import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P, NamedSharding, AxisType
from jztree.jax_ext import get_rank_info, expanding_shard_map, shard_map_constructor
from jztree.config import FofConfig
from jztree.tools import cumsum_starting_with_zero, multi_to_dense
from jztree.data import ParticleData, Link, Label, flatten_particles, pad_particles
from jztree.data import squeeze_particles, expand_particles, squeeze_catalogue, sort_catalogue
from jztree.tree import zsort_and_tree, zsort
from jztree.fof import _distr_link, _insert_links, distr_fof_labels, fof_labels
from jztree.fof import fof_and_catalogue, fof_and_catalogue
from jztree_utils import ics
import importlib
has_discodj = importlib.util.find_spec("discodj") is not None

mesh = jax.sharding.Mesh(jax.devices(), ('gpus',), axis_types=(AxisType.Auto))
sharding = NamedSharding(mesh, P('gpus'))

@pytest.mark.skipif((jax.device_count() <= 1) or (jax.device_count() > 4), reason="Only single node")
@pytest.mark.shrink_in_quick(keep_index=2)
@pytest.mark.parametrize("nperdev", (16, 256, 5012))
def test_distributed_links(nperdev):
    """Define a random distributed link graph and check against local implementation"""

    ndev = len(jax.devices())
    
    iA = jnp.arange(ndev*nperdev)
    irand = jax.random.randint(jax.random.key(0), len(iA), minval=0, maxval=nperdev//2)
    iB = jnp.maximum(iA - irand, 0)

    links = Link(
        Label(iA // nperdev, iA % nperdev),
        Label(iB // nperdev, iB % nperdev)
    )

    @jax.jit
    @jax.shard_map(out_specs=P("gpus"), in_specs=P("gpus"), mesh=mesh)
    def my_distr_links(links: Link):
        labels = links.a
        igroup = links.a.igroup

        rank, ndev, axis_name = get_rank_info()

        dev_spl = (jnp.zeros(ndev+1, dtype=jnp.int32)).at[rank+1].set(len(igroup))

        labels = _distr_link(
            igroup, labels, links, dev_spl, len(igroup) + rank*0,
        )
        
        # convert back to global indices
        return labels.igroup + labels.irank * len(igroup)
    
    igroup_a = _insert_links(iA, iA, iB, num_links=len(iA)) # fully local operation
    igroup_b = my_distr_links(links)[:ndev*nperdev] # distributed linking

    assert jnp.all(igroup_a == igroup_b)

def my_distr_fof_labels(seed):
    # almost everything gets linked so we need a bit larger allocation than usual:
    cfg = FofConfig(alloc_fac_distr_links=0.1)
    part = ics.gaussian_particles(1024*1024, npad=1024*256, seed=seed)
    partz, igroup = distr_fof_labels(part, rlink=0.03, linearize_labels=True, cfg=cfg)
    return partz, igroup
my_distr_fof_labels.smapped = expanding_shard_map(my_distr_fof_labels, 
    in_specs=P(), input_tiled=True, mesh=mesh, jit=True
)

@pytest.mark.shrink_in_quick
@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
@pytest.mark.parametrize("seed", [3,17,23,99])
def test_labels_vs_single(seed):
    partz, igroup1 = my_distr_fof_labels.smapped(seed)
    dev_spl = cumsum_starting_with_zero(partz.num)
    # combine arrays into one:
    igroup1 = multi_to_dense(igroup1, dev_spl, out_size=dev_spl[-1])
    partz = squeeze_particles(partz)
    
    partz, igroup2 = fof_labels.jit(partz, rlink=0.03)

    assert igroup1 == pytest.approx(igroup2, abs=0.1)

@pytest.mark.shrink_in_quick
@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
@pytest.mark.parametrize("seed", [0,17,23,99])
def test_catalogue_vs_single(seed):
    # almost everything gets linked so we need a bit larger allocation than usual:
    cfg = FofConfig(alloc_fac_distr_links=0.1)
    part = ics.gaussian_particles.smap(mesh, jit=True)(1024*1024, npad=1024*256, seed=seed)
    partf, cata1 = fof_and_catalogue.smap(mesh, jit=True)(part, rlink=0.05, cfg=cfg)

    p2, cata2 = fof_and_catalogue.jit(squeeze_particles(partf), rlink=0.05)
    
    # Sort by masses and equalize shapes
    assert np.sum(cata1.ngroups) == np.sum(cata2.ngroups)

    cata1 = sort_catalogue(squeeze_catalogue(cata1, offset_mode="global", nparts=partf.num))
    cata2 = sort_catalogue(squeeze_catalogue(cata2))

    assert jnp.all(cata1.count == cata2.count)
    assert jnp.all(cata1.offset.astype(jnp.int32) == cata2.offset)
    assert cata1.mass == pytest.approx(cata2.mass, abs=0.1)
    # Float32 summation order changes with the partition. Previous eight-GPU
    # million-particle groups differed by 0.0106--0.0124; the analytic million-
    # contribution regression independently reproduces 0.01092 rounding error.
    # Only large-group centres receive headroom; small groups retain 0.01.
    centre_atol = jnp.where(cata1.count >= 1_000_000, 0.02, 0.01)
    centre_error = jnp.abs(cata1.com_pos - cata2.com_pos)
    print("CATALOGUE_PARTITION_ERROR", seed, float(jnp.max(centre_error)), flush=True)
    assert jnp.all(centre_error <= centre_atol[:, None] + 1e-6 * jnp.abs(cata2.com_pos))
    assert cata1.com_inertia_radius == pytest.approx(cata2.com_inertia_radius, abs=0.01)

@pytest.mark.skipif(not has_discodj, reason="requires DISCO-DJ (discodj) installed")
@pytest.mark.skipif(jax.process_count() > 1, reason="Host-array comparisons require a single host")
def test_discodj_particles():
    """The DISCO-DJ handoff preserves live particles, mass and padded storage."""
    ndev = jax.device_count()
    part = jax.block_until_ready(ics.multi_gpu_dj_sim.jit(boxsize=100., num_per_device=16**3))
    live = np.arange(part.pos.shape[1])[None, :] < np.asarray(part.num)[:, None]
    pos = np.asarray(part.pos)[live]
    assert int(np.sum(part.num)) == part.num_total
    assert len(pos) == part.num_total
    assert np.all(np.isfinite(pos))
    assert np.all((pos >= 0.) & (pos < 100.))
    assert np.all(np.isfinite(np.asarray(part.vel)[live]))
    assert np.all(np.asarray(part.mass) > 0.)
    if ndev > 1:
        assert part.pos.shape[1] * ndev > part.num_total

    if ndev == 1:
        local = jax.block_until_ready(ics.discodj_sim.jit(16, 100.))
        np.testing.assert_allclose(pos, local.pos.reshape(-1, 3), atol=1e-4)
        np.testing.assert_allclose(part.mass[0], local.mass * 1e10)
        normalized = jax.block_until_ready(ics.discodj_particles.jit(8, 100.))
        assert len(normalized.pos) * normalized.mass == pytest.approx(1.)
        assert np.all(np.isfinite(normalized.pos))


@pytest.mark.skip_in_quick
@pytest.mark.skipif(not has_discodj, reason="requires discodj module installed")
@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
def test_discodj_fof():
    mesh = jax.sharding.Mesh(jax.devices(), ("gpus",), axis_types=(AxisType.Explicit,))
    ndev = jax.device_count()
    boxsize = 1000.

    part = ics.multi_gpu_dj_sim.jit(boxsize=boxsize, num_per_device=128**3)

    rlink = 0.2 * boxsize / np.cbrt(part.num_total)

    def distr_fof(part: ParticleData):
        ndev = jax.lax.axis_size("gpus")

        part = pad_particles(part, int(part.num_total // ndev * 0.5))
        cfg = FofConfig()
        cfg.tree.alloc_fac_nodes = 1.2
        part_fof, cata = fof_and_catalogue(part, rlink=rlink, boxsize=boxsize, cfg=cfg)
        return part_fof, cata
    distr_fof = expanding_shard_map(distr_fof, mesh=mesh, jit=True)
    
    sharding = jax.sharding.NamedSharding(mesh, P())
    cata = jax.device_put(distr_fof(part)[1], sharding)

    cata = sort_catalogue(squeeze_catalogue(cata))

    print(cata.mass[0:20])

    assert (jnp.max(cata.mass) >= 1e15) & (jnp.max(cata.mass) <= 1e17)


@pytest.mark.skip_in_quick
def test_cosmo_fof_partition(request):
    """Opt in with --run-cosmo-fof-validation on eight GPUs across processes.

    E.g. two nodes with four GPU tasks each, running this test on every rank.
    Generate one realization, replicate the distributed result, then compare
    against a local one-GPU reference on every process. Replication is deliberate
    here: each reference GPU needs memory for all 512^3 particles and its tree.
    For development, temporarily reduce ngrid below (keep a multiple of eight).
    A skip is not a completed validation; look for COSMO_FOF_RESULT agreement=True.
    """
    if not request.config.getoption("--run-cosmo-fof-validation"):
        pytest.skip("Opt in with --run-cosmo-fof-validation; comparison NOT RUN")
    if not has_discodj:
        pytest.skip("Requires DISCO-FM (discodj); comparison NOT RUN")
    if (jax.device_count() != 8 or jax.process_count() < 2
            or any(d.platform != "gpu" for d in jax.devices())):
        pytest.skip("Requires eight GPUs across multiple processes; comparison NOT RUN")

    from jztree.fof import fof_is_superset
    from discodj.config import SimConfig
    import gc

    ngrid, boxsize, n_steps = 512, 1000., 16
    n = ngrid**3
    rlink = 0.2 * boxsize / np.cbrt(n)
    mesh8 = jax.sharding.Mesh(jax.devices(), ("gpus",), axis_types=(AxisType.Explicit,))
    mesh1 = jax.sharding.Mesh([jax.local_devices()[0]], ("gpus",),
                              axis_types=(AxisType.Explicit,))
    replicated = NamedSharding(mesh8, P())
    local = NamedSharding(mesh1, P())
    cfg = FofConfig()
    cfg.tree.alloc_fac_nodes = 1.2
    print(f"COSMO_FOF_CONFIG ngrid={ngrid} seed=0 boxsize={boxsize} "
          f"a_ini=0.02 a_end=1 lpt_order=1 PM_res={ngrid} assignment=FFI "
          f"steps={n_steps} stepper=bullfrog simulation_padding=0.25 "
          f"cosmology={SimConfig().cosmology!r} fof={cfg!r}", flush=True)

    def simulate():
        sim = ics.discodj_sim(ngrid, boxsize, n_steps)
        num = sim.num if sim.num is not None else jnp.int32(n // 8)
        counts = jax.lax.all_gather(num, "gpus")
        rank = jax.lax.axis_index("gpus")
        offset = jnp.sum(jnp.where(jnp.arange(8) < rank, counts, 0))
        # Only positions, counts and stable IDs escape the simulation.
        return ParticleData(pos=sim.pos, num=num, num_total=n,
                            id=offset + jnp.arange(sim.pos.shape[0], dtype=jnp.int32))

    part = jax.block_until_ready(expanding_shard_map(simulate, mesh=mesh8, jit=True)())
    counts = jax.device_put(part.num, replicated).addressable_shards[0].data
    assert int(jnp.sum(counts)) == n, "Simulation particle count differs from requested N"
    jax.clear_caches()
    gc.collect()

    def distributed(p):
        p = pad_particles(p, n // 8 // 2)
        return distr_fof_labels(p, rlink=rlink, boxsize=boxsize, cfg=cfg,
                               linearize_labels=True)

    result = jax.block_until_ready(expanding_shard_map(distributed, mesh=mesh8, jit=True)(part))
    del part
    # Collective resharding on all processes; never convert a non-addressable
    # global array to NumPy. Select a local replica for the one-GPU calculation.
    result = jax.device_put(result, replicated)
    part, labels8 = jax.tree.map(
        lambda x: jax.device_put(x.addressable_shards[0].data, local), result)
    del result
    assert int(jnp.sum(part.num)) == n, "Distributed FoF changed the live count"

    @jax.jit
    def compact(p, labels):
        splits = cumsum_starting_with_zero(p.num)
        return squeeze_particles(p), multi_to_dense(labels, splits, out_size=n)

    dense, labels8 = jax.block_until_ready(compact(part, labels8))
    del part

    @jax.jit
    def valid_particles(p):
        occurrences = jnp.zeros(n, dtype=jnp.int32).at[p.id].add(1)
        # Float32 periodic wrapping can round a tiny negative coordinate to L.
        # Keep these exact positions: L and 0 are the same periodic endpoint.
        return dict(invalid_ids=jnp.sum((p.id < 0) | (p.id >= n)),
                    missing_ids=jnp.sum(occurrences == 0), duplicate_ids=jnp.sum(occurrences > 1),
                    nonfinite=jnp.sum(~jnp.isfinite(p.pos)),
                    outside_box=jnp.sum((p.pos < 0) | (p.pos > boxsize)))

    integrity = {key: int(value) for key, value in valid_particles(dense).items()}
    print(f"COSMO_FOF_INTEGRITY {integrity} "
          f"pos_min={float(jnp.nanmin(dense.pos))} pos_max={float(jnp.nanmax(dense.pos))}", flush=True)
    assert not any(integrity.values()), f"Invalid live particle data: {integrity}"
    pos = dense.pos
    del dense
    jax.clear_caches()
    gc.collect()

    @jax.jit
    def reference(p):
        # These are precisely the distributed output's live positions, in the
        # same order as labels8. No second simulation or matching by coordinates.
        return fof_labels(p, rlink=rlink, boxsize=boxsize, cfg=cfg, output_order="input")[1]

    labels1 = jax.block_until_ready(reference(pos))
    del pos

    @jax.jit
    def equivalent(a, b):
        return (jnp.all((a >= 0) & (a < n)) & jnp.all((b >= 0) & (b < n))
                & fof_is_superset(a, b) & fof_is_superset(b, a))

    agreement = bool(equivalent(labels1, labels8))
    print(f"COSMO_FOF_RESULT process={jax.process_index()} devices=8 "
          f"processes={jax.process_count()} particles={n} boxsize={boxsize} "
          f"rlink={rlink} comparison_completed=True agreement={agreement}", flush=True)
    assert agreement, "One- and eight-GPU FoF partitions disagree"
