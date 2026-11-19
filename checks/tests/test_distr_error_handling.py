"""Runtime checks (jztree.checks) across ranks and automatic fixes of distributed kNN and FoF.

Also runs on a single device. On multiple ranks, a check that fails on some ranks only must raise
the same error on every rank (instead of the other ranks hanging in the next collective).
"""
import jax
import jax.numpy as jnp
import pytest
from jax.sharding import PartitionSpec as P, AxisType

import jztree as jz
from jztree.checks import raise_if, check_info
from jztree.config import KNNConfig, FofConfig
from jztree.config_utils import config_dataclass, static_field
from jztree import knn
from jztree.fof import distr_fof_labels, fof_labels
from jztree.data import squeeze_any, squeeze_particles
from jztree.jax_ext import expanding_shard_map
from jztree.tools import cumsum_starting_with_zero, multi_to_dense
from jztree_utils import ics

mesh = jax.sharding.Mesh(jax.devices(), ('gpus',), axis_types=(AxisType.Auto))
ndev = jax.device_count()

@config_dataclass(slots=True)
class ToyConfig:
    alloc_fac: float = static_field(default=1.0)

def uneven_failure(cfg):
    """Rank 0 and the last rank overflow small allocations (the last one more); a collective
    follows the check."""
    def step():
        rank = jax.lax.axis_index("gpus")
        need = jnp.where(rank == ndev - 1, 50, jnp.where(rank == 0, 30, 5)).astype(jnp.int32)
        have = int(10 * cfg.alloc_fac)
        tok = raise_if(need > have, "Allocation too small (need: {need}, have: {have})",
                       need=need, have=have, fix="alloc_fac")
        return jnp.broadcast_to(jax.lax.psum(need + tok, "gpus"), (1,))
    return jax.jit(jax.shard_map(step, mesh=mesh, in_specs=(), out_specs=P("gpus")))()

def test_uneven_failure():
    with pytest.raises(RuntimeError) as err:
        uneven_failure(ToyConfig(alloc_fac=1.0)).block_until_ready()
    info = check_info(err.value)
    nfailed = 2 if ndev > 1 else 1
    # All ranks report the rank that needs the largest fix
    assert info.values == {"need": 50, "have": 10}
    assert (info.rank, info.nfailed) == (ndev - 1, nfailed)
    assert f"on rank {ndev - 1}; {nfailed} of {ndev} ranks failed" in str(err.value)

    # Every rank computes the same new config, and therefore compiles the same program
    out, cfg = jz.run_with_fixes(uneven_failure, ToyConfig(alloc_fac=1.0), verbose=False)
    assert cfg.alloc_fac == pytest.approx(5.5)
    expected = 50 + (30 + 5 * (ndev - 2) if ndev > 1 else 0)
    assert int(out.addressable_shards[0].data[0]) == expected

def distr_knn(part, cfg):
    rnn, inn = knn.knn.smap(mesh, jit=True)(
        part, k=4, cfg=cfg, output_order="input", result="rad_globalidx"
    )
    return squeeze_any((rnn, inn), rnn.shape[1], part.num, part.num_total)

def knn_cfg(**kwargs):
    """Default kNN config with enough node allocation for the node exchange between ranks."""
    cfg = KNNConfig(**kwargs)
    cfg.tree.alloc_fac_nodes = 2.0
    return cfg

def gaussian_fof(cfg, npad=1024*64):
    def f(seed):
        part = ics.gaussian_particles(1024*256, npad=npad, seed=seed)
        return distr_fof_labels(part, rlink=0.05, linearize_labels=True, cfg=cfg)
    return expanding_shard_map(f, in_specs=P(), input_tiled=True, mesh=mesh, jit=True)(17)

def compare_fof(partz, igroup):
    dev_spl = cumsum_starting_with_zero(partz.num)
    igroup = multi_to_dense(igroup, dev_spl, out_size=dev_spl[-1])
    partz, igroup_ref = fof_labels.jit(squeeze_particles(partz), rlink=0.05)
    assert igroup == pytest.approx(igroup_ref, abs=0.1)

def test_distr_fixes():
    """Distributed kNN and FoF recover from too small node, interaction-list, communication and
    link allocations, and match the results with default allocations."""
    part = ics.uniform_particles.smap(mesh, jit=True)(1000000, npad=400000)
    rnn_ref, inn_ref = distr_knn(part, knn_cfg())

    cfg = KNNConfig(alloc_fac_ilist=10.)
    cfg.tree.alloc_fac_nodes = 0.3
    fixes = []
    def f(cfg):
        fixes.append(cfg)
        return distr_knn(part, cfg)
    (rnn, inn), cfg = jz.run_with_fixes(f, cfg, verbose=False)
    assert len(fixes) > 2, "expected failed node and interaction-list allocations"
    assert jnp.all(inn == inn_ref)
    assert jnp.allclose(rnn, rnn_ref)

    # extra_pad_fac=0: on many ranks the padding may need to grow as well
    cfg = FofConfig(alloc_fac_ilist=8., alloc_fac_distr_links=0.001, extra_pad_fac=0.)
    fixes = []
    def f(cfg):
        fixes.append(cfg)
        return gaussian_fof(cfg)
    (partz, igroup), cfg = jz.run_with_fixes(f, cfg, verbose=False)
    assert len(fixes) > 1, "expected at least one failed attempt"
    compare_fof(partz, igroup)

def test_distr_padding():
    """Inputs with too little padding: without extra_pad_fac the fix explains what to do, with
    it the padding grows automatically and input-ordered outputs keep the input length."""
    part_ref = ics.uniform_particles.smap(mesh, jit=True)(1000000, npad=400000)
    rnn_ref, inn_ref = distr_knn(part_ref, knn_cfg())
    # Same positions, but almost no padding (none at all is rejected at trace time)
    part = ics.uniform_particles.smap(mesh, jit=True)(1000000, npad=100)

    if ndev > 1:
        with pytest.raises(RuntimeError) as err:
            distr_knn(part, knn_cfg())[0].block_until_ready()
        assert "padding" in check_info(err.value).suggest_fixes()
        with pytest.raises(ValueError, match="extra_pad_fac"):
            jz.apply_fix(knn_cfg(), err.value)

    pads = []
    def f(cfg):
        pads.append(cfg.extra_pad_fac)
        return distr_knn(part, cfg)
    (rnn, inn), cfg = jz.run_with_fixes(f, knn_cfg(extra_pad_fac=0.001), verbose=False)
    assert rnn.shape == rnn_ref.shape
    assert jnp.all(inn == inn_ref)
    assert ndev == 1 or len(pads) > 1, "expected at least one failed attempt"

    # FoF uses the same mechanism; the z-ordered outputs have the padded length
    (partz, igroup), cfg = jz.run_with_fixes(
        lambda c: gaussian_fof(c, npad=100), FofConfig(extra_pad_fac=0.001), verbose=False
    )
    compare_fof(partz, igroup)
