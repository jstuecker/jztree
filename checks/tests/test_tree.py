import jax
import jax.numpy as jnp
import numpy as np
from jztree.data import LevelInfo, Pos, PosMass, TreeHierarchy, pad_particles
import pytest
import numpy.testing as npt
from jztree.config import TreeConfig
from jztree.tree import detect_leaf_boundaries, get_node_geometry, search_sorted_z, zsort, build_tree_hierarchy
from jztree_utils import ics
import jztree as jz

def test_tree_hierarchy(tree_hierarchy : TreeHierarchy):
    th = tree_hierarchy

    nleaves = jnp.argmax(th.ispl_n2l.get(0))
    for lvl in range(1, th.num_planes()):
        in2l = th.ispl_n2l.get(lvl)
        in2n = th.ispl_n2n.get(lvl)

        assert jnp.all(in2l[1:] >= in2l[:-1])
        assert jnp.all(in2n[1:] >= in2n[:-1])
        
        assert jnp.max(in2l) == nleaves
        assert jnp.max(in2n) == jnp.argmax(th.ispl_n2n.get(lvl-1))
    
    npart = jnp.sum(th.npart(0))
    for i in range(th.num_planes()):
        assert jnp.sum(th.npart(i)) == npart
        lvls = th.lvl.get(i, size=th.num(i))
        assert jnp.all((lvls >= -450 ) & (lvls < 100))


@pytest.mark.skip_in_quick
def test_coincident_tree():
    npart = 1_000_000
    point = jnp.array([0.7, -0.2, 0.4], dtype=jnp.float32)
    pos = jnp.broadcast_to(point, (npart, 3))
    cfg = TreeConfig()
    th = jax.block_until_ready(build_tree_hierarchy.jit(pos, cfg_tree=cfg))

    assert th.num_planes() > 1
    num_children = npart
    total_nodes = 0
    for level in range(th.num_planes()):
        num = int(th.num(level))
        assert 0 < num < num_children
        splits = np.asarray(th.ispl_n2n.get(level))[:num + 1]
        assert splits[0] == 0
        assert splits[-1] == num_children
        assert np.all(np.diff(splits) > 0)

        counts = np.asarray(th.npart(level))[:num]
        assert counts.sum() == npart
        assert np.all(counts > 0)
        assert counts.max() <= int(cfg.max_leaf_size * cfg.coarse_fac**level)
        bounds = np.asarray(th.bounds.get(level))[:num]
        expected = np.broadcast_to(np.tile(np.asarray(point), 2), bounds.shape)
        npt.assert_array_equal(bounds, expected)
        total_nodes += num
        num_children = num

    # The degenerate geometry must still produce a compact hierarchy.
    assert total_nodes < 2 * ((npart + cfg.max_leaf_size - 1) // cfg.max_leaf_size)


def test_node_geometry(pos_mass_z: PosMass):
    pos = pos_mass_z.pos
    pos = pos[::500]
    ispl = jnp.sort(jax.random.randint(jax.random.PRNGKey(42), (50,), 0, pos.shape[0]))

    cent, ext = get_node_geometry(pos, ispl[:-1], ispl[1:], result="cent_ext")

    for i in range(len(ispl)-1):
        if ispl[i+1] - ispl[i] <= 1:
            continue
        pnode = pos[ispl[i]:ispl[i+1]]

        pmin, pmax = jnp.min(pnode, axis=0), jnp.max(pnode, axis=0)
                
        npt.assert_array_less(cent[i] - ext[i]*0.5, pmin)
        npt.assert_array_less(pmax, cent[i] + ext[i]*0.5)

        # Check that node is not too big, by seeing that half the extent would not be sufficient
        if jnp.all(jnp.isfinite(ext[i])):
            assert jnp.any(cent[i] - ext[i]*0.25 >= pmin) or jnp.any(cent[i] + ext[i]*0.25 <= pmax)

def test_x64_leaves():
    with jax.enable_x64():
        pos = 100.0 * jax.random.normal(jax.random.PRNGKey(42), (10_000, 3), dtype=jnp.float64)
        posz = zsort.jit(pos)[0]

        linfo = LevelInfo(dim=posz.shape[-1], dtype=posz.dtype)
        lvl_bound = jnp.array((linfo.max_lvl(), linfo.max_lvl()), dtype=jnp.int32)

        ispl_implicit = detect_leaf_boundaries.jit(posz, leaf_size=32)
        ispl_explicit = detect_leaf_boundaries.jit(posz, leaf_size=32, lvl_bound=lvl_bound)

        ispl_implicit = np.asarray(ispl_implicit)
        ispl_explicit = np.asarray(ispl_explicit)
        npt.assert_array_equal(ispl_implicit, ispl_explicit)

        spl = ispl_implicit[:np.argmax(ispl_implicit == len(posz)) + 1]
        assert spl[0] == 0
        assert spl[-1] == len(posz)
        assert np.all(spl[1:] > spl[:-1])
        assert np.all(spl[1:] - spl[:-1] <= 32)

def test_multi_type_tree():
    n1, n2 = int(1e5), int(2e5)
    p1 = ics.uniform_particles(n1)
    p2 = ics.uniform_particles(n2)

    (p1z, p2z), th = jz.tree.zsort_and_tree_multi_type.jit((p1,p2), cfg_tree=jz.config.KNNConfig().tree)

    ispl_t = th.ispl_l2p_per_type
    assert jnp.all(ispl_t[0,1:] >= ispl_t[0,:-1])
    assert jnp.all(ispl_t[1,1:] >= ispl_t[1,:-1])
    assert ispl_t[0,-1] == n1
    assert ispl_t[1,-1] == n2

    nleaves = th.num(0)
    cent = th.geom_cent.get(0, nleaves)
    ext = jz.tree._lvl_to_ext(th.lvl.get(0, nleaves), th.info())

    ileaf1 = jz.tools.inverse_of_splits(ispl_t[0], n1)
    ileaf2 = jz.tools.inverse_of_splits(ispl_t[1], n2)

    assert jnp.all(p1z.pos >= cent[ileaf1] - 0.5*ext[ileaf1])
    assert jnp.all(p1z.pos <= cent[ileaf1] + 0.5*ext[ileaf1])

    assert jnp.all(p2z.pos >= cent[ileaf2] - 0.5*ext[ileaf2])
    assert jnp.all(p2z.pos <= cent[ileaf2] + 0.5*ext[ileaf2])
    
def get_pos(N=5555, xmin=0., xmax=1., seed=1):
    pos0 = jax.random.uniform(
        jax.random.PRNGKey(seed), (N,3), dtype=jnp.float32, minval=xmin, maxval=xmax
    )
    
    return pos0

def test_zsort_infinities():
    xin = jnp.array([
        [0.1, 0.1, 0.5],
        [jnp.nan, jnp.nan, jnp.nan],
        [0.5, 0.1, 0.1],
        [jnp.inf, 0.2, jnp.inf],
        [-0.7, jnp.inf, 0.],
        [-jnp.inf, -jnp.inf, -jnp.inf],
        [0.3, 0.3, 0.3]
    ])
    xout = jnp.array([
        [-jnp.inf, -jnp.inf, -jnp.inf],
        [-0.7,  jnp.inf,  0. ],
        [ 0.3,  0.3,  0.3],
        [ 0.1,  0.1,  0.5],
        [ 0.5,  0.1,  0.1],
        [ jnp.inf,  0.2,  jnp.inf],
        [ jnp.nan,  jnp.nan,  jnp.nan]
    ])

    xz = zsort.jit(xin)[0]

    assert jnp.all(xout[:-1] == xz[:-1])
    assert jnp.all(jnp.isnan(xz[-1]))  # have to split of nan comparison since nan != nan

@pytest.mark.parametrize('dim', [2, 3])
def test_search_sorted_z(dim):
    posz, idz = zsort.jit(get_pos(1387, xmin=0.1, xmax=0.4, seed=0)[:, :dim])
    posz2, idz2 = zsort.jit(get_pos(2222, xmin=0.1, xmax=0.4, seed=2)[:, :dim])

    iself = search_sorted_z.jit(posz, posz)
    assert jnp.all(iself == jnp.arange(len(posz), dtype=jnp.int32))

    i2 = search_sorted_z.jit(posz, posz2)
    pos_ins = jnp.insert(posz, i2, posz2, axis=0)
    pos_ins_ref = zsort.jit(pos_ins)[0]
    assert jnp.all(pos_ins == pos_ins_ref), "If indices were right, we should already be in z-order"

def test_leaf_search(pos_mass_z: PosMass, tree_hierarchy: TreeHierarchy):
    # Check whether we can learn the right leaf numbers just from the leaf positions
    nleaves = tree_hierarchy.lvl.num(0)
    xleaf = tree_hierarchy.geom_cent.get(0, nleaves)
    spl = tree_hierarchy.splits_leaf_to_part(size=nleaves+1)

    ileaf = search_sorted_z(xleaf, pos_mass_z.pos, leaf_search=True)
    spl2 = jnp.searchsorted(ileaf, jnp.arange(len(xleaf)+1), side="left")

    print("lvl", tree_hierarchy.lvl.get(0, 20))

    assert jnp.all(spl == spl2), "Leaf ranges should be identical"

def test_tree_nans(pos_mass_z: PosMass):
    cfg_tree = TreeConfig(mass_centered=True)
    npart = len(pos_mass_z.pos)
    nextra = 1356

    pos_mass_z2 = PosMass(
        pos = jnp.pad(pos_mass_z.pos, ((0,nextra),(0,0)), constant_values=jnp.nan),
        mass = jnp.pad(pos_mass_z.mass, (0, nextra), constant_values=jnp.nan),
        num_total=npart
    )

    th1 = build_tree_hierarchy(pos_mass_z, cfg_tree)
    th2 = build_tree_hierarchy(pos_mass_z2, cfg_tree)

    assert th1.ispl_n2l.all_equal(th2.ispl_n2l)
    assert th1.ispl_n2n.all_equal(th2.ispl_n2n)
    assert th1.geom_cent.all_equal(th2.geom_cent)
    assert th1.lvl.all_equal(th2.lvl)
    assert th1.mass.all_equal(th2.mass)
    assert th1.mass_cent.all_equal(th2.mass_cent)


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize("dim,dtype", [(3, jnp.float32), (2, jnp.float64)])
def test_node_bounds(dim, dtype):
    with jax.enable_x64():
        pos = np.random.default_rng(15).uniform(-1., 1., (512, dim))
        pos[:, -1] = .375  # Include a zero-width axis.
        pz, th = jz.tree.zsort_and_tree.jit(jnp.asarray(pos, dtype=dtype), TreeConfig(max_leaf_size=48, coarse_fac=8., stop_coarsen=32))
        pz = np.asarray(pz)
        for level in range(th.num_planes()):
            num = int(th.num(level))
            lo, hi = np.split(np.asarray(th.bounds.get(level))[:num], 2, axis=-1)
            splits = np.asarray(th.splits_leaf_to_part())[np.asarray(th.ispl_n2l.get(level, num+1))]
            for i in range(num):
                points = pz[splits[i]:splits[i+1]]
                np.testing.assert_array_equal(lo[i], points.min(axis=0))
                np.testing.assert_array_equal(hi[i], points.max(axis=0))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("leaf", [True, False])
def test_cuda_bounds_ragged_ranges(dtype, dim, leaf):
    """Exact extrema across empty, partial-warp and multi-iteration ranges."""
    with jax.enable_x64():
        rng = np.random.default_rng(123)
        lo = rng.normal(size=(1200, dim)).astype(np.dtype(dtype))
        hi = lo if leaf else lo + abs(rng.normal(size=lo.shape)).astype(lo.dtype)
        # Five live nodes; unused slots deliberately point into NaN padding.
        lo[1060:] = np.nan
        hi[1060:] = np.nan
        splits = np.array([0, 0, 1, 33, 97, 1060, 1200, 1200, 1200], dtype=np.int32)
        actual = jz.tree._reduce_node_bounds.jit(
            jnp.asarray(lo if leaf else np.concatenate((lo, hi), axis=-1)),
            jnp.asarray(splits), jnp.int32(5), leaf=leaf)
        actual_lo, actual_hi = np.split(np.asarray(actual), 2, axis=-1)
        expected_lo = np.full((8, dim), np.inf, dtype=lo.dtype)
        expected_hi = np.full((8, dim), -np.inf, dtype=lo.dtype)
        for i in range(5):
            if splits[i] < splits[i+1]:
                expected_lo[i] = lo[splits[i]:splits[i+1]].min(axis=0)
                expected_hi[i] = hi[splits[i]:splits[i+1]].max(axis=0)
        np.testing.assert_array_equal(actual_lo, expected_lo)
        np.testing.assert_array_equal(actual_hi, expected_hi)


_geom_cent = jax.jit(lambda tree: tree.geom_cent)


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dim", [3, 2])
def test_geom_cent(dtype, dim):
    """Compare particle-based geometry with reconstruction from node bounds."""
    with jax.enable_x64():
        rng = np.random.default_rng(9)
        boundary = dtype(.5)
        maximum = dtype(np.finfo(dtype).max)
        subnormal = np.nextafter(dtype(0), dtype(1))
        cases = [rng.uniform(-1, 1, (128, dim)).astype(dtype)]
        # Cell boundaries on either side of zero, coincident coordinates,
        # subnormals and extreme finite coordinates.
        for values in [
            [np.nextafter(boundary, dtype(0)), boundary, np.nextafter(boundary, dtype(1))],
            [-boundary, np.nextafter(-boundary, dtype(-1)), np.nextafter(-boundary, dtype(0))],
            [dtype(.375)], [dtype(0), dtype(-0.)],
            [-subnormal, dtype(0), subnormal], [dtype(np.finfo(dtype).tiny)],
            [np.nextafter(maximum, dtype(0)), maximum], [-maximum, maximum],
        ]:
            cases.append(np.resize(np.asarray(values, dtype=dtype), (128, dim)))
        for i, pos in enumerate(cases):
            part = Pos(pos=jnp.asarray(pos), num=len(pos), num_total=len(pos))
            if i == 0:
                part = pad_particles(part, 32)
            partz, tree = jz.tree.zsort_and_tree.jit(part, TreeConfig(stop_coarsen=16))
            # Reference uses particle endpoints; the property uses reduced node minima.
            splits = tree.ispl_n2n.get(0)[tree.ispl_n2l.data]
            levels, centers = get_node_geometry.jit(
                partz.pos, splits[:-1], splits[1:], num=tree.ispl_n2l.nfilled()-1,
                result="lvl_cent")
            remove = tree.ispl_n2l.ispl[1:-1]-1
            centers = jnp.delete(centers, remove, axis=0, assume_unique_indices=True)
            levels = jnp.delete(levels, remove, assume_unique_indices=True)
            restored = _geom_cent(tree)
            n = int(tree.lvl.nfilled())
            uint = np.uint32 if dtype == np.float32 else np.uint64
            np.testing.assert_array_equal(np.asarray(restored.data)[:n].view(uint),
                                          np.asarray(centers)[:n].view(uint))
            np.testing.assert_array_equal(tree.lvl.data, levels)
            np.testing.assert_array_equal(restored.ispl, tree.lvl.ispl)
            assert np.isnan(np.asarray(restored.data)[n:]).all()
            assert np.isnan(np.asarray(restored.fill_values)).all()


def test_config_representation_and_dynamic_thresholds():
    from dataclasses import replace
    from io import StringIO
    from jztree.config import KNNConfig, RegularizationConfig

    from jztree.config import FofConfig, TreeConfig
    # Regularization is off by default in all configs; it can be switched back on.
    assert KNNConfig().tree.regularization is not None
    assert FofConfig().tree.regularization is None
    assert TreeConfig().regularization is None
    default = KNNConfig()
    cfg = replace(default, tree=replace(default.tree, regularization=RegularizationConfig()))
    output = StringIO()
    cfg.print(file=output, links=None)
    assert 'KNNConfig' in output.getvalue()
    assert 'regularize_percentile = 90.0' in output.getvalue()
    assert '\x1b' not in repr(cfg)
    traces = []

    @jax.jit
    def thresholds(config):
        traces.append(None)
        return config.tree.regularization.max_volume_fac

    assert thresholds(cfg) == 20
    changed = replace(cfg, tree=replace(cfg.tree, regularization=RegularizationConfig(max_volume_fac=30.)))
    assert thresholds(changed) == 30
    assert len(traces) == 1
    leaves, structure = jax.tree.flatten(cfg)
    assert repr(jax.tree.unflatten(structure, leaves)) == repr(cfg)

    # Structural field changes retrace, without hashing the containing configs.
    structural = replace(changed, tree=replace(changed.tree, max_leaf_size=24))
    assert thresholds(structural) == 30
    assert len(traces) == 2
    assert KNNConfig.__hash__ is None


@pytest.mark.parametrize("seed,nsrc,nquery", [(130, 952, 435), (133, 770, 751), (137, 742, 637), (142, 314, 14),
                                          (138, 879, 507), (139, 698, 295), (131, 719, 467), (119, 685, 655)])
def test_multi_type_leaves_respect_max_size(seed, nsrc, nquery):
    """No leaf holds more than max_leaf_size particles of any type (sources and queries)."""
    cfg = jz.config.KNNConfig().tree  # max_leaf_size = 48, the size used for the seeds below
    rng = np.random.default_rng(seed)
    src = jnp.asarray(rng.random((nsrc, 3), dtype=np.float32))
    query = jnp.asarray(rng.random((nquery, 3), dtype=np.float32))

    _, th = jz.tree.zsort_and_tree_multi_type.jit((src, query), cfg_tree=cfg)

    for itype, num in enumerate((nsrc, nquery)):
        spl = np.asarray(th.splits_leaf_to_part(ptype=itype))
        counts = np.diff(spl)
        assert counts.sum() == num
        assert counts.max() <= cfg.max_leaf_size, f"type {itype}: leaf with {counts.max()} particles"


@pytest.mark.parametrize("capacity", [2**31, 2**31 + 1])
def test_int32_capacity_rejection(capacity):
    """Reject oversized shapes during tracing without allocating their storage."""
    from jztree.tree import _dense_interaction_list

    with pytest.raises(ValueError, match=f"Particle capacity {capacity}.*signed int32"):
        jax.eval_shape(zsort, jax.ShapeDtypeStruct((capacity, 3), jnp.float32))
    with pytest.raises(ValueError, match=f"Interaction-list capacity {capacity}.*signed int32"):
        jax.eval_shape(lambda: _dense_interaction_list(jnp.int32(1), 1, capacity))


def test_int32_interaction_capacity_boundary():
    from jztree.tree import _dense_interaction_list

    result = jax.eval_shape(lambda: _dense_interaction_list(jnp.int32(1), 1, 2**31 - 1))
    assert result.isrc.shape == (2**31 - 1,)
