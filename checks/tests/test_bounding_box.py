"""Fitted bounds: containment and exact kNN reference checks."""
from dataclasses import replace
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.spatial import cKDTree
import jztree as jz
from jztree.config import TreeConfig, KNNConfig
from jztree.data import PosMass


def config():
    return KNNConfig(tree=replace(KNNConfig().tree, stop_coarsen=32, regularization=None))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("kind", ["uniform", "sheet", "duplicates", "lattice", "periodic", "query", "2d", "signed", "coincident"])
def test_bounding_box_knn(kind, dtype):
    with jax.enable_x64():
        rng = np.random.default_rng(15)
        pos = rng.uniform(size=(2048, 2 if kind == "2d" else 3))
        if kind == "signed": pos = (pos-.5)*1e6
        if kind == "coincident": pos[:] = .375
        if kind == "sheet": pos[:, 2] *= 1e-5
        if kind == "duplicates": pos[1024:] = pos[:1024]
        if kind == "lattice": pos = np.indices((12,12,12)).reshape(3,-1).T / 16
        box = 1. if kind == "periodic" else None
        if box: pos[:, 0] = np.where(pos[:,0] < .5, pos[:,0]*.01, .99+pos[:,0]*.01)
        query = rng.uniform(size=(511,3)) if kind == "query" else None
        pos = jnp.asarray(pos, dtype=dtype)
        query = None if query is None else jnp.asarray(query, dtype=dtype)
        cfg = config()
        rad, ids = jz.knn.knn.jit(pos, k=16, boxsize=box, part_query=query, cfg=cfg)
        rad, ids = np.asarray(rad), np.asarray(ids)
        q = np.asarray(pos if query is None else query)
        ref = cKDTree(np.asarray(pos), boxsize=box).query(q, k=16)[0]
        np.testing.assert_allclose(rad, ref, rtol=1e-4, atol=2e-7)
        delta = abs(np.asarray(pos)[ids] - q[:,None])
        if box: delta = np.minimum(delta, box-delta)
        np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), rad, rtol=1e-4, atol=2e-7)
        assert np.all(np.diff(rad, axis=-1) >= 0)

        pz, _ = jz.tree.zsort.jit(pos)
        th = jz.tree.build_tree_hierarchy.jit(pz, cfg.tree)
        assert_morton_geometry(pz, th)
        pz = np.asarray(pz)
        for level in range(th.num_planes()):
            num = int(th.num(level))
            lo, hi = np.split(np.asarray(th.bounds.get(level))[:num], 2, axis=-1)
            splits = np.asarray(th.splits_leaf_to_part())[np.asarray(th.ispl_n2l.get(level, num+1))]
            for i in range(num):
                points = pz[splits[i]:splits[i+1]]
                assert np.all(points >= lo[i])
                assert np.all(points <= hi[i])
                np.testing.assert_array_equal(lo[i], points.min(axis=0))
                np.testing.assert_array_equal(hi[i], points.max(axis=0))


def test_mass_centering_unchanged():
    pos = jax.random.uniform(jax.random.key(3), (512,3))
    pz, _ = jz.tree.zsort.jit(pos)
    part = PosMass(pos=pz, mass=jnp.linspace(.5,2.,len(pos)))
    mass_tree = jz.tree.build_tree_hierarchy.jit(part, TreeConfig(mass_centered=True))
    plain_tree = jz.tree.build_tree_hierarchy.jit(part, TreeConfig())
    assert mass_tree.center() is mass_tree.mass_cent
    np.testing.assert_array_equal(plain_tree.center().data, plain_tree.geom_cent.data)
    np.testing.assert_array_equal(mass_tree.bounds.data, plain_tree.bounds.data)
    splits = np.asarray(mass_tree.splits_leaf_to_part())
    for i in range(int(mass_tree.num(0))):
        lo, hi = splits[i:i+2]
        expected = np.average(np.asarray(part.pos[lo:hi]), axis=0,
                              weights=np.asarray(part.mass[lo:hi]))
        np.testing.assert_allclose(mass_tree.center().get(0)[i], expected, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("k", [4, 32, 53])
def test_bounding_box_padded(k):
    from jztree.data import Pos, pad_particles
    pos = jax.random.uniform(jax.random.key(42), (2048,3))
    part = pad_particles(Pos(pos=pos, num=2048, num_total=2048), 128)
    pz, _ = jz.tree.zsort.jit(part)
    th = jz.tree.build_tree_hierarchy.jit(pz, config().tree)
    # Only live inputs should contribute to any box.
    for level in range(th.num_planes()):
        n = int(th.num(level))
        assert np.isfinite(np.asarray(th.bounds.get(level))[:n]).all()
    rad, _ = jz.knn.knn.jit(pos,k=k,cfg=config())
    ref = cKDTree(np.asarray(pos)).query(np.asarray(pos), k=k)[0]
    np.testing.assert_allclose(rad,ref,rtol=1e-4,atol=2e-7)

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


@pytest.mark.parametrize('mass_centered', [False, True])
def test_searches_with_prebuilt_tree(mass_centered):
    from jztree.config import FofConfig
    pos = jax.random.uniform(jax.random.key(74), (512, 3))
    part = PosMass(pos=pos, mass=jnp.linspace(.5, 2., 512))
    cfg_tree = TreeConfig(mass_centered=mass_centered, stop_coarsen=16)
    partz, tree = jz.tree.zsort_and_tree.jit(part, cfg_tree)
    assert tree.bounds is not None
    actual = jz.knn.knn.jit(partz, k=8, th=tree)[0]
    expected = jz.knn.knn.jit(partz, k=8, cfg=KNNConfig(tree=cfg_tree))[0]
    np.testing.assert_array_equal(actual, expected)
    actual = jz.fof.fof_labels.jit(partz, rlink=.125, th=tree)[1]
    expected = jz.fof.fof_labels.jit(partz, rlink=.125, cfg=FofConfig(tree=cfg_tree))[1]
    np.testing.assert_array_equal(actual, expected)


_reference_geometry = jax.jit(jz.tree.get_node_geometry, static_argnames=("result",))
_reconstructed_geometry = jax.jit(lambda tree: tree.geom_cent)


def assert_morton_geometry(partz, tree):
    """Compare the property bit-for-bit with the original particle-based geometry."""
    from dataclasses import fields
    # The original builder calculated geometry from the first/last particle in each node.
    splits = tree.ispl_n2n.get(0)[tree.ispl_n2l.data]
    levels, centers = _reference_geometry(
        partz, splits[:-1], splits[1:], num=tree.ispl_n2l.nfilled()-1, result="lvl_cent")
    remove = tree.ispl_n2l.ispl[1:-1]-1
    centers = jnp.delete(centers, remove, axis=0, assume_unique_indices=True)
    levels = jnp.delete(levels, remove, assume_unique_indices=True)
    restored = _reconstructed_geometry(tree)
    n = int(tree.lvl.nfilled())
    uint = np.uint32 if centers.dtype == jnp.float32 else np.uint64
    np.testing.assert_array_equal(np.asarray(restored.data)[:n].view(uint),
                                  np.asarray(centers)[:n].view(uint))
    np.testing.assert_array_equal(tree.lvl.data, levels)
    np.testing.assert_array_equal(restored.ispl, tree.lvl.ispl)
    assert np.isnan(np.asarray(restored.data)[n:]).all()
    assert np.isnan(np.asarray(restored.fill_values)).all()
    assert 'geom_cent' not in {f.name for f in fields(tree)}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [2, 3])
def test_morton_center_reconstruction_extremes(dtype, dim):
    rng = np.random.default_rng(9)
    with jax.enable_x64():
        for case in range(60):
            pos = rng.uniform(-1, 1, (512, dim)).astype(dtype)
            if case < 20:
                exponent = (-140 if dtype == np.float32 else -1060) + case * (14 if dtype == np.float32 else 105)
                pos = np.ldexp(pos, exponent)
            elif case < 40:
                val = dtype(2. ** (case-30))
                pos[:, 0] = rng.choice([np.nextafter(val, dtype(0)), val,
                                       np.nextafter(val, dtype(np.inf))], 512)
                if case % 2:
                    pos = -pos
            else:
                pos = (rng.integers(-30, 31, (512, dim)) * np.nextafter(dtype(0), dtype(1))).astype(dtype)
            partz, tree = jz.tree.zsort_and_tree.jit(
                jnp.asarray(pos), TreeConfig(stop_coarsen=32, alloc_fac_nodes=4.))
            assert_morton_geometry(partz, tree)


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_morton_center_reconstruction_padding(dtype):
    from jztree.data import Pos, pad_particles
    with jax.enable_x64():
        pos = jax.random.uniform(jax.random.key(75), (512, 3), dtype=dtype)
        part = pad_particles(Pos(pos=pos, num=512, num_total=512), 128)
        partz, tree = jz.tree.zsort_and_tree.jit(part, TreeConfig(stop_coarsen=16))
        assert_morton_geometry(partz.pos, tree)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_morton_center_reconstruction_degenerate(dtype):
    with jax.enable_x64():
        subnormal = np.nextafter(dtype(0), dtype(1))
        values = [dtype(0), dtype(-0.), subnormal, -subnormal,
                  dtype(np.finfo(dtype).tiny), dtype(np.finfo(dtype).max),
                  dtype(-np.finfo(dtype).max)]
        for value in values:
            pos = jnp.asarray(np.full((128, 3), value, dtype=dtype))
            partz, tree = jz.tree.zsort_and_tree.jit(pos, TreeConfig())
            assert_morton_geometry(partz, tree)
        maximum = dtype(np.finfo(dtype).max)
        for lo, hi in [(np.nextafter(maximum, dtype(0)), maximum),
                       (-maximum, -np.nextafter(maximum, dtype(0))),
                       (-maximum, maximum)]:
            pos = np.full((128, 3), lo, dtype=dtype)
            pos[::2] = hi
            partz, tree = jz.tree.zsort_and_tree.jit(jnp.asarray(pos), TreeConfig())
            assert_morton_geometry(partz, tree)
        pos = np.zeros((128, 3), dtype=dtype)
        pos[::2] = -0.
        partz, tree = jz.tree.zsort_and_tree.jit(jnp.asarray(pos), TreeConfig())
        assert_morton_geometry(partz, tree)
