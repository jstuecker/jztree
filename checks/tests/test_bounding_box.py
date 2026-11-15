"""Tree geometry and search regression tests."""
from dataclasses import replace
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.spatial import cKDTree
import jztree as jz
from jztree.config import TreeConfig, KNNConfig
from jztree.data import Pos, PosMass, pad_particles


def config():
    return KNNConfig(tree=replace(KNNConfig().tree, stop_coarsen=32, regularization=None))


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=pytest.mark.skip_in_quick)])
@pytest.mark.parametrize("kind", ["sheet", "duplicates", "periodic", "coincident"])
def test_knn_degenerate_inputs(kind, dtype):
    with jax.enable_x64():
        pos = np.random.default_rng(15).uniform(size=(2048, 3))
        if kind == "coincident":
            pos[:] = .375
        elif kind == "sheet":
            pos[:, 2] *= 1e-5
        elif kind == "duplicates":
            pos[1024:] = pos[:1024]
        elif kind == "periodic":
            pos[:, 0] = np.where(pos[:, 0] < .5, pos[:, 0]*.01, .99+pos[:, 0]*.01)
        box = 1. if kind == "periodic" else None
        pos = jnp.asarray(pos, dtype=dtype)
        rad, ids = jz.knn.knn.jit(pos, k=16, boxsize=box, cfg=config())
        rad, ids, pos = np.asarray(rad), np.asarray(ids), np.asarray(pos)
        ref = cKDTree(pos, boxsize=box).query(pos, k=16)[0]
        np.testing.assert_allclose(rad, ref, rtol=1e-4, atol=2e-7)
        delta = abs(pos[ids] - pos[:, None])
        if box:
            delta = np.minimum(delta, box-delta)
        np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), rad, rtol=1e-4, atol=2e-7)
        assert np.all(np.diff(rad, axis=-1) >= 0)
        assert np.all(np.diff(np.sort(ids, axis=-1), axis=-1) > 0)


@pytest.mark.parametrize("dim,dtype", [(3, jnp.float32),
    pytest.param(2, jnp.float64, marks=pytest.mark.skip_in_quick)])
def test_node_bounds(dim, dtype):
    with jax.enable_x64():
        pos = np.random.default_rng(15).uniform(-1., 1., (512, dim))
        pos[:, -1] = .375  # Include a zero-width axis.
        pz, th = jz.tree.zsort_and_tree.jit(jnp.asarray(pos, dtype=dtype), config().tree)
        pz = np.asarray(pz)
        for level in range(th.num_planes()):
            num = int(th.num(level))
            lo, hi = np.split(np.asarray(th.bounds.get(level))[:num], 2, axis=-1)
            splits = np.asarray(th.splits_leaf_to_part())[np.asarray(th.ispl_n2l.get(level, num+1))]
            for i in range(num):
                points = pz[splits[i]:splits[i+1]]
                np.testing.assert_array_equal(lo[i], points.min(axis=0))
                np.testing.assert_array_equal(hi[i], points.max(axis=0))


def test_padded_tree_search():
    pos = jax.random.uniform(jax.random.key(42), (512, 3))
    part = pad_particles(Pos(pos=pos, num=len(pos), num_total=len(pos)), 128)
    pz, th = jz.tree.zsort_and_tree.jit(part, config().tree)
    _, plain = jz.tree.zsort_and_tree.jit(pos, config().tree)
    for level in range(th.num_planes()):
        n = int(th.num(level))
        assert n == int(plain.num(level))
        np.testing.assert_array_equal(th.bounds.get(level, n), plain.bounds.get(level, n))
    # Search the padded particles using the padded tree, in sorted order.
    rad, _ = jz.knn.knn.jit(pz, k=16, th=th, cfg=config())
    ref = cKDTree(np.asarray(pos)).query(np.asarray(pz.pos)[:len(pos)], k=16)[0]
    np.testing.assert_allclose(np.asarray(rad)[:len(pos)], ref, rtol=1e-4, atol=2e-7)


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


@pytest.mark.parametrize('mass_centered', [False, pytest.param(True, marks=pytest.mark.skip_in_quick)])
def test_searches_with_prebuilt_tree(mass_centered):
    from jztree.config import FofConfig
    pos = jax.random.uniform(jax.random.key(74), (512, 3))
    part = PosMass(pos=pos, mass=jnp.linspace(.5, 2., 512))
    cfg_tree = TreeConfig(mass_centered=mass_centered, stop_coarsen=16)
    partz, tree = jz.tree.zsort_and_tree.jit(part, cfg_tree)
    actual = jz.knn.knn.jit(partz, k=8, th=tree)[0]
    expected = jz.knn.knn.jit(partz, k=8, cfg=KNNConfig(tree=cfg_tree))[0]
    np.testing.assert_array_equal(actual, expected)
    actual = jz.fof.fof_labels.jit(partz, rlink=.125, th=tree)[1]
    expected = jz.fof.fof_labels.jit(partz, rlink=.125, cfg=FofConfig(tree=cfg_tree))[1]
    np.testing.assert_array_equal(actual, expected)


_reference_geometry = jax.jit(jz.tree.get_node_geometry, static_argnames=("result",))
_geom_cent = jax.jit(lambda tree: tree.geom_cent)


@pytest.mark.parametrize("dtype", [np.float32, pytest.param(np.float64, marks=pytest.mark.skip_in_quick)])
@pytest.mark.parametrize("dim", [3, pytest.param(2, marks=pytest.mark.skip_in_quick)])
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
            levels, centers = _reference_geometry(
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
