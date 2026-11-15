"""FoF connected components, label propagation and catalogues."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from jztree.config import FofConfig
from jztree.fof import fof_labels, _node_to_child_label


def canonical(labels):
    _, inverse = np.unique(np.asarray(labels), return_inverse=True)
    first = np.full(inverse.max() + 1, len(inverse))
    np.minimum.at(first, inverse, np.arange(len(inverse)))
    return first[inverse]


@pytest.mark.parametrize('dim,dtype', [(3, jnp.float32),
    pytest.param(2, jnp.float64, marks=pytest.mark.skip_in_quick)])
@pytest.mark.parametrize('kind', ['uniform', 'coincident', 'periodic',
    pytest.param('clusters', marks=pytest.mark.skip_in_quick),
    pytest.param('flat', marks=pytest.mark.skip_in_quick),
    pytest.param('threshold', marks=pytest.mark.skip_in_quick)])
def test_fof_reference(dtype, dim, kind):
    with jax.enable_x64():
        rng = np.random.default_rng(19)
        pos = rng.uniform(size=(1024, dim)).astype(np.dtype(dtype))
        radius, box = .0625, 0.
        if kind == 'clusters':
            centers = rng.uniform(size=(16, dim)).astype(pos.dtype)
            pos = centers[np.arange(len(pos)) % 16] + pos * .01
        elif kind == 'coincident':
            pos[:] = .375
            radius = 0.
        elif kind == 'flat':
            pos[:, -1] = .375
        elif kind == 'periodic':
            pos[:, 0] = np.where(pos[:, 0] < .5, pos[:, 0]*.02, .98+pos[:, 0]*.02)
            box = 1.
        elif kind == 'threshold':
            # Exact threshold links, duplicates, and gaps just above/below it.
            pos[:] = 0.
            pos[:, 0] = np.tile([0., .125, .25, .5, .625, .875, 1., 1.25], 128)
            pos[::8, 0] = np.nextafter(pos[::8, 0], np.asarray(1., dtype=pos.dtype))
            radius = .125
        pairs = cKDTree(pos, boxsize=box or None).query_pairs(radius, output_type='ndarray')
        # Match the kernel's float32 squared linking threshold.
        if len(pairs):
            delta = abs(pos[pairs[:, 0]] - pos[pairs[:, 1]])
            if box:
                delta = np.minimum(delta, box-delta)
            pairs = pairs[(delta*delta).sum(axis=1) <= np.float32(radius*radius)]
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pos), len(pos)))
        expected = canonical(connected_components(graph, directed=False)[1])
        cfg = FofConfig(tree=replace(FofConfig().tree,
            max_leaf_size=8, stop_coarsen=16, alloc_fac_nodes=2.), alloc_fac_ilist=256.)
        _, labels = fof_labels.jit(jnp.asarray(pos), rlink=radius, boxsize=box,
                                  cfg=cfg, output_order='input')
        labels = np.asarray(labels)
        assert np.all((labels >= 0) & (labels < len(pos)))
        np.testing.assert_array_equal(canonical(labels), expected)


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.float64])
def test_label_propagation(dtype):
    with jax.enable_x64():
        # Root zero has zero diameter, so its children are self-linked.
        # Node one is a separate root with a large box; node two links to root zero.
        result = _node_to_child_label(
            jnp.array([0, 1, 0]),
            jnp.array([[0., 0., 0., 0., 0., 0.],
                       [-1., -1., -1., 1., 1., 1.],
                       [-.01, -.01, -.01, .01, .01, .01]], dtype=dtype),
            jnp.array([0, 2, 4, 6]), rlink=.125, size_child=6)
        np.testing.assert_array_equal(result, [0, 0, 2, 3, 0, 0])


@pytest.mark.parametrize('padded', [True, pytest.param(False, marks=pytest.mark.skip_in_quick)])
def test_fof_catalogue(padded):
    from jztree.data import ParticleData, pad_particles
    from jztree.fof import fof_and_catalogue

    centers = np.indices((2, 2, 4)).reshape(3, -1).T.astype(np.float32) * .25
    rng = np.random.default_rng(72)
    pos = np.repeat(centers, 32, axis=0) + rng.uniform(0., .001, (512, 3)).astype(np.float32)
    part = ParticleData(pos=jnp.asarray(pos), mass=1., num=512, num_total=512)
    if padded:
        part = pad_particles(part, 128)
    cfg = FofConfig(tree=replace(FofConfig().tree,
        max_leaf_size=8, stop_coarsen=16, alloc_fac_nodes=2.))
    _, labels = fof_labels.jit(part, rlink=.01, cfg=cfg, output_order='input')
    np.testing.assert_array_equal(canonical(np.asarray(labels)[:512]), np.repeat(np.arange(16)*32, 32))
    _, catalogue = fof_and_catalogue.jit(part, rlink=.01, cfg=cfg)
    assert int(catalogue.ngroups) == 16
    np.testing.assert_array_equal(np.asarray(catalogue.count)[:16], 32)
    np.testing.assert_allclose(np.asarray(catalogue.mass)[:16], 32.)
    expected = pos.reshape(16, 32, 3).mean(axis=1)
    actual = np.asarray(catalogue.com_pos)[:16]
    # Match well-separated cluster centers, independent of catalogue order.
    nearest = cKDTree(expected).query(actual)[1]
    assert len(np.unique(nearest)) == 16
    np.testing.assert_allclose(actual, expected[nearest], atol=2e-7)
