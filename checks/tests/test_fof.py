from dataclasses import dataclass, fields, replace
import pytest
import numpy as np
import jax
import jax.numpy as jnp
import jztree as jz
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import importlib
from pathlib import Path
from jztree.config import FofConfig, TreeConfig
from jztree.data import PosMass, pad_particles, ParticleData, squeeze_catalogue
from jztree.fof import _node_to_child_label, fof_labels, fof_is_superset, fof_and_catalogue

has_hfof = importlib.util.find_spec("hfof") is not None

@pytest.mark.skipif(not has_hfof, reason="requires hfof module installed")
def test_vs_hfof_uniform():
    from hfof import fof as fof_hfof

    boxsize = 1.0

    pos = jax.random.uniform(jax.random.PRNGKey(0), (1000000, 3), minval=0.0, maxval=boxsize)

    rlink = 0.8 * boxsize / len(pos)**(1/3)

    posz, igr_jz = fof_labels.jit(pos, rlink=rlink, boxsize=boxsize)
    igr_hfof = fof_hfof(posz, rlink, boxsize=boxsize)

    # Since labels may differ, test set wise >= from both directions
    assert fof_is_superset(igr_hfof, igr_jz)
    assert fof_is_superset(igr_jz, igr_hfof)

    group_sizes_jz = jnp.sort(jnp.bincount(igr_jz, minlength=len(pos)))[::-1]
    group_sizes_hfof = jnp.sort(jnp.bincount(igr_hfof, minlength=len(pos)))[::-1]

    assert group_sizes_jz == pytest.approx(group_sizes_hfof)

@pytest.fixture()
def camels_positions(request):
    if not request.config.getoption("--camels"):
        pytest.skip("Use --camels to run external-data validation")
    import h5py
    import hdf5plugin

    path = Path(__file__).resolve().parent.parent / "data/CAMELS_snapshot.hdf5"
    if not path.exists():
        pytest.fail("CAMELS snapshot missing; run python checks/prepare_tests.py from the repo root")
    with h5py.File(path) as snapshot:
        boxsize = snapshot["Header"].attrs["BoxSize"] / 1000
        pos = snapshot["PartType1"]["Coordinates"][:] / 1000
    return pos, boxsize


@pytest.mark.skip_in_quick
@pytest.mark.skipif(not has_hfof, reason="requires hfof module installed")
def test_hfof_labels_camels(camels_positions):
    from hfof import fof

    pos, boxsize = camels_positions
    rlink = 0.2 * boxsize / 256
    cfg = FofConfig()
    _, igr_jz = fof_labels.jit(pos, rlink, boxsize=boxsize, cfg=cfg, output_order="input")
    igr_hfof = fof(pos, rlink, boxsize=boxsize)
    assert fof_is_superset(igr_hfof, igr_jz)
    assert fof_is_superset(igr_jz, igr_hfof)


def canonical(labels):
    _, inverse = np.unique(np.asarray(labels), return_inverse=True)
    first = np.full(inverse.max() + 1, len(inverse))
    np.minimum.at(first, inverse, np.arange(len(inverse)))
    return first[inverse]


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('dim,dtype', [(3, jnp.float32), (2, jnp.float64)])
@pytest.mark.parametrize('kind', ['uniform', 'coincident', 'periodic', 'clusters', 'flat', 'threshold'])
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
        cfg = FofConfig()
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


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize('padded', [True, False])
def test_fof_catalogue(padded):
    centers = np.indices((2, 2, 4)).reshape(3, -1).T.astype(np.float32) * .25
    rng = np.random.default_rng(72)
    pos = np.repeat(centers, 32, axis=0) + rng.uniform(0., .001, (512, 3)).astype(np.float32)
    part = ParticleData(pos=jnp.asarray(pos), mass=1., num=512, num_total=512)
    if padded:
        part = pad_particles(part, 128)
    cfg = FofConfig()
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


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize('mass_centered', [False, True])
def test_fof_prebuilt_tree(mass_centered):
    pos = jax.random.uniform(jax.random.key(74), (512, 3))
    part = PosMass(pos=pos, mass=jnp.linspace(.5, 2., 512))
    cfg_tree = TreeConfig(mass_centered=mass_centered, stop_coarsen=16)
    partz, tree = jz.tree.zsort_and_tree.jit(part, cfg_tree)
    actual = jz.fof.fof_labels.jit(partz, rlink=.125, th=tree)[1]
    expected = jz.fof.fof_labels.jit(partz, rlink=.125, cfg=FofConfig(tree=cfg_tree))[1]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_wide_source_node_link(dtype):
    """A narrow target connects both ends of a wider source node."""
    from jztree.data import InteractionList, FofNodeData
    from jztree.fof import _fof_node2node, _fof_leaf2leaf
    with jax.enable_x64():
        # Source node spans [0, .02]; the target at .01 links both particles,
        # although the source node cannot be declared internally linked alone.
        bounds = jnp.array([[0., 0., 0., .02, 0., 0.],
                            [.01, 0., 0., .01, 0., 0.]], dtype=dtype)
        parent_list = InteractionList(jnp.array([0, 1], dtype=jnp.int32),
                                      jnp.zeros(512, dtype=jnp.int32))
        groups, interactions = _fof_node2node.jit(
            parent_list, jnp.array([0, 2], dtype=jnp.int32), bounds,
            jnp.arange(2, dtype=jnp.int32), rlink=.011)
        leaves = FofNodeData(groups, jnp.array([0, 2, 3], dtype=jnp.int32), bounds)
        points = jnp.array([[0., 0., 0.], [.02, 0., 0.], [.01, 0., 0.]], dtype=dtype)
        labels = _fof_leaf2leaf.jit(leaves, interactions, points, rlink=.011)
        np.testing.assert_array_equal(canonical(np.asarray(labels)), np.zeros(3, dtype=int))


def test_large_catalogue_accumulation():
    """Retain float32 arithmetic; bound its measured large-group rounding error."""
    from jztree.fof import _fof_catalogue_from_groups
    n = 1_000_000
    pos = jnp.zeros((n, 3), dtype=jnp.float32).at[:, 0].set(1.1).at[0, 0].set(0.)
    part = ParticleData(pos=pos, mass=jnp.array(1., dtype=jnp.float32))
    counts = jnp.zeros(n, dtype=jnp.int32).at[0].set(n)
    catalogue = jax.jit(lambda p, c:
        _fof_catalogue_from_groups(p, c, size_cata=1))(part, counts)
    expected = float(np.float32(1.1)) * (n - 1) / n
    assert catalogue.com_pos.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(catalogue.com_pos[0]),
                               [expected, 0., 0.], rtol=0., atol=0.015)

    # The analytic reference is evaluated in host float64. Sequential float32
    # scatter addition of these million 1.1 contributions errs by ~0.01092;
    # 0.015 allows device summation-order differences, not float64 accuracy.
    error = float(np.max(np.abs(np.asarray(catalogue.com_pos[0]) - [expected, 0., 0.])))
    print(f"CATALOGUE_PRECISION n={n} error={error:.9g} expected={expected:.9g}", flush=True)
    lowered = jax.jit(lambda p, c:
        _fof_catalogue_from_groups(p, c, size_cata=1)).lower(part, counts)
    assert "f64" not in lowered.as_text(), "Catalogue silently promotes float32 arithmetic"


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class _CatalogueParticles(ParticleData):
    v_rad: jax.Array
    zplus1: jax.Array


@pytest.mark.parametrize("outputs", [(), ("mass",), ("mass", "count"),
    ("com_inertia_radius", "vel_disp", "v_rad_disp", "scale_factor"), ("ngroups", "com_vel")])
def test_catalogue_output_selection(outputs):
    """Selection preserves weighted properties even when their intermediates are hidden."""
    from jztree.fof import _fof_catalogue_from_groups
    from jztree.config import FofCatalogueConfig
    x = jnp.arange(8, dtype=jnp.float32)
    part = _CatalogueParticles(pos=jnp.stack((x, x*0, x*0), -1),
        vel=jnp.stack((2*x, x*0, x*0), -1), mass=x+1, v_rad=3*x, zplus1=x+1)
    counts = jnp.array([4, 0, 0, 0, 4, 0, 0, 0], dtype=jnp.int32)
    def evaluate(cfg):
        return jax.jit(lambda p: _fof_catalogue_from_groups(p, counts,
            cfg_cata=cfg, size_cata=2))(part)
    full = evaluate(FofCatalogueConfig(npart_min=2))
    selected = evaluate(FofCatalogueConfig(npart_min=2, outputs=outputs))
    assert int(selected.ngroups) == 2
    for f in fields(full):
        value = getattr(selected, f.name)
        if f.name in outputs or f.name == "ngroups":
            np.testing.assert_allclose(value, getattr(full, f.name), rtol=2e-6)
        else:
            assert value is None
    # Independent weighted references for properties with hidden means/masses.
    for i in range(2):
        xx = np.arange(4*i, 4*i+4, dtype=np.float64)
        weights = xx+1
        mean = np.average(xx, weights=weights)
        variance = np.average((xx-mean)**2, weights=weights)
        for name, expected in (("com_inertia_radius", np.sqrt(variance)),
                ("vel_disp", np.sqrt(4*variance/3)), ("v_rad_disp", 3*np.sqrt(variance)),
                ("scale_factor", np.average(1/(xx+1), weights=weights))):
            if name in outputs:
                np.testing.assert_allclose(getattr(selected, name)[i], expected, rtol=2e-6)

    # Squeezing must not require count or offset to have been selected.
    expanded = jax.tree.map(lambda x: jnp.stack((x, x)), selected)
    squeezed = squeeze_catalogue(expanded)
    assert int(squeezed.ngroups) == 4
    for name in outputs:
        if name != "ngroups":
            np.testing.assert_allclose(getattr(squeezed, name),
                                       np.concatenate([getattr(selected, name)]*2), rtol=2e-6)
    if "mass" in outputs:
        sorted_cata = jz.data.sort_catalogue(squeezed, by="mass")
        np.testing.assert_allclose(sorted_cata.mass, np.sort(squeezed.mass)[::-1])
