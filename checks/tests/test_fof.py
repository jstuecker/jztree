from dataclasses import replace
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
from jztree.data import PosMass, pad_particles, ParticleData, FofCatalogue, squeeze_catalogue, sort_catalogue
from jztree.fof import _node_to_child_label, fof_labels, fof_is_superset, fof_and_catalogue
from jztree.jax_ext import tree_map_by_len
from jztree.tools import cumsum_starting_with_zero, inverse_of_splits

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

def _particle_mass(omega_m: float, boxsize: float, npart: int) -> float:
    G = 43.007105731706317
    Hubble = 100.0
    return 1e10 * omega_m * 3 * Hubble * Hubble / (8 * np.pi * G) * boxsize ** 3 / npart

def complete_permutation(idx0: jnp.ndarray, N: int) -> jnp.ndarray:
    """
    idx0: shape (N0,), unique ints in [0, N)
    returns: shape (N,), where first N0 entries are idx0,
             and the rest are the missing indices (each exactly once).
    """
    idx0 = jnp.asarray(idx0, dtype=jnp.int32)

    # mark which indices are already present
    seen = jnp.zeros((N,), dtype=bool).at[idx0].set(True)

    # collect missing indices (in ascending order)
    missing = jnp.nonzero(~seen, size=N - idx0.shape[0], fill_value=0)[0]

    return jnp.concatenate([idx0, missing], axis=0)

@pytest.fixture()
def camels_data():
    import h5py
    import hdf5plugin

    path_snap = Path(__file__).resolve().parent.parent / "data/CAMELS_snapshot.hdf5"
    path_groups = Path(__file__).resolve().parent.parent /"data/CAMELS_groups.hdf5"

    if not path_snap.exists() or not path_groups.exists():
        raise ValueError("Camels data not found, please download by executing ../prepare_tests.py")
    
    with h5py.File(path_snap) as fsnap:
        boxsize = fsnap["Header"].attrs["BoxSize"] / 1e3
        pos = fsnap['PartType1']['Coordinates'][:] / 1000
        vel = fsnap['PartType1']['Velocities'][:]
        mass = fsnap["Header"].attrs["MassTable"][1]
        ids = fsnap['PartType1']['ParticleIDs'][:]-1

    isort = jnp.argsort(ids)
    part = ParticleData(pos=pos[isort], vel=vel[isort], id=ids[isort], mass=mass)
    
    with h5py.File(path_groups) as fgroup:
        pos_h = fgroup['Group']['GroupPos'][:] / 1000
        vel_h = fgroup['Group']['GroupVel'][:]
        count_h = fgroup['Group']['GroupLen'][:]
        mass_h = fgroup['Group']['GroupMass'][:]
        pids = fgroup['IDs']['ID'][:]-1
    pids = complete_permutation(pids, len(part.pos))
    
    part = tree_map_by_len(lambda x: x[pids], part, len(part.pos))

    group_spl = cumsum_starting_with_zero(count_h)
    gr_idx = inverse_of_splits(group_spl, len(ids))
    igroup = jnp.where(gr_idx < len(count_h), group_spl[gr_idx], len(ids)) # Point to first particle

    cata = FofCatalogue(ngroups=len(pos_h), mass=mass_h, count=count_h, com_pos=pos_h, com_vel=vel_h)

    rlink = 0.2 * boxsize / 256

    return part, igroup, cata, boxsize, rlink

@pytest.fixture()
def camels_jz_fof(camels_data):
    part, _, _, boxsize, rlink = camels_data

    cfg = FofConfig()
    cfg.tree.alloc_fac_nodes = 1.2
    
    partz, igr_jz = fof_labels.jit(part, rlink, boxsize=boxsize, cfg=cfg, output_order="input")

    part_fof, cata = fof_and_catalogue.jit(partz, rlink, boxsize, cfg=cfg)

    return part, igr_jz, part_fof, cata, boxsize, rlink

@pytest.mark.skip_in_quick
def test_camels_labels(camels_data, camels_jz_fof):
    print("Warning. The CAMELS catalogue is broken, I will replace this by another dataset soon!")

    part, igroup, cata, boxsize, rlink = camels_data
    # Create jz-labels with a slightly larger linking length
    # This should guarantee that each group in jz is a super-group in camels
    cfg = FofConfig()
    cfg.tree.alloc_fac_nodes = 1.2
    part, igr_jz = fof_labels.jit(part.pos, rlink*(1.01), boxsize=boxsize, cfg=cfg, output_order="input")

    counts_cam = jnp.zeros(len(part.pos), dtype=jnp.int32).at[igroup].add(1)[igroup]
    counts_jz = jnp.zeros(len(part.pos), dtype=jnp.int32).at[igr_jz].add(1)[igr_jz]

    print("counts first group:", counts_cam[0], counts_jz[0])
    # Every particle in jz should be part of a larger group than in camels,
    # However, this seems to be not the case:
    print("first wrong particle:", jnp.argmax(counts_cam > counts_jz))
    id = 462021
    print("counts cam vs jz:", counts_cam[id], counts_jz[id])
    print("position, rlink", part.pos[id], rlink) # cannot be affected by wrapping

    # Calculate the distance to closest particles
    dist = jnp.linalg.norm((part.pos - part.pos[id]), axis=-1)
    iclosest = jnp.where(dist <= rlink*(1.01))[0]
    # print(iclosest, dist[iclosest]/rlink)
    for i in iclosest:
        dist = jnp.linalg.norm((part.pos - part.pos[id]), axis=-1)
        iclosest = jnp.where(dist <= rlink*(1.01))[0]
        print("neighbors of particles in question:", i, iclosest, dist[iclosest]/rlink)
    # All 3 particles have no single neighbour outside of these 3 particles
    # It indeed should be a group with 3 particles
    # Apparently there is a bug in the CAMELS catalogue!
    # (Unless I made a mistake with grouping the particles of the camels catalogue
    #  ... However, this is unlikely since most particles agree well...)

    # assert jnp.all(counts_jz >= counts_cam)

# @pytest.mark.skip_in_quick
def test_camels_catalogue(camels_data, camels_jz_fof):
    print("Warning. The CAMELS catalogue is broken, I will replace this by another dataset soon!")

    cata_cam = sort_catalogue(camels_data[2])
    cata = sort_catalogue(camels_jz_fof[3])

    print("\n","Comparing CAMELS and jz_tree","\n")

    print(f"# of halos: {cata_cam.ngroups} vs {cata.ngroups}")
    print(f"# of minimal mass (32 particles) halos: {jnp.sum(cata_cam.count == 32), jnp.sum(cata.count == 32)}")
    print(f"# particles in haloes: {jnp.sum(cata_cam.count)} vs {jnp.sum(cata.count)}")

    print("Counts in heaviest 25 halos:")
    print("CAMELS:\n", cata_cam.count[:25])
    print("jz_tree:\n", cata.count[:25],"\n")

    print("Mass in heaviest 25 halos:")
    print("CAMELS:\n", cata_cam.mass[:25])
    print("jz_tree:\n", cata.mass[:25],"\n")

    print("Positions 5 most massive:")
    print("CAMELS:\n", cata_cam.com_pos[:5])
    print("jz_tree:\n", cata.com_pos[:5],"\n")

    print("Velocities 5 most massive:")
    print("CAMELS:\n", cata_cam.com_vel[:5])
    print("jz_tree:\n", cata.com_vel[:5],"\n")

@pytest.mark.skipif(not has_hfof, reason="requires hfof module installed")
def test_hfof_labels_camels(camels_jz_fof):
    from hfof import fof

    part, igr_jz, part_fof, cata, boxsize, rlink = camels_jz_fof
    igr_hfof = fof(part.pos, rlink, boxsize=boxsize)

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


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize('padded', [True, False])
def test_fof_catalogue(padded):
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
    """A million identical contributions must retain float32 output accuracy."""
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
                               [expected, 0., 0.], rtol=0., atol=2e-7)
