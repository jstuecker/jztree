from dataclasses import replace
import jax
import jax.numpy as jnp
import pytest
import numpy as np
from scipy.spatial import cKDTree
from jztree.config import KNNConfig, TreeConfig, QueryBallConfig, RegularizationConfig
from jztree.data import Pos, PosMass, pad_particles
import jztree as jz
from jztree_utils import ics

def get_pos(N=5555, duplicate=False, xmin=0., xmax=1., seed=1, dim=3, dtype=jnp.float32):
    pos0 = jax.random.uniform(jax.random.PRNGKey(seed), (N,dim), dtype=dtype, minval=xmin, maxval=xmax)
    if duplicate:
        pos0 = jnp.concatenate((pos0, pos0, pos0, pos0))
    
    return pos0

@pytest.mark.skip_in_quick
def test_segment_sort():
    spl = jnp.insert(jnp.sort(jax.random.randint(jax.random.PRNGKey(0), (5000,), 0, 1000000)), 0, 0)
    print(f"\n max seg: {jnp.max(spl[1:] - spl[:-1])}, mean seg: {jnp.mean(spl[1:] - spl[:-1])}")

    r = jax.random.uniform(jax.random.PRNGKey(1), (spl[-1],), minval=0, maxval=1)

    ikey  = jnp.arange(len(r))
    rnew, inew = jz.knn._segment_sort(spl, r, ikey, smem_size=64)

    # for this test, we can emulate a segmented sort through a lexsort in jax
    # (it takes a factor 10 longer though)
    iseg = jnp.digitize(inew, spl) - 1
    inew2 = jnp.lexsort((r, iseg))

    print(f"Ids different {jnp.sum(inew != inew2)}/{len(inew)} (this is ok, if radii are identical):")
    assert jnp.all(rnew == r[inew2])

def check_against_ckdtree(pos, k=16, boxsize=0., pos_query=None):
    cfg = KNNConfig()

    rnn, inn = jz.knn.knn(pos, k=k, boxsize=boxsize, result="rad_globalidx", part_query=pos_query)

    tree = cKDTree(np.array(pos), boxsize=boxsize)
    if pos_query is None:
        pos_query = pos
    rnn2, inn2 = tree.query(np.array(pos_query), k=k)

    assert jnp.all(rnn[:,1:] >= rnn[:,:-1]), "Radii should be sorted"
    assert jnp.allclose(rnn, rnn2, rtol=1e-4), "Only small differences may arise due to float64 precision in cKDTree"

    degenerate_radii = jnp.sum(rnn[:,1:] == rnn[:,:-1])
    nids_diff = jnp.sum(inn2[:,:-1] != inn[:,:-1])
    print(f"Ids different: {nids_diff}. Expected up to: {degenerate_radii}")

    assert  nids_diff/len(pos_query) <= 1e-2, "A lot of ids are different (some expected due to degenerate radii)"

@pytest.mark.skip_in_quick
@pytest.mark.parametrize("xmin,xmax", [(-0.3,0.7), (0.1, 0.4), (0.25,0.5), (-1, 0), (0, 1e6), (-1, 1), (-0.5, 1.)])
def test_domain(xmin, xmax):
    posz, idz = jz.tree.zsort.jit(get_pos(N=1024*256, xmin=xmin, xmax=xmax))

    check_against_ckdtree(posz)

# @pytest.mark.shrink_in_quick(keep_index=6)
@pytest.mark.parametrize("k", [4,8,12,16,32,53,133])
def test_k(k):
    posz, idz = jz.tree.zsort.jit(get_pos(N=1024*256, xmin=0., xmax=10.))

    check_against_ckdtree(posz, k=k)

@pytest.mark.shrink_in_quick(keep_index=0)
@pytest.mark.parametrize("dim", [2,3])
def test_dim(dim):
    k = 13
    posz, idz = jz.tree.zsort.jit(get_pos(N=1024*256, xmin=0., xmax=10., dim=dim))

    check_against_ckdtree(posz, k=k)

def test_double():
    k = 13
    with jax.enable_x64():
        posz, idz = jz.tree.zsort.jit(get_pos(N=1024*256, xmin=0., xmax=10., dtype=jnp.float64))
        check_against_ckdtree(posz, k=k)

@pytest.mark.skip_in_quick
@pytest.mark.parametrize("boxsize", [0.03,1.,170.])
def test_boxsize(boxsize):
    posz, idz = jz.tree.zsort.jit(get_pos(N=1024*256, xmin=0., xmax=boxsize))

    check_against_ckdtree(posz, boxsize=boxsize)

@pytest.mark.skip_in_quick
@pytest.mark.parametrize("npart", [1e5, 1e6, 4e6])
def test_npart(npart):
    posz, idz = jz.tree.zsort.jit(get_pos(N=int(npart), xmin=-1., xmax=1.))

    check_against_ckdtree(posz)

def test_query():
    pos = get_pos(N=int(1e5), xmin=-1., xmax=1.)
    posq = get_pos(N=int(1.3e5), xmin=-0.5, xmax=0.5)

    check_against_ckdtree(pos, pos_query=posq)

@pytest.mark.parametrize("boxsize", [None, 1.0])
@pytest.mark.parametrize("query_n", [None, 32], ids=["self", "part_query"])
@pytest.mark.parametrize("k", [8, 64, 117])
@pytest.mark.parametrize("sort_ilist", [True, False], ids=["sorted", "unsorted"])
def test_lattice_ties(k, query_n, boxsize, sort_ilist):
    # Dyadic coordinates give exact float32 distance ties. k > 32 also tests
    # ties spanning multiple passes of KnnLeaf2LeafKernel.
    def lattice(n):
        g = (np.arange(n, dtype=np.float32) + 0.5) / n
        x, y = np.meshgrid(g, g, indexing="ij")
        return np.column_stack((x.ravel(), y.ravel()))

    pos = lattice(16)
    pos_query = None if query_n is None else lattice(query_n)
    query = pos if pos_query is None else pos_query
    radii, indices = jz.knn.knn(
        jnp.asarray(pos), k=k, boxsize=boxsize,
        part_query=None if pos_query is None else jnp.asarray(pos_query),
        cfg=KNNConfig(sort_ilist=sort_ilist),
    )
    radii, indices = np.asarray(radii), np.asarray(indices)

    assert indices.shape == (len(query), k)
    assert np.all((indices >= 0) & (indices < len(pos)))
    assert np.all(np.diff(np.sort(indices, axis=1), axis=1) > 0), \
        "Each row must contain k distinct particle indices"

    reference_radii, _ = cKDTree(pos, boxsize=boxsize).query(query, k=k)
    assert np.all(np.diff(radii, axis=1) >= 0), "Radii must be sorted"
    np.testing.assert_allclose(radii, reference_radii, rtol=1e-6, atol=1e-7)

    # Check indices as well as radii; matching distances alone cannot detect
    # duplicates on a lattice. Do not prescribe which tied cutoff IDs to use.
    delta = pos[None, :, :].astype(np.float64) - query[:, None, :]
    if boxsize is not None:
        delta -= boxsize * np.rint(delta / boxsize)
    distances = np.sqrt(np.sum(delta**2, axis=-1))
    selected_distances = np.take_along_axis(distances, indices, axis=1)
    np.testing.assert_allclose(radii, selected_distances, rtol=1e-6, atol=1e-7)

    selected = np.zeros(distances.shape, dtype=bool)
    np.put_along_axis(selected, indices, True, axis=1)
    strictly_closer = distances < reference_radii[:, -1:]
    assert np.all(selected | ~strictly_closer), \
        "All neighbours strictly inside the k-th radius must be returned"

@pytest.mark.parametrize("boxsize", [None, 1.0])
@pytest.mark.parametrize("k", [8, 32, 64])
def test_unsorted_ilist(k, boxsize):
    # Without sorting the interaction lists, searches cannot stop early, but must find the
    # same neighbours (up to the choice among equal distances).
    pos = get_pos(N=1024*64)
    rnn, inn = jz.knn.knn(pos, k=k, boxsize=boxsize)
    rnn_u, inn_u = jz.knn.knn(pos, k=k, boxsize=boxsize, cfg=KNNConfig(sort_ilist=False))
    np.testing.assert_array_equal(np.asarray(rnn_u), np.asarray(rnn))
    distinct = np.asarray(rnn[:, 1:] != rnn[:, :-1])
    distinct = np.concatenate([distinct[:, :1], distinct[:, :-1] & distinct[:, 1:], distinct[:, -1:]], axis=1)
    np.testing.assert_array_equal(np.asarray(inn_u)[distinct], np.asarray(inn)[distinct])

    rnn_ref, _ = cKDTree(np.asarray(pos), boxsize=boxsize).query(np.asarray(pos), k=k)
    np.testing.assert_allclose(np.asarray(rnn_u), rnn_ref, rtol=1e-5, atol=1e-7)

def test_io_order():
    # tests (and demonstrates) the different output/input ordering options
    part = ics.uniform_particles(int(1024*128))
    partz, idz, th = jz.tree.zsort_and_tree(part, jz.config.KNNConfig().tree, data=jnp.arange(len(part.pos)))

    rnn00, inn00 = jz.knn.knn.jit(part, k=16)
    rnn0z, inn0z = jz.knn.knn.jit(part, k=16, output_order="z")
    rnnzz, innzz = jz.knn.knn.jit(partz, k=16, th=th)

    print("radii only depent on output order:")
    assert jnp.all(rnn00[idz] == rnn0z)
    assert jnp.all(rnn0z == rnnzz)

    print("ids also depent on input order used to define the data")
    assert jnp.all(inn00[idz] == idz[innzz])
    assert jnp.all(inn0z == innzz)


def _search_config():
    return KNNConfig(tree=replace(KNNConfig().tree, stop_coarsen=32, regularization=None))


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_knn_degenerate_inputs(dtype):
    with jax.enable_x64():
        for kind in ["sheet", "duplicates", "periodic", "coincident"]:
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
            rad, ids = jz.knn.knn.jit(pos, k=16, boxsize=box, cfg=_search_config())
            rad, ids, pos = np.asarray(rad), np.asarray(ids), np.asarray(pos)
            ref = cKDTree(pos, boxsize=box).query(pos, k=16)[0]
            np.testing.assert_allclose(rad, ref, rtol=1e-4, atol=2e-7)
            delta = abs(pos[ids] - pos[:, None])
            if box:
                delta = np.minimum(delta, box-delta)
            np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), rad, rtol=1e-4, atol=2e-7)
            assert np.all(np.diff(rad, axis=-1) >= 0)
            assert np.all(np.diff(np.sort(ids, axis=-1), axis=-1) > 0)


def test_padded_tree_search():
    pos = jax.random.uniform(jax.random.key(42), (512, 3))
    part = pad_particles(Pos(pos=pos, num=len(pos), num_total=len(pos)), 128)
    pz, th = jz.tree.zsort_and_tree.jit(part, _search_config().tree)
    _, plain = jz.tree.zsort_and_tree.jit(pos, _search_config().tree)
    for level in range(th.num_planes()):
        n = int(th.num(level))
        assert n == int(plain.num(level))
        np.testing.assert_array_equal(th.bounds.get(level, n), plain.bounds.get(level, n))
    # Search the padded particles using the padded tree, in sorted order.
    rad, _ = jz.knn.knn.jit(pz, k=16, th=th, cfg=_search_config())
    ref = cKDTree(np.asarray(pos)).query(np.asarray(pz.pos)[:len(pos)], k=16)[0]
    np.testing.assert_allclose(np.asarray(rad)[:len(pos)], ref, rtol=1e-4, atol=2e-7)


@pytest.mark.shrink_in_quick
@pytest.mark.parametrize('mass_centered', [False, True])
def test_knn_prebuilt_tree(mass_centered):
    pos = jax.random.uniform(jax.random.key(74), (512, 3))
    part = PosMass(pos=pos, mass=jnp.linspace(.5, 2., 512))
    cfg_tree = TreeConfig(mass_centered=mass_centered, stop_coarsen=16)
    partz, tree = jz.tree.zsort_and_tree.jit(part, cfg_tree)
    actual = jz.knn.knn.jit(partz, k=8, th=tree)[0]
    expected = jz.knn.knn.jit(partz, k=8, cfg=KNNConfig(tree=cfg_tree))[0]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("boxsize", [None, 0., 2.])
def test_knn_drad(boxsize):
    # Query across each periodic face, away from ties and zero distances.
    pos = np.random.default_rng(51).uniform(.4, 1.6, (512, 3)).astype(np.float32)
    pos[:3] = [[1.95, .2, .2], [.2, 1.95, .2], [.2, .2, 1.95]]
    query = np.random.default_rng(52).uniform(.1, 1.9, (512, 3)).astype(np.float32)
    query[:3] = [[.05, .2, .2], [.2, .05, .2], [.2, .2, .05]]
    query = jnp.asarray(query)
    ref_rad, ref_ids = cKDTree(pos, boxsize=boxsize).query(np.asarray(query), k=1)
    delta = np.asarray(query) - pos[ref_ids]
    if boxsize:
        delta -= boxsize * np.floor(delta / boxsize + .5)
    query_grad = delta / ref_rad[:, None]
    source_grad = np.zeros_like(pos)
    np.add.at(source_grad, ref_ids, -query_grad)

    def distances(source, target):
        return jz.knn.knn(
            source, k=1, boxsize=boxsize, part_query=target,
            result="drad", cfg=_search_config())

    rad = jz.knn.knn.jit(
        jnp.asarray(pos), k=1, boxsize=boxsize, part_query=query,
        result="rad", cfg=_search_config())
    drad = jax.jit(distances)(jnp.asarray(pos), query)
    np.testing.assert_allclose(drad, rad, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(np.asarray(drad)[:, 0], ref_rad, rtol=2e-6, atol=2e-7)
    actual_source, actual_query = jax.jit(jax.grad(
        lambda source, target: distances(source, target).sum(), argnums=(0, 1)
    ))(jnp.asarray(pos), query)
    np.testing.assert_allclose(actual_source, source_grad, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(actual_query, query_grad, rtol=2e-6, atol=2e-7)

@pytest.mark.skip_in_quick
@pytest.mark.parametrize("k", [1, 16, 33, 65])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@jax.enable_x64()
def test_knn_output_selection(k, dtype):
    # Duplicates also exercise equal-distance continuation across the 32-neighbour passes.
    pos = get_pos(N=128, duplicate=True, dtype=dtype)
    query = get_pos(N=32, seed=3, dtype=dtype)
    kwargs = dict(k=k, boxsize=1., part_query=query)
    rad, idx = jz.knn.knn.jit(pos, **kwargs)
    reference = cKDTree(np.asarray(pos), boxsize=1.).query(np.asarray(query), k=k)[0]
    np.testing.assert_allclose(rad, np.asarray(reference).reshape(len(query), k), rtol=1e-5)
    np.testing.assert_array_equal(jz.knn.knn.jit(pos, result="rad", **kwargs), rad)
    np.testing.assert_array_equal(jz.knn.knn.jit(pos, result="globalidx", **kwargs), idx)
    rmax, imax = jz.knn.knn.jit(pos, result="rmax_imax", **kwargs)
    np.testing.assert_array_equal(rmax, rad[:, -1])
    np.testing.assert_array_equal(imax, idx[:, -1])
    np.testing.assert_array_equal(jz.knn.knn.jit(pos, result="rmax", **kwargs), rmax)
    np.testing.assert_array_equal(jz.knn.knn.jit(pos, result="imax", **kwargs), imax)
    np.testing.assert_allclose(jz.knn.knn.jit(pos, result="drmax", **kwargs), rmax, rtol=2e-6)


@pytest.mark.parametrize("regularization", [None, RegularizationConfig()])
@pytest.mark.parametrize("seed", [4, 20])
def test_knn_query_keeps_all_leaves(seed, regularization):
    """Leaf boundaries that merge to exactly the maximum size must not drop leaves.

    For these small inputs (separate query points, a single-level tree) a leaf pair holds exactly
    max_leaf_size sources. Dropping its split from the hierarchy used to remove the last leaf from
    all interaction lists, which gave wrong neighbours for regularization=None.
    """
    cfg = KNNConfig()
    cfg = replace(cfg, tree=replace(cfg.tree, regularization=regularization))
    pos = get_pos(N=700, seed=seed)
    query = get_pos(N=32, seed=3)
    rad, _ = jz.knn.knn.jit(pos, k=16, boxsize=1., part_query=query, cfg=cfg)
    reference = cKDTree(np.asarray(pos), boxsize=1.).query(np.asarray(query), k=16)[0]
    np.testing.assert_allclose(rad, reference, rtol=1e-5)


@pytest.mark.parametrize("n,k", [(1, 1), (3, 2), (3, 3), (40, 8)])
def test_single_leaf(n, k):
    # Inputs that fit into one leaf still need room for one node per plane and the top-level splits.
    pos = jnp.asarray(np.random.default_rng(0).uniform(size=(n, 3)).astype(np.float32))
    rnn, _ = jz.knn.knn(pos, k=k, cfg=KNNConfig(alloc_fac_ilist=512.))
    ref = cKDTree(np.asarray(pos)).query(np.asarray(pos), k=k)[0].reshape(n, k)
    np.testing.assert_allclose(np.asarray(rnn), ref, rtol=1e-6)


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('periodic', [False, True])
def test_query_ball(periodic):
    """Packed lists agree with SciPy, including ties, empty balls and zero radii."""
    pos = get_pos(N=257)
    pos = pos.at[1].set(pos[0])
    query = get_pos(N=47, seed=9)
    radius = jnp.linspace(0., .3, len(query))
    box = 1. if periodic else None
    cfg = QueryBallConfig(tree=TreeConfig(stop_coarsen=2, coarse_fac=2., alloc_fac_nodes=4.)) if periodic else QueryBallConfig()
    result = jz.knn.query_ball.jit(pos, radius, boxsize=box, part_query=query, cfg=cfg)
    expected = cKDTree(np.asarray(pos), boxsize=box).query_ball_point(np.asarray(query), np.asarray(radius))
    ids, offsets = map(np.asarray, result)
    assert offsets.shape == (len(query)+1,)
    for i, neighbours in enumerate(expected):
        assert sorted(ids[offsets[i]:offsets[i+1]]) == sorted(neighbours)
    assert np.all(ids[offsets[-1]:] == -1)
    empty = jz.knn.query_ball.jit(pos[:0], radius, part_query=query)
    np.testing.assert_array_equal(empty.offsets, 0)
    same = jz.knn.query_ball.jit(pos, 0., cfg=QueryBallConfig(alloc_fac_neighbours=2.))
    np.testing.assert_array_equal(np.diff(same.offsets)[:2], [2, 2])
    for i in range(2):
        assert set(np.asarray(same.indices[same.offsets[i]:same.offsets[i+1]])) == {0, 1}
    tied_pos = jnp.asarray([[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]], dtype=pos.dtype)
    tiny_cfg = QueryBallConfig(alloc_fac_ilist=512., alloc_fac_neighbours=3.)
    tied = jz.knn.query_ball.jit(tied_pos, .5, cfg=tiny_cfg)
    np.testing.assert_array_equal(np.diff(tied.offsets), [2, 3, 2])
    with pytest.raises(jax.errors.JaxRuntimeError, match='neighbour list allocation'):
        jz.knn.query_ball.jit(pos, 2., cfg=QueryBallConfig(alloc_fac_neighbours=1.)).indices.block_until_ready()
    with pytest.raises(jax.errors.JaxRuntimeError, match='finite and nonnegative'):
        jz.knn.query_ball.jit(pos, -1., part_query=query).indices.block_until_ready()


@pytest.mark.skip_in_quick
def test_query_ball_fixes():
    """Too small allocations raise catchable errors that run_with_fixes fixes in QueryBallConfig."""
    pos, query = get_pos(N=2000), get_pos(N=300, seed=4)
    expected = jz.knn.query_ball.jit(pos, .15, part_query=query)
    cfg = QueryBallConfig(alloc_fac_ilist=1., alloc_fac_neighbours=4.)
    result, fixed = jz.run_with_fixes(
        lambda c: jz.knn.query_ball.jit(pos, .15, part_query=query, cfg=c), cfg, verbose=False)
    assert fixed.alloc_fac_ilist > cfg.alloc_fac_ilist
    assert fixed.alloc_fac_neighbours > cfg.alloc_fac_neighbours
    np.testing.assert_array_equal(result.offsets, expected.offsets)
    for i in range(len(query)):
        o0, o1 = int(expected.offsets[i]), int(expected.offsets[i+1])
        assert sorted(np.asarray(result.indices[o0:o1])) == sorted(np.asarray(expected.indices[o0:o1]))





@pytest.mark.skip_in_quick
@pytest.mark.parametrize('mode', ['gather', 'scatter'])
def test_query_ball_reduction(mode):
    """Independent dense reference checks values and position/weight/radius VJPs."""
    from jztree.neighbour_reductions import GaussianKDE
    from jax.scipy.special import erf
    pos, query = get_pos(N=193), get_pos(N=41, seed=7)
    radius = jnp.linspace(.15, .4, len(query))
    weights = jnp.linspace(.5, 1.5, len(pos) if mode == 'gather' else len(query))[:, None]
    cfg = GaussianKDE(mode=mode)
    # Multiple tree planes exercise pruning with unsorted candidate lists.
    search_cfg = QueryBallConfig(tree=TreeConfig(max_leaf_size=8, stop_coarsen=2,
                                         coarse_fac=2., alloc_fac_nodes=8.))
    factor = jnp.linspace(.5, 1.5, len(query) if mode == 'gather' else len(pos))[:, None]
    def reference(x, q, w, r):
        dx = x[None, :, :] - q[:, None, :]
        dx = dx - jnp.floor(dx + .5)
        r2 = jnp.sum(dx*dx, axis=-1)
        sigma = r/3
        enclosed = erf(3/jnp.sqrt(2.)) - jnp.sqrt(2/jnp.pi)*3*jnp.exp(-4.5)
        kernel = jnp.exp(-r2/(2*sigma[:, None]**2)) / ((2*jnp.pi)**1.5*sigma[:, None]**3*enclosed)
        kernel = jnp.where(r2 <= r[:, None]**2, kernel, 0)
        return (kernel @ w) if mode == 'gather' else (kernel.T @ w)
    def actual(x, q, w, r):
        fields = {'source_fields': w} if mode == 'gather' else {'query_fields': w}
        return jz.knn.query_ball_reduction(x, r, cfg, part_query=q, boxsize=1., cfg=search_cfg, **fields)
    args = (pos, query, weights, radius)
    np.testing.assert_allclose(jax.jit(actual)(*args), reference(*args), rtol=2e-5, atol=2e-4)
    def gradients(fn):
        return jax.jit(jax.grad(lambda *a: jnp.sum(fn(*a)*factor), argnums=(0,1,2,3)))(*args)
    for actual_grad, expected_grad in zip(gradients(actual), gradients(reference)):
        np.testing.assert_allclose(actual_grad, expected_grad, rtol=5e-4, atol=.03)


def test_reduction_input_errors():
    """Invalid inputs of reductions raise catchable errors that name the offending values."""
    from jztree.neighbour_reductions import GaussianKDE
    pos, query = get_pos(N=300), get_pos(N=40, seed=5)
    with pytest.raises(ValueError, match='exclude_self requires query=None'):
        jz.kde.kde.jit(pos, .2, query=query)
    radius = jnp.full(len(query), .2).at[3].set(0.)
    with pytest.raises(jax.errors.JaxRuntimeError, match='positive query radii'):
        jz.knn.query_ball_reduction.jit(pos, radius, GaussianKDE(), part_query=query).block_until_ready()
    # Scatter from a query whose k neighbours coincide with it has no defined smoothing radius.
    dup = jnp.concatenate([pos[:1]] * 5 + [pos])
    with pytest.raises(jax.errors.JaxRuntimeError, match='positive kth radius'):
        jz.knn.knn_reduction.jit(dup, 4, GaussianKDE(mode='scatter')).block_until_ready()


def _kde_gradient_reference(x, q, weights, bandwidth, owner, kernel, boxsize, exclude_self=False):
    """Dense differentiable reference for gradients, periodic wrapping and the normal cutoff."""
    from jztree.kde import KNNBandwidth
    from jax.scipy.special import erf

    def distances(a, b):
        dx = a[:, None, :] - b[None, :, :]
        if boxsize is not None:
            dx = dx - boxsize*jnp.floor(dx/boxsize + .5)
        return jnp.sum(dx*dx, axis=-1)

    dim = x.shape[1]
    q = x if q is None else q
    r2 = distances(q, x)
    if isinstance(bandwidth, KNNBandwidth):
        selected = distances(x, x) if owner == 'source' else r2
        h2 = jnp.sort(selected, axis=1)[:, bandwidth.k-1]
        h = jnp.sqrt(h2)
    else:
        h = jnp.broadcast_to(bandwidth, (len(x) if owner == 'source' else len(q),))
        h2 = h*h
    h, h2 = (h[None, :], h2[None, :]) if owner == 'source' else (h[:, None], h2[:, None])
    # Avoid an undefined sqrt derivative on the self diagonal.
    u = jnp.where(r2 > 0, jnp.sqrt(jnp.where(r2 > 0, r2, 1)), 0)/h
    if kernel == 'gaussian':
        enclosed = erf(3/jnp.sqrt(2.)) - jnp.sqrt(2/jnp.pi)*3*jnp.exp(-4.5)
        if dim == 2:
            enclosed = 1-jnp.exp(-4.5)
        value = jnp.exp(-4.5*r2/h2) * 3**dim / ((2*jnp.pi)**(dim/2)*h**dim*enclosed)
        value = jnp.where(r2 <= h2*(1+1e-14), value, 0)
    else:
        assert kernel == 'cubic_spline'
        shape = jnp.where(u < .5, 1-6*u*u+6*u**3, 2*(1-u)**3)
        norm = 40/7 if dim == 2 else 8.
        value = jnp.where(u < 1, norm*shape/(jnp.pi*h**dim), 0)
    if exclude_self:
        value = jnp.where(jnp.eye(len(x), dtype=bool), 0, value)
    return value @ (jnp.ones(len(x), x.dtype) if weights is None else weights)


def _kde_sklearn_reference(x, query, weights, bandwidth, owner, kernel, exclude_self):
    """Library reference; bandwidth selection is independent of the CUDA search."""
    from scipy.spatial import KDTree
    from sklearn.neighbors import KernelDensity
    from jztree.kde import KNNBandwidth

    x = np.asarray(x)
    q = x if query is None else np.asarray(query)
    weights = np.ones(len(x)) if weights is None else np.asarray(weights)
    centers = x if owner == 'source' else q
    if isinstance(bandwidth, KNNBandwidth):
        radii = KDTree(x).query(centers, k=[bandwidth.k])[0][:, 0]
    else:
        radii = np.broadcast_to(bandwidth, (len(centers),))
    # sklearn's Gaussian bandwidth is sigma, whereas ours is the support radius.
    widths = radii / 8 if kernel == 'gaussian' else radii
    result = np.zeros(len(q))
    if owner == 'source':
        for i, width in enumerate(widths):
            model = KernelDensity(kernel=kernel, bandwidth=float(width)).fit(x[i:i+1])
            contribution = weights[i] * np.exp(model.score_samples(q))
            if exclude_self:
                contribution[i] = 0
            result += contribution
    else:
        for i, width in enumerate(widths):
            keep = np.arange(len(x)) != i if exclude_self else np.ones(len(x), dtype=bool)
            model = KernelDensity(kernel=kernel, bandwidth=float(width)).fit(
                x[keep], sample_weight=weights[keep])
            # Restore the unnormalized weighted sum, including for leave-one-out queries.
            result[i] = weights[keep].sum() * np.exp(model.score_samples(q[i:i+1]))[0]
    return result


@pytest.mark.shrink_in_quick(keep_index=0)
@pytest.mark.parametrize('owner,bandwidth_kind,self_query,kernel,dim,exclude_self', [
    ('source', 'scalar', True, 'gaussian', 3, False),
    ('query', 'scalar', False, 'linear', 2, False),
    ('query', 'knn', False, 'linear', 3, False),
    ('source', 'knn', False, 'linear', 2, False),
    ('source', 'array', True, 'gaussian', 3, True),
    ('query', 'array', True, 'linear', 2, True),
])
def test_kde(owner, bandwidth_kind, self_query, kernel, dim, exclude_self):
    from jztree.kde import kde, KNNBandwidth
    with jax.enable_x64():
        x, q = get_pos(N=97, dtype=jnp.float64), get_pos(N=31, seed=7, dtype=jnp.float64)
        x, q = x[:, :dim], q[:, :dim]
        if exclude_self:
            x = x.at[1].set(x[0])  # Distinct coincident particles must still contribute.
        q = None if self_query else q
        n = len(x) if owner == 'source' or self_query else len(q)
        bandwidth = {'scalar': .35, 'array': jnp.linspace(.25, .45, n),
                     'knn': KNNBandwidth(k=12)}[bandwidth_kind]
        w = None if bandwidth_kind == 'scalar' else jnp.linspace(.5, 1.5, len(x))
        cfg = KNNConfig(tree=TreeConfig(max_leaf_size=8, stop_coarsen=2,
                                       coarse_fac=2., alloc_fac_nodes=8.))
        actual = kde.jit(x, bandwidth, weights=w, query=q, bandwidth_at=owner,
                         kernel=kernel, cutoff_sigma=8., cfg=cfg, **({} if exclude_self else {'exclude_self': False}))
        expected = _kde_sklearn_reference(x, q, w, bandwidth, owner, kernel, exclude_self)
        assert actual.shape == (len(x) if self_query else len(q),)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('owner,bandwidth_kind,self_query,dim,exclude_self', [
    ('query', 'array', False, 3, False),
    ('source', 'knn', False, 3, False),
    ('source', 'array', True, 2, True),
    ('query', 'knn', True, 2, True),
])
def test_kde_gradients(owner, bandwidth_kind, self_query, dim, exclude_self):
    from jztree.kde import kde, KNNBandwidth
    with jax.enable_x64():
        x, q = get_pos(N=73, dtype=jnp.float64), get_pos(N=23, seed=4, dtype=jnp.float64)
        x, q = x[:, :dim], q[:, :dim]
        if exclude_self:
            x = x.at[1].set(x[0])
        w = jnp.linspace(.5, 1.5, len(x))
        h = jnp.linspace(.25, .45, len(x) if owner == 'source' or self_query else len(q))
        factor = jnp.linspace(.7, 1.3, len(x) if self_query else len(q))
        # Smooth support boundary avoids testing a derivative at a discontinuity.
        kernel = 'cubic_spline' if bandwidth_kind == 'knn' else 'gaussian'
        def loss(x, q, w, h, reference=False):
            bandwidth = KNNBandwidth(k=12) if bandwidth_kind == 'knn' else h
            query = None if self_query else q
            result = (_kde_gradient_reference(x, query, w, bandwidth, owner, kernel, 1., exclude_self) if reference else
                      kde(x, bandwidth, weights=w, query=query, bandwidth_at=owner,
                          kernel=kernel, boxsize=1., exclude_self=exclude_self))
            return jnp.sum(result*factor)
        args = (x, q, w, h)
        actual = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(*args)
        expected = jax.jit(jax.grad(lambda *a: loss(*a, reference=True), argnums=(0, 1, 2, 3)))(*args)
        for a, b in zip(actual, expected):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('owner,kernel,width', [
    ('query', 'gaussian', 3), ('source', 'cubic_spline', 10),
    ('source', 'gaussian', 3), ('query', 'cubic_spline', 1),
])
def test_kde_vector_weights(owner, kernel, width):
    """Shared vector reductions agree with independent scalar calls, including VJPs."""
    from jztree.kde import kde, KNNBandwidth
    with jax.enable_x64():
        x = get_pos(N=61, dtype=jnp.float64)[:, :2]
        q = get_pos(N=19, seed=4, dtype=jnp.float64)[:, :2]
        w = jnp.linspace(-.5, 1.5, len(x)*width).reshape(len(x), width)
        h = jnp.linspace(.3, .5, len(q))
        factor = jnp.linspace(.7, 1.3, len(q)*width).reshape(len(q), width)

        def evaluate(x, q, w, h, scalar=False):
            # Exercise supplied-radius gather and source-owned two-walk kNN scatter.
            bandwidth = h if owner == 'query' else KNNBandwidth(k=12)
            def run(weights):
                return kde(x, bandwidth, weights=weights, query=q,
                           bandwidth_at=owner, kernel=kernel, exclude_self=False)
            out = jnp.stack([run(w[:, c]) for c in range(width)], axis=-1) if scalar else run(w)
            return jnp.sum(out*factor), out

        args = (x, q, w, h)
        actual = jax.jit(jax.value_and_grad(evaluate, argnums=(0, 1, 2, 3), has_aux=True))(*args)
        expected = jax.jit(jax.value_and_grad(
            lambda *a: evaluate(*a, scalar=True), argnums=(0, 1, 2, 3), has_aux=True))(*args)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
