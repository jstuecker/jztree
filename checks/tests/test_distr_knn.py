import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P, NamedSharding, AxisType

from jztree_utils import ics
from jztree.config import KNNConfig, QueryBallConfig
from jztree import knn
from jztree.data import squeeze_any, squeeze_particles

mesh = jax.sharding.Mesh(jax.devices(), ('gpus',), axis_types=(AxisType.Auto))

@pytest.mark.shrink_in_quick
@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
def test_distr_knn():
    cfg = KNNConfig()

    part = ics.uniform_particles.smap(mesh, jit=True)(1000000, npad=400000)

    rnn, inn = knn.knn.smap(mesh, jit=True)(
        part, k=4, cfg=cfg, output_order="input", result="rad_globalidx"
    )
    rnn, inn = squeeze_any((rnn, inn), rnn.shape[1], part.num, part.num_total)

    part_fl = squeeze_particles(part)
    rnn_ref, inn_ref = knn.knn.jit(part_fl.pos, k=4, cfg=cfg)

    assert jnp.all(inn == inn_ref)
    assert jnp.allclose(rnn, rnn_ref, rtol=1e-6, atol=1e-6)

@pytest.mark.shrink_in_quick
@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
def test_distr_query():
    cfg = KNNConfig()

    part = ics.uniform_particles.smap(mesh, jit=True)(1000000, npad=400000)
    partq = ics.uniform_particles.smap(mesh, jit=True)(1200000, npad=500000, seed=100)
    
    rnn, inn = knn.knn.smap(mesh, jit=True)(
        part, k=4, cfg=cfg, output_order="input", result="rad_globalidx", part_query=partq
    )
    rnn, inn = squeeze_any((rnn, inn), rnn.shape[1], partq.num, partq.num_total)

    part_fl, partq_fl = squeeze_particles(part), squeeze_particles(partq)
    rnn_ref, inn_ref = knn.knn.jit(part_fl, k=4, cfg=cfg, part_query=partq_fl)

    assert jnp.all(inn == inn_ref)
    assert jnp.allclose(rnn, rnn_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('mode', ['gather', 'scatter'])
def test_distr_reduction(mode):
    """Compare padded distributed outputs and gradients with one-device results."""
    from dataclasses import replace
    from jztree.neighbour_reductions import PolynomialKDE
    from jztree.jax_ext import shard_map_constructor
    from jztree.comm import get_rank_info, in_shard_map_context
    # Small fixtures may exchange the entire population, with repeated sends.
    npad = 2048 * jax.device_count()
    part = ics.uniform_particles.smap(mesh, jit=True)(512, npad=npad)
    query = ics.uniform_particles.smap(mesh, jit=True)(137, npad=npad, seed=125)
    sf, qf = part.pos[..., :2], query.pos[..., :3]
    cfg = KNNConfig()
    _full_exchange(cfg)
    reduction = PolynomialKDE(mode=mode, smoothing_fraction=.8)

    def loss(x, y, source_fields, query_fields, nx, ny):
        p, q = replace(part, pos=x, num=nx), replace(query, pos=y, num=ny)
        out = knn.knn_reduction(p,k=17,part_query=q,source_fields=source_fields,
            query_fields=query_fields,reduction_type=reduction,cfg=cfg,boxsize=1.)
        valid = jnp.arange(len(out)) < (nx if mode == 'scatter' else ny)
        result = jnp.sum(jnp.where(valid[:,None],out,0))
        if in_shard_map_context():
            result = jax.lax.psum(result, get_rank_info()[2])
        return result, out

    evaluate = jax.value_and_grad(loss,argnums=(0,1,2,3),has_aux=True)
    mapped = shard_map_constructor(evaluate, in_specs=(P(-1),)*6,
        out_specs=((P(),P(-1)),(P(-1),)*4))(mesh,jit=True)
    (value, output), gradients = mapped(part.pos,query.pos,sf,qf,part.num,query.num)
    receiver = part if mode == 'scatter' else query
    actual_output = squeeze_any(output,output.shape[1],receiver.num,receiver.num_total)
    actual_gradients = tuple(squeeze_any(g,g.shape[1],p.num,p.num_total)
                            for g,p in zip(gradients,(part,query,part,query)))
    flatp,flatq = squeeze_particles(part),squeeze_particles(query)
    (expected_value, expected_output), expected_gradients = jax.jit(evaluate)(
        flatp.pos,flatq.pos,flatp.pos[:, :2],flatq.pos[:, :3],flatp.num,flatq.num)
    np.testing.assert_allclose(value,expected_value,rtol=5e-5)
    np.testing.assert_allclose(actual_output,expected_output,rtol=5e-5,atol=2e-3)
    for a,b in zip(actual_gradients,expected_gradients):
        np.testing.assert_allclose(a,b,rtol=2e-3,atol=.05)
    for g,p in zip(gradients,(part,query,part,query)):
        pad = jnp.arange(g.shape[1])[None,:] >= p.num[:,None]
        assert jnp.all(jnp.where(pad[...,None], g, 0) == 0)


@pytest.mark.skipif(jax.device_count() <= 1, reason="Requires multiple devices")
@pytest.mark.parametrize('separate', [False, True], ids=['self', 'part_query'])
def test_distr_query_ball(separate):
    """Distributed neighbour lists (returned to the query owners) match one-device lists."""
    cfg = QueryBallConfig()
    part = ics.uniform_particles.smap(mesh, jit=True)(100000, npad=40000)
    partq = ics.uniform_particles.smap(mesh, jit=True)(30000, npad=12000, seed=100) if separate else None
    target = partq if separate else part
    radius = jnp.full(target.pos.shape[:2], .02, target.pos.dtype)

    res = knn.query_ball.smap(mesh, jit=True)(part, radius, part_query=partq, cfg=cfg)
    flat, flatq = squeeze_particles(part), squeeze_particles(target)
    ref = knn.query_ball.jit(flat.pos, .02, cfg=cfg,
                             part_query=flatq.pos if separate else None)
    # Arrays may span devices of other processes (one GPU per process on clusters).
    from jax.experimental.multihost_utils import process_allgather
    fetch = lambda x: np.asarray(process_allgather(x, tiled=True))
    ref_ids, ref_off = fetch(ref.indices), fetch(ref.offsets)
    ids, offsets, num = fetch(res.indices), fetch(res.offsets), fetch(target.num)
    start = 0
    for d in range(len(num)):
        for i in range(num[d]):
            got = np.sort(ids[d, offsets[d, i]:offsets[d, i+1]])
            g = start + i
            np.testing.assert_array_equal(got, np.sort(ref_ids[ref_off[g]:ref_off[g+1]]))
        assert np.all(ids[d, offsets[d, num[d]]:] == -1)
        start += num[d]


# The following tests also run on a single device: the mesh then has one rank, but the code still
# takes the shard_map paths (exchanges, internal padding, checks reduced over ranks). Like the tests
# of test_distr_error_handling.py, they compare a run on inputs with generous padding to a run on the
# same particles with almost no padding (zero padding is rejected at trace time), where
# extra_pad_fac and jz.run_with_fixes have to provide the space for the particle exchange.

NPART, NQUERY, NPAD_SMALL = 4000, 900, 100


def _full_exchange(cfg):
    """Tiny fixtures request (nearly) all nodes and particles from every rank."""
    cfg.alloc_fac_comm_nodes = 2. * jax.device_count()
    cfg.alloc_fac_comm_particles = 2. * jax.device_count()
    return cfg


def _fetch(x):
    """Numpy copy of x. On clusters every process owns one device, so sharded arrays span
    devices of other processes and must be gathered first (tiled: the global array)."""
    if getattr(x, 'is_fully_addressable', True):
        return np.asarray(x)
    from jax.experimental.multihost_utils import process_allgather
    return np.asarray(process_allgather(x, tiled=True))


def _ball_lists(res, target):
    """Sorted neighbour lists of all valid queries of a shard-mapped query_ball result."""
    ids, offsets, num = _fetch(res.indices), _fetch(res.offsets), _fetch(target.num)
    return [np.sort(ids[d, offsets[d, i]:offsets[d, i+1]]) for d in range(len(num)) for i in range(num[d])]


def _particles(npad):
    """Sources and queries: the positions do not depend on the padding."""
    part = ics.uniform_particles.smap(mesh, jit=True)(NPART, npad=npad)
    query = ics.uniform_particles.smap(mesh, jit=True)(NQUERY, npad=npad // 4 + 1, seed=7)
    return part, query


def _generous():
    """Padding with room for every particle of all ranks."""
    return _particles(NPART * jax.device_count())


@pytest.mark.parametrize('separate', [False, True], ids=['self', 'part_query'])
def test_query_ball_extra_pad(separate):
    """Internal padding (grown automatically) gives the same neighbours as padded inputs, and
    the lists keep the input length."""
    import jztree as jz
    from jztree.config import QueryBallConfig
    ref_part, ref_query = _generous()
    part, query = _particles(NPAD_SMALL)
    ref_target, target = (ref_query, query) if separate else (ref_part, part)

    def run(p, q, t, cfg):
        radius = jnp.full(t.pos.shape[:2], .05, t.pos.dtype)
        return knn.query_ball.smap(mesh, jit=True)(p, radius, part_query=q if separate else None, cfg=cfg)

    ref_cfg = QueryBallConfig()
    _full_exchange(ref_cfg)
    expected = run(ref_part, ref_query, ref_target, ref_cfg)
    cfg = QueryBallConfig(extra_pad_fac=0.001)
    _full_exchange(cfg)
    result, fixed = jz.run_with_fixes(lambda c: run(part, query, target, c), cfg, verbose=False)
    assert result.offsets.shape[-1] == target.pos.shape[1] + 1
    for a, b in zip(_ball_lists(result, target), _ball_lists(expected, ref_target)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('mode', ['gather', 'scatter'])
@pytest.mark.parametrize('kind', ['knn', 'ball'])
def test_reduction_extra_pad(kind, mode):
    """Internal padding does not change reductions; outputs keep the input length."""
    import jztree as jz
    from jztree.config import QueryBallConfig
    from jztree.neighbour_reductions import GaussianKDE
    ref_part, ref_query = _generous()
    part, query = _particles(NPAD_SMALL)

    def run(p, q, cfg):
        fields = p.pos[..., :1] if mode == 'gather' else q.pos[..., :1]
        kwargs = {'source_fields': fields} if mode == 'gather' else {'query_fields': fields}
        if kind == 'knn':
            return knn.knn_reduction.smap(mesh, jit=True)(
                p, 17, GaussianKDE(mode=mode), part_query=q, cfg=cfg, **kwargs)
        radius = jnp.full(q.pos.shape[:2], .06, q.pos.dtype)
        return knn.query_ball_reduction.smap(mesh, jit=True)(
            p, radius, GaussianKDE(mode=mode), part_query=q, cfg=cfg, **kwargs)

    def config(**kwargs):
        cfg = (KNNConfig if kind == 'knn' else QueryBallConfig)(**kwargs)
        _full_exchange(cfg)
        return cfg

    expected = run(ref_part, ref_query, config())
    result, _ = jz.run_with_fixes(lambda c: run(part, query, c), config(extra_pad_fac=0.001), verbose=False)
    receiver, ref_receiver = (part, ref_part) if mode == 'scatter' else (query, ref_query)
    assert result.shape[1] == receiver.pos.shape[1]
    valid = lambda x, r: squeeze_any(x, x.shape[1], r.num, r.num_total)
    np.testing.assert_allclose(_fetch(valid(result, receiver)), _fetch(valid(expected, ref_receiver)),
                               rtol=2e-4, atol=1e-3)


def test_query_ball_fixes_distributed():
    """run_with_fixes grows every allocation of a shard-mapped query_ball (interaction lists,
    neighbour capacity, internal padding), with identical results."""
    import jztree as jz
    from jztree.config import QueryBallConfig
    ref_part, _ = _generous()
    part, _ = _particles(NPAD_SMALL)

    def run(p, cfg):
        radius = jnp.full(p.pos.shape[:2], .05, p.pos.dtype)
        return knn.query_ball.smap(mesh, jit=True)(p, radius, cfg=cfg)

    generous = QueryBallConfig(alloc_fac_neighbours=200.)
    _full_exchange(generous)
    expected = run(ref_part, generous)
    small = QueryBallConfig(alloc_fac_ilist=1., alloc_fac_neighbours=2., extra_pad_fac=0.001)
    _full_exchange(small)
    result, fixed = jz.run_with_fixes(lambda c: run(part, c), small, max_tries=40, verbose=False)
    assert fixed.alloc_fac_ilist > small.alloc_fac_ilist
    assert fixed.alloc_fac_neighbours > small.alloc_fac_neighbours
    for a, b in zip(_ball_lists(result, part), _ball_lists(expected, ref_part)):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skip_in_quick
@pytest.mark.parametrize('owner,inferred,separate,dim', [
    ('source', True, False, 3),
    ('query', True, True, 3),
    ('source', True, True, 3),
    ('query', False, True, 2),
], ids=['self-knn-scatter', 'query-knn-gather', 'source-knn-two-walks', 'query-radius-gather'])
def test_distr_kde(owner, inferred, separate, dim):
    """Four traversal paths: distributed values and VJPs match a single-device evaluation."""
    from dataclasses import replace
    from jztree.kde import kde, KNNBandwidth
    from jztree.jax_ext import shard_map_constructor
    from jztree.comm import get_rank_info, in_shard_map_context

    npad = 1024 * jax.device_count()
    part = ics.uniform_particles.smap(mesh, jit=True)(512, npad=npad)
    query = ics.uniform_particles.smap(mesh, jit=True)(137, npad=npad, seed=125)
    part, query = replace(part, pos=part.pos[..., :dim]), replace(query, pos=query.pos[..., :dim])
    if not separate:
        # Different input ranks contain distinct particles at the same position.
        part = replace(part, pos=part.pos.at[:, 0, :].set(.5))
    cfg = _full_exchange(KNNConfig())
    cfg.tree.max_leaf_size = 16
    # Keep several topnodes per rank even with this small particle sample.
    cfg.tree.coarse_fac = 2.
    cfg.tree.stop_coarsen = 8 * jax.device_count()
    cfg.tree.alloc_fac_nodes = 8.
    def weights_for(pos):
        scalar = .5 + pos[..., 0]
        if inferred and separate:
            return jnp.stack((scalar, pos[..., 1]-.5, pos[..., 2]), axis=-1)
        return scalar

    weights = weights_for(part.pos)
    receiver = query if separate else part
    radii = .25 + .05 * receiver.pos[..., 0]

    def loss(x, y, w, h, nx, ny):
        p, q = replace(part, pos=x, num=nx), replace(query, pos=y, num=ny)
        out = kde(p, KNNBandwidth(k=17) if inferred else h, weights=w,
                  query=q if separate else None, bandwidth_at=owner,
                  kernel='gaussian', boxsize=1., cfg=cfg, exclude_self=not separate)
        valid = jnp.arange(len(out)) < (ny if separate else nx)
        if out.ndim == 2:
            valid = valid[:, None]
        value = jnp.sum(jnp.where(valid, out, 0))
        if in_shard_map_context():
            value = jax.lax.psum(value, get_rank_info()[2])
        return value, out

    evaluate = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)
    mapped = shard_map_constructor(evaluate, in_specs=(P(-1),)*6,
        out_specs=((P(), P(-1)), (P(-1),)*4))(mesh, jit=True)
    (value, output), gradients = mapped(part.pos, query.pos, weights, radii, part.num, query.num)
    flatp, flatq = squeeze_particles(part), squeeze_particles(query)
    flatr = flatq if separate else flatp
    (ref_value, ref_output), ref_gradients = jax.jit(evaluate)(
        flatp.pos, flatq.pos, weights_for(flatp.pos), .25+.05*flatr.pos[:, 0], flatp.num, flatq.num)

    def valid_values(array, particles):
        return _fetch(squeeze_any(array, array.shape[1], particles.num, particles.num_total))

    np.testing.assert_allclose(_fetch(value), _fetch(ref_value), rtol=5e-5)
    np.testing.assert_allclose(valid_values(output, receiver), _fetch(ref_output), rtol=5e-5, atol=2e-3)
    for actual, expected, particles in zip(gradients, ref_gradients, (part, query, part, receiver)):
        np.testing.assert_allclose(valid_values(actual, particles), _fetch(expected), rtol=2e-3, atol=.05)
        pad = jnp.arange(actual.shape[1])[None, :] >= particles.num[:, None]
        if actual.ndim == 3:
            pad = pad[..., None]
        assert np.all(_fetch(jnp.where(pad, actual, 0)) == 0)


@pytest.mark.parametrize("adaptive", [False, True])
def test_kde_single_device_map_tracing(adaptive):
    """Replicated tree levels must not make the interaction-count carry invariant."""
    from jztree.kde import kde, KNNBandwidth
    from jztree.jax_ext import shard_map_constructor

    one_device = jax.sharding.Mesh(jax.devices()[:1], ('gpus',),
                                   axis_types=(AxisType.Auto,))

    def estimate(cfg):
        part = ics.uniform_particles(N=10000, npad=5000)
        valid = jnp.arange(part.pos.shape[0]) < part.num
        weights = jnp.where(valid, 1.0 / part.num_total, 0).astype(part.pos.dtype)
        bandwidth = KNNBandwidth(k=32) if adaptive else 0.1
        return kde(part, bandwidth, weights=weights, boxsize=1.0, cfg=cfg)

    mapped = shard_map_constructor(estimate, in_specs=(None,), out_specs=P(-1))(
        one_device, jit=True)
    # The reported failure occurs during tracing, before any CUDA kernel runs.
    result = jax.eval_shape(mapped, KNNConfig(extra_pad_fac=0.1))
    assert result.shape == (1, 15000)
    assert result.dtype == jnp.float32
