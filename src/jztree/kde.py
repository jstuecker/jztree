"""Kernel density estimates with source- or query-owned support radii."""
from typing import Literal
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import KNNConfig, QueryBallConfig
from .config_utils import config_dataclass, static_field
from .data import Pos, get_pos, get_num
from .jax_ext import jitable
from .knn import knn_reduction, query_ball_reduction
from .knn import (_search_particles, _prepare_neighbour_tree, _search_neighbour_tree,
                  _knn_dual_walk, _knn_leaf2leaf, _selected_distances, _query_ball_dual_walk,
                  _reduce_neighbours, _restore_reduction_order, _fixed_reduction_params)
from .checks import raise_if
from .neighbour_reductions import GaussianKDE, PolynomialKDE


@config_dataclass(slots=True)
class KNNBandwidth:
    """Use distance to the kth source as the support radius (self counts toward k).

    This describes the estimator, not its execution settings. k is static under JIT.
    Coincident neighbours yielding a zero radius are rejected.
    """
    k: int = static_field(default=64)


@jitable(static_argnames=('bandwidth_at', 'kernel', 'boxsize'),
         smap={'in_specs': (P(-1), P(-1), P(-1), P(-1), None, None, None, None, None)})
def kde(sources: jax.Array | Pos, bandwidth: float | jax.Array | KNNBandwidth,
        weights: jax.Array | None = None, query: jax.Array | Pos | None = None,
        bandwidth_at: Literal['source', 'query'] = 'source',
        kernel: Literal['tophat', 'linear', 'quadratic', 'cubic_spline', 'gaussian'] = 'cubic_spline',
        cutoff_sigma: float = 3., boxsize: float | None = None,
        cfg: KNNConfig | None = None) -> jax.Array:
    """Estimate a weighted density at query points, or at sources when query is omitted.

    bandwidth is a positive support radius, an array with one radius per owning point,
    or KNNBandwidth(k). Neighbours determining a bandwidth always come from sources.
    With bandwidth_at='source', each source distributes its weight using its own radius;
    with 'query', each output collects source weights using its own radius. A scalar
    radius makes both choices equivalent. Kernels have unit volume integral in 3D;
    weights default to one. Normalize weights yourself for a probability density.

    The Gaussian is truncated at the support radius, with sigma=radius/cutoff_sigma,
    and normalized within that sphere. Polynomial kernels vanish at and beyond the
    support boundary; the truncated Gaussian includes the boundary. Fused kNN reductions
    retain the existing k-neighbour tie selection; radius searches include all boundary ties.
    For self queries, self counts toward k.

    Returns shape (Nquery,) in input order. Reverse-mode differentiation supports
    positions, weights and supplied radii, including the kth-distance contribution for
    inferred bandwidths. Neighbour membership is held fixed. Kernel parameter gradients
    (cutoff_sigma) and forward-mode differentiation are unsupported for now.

    cfg only controls execution: tree construction and buffer allocations. No packed
    neighbour output is allocated, so alloc_fac_neighbours is ignored. .jit compiles
    the operation; .smap uses the usual padded, expanding particle layout. For .smap,
    pass scalar bandwidths as one scalar per device, or close over a shared scalar when
    composing a shard map. Radius arrays follow their owning population's layout.
    """
    if bandwidth_at not in ('source', 'query'):
        raise ValueError("bandwidth_at must be 'source' or 'query'")
    if kernel not in ('tophat', 'linear', 'quadratic', 'cubic_spline', 'gaussian'):
        raise ValueError(f'Unknown KDE kernel: {kernel}')
    pos = get_pos(sources)
    fields = None
    if weights is not None:
        weights = jnp.asarray(weights, dtype=pos.dtype)
        if weights.shape != (len(pos),):
            raise ValueError('weights must have shape (Nsource,)')
        fields = weights[:, None]
    inferred = isinstance(bandwidth, KNNBandwidth)
    cfg = (KNNConfig() if inferred else QueryBallConfig()) if cfg is None else cfg
    # A scalar support radius defines the same estimator in either direction.
    scatter = bandwidth_at == 'source' and (inferred or jnp.ndim(bandwidth) != 0)
    mode = 'scatter' if scatter else 'gather'
    reduction = (GaussianKDE(mode=mode, cutoff_sigma=cutoff_sigma) if kernel == 'gaussian'
                 else PolynomialKDE(mode=mode, kernel=kernel))

    if inferred and (query is None or not scatter):
        field_args = {'query_fields': fields} if scatter else {'source_fields': fields}
        return knn_reduction(sources, bandwidth.k, reduction, part_query=query,
                             boxsize=boxsize, cfg=cfg, **field_args)[:, 0]

    if inferred:
        return _source_bandwidth_kde(sources, query, fields, bandwidth.k, reduction, boxsize, cfg)
    radius = bandwidth
    if scatter:
        # Search roles are reversed: original sources own the radii and scatter their
        # weights to the original query points. Restoration follows the receiving set.
        return query_ball_reduction(sources if query is None else query, radius, reduction,
            part_query=None if query is None else sources, query_fields=fields,
            boxsize=boxsize, cfg=cfg)[:, 0]
    return query_ball_reduction(sources, radius, reduction, part_query=query,
        source_fields=fields, boxsize=boxsize, cfg=cfg)[:, 0]


def _source_bandwidth_kde(sources, query, weights, k, reduction, boxsize, cfg):
    """Two walks on one combined tree: source bandwidths, then source-to-output scatter."""
    if k < 1:
        raise ValueError('k must be positive')
    x, q = get_pos(sources), get_pos(query)
    if x.shape[1] != 3 or q.shape[1] != 3:
        raise ValueError('The current reduction backend supports 3D positions')
    if x.dtype not in (jnp.float32, jnp.float64) or q.dtype != x.dtype:
        raise TypeError('Source/query positions must have matching float32 or float64 dtype')
    weights = jnp.empty((len(x), 0), x.dtype) if weights is None else weights
    fields = jnp.empty((len(q), 0), x.dtype)
    # For the scatter, original sources are the radius-owning queries. Sort their
    # weights together with positions; original output points carry no fields.
    target, source = _search_particles(query, sources, fields=fields, query_fields=weights)
    prepared = _prepare_neighbour_tree(source, target, None, cfg, 'input')

    def bandwidth_pairs(th, particles):
        return _knn_dual_walk(th, k, boxsize=boxsize, alloc_fac_ilist=cfg.alloc_fac_ilist,
                              alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes, sort_ilist=cfg.sort_ilist)

    search = _search_neighbour_tree(prepared, cfg, bandwidth_pairs)
    _, indices = _knn_leaf2leaf(search.ilist, search.source_splits,
        jax.lax.stop_gradient(search.source.pos), splQ=search.query_splits,
        xQ=jax.lax.stop_gradient(search.query.pos), k=k, boxsize=boxsize,
        return_rad=False, return_idx=True, kth_only=True, sort_ilist=cfg.sort_ilist)
    source, target = prepared.particles
    count = get_num(source, default_to_length=True)
    radius = _selected_distances(search.source.pos, source.pos, indices, boxsize, True, count)
    valid = jnp.arange(len(radius)) < count
    radius = radius + raise_if(jnp.any(valid & (~jnp.isfinite(radius) | (radius <= 0))),
                              'KDE needs k finite neighbours and a positive kth radius')
    # Keep radii in the shared tree order, avoiding a round-trip to input ownership.
    prepared = prepared._replace(particles=(replace(source, radius=radius), target))

    def radius_pairs(th, particles):
        return _query_ball_dual_walk(th, particles.radius, query_type=0, boxsize=boxsize,
            alloc_fac_ilist=cfg.alloc_fac_ilist, alloc_fac_comm_nodes=cfg.alloc_fac_comm_nodes)

    search = _search_neighbour_tree(prepared, cfg, radius_pairs, source_type=1, query_type=0,
                                    return_plan=True)
    params = _fixed_reduction_params(reduction.params(x.dtype, k=None))
    result = _reduce_neighbours(search, params, reduction, fields.shape, weights.shape,
                                None, boxsize, 1, True, False)
    return _restore_reduction_order(result, search, True, 'input')[:, 0]
