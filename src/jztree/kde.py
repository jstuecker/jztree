"""Kernel density estimates with source- or query-owned support radii."""
from typing import Literal

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import KNNConfig, QueryBallConfig
from .config_utils import config_dataclass, static_field
from .data import Pos, get_pos
from .jax_ext import jitable
from .knn import knn, knn_reduction, query_ball_reduction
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
        cfg: KNNConfig | QueryBallConfig | None = None) -> jax.Array:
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
    retain the existing k-neighbour tie selection; radius searches include all boundary ties. For self queries, self counts toward k.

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
        # Source bandwidths depend on sources, never on the output points. drmax keeps
        # one selected index per source and propagates gradients through that distance.
        radius = knn(sources, bandwidth.k, result='drmax', boxsize=boxsize, cfg=cfg)
    else:
        radius = bandwidth
    if scatter:
        # Search roles are reversed: original sources own the radii and scatter their
        # weights to the original query points. Restoration follows the receiving set.
        return query_ball_reduction(sources if query is None else query, radius, reduction,
            part_query=None if query is None else sources, query_fields=fields,
            boxsize=boxsize, cfg=cfg)[:, 0]
    return query_ball_reduction(sources, radius, reduction, part_query=query,
        source_fields=fields, boxsize=boxsize, cfg=cfg)[:, 0]
