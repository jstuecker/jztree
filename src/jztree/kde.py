"""Kernel density estimates with source- or query-owned support radii."""
from typing import Literal

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .config import KNNConfig, QueryBallConfig
from .config_utils import config_dataclass, static_field
from .data import Pos, get_pos
from .jax_ext import jitable
from .knn import _neighbour_reduction, _source_bandwidth_reduction
from .neighbour_reductions import GaussianKDE, PolynomialKDE


@config_dataclass(slots=True)
class KNNBandwidth:
    """Use distance to the kth source as the support radius (self counts toward k).

    This describes the estimator, not its execution settings. k is static under JIT.
    Coincident neighbours yielding a zero radius are rejected.
    """
    k: int = static_field(default=64)


@jitable(static_argnames=('bandwidth_at', 'kernel', 'boxsize', 'exclude_self'),
         smap={'in_specs': (P(-1), P(-1), P(-1), P(-1), None, None, None, None, None, None)})
def kde(sources: jax.Array | Pos, bandwidth: float | jax.Array | KNNBandwidth,
        weights: jax.Array | None = None, query: jax.Array | Pos | None = None,
        bandwidth_at: Literal['source', 'query'] = 'source',
        kernel: Literal['tophat', 'linear', 'quadratic', 'cubic_spline', 'gaussian'] = 'cubic_spline',
        cutoff_sigma: float = 3., boxsize: float | None = None,
        cfg: KNNConfig | None = None, exclude_self: bool = True) -> jax.Array:
    """Estimate a weighted density at query points, or at sources when query is omitted.

    bandwidth is a positive support radius, an array with one radius per owning point,
    or KNNBandwidth(k). Neighbours determining a bandwidth always come from sources.
    With bandwidth_at='source', each source distributes its weight using its own radius;
    with 'query', each output collects source weights using its own radius. A scalar
    radius makes both choices equivalent. Kernels have unit integral in 2D or 3D;
    weights default to one. Normalize weights yourself for a probability density.

    The Gaussian is truncated at the support radius, with sigma=radius/cutoff_sigma,
    and normalized within that disk or sphere. Polynomial kernels vanish at and beyond the
    support boundary; the truncated Gaussian includes the boundary. Fused kNN reductions
    retain the existing k-neighbour tie selection; radius searches include all boundary ties.
    For self queries, self counts toward k, even with exclude_self=True.
    exclude_self=True (the default) skips only the own density contribution and
    requires query=None; distinct particles at identical coordinates still contribute.

    Weights may have shape (Nsource,) or (Nsource, C), with 1 <= C <= 10.
    Each component is summed independently using the same neighbours and bandwidth.
    Returns shape (Nquery,) for scalar/omitted weights or (Nquery, C) for vector
    weights, in input order. Reverse-mode differentiation supports
    positions, weights and supplied radii, including the kth-distance contribution for
    inferred bandwidths. Neighbour membership is held fixed. Kernel parameter gradients
    (cutoff_sigma) and forward-mode differentiation are unsupported for now.

    cfg only controls execution: tree construction and buffer allocations. No packed
    neighbour output is allocated, so alloc_fac_neighbours is ignored. .jit compiles
    the operation; .smap uses the usual padded, expanding particle layout. For .smap,
    pass scalar bandwidths as one scalar per device, or close over a shared scalar when
    composing a shard map. Radius arrays follow their owning population's layout.
    """
    if exclude_self and query is not None:
        raise ValueError('exclude_self requires query=None')
    if bandwidth_at not in ('source', 'query'):
        raise ValueError("bandwidth_at must be 'source' or 'query'")
    if kernel not in ('tophat', 'linear', 'quadratic', 'cubic_spline', 'gaussian'):
        raise ValueError(f'Unknown KDE kernel: {kernel}')
    pos = get_pos(sources)
    scalar_output = weights is None or jnp.ndim(weights) == 1
    fields = None
    if weights is not None:
        weights = jnp.asarray(weights, dtype=pos.dtype)
        if weights.ndim not in (1, 2) or weights.shape[0] != len(pos):
            raise ValueError('weights must have shape (Nsource,) or (Nsource, C)')
        if weights.ndim == 2 and not 1 <= weights.shape[1] <= 10:
            raise ValueError('Vector weights require 1–10 components')
        fields = weights[:, None] if scalar_output else weights

    def output(result):
        return result[:, 0] if scalar_output else result

    inferred = isinstance(bandwidth, KNNBandwidth)
    cfg = (KNNConfig() if inferred else QueryBallConfig()) if cfg is None else cfg
    # A scalar support radius defines the same estimator in either direction.
    scatter = bandwidth_at == 'source' and (inferred or jnp.ndim(bandwidth) != 0)
    mode = 'scatter' if scatter else 'gather'
    reduction = (GaussianKDE(mode=mode, cutoff_sigma=cutoff_sigma) if kernel == 'gaussian'
                 else PolynomialKDE(mode=mode, kernel=kernel))

    if inferred and (query is None or not scatter):
        return output(_neighbour_reduction(sources, bandwidth.k, reduction,
            None if scatter else fields, fields if scatter else None,
            boxsize, None, query, 'input', cfg, exclude_self=exclude_self))

    if inferred:
        return output(_source_bandwidth_reduction(sources, query, fields, bandwidth.k, reduction, boxsize, cfg))
    radius = bandwidth
    if scatter:
        # Search roles are reversed: original sources own the radii and scatter their
        # weights to the original query points. Restoration follows the receiving set.
        return output(_neighbour_reduction(sources if query is None else query, None, reduction,
            None, fields, boxsize, None, None if query is None else sources, 'input', cfg,
            radius=radius, exclude_self=exclude_self))
    return output(_neighbour_reduction(sources, None, reduction, fields, None, boxsize, None,
        query, 'input', cfg, radius=radius, exclude_self=exclude_self))
