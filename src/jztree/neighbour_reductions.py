"""Configurations for compiled CUDA neighbour sums."""
from typing import Literal
import jax.numpy as jnp
from .config_utils import config_dataclass, static_field

# Concrete CUDA variants compiled by _generate_ffi.py; order defines dispatch IDs.
REDUCTIONS = [
    "PolynomialKDE<dim, T, 0>",
    "PolynomialKDE<dim, T, 1>",
    "PolynomialKDE<dim, T, 2>",
    "PolynomialKDE<dim, T, 3>",
    "PolynomialKDE<dim, T, 4>",
    "PolynomialKDE<dim, T, 5>",
    "PolynomialKDE<dim, T, 6>",
    "PolynomialKDE<dim, T, 7>",
    "PolynomialKDE<dim, T, 8>",
    "PolynomialKDE<dim, T, 9>",
    "PolynomialKDE<dim, T, 10>",
    "GaussianKDE<dim, T, 0>",
    "GaussianKDE<dim, T, 1>",
    "GaussianKDE<dim, T, 2>",
    "GaussianKDE<dim, T, 3>",
    "GaussianKDE<dim, T, 4>",
    "GaussianKDE<dim, T, 5>",
    "GaussianKDE<dim, T, 6>",
    "GaussianKDE<dim, T, 7>",
    "GaussianKDE<dim, T, 8>",
    "GaussianKDE<dim, T, 9>",
    "GaussianKDE<dim, T, 10>",
]

VJP_REDUCTIONS = [
    "PolynomialKDEVJP<dim, T, 0>",
    "PolynomialKDEVJP<dim, T, 1>",
    "PolynomialKDEVJP<dim, T, 2>",
    "PolynomialKDEVJP<dim, T, 3>",
    "PolynomialKDEVJP<dim, T, 4>",
    "PolynomialKDEVJP<dim, T, 5>",
    "PolynomialKDEVJP<dim, T, 6>",
    "PolynomialKDEVJP<dim, T, 7>",
    "PolynomialKDEVJP<dim, T, 8>",
    "PolynomialKDEVJP<dim, T, 9>",
    "PolynomialKDEVJP<dim, T, 10>",
    "GaussianKDEVJP<dim, T, 0>",
    "GaussianKDEVJP<dim, T, 1>",
    "GaussianKDEVJP<dim, T, 2>",
    "GaussianKDEVJP<dim, T, 3>",
    "GaussianKDEVJP<dim, T, 4>",
    "GaussianKDEVJP<dim, T, 5>",
    "GaussianKDEVJP<dim, T, 6>",
    "GaussianKDEVJP<dim, T, 7>",
    "GaussianKDEVJP<dim, T, 8>",
    "GaussianKDEVJP<dim, T, 9>",
    "GaussianKDEVJP<dim, T, 10>",
]

@config_dataclass(slots=True)
class NeighbourReduction:
    def cuda_type(self, source_shape, query_shape, k: int | None) -> str:
        raise NotImplementedError

    def cuda_vjp_type(self, source_shape, query_shape, k: int | None) -> str | None:
        return None

    @property
    def output_mode(self) -> Literal['query', 'source_atomic']:
        return 'query'

    @property
    def requires_positive_radius(self) -> bool:
        """Whether query_ball_reduction must reject zero query radii (e.g. smoothing kernels)."""
        return False

    def params(self, dtype, k: int | None = None):
        raise NotImplementedError

    def specialization_id(self, source_shape, query_shape, k: int | None) -> int:
        cuda_type = self.cuda_type(source_shape, query_shape, k)
        if cuda_type not in REDUCTIONS:
            raise ValueError(f'Unsupported reduction CUDA type {cuda_type}; compiled: {REDUCTIONS}. '
                             'Add the type to REDUCTIONS, regenerate bindings and rebuild the CUDA backend.')
        return REDUCTIONS.index(cuda_type)

@config_dataclass(slots=True)
class PolynomialKDE(NeighbourReduction):
    """Normalized compact-support polynomial and spline kernels in 2D and 3D.

    Kernel shapes for q=r/h<1: 1, 1-q, (1-q)^2, or the cubic spline.
    All are zero at and beyond q=1. h=smoothing_fraction*r_k.
    """
    mode: Literal['gather', 'scatter'] = static_field(default='gather')
    kernel: Literal['tophat', 'linear', 'quadratic', 'cubic_spline'] = static_field(default='cubic_spline')
    smoothing_fraction: float = 1.

    def cuda_type(self, source_shape, query_shape, k: int | None) -> str:
        nfields = (query_shape if self.mode == 'scatter' else source_shape)[-1]
        return f"PolynomialKDE<dim, T, {nfields}>"

    def cuda_vjp_type(self, source_shape, query_shape, k: int | None) -> str | None:
        nfields = (query_shape if self.mode == 'scatter' else source_shape)[-1]
        return f"PolynomialKDEVJP<dim, T, {nfields}>"

    @property
    def output_mode(self) -> Literal['query', 'source_atomic']:
        if self.mode not in ('gather', 'scatter'):
            raise ValueError(f'Unknown reduction mode: {self.mode}')
        return 'source_atomic' if self.mode == 'scatter' else 'query'

    @property
    def requires_positive_radius(self) -> bool:
        return True

    def params(self, dtype=jnp.float32, k: int | None = None):
        kinds = ('tophat', 'linear', 'quadratic', 'cubic_spline')
        if self.kernel not in kinds:
            raise ValueError(f'Unknown kernel: {self.kernel}')
        from .checks import raise_if
        fraction = jnp.asarray(self.smoothing_fraction, dtype=dtype)
        fraction = fraction + raise_if(~((fraction > 0) & (fraction <= 1)),
                                       'smoothing_fraction must be in (0, 1] (got {value})', value=fraction)
        return jnp.asarray([kinds.index(self.kernel), fraction, self.output_mode == 'source_atomic'], dtype=dtype)


@config_dataclass(slots=True)
class GaussianKDE(NeighbourReduction):
    """Truncated, unit-integral 2D/3D Gaussian density with optional scalar or vector weights."""
    mode: Literal['gather', 'scatter'] = static_field(default='gather')
    cutoff_sigma: float = 3.

    def cuda_type(self, source_shape, query_shape, k: int | None) -> str:
        width = (query_shape if self.mode == 'scatter' else source_shape)[-1]
        return f"GaussianKDE<dim, T, {width}>"

    def cuda_vjp_type(self, source_shape, query_shape, k: int | None) -> str | None:
        width = (query_shape if self.mode == 'scatter' else source_shape)[-1]
        return f"GaussianKDEVJP<dim, T, {width}>"

    @property
    def output_mode(self) -> Literal['query', 'source_atomic']:
        if self.mode not in ('gather', 'scatter'):
            raise ValueError(f'Unknown reduction mode: {self.mode}')
        return 'source_atomic' if self.mode == 'scatter' else 'query'

    @property
    def requires_positive_radius(self) -> bool:
        return True

    def params(self, dtype=jnp.float32, k: int | None = None):
        from jax.scipy.special import gammainc
        from .checks import raise_if
        cutoff = jnp.asarray(self.cutoff_sigma, dtype=dtype)
        cutoff = cutoff + raise_if(~(jnp.isfinite(cutoff) & (cutoff > 0)),
                                   'cutoff_sigma must be finite and positive (got {value})', value=cutoff)
        enclosed = gammainc(jnp.asarray(1.5, dtype), cutoff**2 / 2)
        norm = cutoff**3 / ((2*jnp.pi)**1.5 * enclosed)
        norm2 = cutoff**2 / (2*jnp.pi * -jnp.expm1(-cutoff**2 / 2))
        return jnp.asarray([cutoff, norm, self.output_mode == 'source_atomic', norm2], dtype=dtype)
