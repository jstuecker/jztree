from dataclasses import field
from jztree.config_utils import config_dataclass

@config_dataclass(data_fields=(), unsafe_hash=True, slots=True)
class LoggingConfig():
    """Config dataclass controlling logging."""
    level : int = 1
    show_loc : bool = True

@config_dataclass(data_fields=('regularize_percentile', 'max_volume_fac'), unsafe_hash=True, slots=True)
class RegularizationConfig():
    """Config controlling regularization."""
    regularize_percentile: float = 90.
    max_volume_fac: float = 20.

@config_dataclass(data_fields=('regularization',), unsafe_hash=True, slots=True)
class TreeConfig():
    """Config dataclass controlling tree structure and allocation."""
    # structure:
    max_leaf_size: int = 32
    coarse_fac: float = 6.0
    stop_coarsen: int = 1024
    regularization: RegularizationConfig | None = None

    # memory usage:
    alloc_fac_nodes: float = 1.0

    # distributed sort:
    nsamp: int = 1024

    # other:
    mass_centered: bool = False


@config_dataclass(data_fields=(), unsafe_hash=True, slots=True)
class FofCatalogueConfig():
    """Config dataclass controlling aspects of friends-of-friends catalogues"""
    npart_min: int = 20

@config_dataclass(data_fields=('tree', 'catalogue'), unsafe_hash=True, slots=True)
class FofConfig:
    """Main nested config for friends-of-friends"""
    alloc_fac_ilist: float = 32.
    alloc_fac_distr_links: float = 0.01

    tree: TreeConfig = field(default_factory=lambda: TreeConfig(
        max_leaf_size = 48,
        coarse_fac = 8.,
        alloc_fac_nodes = 1.1,
        stop_coarsen = 2048,
        mass_centered = False
    ))
    catalogue: FofCatalogueConfig = field(default_factory=FofCatalogueConfig)

@config_dataclass(data_fields=('tree',), unsafe_hash=True, slots=True)
class KNNConfig:
    """Main nested config for k nearest neighbour search"""
    alloc_fac_ilist: float = 256.

    tree: TreeConfig = field(default_factory=lambda: TreeConfig(
        max_leaf_size = 48,
        coarse_fac = 8.,
        alloc_fac_nodes = 1.,
        stop_coarsen = 2048,
        mass_centered = False,
        regularization=RegularizationConfig()
    ))
