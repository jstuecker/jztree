from dataclasses import field
from jztree.config_utils import config_dataclass, static_field

@config_dataclass(slots=True)
class LoggingConfig():
    """Config dataclass controlling logging."""
    level : int = static_field(default=1)
    show_loc : bool = static_field(default=True)

@config_dataclass(slots=True)
class RegularizationConfig():
    """Config controlling regularization of the tree.

    Regularization splits tree nodes above a dynamically determined size. It is off by default
    (``TreeConfig.regularization = None``): with bounding boxes, very large nodes no longer slow
    down searches. It can still speed up strongly centrally concentrated distributions, e.g. a
    Gaussian point distribution, by about 30-60%, while it costs 2-6% for grid, uniform and
    cosmological particles. Switch it on with ``cfg.tree.regularization = RegularizationConfig()``.
    """
    regularize_percentile: float = 90.
    max_volume_fac: float = 20.

@config_dataclass(slots=True)
class TreeConfig():
    """Config dataclass controlling tree structure and allocation."""
    # structure:
    max_leaf_size: int = static_field(default=32)
    coarse_fac: float = static_field(default=6.0)
    stop_coarsen: int = static_field(default=1024)
    regularization: RegularizationConfig | None = None

    # memory usage:
    alloc_fac_nodes: float = static_field(default=1.0)

    # distributed sort:
    nsamp: int = static_field(default=1024)

    # other:
    mass_centered: bool = static_field(default=False)


@config_dataclass(slots=True)
class FofCatalogueConfig():
    """Config dataclass controlling aspects of friends-of-friends catalogues"""
    npart_min: int = static_field(default=20)

@config_dataclass(slots=True)
class FofConfig:
    """Main nested config for friends-of-friends"""
    alloc_fac_ilist: float = static_field(default=32.)
    alloc_fac_distr_links: float = static_field(default=0.01)

    # Multi-GPU only. Capacity of the buffers for the data of other ranks, as a multiple of the
    # local node (alloc_fac_nodes) and particle array sizes. alloc_fac_nodes itself only has to
    # fit the local geometry.
    alloc_fac_comm_nodes: float = static_field(default=1.5)
    alloc_fac_comm_particles: float = static_field(default=1.25)

    # Multi-GPU only: pad the particle inputs internally by this fraction of their length per rank
    # (None: no internal padding; the inputs must then be padded by the caller). Convenient, but
    # costs a copy of the particles; padding the inputs in advance saves memory.
    extra_pad_fac: float | None = static_field(default=None)

    tree: TreeConfig = field(default_factory=lambda: TreeConfig(
        max_leaf_size = 48,
        coarse_fac = 8.,
        alloc_fac_nodes = 1.1,
        stop_coarsen = 2048,
        mass_centered = False
    ))
    catalogue: FofCatalogueConfig = field(default_factory=FofCatalogueConfig)

@config_dataclass(slots=True)
class KNNConfig:
    """Main nested config for k nearest neighbour search"""
    alloc_fac_ilist: float = static_field(default=200.)
    # Sort each node's interaction list by distance, so that searches can stop at the first
    # interaction beyond the current kth radius. False keeps the insertion order and only skips
    # far interactions (same results, more work); mainly useful for A/B comparisons.
    sort_ilist: bool = static_field(default=True)

    # Multi-GPU only. Capacity of the buffers for the data of other ranks, as a multiple of the
    # local node (alloc_fac_nodes) and particle array sizes. alloc_fac_nodes itself only has to
    # fit the local geometry.
    alloc_fac_comm_nodes: float = static_field(default=1.5)
    alloc_fac_comm_particles: float = static_field(default=1.25)

    # Multi-GPU only: pad the particle inputs internally by this fraction of their length per rank
    # (None: no internal padding; the inputs must then be padded by the caller). Convenient, but
    # costs a copy of the particles; padding the inputs in advance saves memory.
    extra_pad_fac: float | None = static_field(default=None)

    tree: TreeConfig = field(default_factory=lambda: TreeConfig(
        max_leaf_size = 48,
        coarse_fac = 8.,
        alloc_fac_nodes = 1.1,
        stop_coarsen = 2048,
        mass_centered = False,
        regularization = RegularizationConfig()
    ))

@config_dataclass(slots=True)
class QueryBallConfig:
    """Main nested config for radius queries (:func:`jztree.knn.query_ball` and
    :func:`jztree.knn.query_ball_reduction`)"""
    alloc_fac_ilist: float = static_field(default=256.)
    # Capacity of the packed neighbour lists of query_ball: neighbours per query point (on
    # average). Too little capacity raises a fixable error (jz.apply_fix / jz.run_with_fixes).
    alloc_fac_neighbours: float = static_field(default=64.)

    # Multi-GPU only. Capacity of the buffers for the data of other ranks, as a multiple of the
    # local node (alloc_fac_nodes) and particle array sizes. alloc_fac_nodes itself only has to
    # fit the local geometry.
    alloc_fac_comm_nodes: float = static_field(default=1.5)
    alloc_fac_comm_particles: float = static_field(default=1.25)

    # Multi-GPU only: pad the particle inputs internally by this fraction of their length per rank
    # (None: no internal padding; the inputs must then be padded by the caller).
    extra_pad_fac: float | None = static_field(default=None)

    tree: TreeConfig = field(default_factory=lambda: TreeConfig(
        max_leaf_size = 48,
        coarse_fac = 8.,
        alloc_fac_nodes = 1.1,
        stop_coarsen = 2048,
        mass_centered = False,
        regularization = RegularizationConfig()
    ))
