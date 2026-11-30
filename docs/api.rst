API Reference
=============

The API of jz-tree. Only functions that may be relevant for interfacing and calling the code
are listed. For developers we recommend to directly consider the source code.

JAX transformations and convenience methods
-------------------------------------------

Use ``function.jit(...)`` where provided to compile with the documented static
arguments. ``function.smap(mesh, jit=True)(...)`` runs a distributed calculation
using the expanding particle layout described in the :doc:`multi_gpu_guide`.
These helpers keep the ordinary Python function available for composition.
Structural config fields, ``k``, ``boxsize`` and FoF linking lengths must be known
while tracing; changing them may require recompilation. Regularization thresholds
are dynamic values; tree topology remains discrete.

Configs have a nested plain-text representation. Use ``cfg.print()`` for optional
Rich colours and GitHub source links, or ``cfg.print(links="local")`` for local
file links when supported by your viewer. ``links=None`` disables links. Source
links use the checkout remote and commit, or wheel build metadata; no network
verification is performed. Missing metadata leaves class names unlinked.

Autodiff support depends on the operation. ``zsort`` provides a reverse-mode
rule that maps gradients back through the selected permutation; sorting decisions
and neighbour/group membership are discrete. For kNN, use
``result="drad"`` to recompute differentiable distances for the selected neighbours,
or ``result="drmax"`` for only the kth distance.
The ordinary ``"rad"`` output comes from the CUDA search and is not the
differentiable-distance path. Periodic distances use the minimum image; gradients
are undefined at image boundaries and can be undefined at zero distance.
FoF labels and tree topology are not differentiable. Do not assume that a
reverse-mode rule also supports forward-mode ``jax.jvp``.

Removing padding can produce data-dependent shapes. Helpers such as
``squeeze_catalogue`` need an explicit static output size when used under JIT;
otherwise use them outside compiled calculations.

jztree.config
-------------
This module contains config dataclasses that bundle arguments that modify low-level details
of the code. Relevant configs are always passed through function arguments and trigger
jit-recompilation if modified. The main reasons to pass non-default configuartions 
is if some allocation turned out too small, or to optimize memory usage.

.. automodule:: jztree.config
   :members: RegularizationConfig, TreeConfig, FofCatalogueConfig, FofConfig, KNNConfig, QueryBallConfig
   :member-order: bysource

jztree.data
-------------
This module contains some dataclasses that define interfaces between different parts of the code.
In particular relevant are the particle data classes, like :class:`Pos` that are needed in
multi-GPU setups, to keep track of particle counts.

.. automodule:: jztree.data
   :members: Pos, PosMass, ParticleData, RankIdx, TreeHierarchy, FofCatalogue, InteractionList, Label,
      LevelInfo, PackedArray
   :member-order: bysource

.. currentmodule:: jztree.data
.. autofunction:: expand_particles
.. autofunction:: flatten_particles
.. autofunction:: pad_particles
.. autofunction:: pad_particles_by_fraction
.. autofunction:: squeeze_catalogue

jztree.tree
------------
This module contains functions for sorting particles into z-order, for building a plane-based
tree hierarchy and for defining interaction lists.

.. automodule:: jztree.tree
   :members: build_tree_hierarchy, grouped_dense_interaction_list, simplify_interaction_list,
      zsort, search_sorted_z, zsort_and_tree, zsort_and_tree_multi_type
   :member-order: bysource

.. _kde-api:

jztree.kde
----------

The KDE interface is experimental and may change in future versions. See the
:doc:`KDE user guide <kde>` for examples and bandwidth choices.

``jz.kde.kde`` estimates density at the sources or at separate query points.
Mathematical choices are explicit arguments; ``cfg`` only controls execution::

    from jztree.kde import KNNBandwidth

    rho = jz.kde.kde.jit(pos, bandwidth=KNNBandwidth(k=64))
    rho_query = jz.kde.kde.jit(pos, bandwidth=0.1, query=output_points,
                              weights=mass, kernel="gaussian", cutoff_sigma=3., exclude_self=False)
    rho_query = jz.kde.kde.jit(pos, bandwidth=source_radii, query=output_points,
                              bandwidth_at="source", exclude_self=False)

``bandwidth_at="source"`` assigns a normalized kernel to each source, preserving
its integrated weight. ``"query"`` assigns the radius to each output point;
with spatially varying radii this need not preserve integrated weight. Bandwidth
always means the support radius. Arrays match the owning population, and kNN
bandwidths always measure distances to sources, counting self when applicable.
By default, ``exclude_self=True`` removes each particle's own contribution when
``query=None``. Distinct coincident particles still contribute, and self still
counts toward ``KNNBandwidth(k)``. Pass ``exclude_self=False`` to include self or
when supplying explicit query points, for which no identity mapping is available.

Scalar or omitted weights give shape ``(Nquery,)`` in input order; vector weights
give ``(Nquery, C)`` as described below. Weights default to one; divide them by their sum if a probability density is desired.

Reverse-mode gradients include positions, weights and bandwidths. The inferred
kth-distance gradient is included, with neighbour selection held fixed. Kernels
support 2D and 3D and require positive finite radii. Kernel-parameter gradients
are unsupported for now. No full neighbour lists are returned or stored.

Both ``KNNConfig`` and ``QueryBallConfig`` can supply execution settings. Their
``alloc_fac_neighbours`` field only applies to packed ``query_ball`` output:
it defaults to ``None`` for kNN and to 64 for query-ball. Reductions ignore it.

Vector weights
~~~~~~~~~~~~~~

Weights may have shape ``(N, C)`` for 1–10 components. Each component is summed
independently, sharing the neighbour search and bandwidths. The result has shape
``(Nquery, C)``; scalar weights ``(N,)`` still give a one-dimensional result.
Position and weight gradients are supported for both forms.

.. code-block:: python

    # Density and two momentum-density components in one search.
    weights = jnp.column_stack((mass, mass * velocity[:, 0], mass * velocity[:, 1]))
    fields = jz.kde.kde.jit(pos, KNNBandwidth(k=32), weights=weights)
    density = fields[:, 0]
    mean_velocity = fields[:, 1:] / density[:, None]

.. automodule:: jztree.kde
   :members: kde, KNNBandwidth
   :member-order: bysource

jztree.knn
-----------
This module contains functions for doing k-nearest neighbour search.

Use ``result="rad"`` for all neighbour radii, ``result="globalidx"`` for
all neighbour indices, or ``result="rmax_imax"`` for only the kth neighbour's
radius and global index (one value per query). ``"rmax"`` and ``"imax"``
can also be requested separately. The default remains ``"rad_globalidx"``.
Unrequested radius/index output buffers are omitted. The search still tracks
candidate distances and indices internally; ``"drad"`` retains indices to
recompute differentiable distances.

For accumulating neighbour contributions directly in CUDA without returning
full neighbour lists, see :doc:`custom_knn_reductions` in the developer guides.
The tutorial also explains how to supply a VJP for automatic differentiation.

.. _radius-queries-api:

Radius queries
~~~~~~~~~~~~~~

``query_ball`` accepts a scalar radius or one radius per query, and returns
packed indices and offsets. It includes all neighbours on the boundary,
including self and coincident particles; it does not sort or return distances.
For example::

    cfg = jz.config.QueryBallConfig(alloc_fac_neighbours=64.)
    neighbours = jz.knn.query_ball.jit(
        source_positions, query_radii, part_query=query_positions, boxsize=1., cfg=cfg,
    )
    # Outside jit: the source indices belonging to query i
    ids = neighbours.indices[neighbours.offsets[i]:neighbours.offsets[i + 1]]

The index buffer has ``ceil(Nquery * cfg.alloc_fac_neighbours)`` entries. Its valid
length is ``offsets[-1]``; unused entries are -1. Capacity is shared across queries,
so individual queries can exceed ``alloc_fac_neighbours`` neighbours. Too little
capacity raises a fixable error rather than returning a truncated list; see
:doc:`error_handling` (``jz.apply_fix`` / ``jz.run_with_fixes``). Inside ``jit``, consume the
fixed-size buffer with offsets/masks or a segmented operation; variable-length
slicing still requires a static size.

``query_ball_reduction`` instead accumulates directly, without a neighbour-output
buffer. It uses the same configurations and optional CUDA
VJPs as ``knn_reduction``::

    from jztree.neighbour_reductions import GaussianKDE

    density = jz.knn.query_ball_reduction.jit(
        source_positions, query_radii, GaussianKDE(mode="gather"),
        source_fields=weights[:, None], part_query=query_positions,
    )

Radii always belong to queries. Gather writes one row per query using source
fields; scatter writes one row per source using query fields. A scalar radius
broadcasts over queries, and its gradient sums the individual radius gradients.
Reduction dispatch and ``params`` receive ``k=None``. Position, field and radius
VJPs hold neighbour membership fixed. KDE radii must be positive, whereas plain
radius searches also accept zero. Supplying the kth-neighbour radius can include
more than k neighbours when distances tie.

Both functions support shard maps. With the standard ``.smap`` helpers, pass
radii as a per-device array alongside query positions. Packed offsets address
each device's own index buffer and include that device's final offset. Source
indices are global input-order IDs; padded queries have empty segments. The
output capacity applies on each device both before and after restoring input
order. Like kNN, radius queries can pad multi-GPU inputs internally with
``cfg.extra_pad_fac``.

.. automodule:: jztree.knn
   :members: knn, knn_reduction, query_ball, query_ball_reduction, BallNeighbours

jztree.fof
-----------
This module contains functions to calculate friends-of-friends (FoF) group labels, for
bringing particles into group order and for calculating a group catalogue.

.. automodule:: jztree.fof
   :members: fof_labels, distr_fof_labels, fof_and_catalogue, fof_is_superset
   :member-order: bysource

Runtime checks
--------------

.. automodule:: jztree.checks
   :members: apply_fix, run_with_fixes, check_info, CheckInfo, raise_if, set_skip_checks
   :member-order: bysource

JAX helpers
-----------

.. automodule:: jztree.jax_ext
   :members: jitable, shard_map_constructor, expanding_shard_map, tree_map_by_len
   :member-order: bysource

Particle and catalogue helpers
------------------------------

.. currentmodule:: jztree.data
.. autofunction:: squeeze_particles
.. autofunction:: sort_catalogue
.. autofunction:: get_pos
.. autofunction:: get_num

Config field declarations
-------------------------

Use ``@config_dataclass`` (or ``@config_dataclass(slots=True)``) from
``jztree.config_utils`` for config classes and their subclasses. Ordinary fields,
including nested configs, are pytree children. Mark structural values with
``static_field(default=...)``; these are JAX metadata and must be hashable.
The config objects themselves need neither hashing nor ``static_argnames``.
This follows DISCO-DJ's field-level convention without importing its full
configuration framework. String selectors should be declared as static fields.

Distributed failure handling
----------------------------

.. autofunction:: jztree.distributed.configure_distributed_fail_fast

.. autofunction:: jztree.distributed.fatal_distributed_errors
