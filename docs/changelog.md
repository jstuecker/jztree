# Changelog

## Version 1.2.0 (unreleased)

### Features and performance

* Support scalar or 1–10 component vector weights in KDE, with shared neighbour
  searches and position/weight/radius gradients for polynomial and Gaussian kernels.
  Rebuild the CUDA backend for the expanded reduction specializations.

* Add `jztree.kde.kde` for weighted 3D KDEs at self or separate query points,
  with source/query-owned scalar, array or kNN support radii and normalized
  polynomial/spline/Gaussian kernels. Includes position, weight and radius VJPs
  without full neighbour-list outputs. Add differentiable kth-only `drmax` output.
* Support 2D KDE kernels and gradients. KDE excludes self contributions by default
  (`exclude_self=True`, requiring `query=None`), without changing bandwidth selection
  or excluding distinct coincident particles. Explicit query points require
  `exclude_self=False`. Rebuild the CUDA backend for the updated reduction bindings.
* Reuse one combined tree and sorting/ownership maps for source-owned kNN KDE
  evaluated at separate output points. Bandwidths stay in tree order between walks.
* Preserve both domain endpoints on coarse tree planes even when a plane can
  hold every particle in one node; fixes empty searches for small combined trees.
* Share search allocation settings between `KNNConfig` and `QueryBallConfig`;
  packed-output capacity is optional for kNN and ignored by reductions.

* Apply varying-axis conversions per pytree leaf, preserving tuples and nested
  containers with mixed varying states. Fixes the distributed FoF tuple call to
  `pcast_like`; accept a single axis name as well as an iterable of names.

* Make `pcast_vma` and `pcast_like` safe for already-varying inputs by marking
  only missing axes. Preserve any additional varying axes; fixes distributed
  sorting on JAX 0.8.1 and shared helper calls used by jz-fmm.

* Add `query_ball` with per-query radii, packed indices/offsets and inclusive
  boundary handling, configured by `QueryBallConfig`. Too little neighbour-list
  capacity (`alloc_fac_neighbours`) raises a fixable error. Add
  `query_ball_reduction` for gather/scatter reductions without neighbour lists,
  including gradients of supplied radii, positions and fields.
* Fix kNN for inputs that fit into a single leaf (the node allocation was too
  small for one node per plane).

* Add custom CUDA neighbour reductions through `knn_reduction`, avoiding full
  neighbour-list output arrays. Includes normalized gather/scatter kernel density
  estimates, independent source/query fields and implicit unit weights. Includes
  a truncated Gaussian density example with optional scalar weights, their
  gradients, an adaptive-radius VJP and
  a step-by-step CUDA implementation guide.
* Support optional custom CUDA VJPs for position and field gradients, including
  derivatives through the kth-neighbour radius. Reductions without a VJP report
  an error when differentiated. See [Custom kNN reductions](custom_knn_reductions.md)
  for the implementation and build guide.

* Use fitted bounding boxes instead of Morton-node bounds, improving speed in
  most cases and making tree searches less prone to edge cases.
* Keep tree regularization on by default in kNN (it is off for FoF). Without it, strongly
  clustered distributions (Gaussian, haloes, cuspy cores) need several times more node and
  interaction-list space on multiple GPUs; on 2x4 GPUs, regularization reduced the extra node
  allocation a Gaussian needed from ~4.3x to ~1.4x. Switch it off with
  `cfg.tree.regularization = None`.
* Split communication buffers from local geometry allocations in multi-GPU kNN and FoF:
  `alloc_fac_nodes` only has to fit the local tree, while the new `alloc_fac_comm_nodes` (1.5) and
  `alloc_fac_comm_particles` (1.25) set the extra capacity (multiples of the local node and
  particle array sizes) for the nodes and particles received from other ranks, as in jzfmm.
  The default kNN `alloc_fac_nodes` is now 1.1 (as for FoF, which uses the same tree
  parameters) and `alloc_fac_ilist` 200. Extreme distributions (strong central cusps, clumps) or
  large k (>~64) may need larger factors; failed checks name the factor to increase.
* Allocate only requested kNN outputs. Request all radii, all indices, or only
  the kth neighbour using `rmax`, `imax`, or `rmax_imax`; the default is unchanged.
* Provide consistent JIT and shard-map compilation helpers, keyword-only
  shard-map arguments, isolated configuration defaults and readable `cfg.print()` output.
* Use local sorting and tree construction for single-device shard maps.
* Runtime checks (e.g. too small allocations) stop jitted computations before anything
  overflows and raise a catchable `RuntimeError` with the trace-time call chain and the
  values involved. `jz.apply_fix(cfg, error)` and `jz.run_with_fixes` increase the
  responsible configuration value automatically; `jz.check_info(error).suggest_fixes()`
  returns the required increases for values passed outside of a config. Under multi-GPU every
  rank raises the same error instead of the other ranks waiting in the next collective.
  `JZ_SKIP_CHECKS=1` removes the checks. See the new error handling guide.
* `KNNConfig.extra_pad_fac` and `FofConfig.extra_pad_fac` pad multi-GPU inputs internally
  (off by default), which `jz.apply_fix` increases if the padding is too small. This costs a
  copy of the particles, so padding the inputs in advance remains preferable for large runs.
* Split the kNN and FoF node-node kernels into counting and inserting, with the prefix sum
  in JAX. They no longer need scratch space in the interaction list, and too small
  interaction lists are always detected before a kernel could overflow them.
* Allocate the exact scratch size of the z-order sort, queried from CUB at trace time
  (about 6% less sort scratch memory).

### Fixes and compatibility

* Fix silently wrong multi-GPU results (seen in FoF, possible in kNN) in a niche case that also
  affects version 1.1: if many ranks request particles or nodes from the same rank, it may need
  to send more of them than its padded arrays can hold. The surplus was silently replaced by
  copies of another particle, which could merge isolated particles into groups (e.g. a Gaussian
  distribution on 8 GPUs with little padding). This now raises an allocation error whose fix is
  more padding (`alloc_fac_comm_particles` for the received particles, `alloc_fac_comm_nodes` for nodes).
* Fix leaf detection for trees with several particle types (kNN with separate query
  points): the leaf-boundary kernel miscounted the particles of each type, which created
  unnecessary leaf splits and, in other cases, leaves above `max_leaf_size`. The hierarchy
  now also keeps every detected leaf boundary. Previously a leaf pair that merged to exactly
  the maximum size could be dropped, removing a leaf from all interaction lists and returning
  wrong neighbours. Regularization had hidden this.
* Fix periodic differentiable kNN distances while keeping neighbour selection fixed.
* Preserve FoF links involving wide source nodes and handle coincident particles
  with index-based topology tie-breaking.
* Preserve the input dtype in FoF catalogue accumulation; large float32 groups
  can show summation-order differences between device partitions.
* Support explicit multi-slice device meshes in the DISCO-DJ particle helper.
* Include `jztree_utils` in non-editable wheels.
* Add opt-in JAX GPU communication workarounds, applied before backend initialization.
* Respect explicit CUDA architecture settings and use the native GPU by default.
* Update cosmological checks to DISCO-DJ's functional API and preserve distributed
  particle counts and padding.

Configuration fields now distinguish static compilation choices from runtime
values. Use the supplied compilation helpers; do not rely on whole-config hashing.

### Performance comparison

Morton nodes (old, dashed) versus bounding boxes (new, solid), using identical
inputs on one A100. kNN uses k=16; FoF includes catalogue construction for a
cosmological distribution with linking length 0.2 times the mean particle spacing.
Curves show mean runtime and one standard deviation over ten synchronized calls,
excluding compilation, warm-up and input generation. Measurements use our `jax-fixes` baseline, before the subsequent interface
changes; the new FoF curve was remeasured after restoring input-dtype catalogue
accumulation.

![kNN performance](./_static/knn-bbox.png)

![Cosmological FoF performance](./_static/fof-bbox.png)

Effect of the new bounding boxes and of regularization: the same kNN benchmark (k=16, five
distributions, one A100, N from 8.5e4 to 1e8) for four variants. The old tree with Morton nodes
(dashed) without and with regularization (the old default), and the new tree with bounding boxes
(solid) without and with regularization (the default). The lower panels show the difference to
the default. Adding bounding boxes speeds up all distributions, and it removes the
order-of-magnitude slowdown that a Gaussian shows with Morton nodes and no regularization.
Regularization stays on by default in kNN: on top of bounding boxes it makes little difference for
grid, uniform and cosmological particles (it costs 2-8%), but it still reduces the run time for
a Gaussian by 14-62%. "Old" is the complete pre-1.2.0 tree, not a bounding-box-only ablation.

![kNN regularization check](./_static/knn-regularization-check.png)

## Version 1.1.0

* Added `TreeHierarchy.poslvl()` for accessing node positions and levels.
* Added separate query/source indexing for interaction lists, including updated
  CUDA bindings. The Python interface and CUDA backend must be upgraded together.
* Improved shard-map context detection, including single-device mapped contexts,
  and fixed multi-GPU edge cases.
* Fixed integer dtype consistency with JAX x64 enabled and added validation and tests.
* Explicitly blocked gradients through tree construction.
* Fixed mass-centering for dimensions other than three.
* Extended initial-condition helpers, statistics, and array utilities.
* Configurations now use slots: assigning an unknown parameter raises an error
  instead of silently adding an unused attribute. Existing parameters remain mutable.
* CUDA 12 release wheels now target manylinux_2_28 (Linux x86-64, glibc >=2.28), matching CUDA 13.

## Version 1.0.3
* Updated .vma access to support jax 0.10
* Fixed issue with CUDA_MAJOR version detection for source builds
* Added source links to documentation

## Version 1.0.2
Initial stable release
