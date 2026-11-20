jz-tree documentation
=====================

Welcome to the documentation of jz-tree!

**jz-tree** offers a framwork for GPU-friendly implementations of tree algorithms in jax (with
a CUDA backend). Currently, nearest neighbour search and friends-of-friends are implemented, but 
more may come in the future! As far as we know, **jz-tree** offers the fastest GPU 
implementation of these two algorithms at the time of writing. For example, this is a benchmark of a
30-nearest neighbour search in three dimensions, run on a single NVIDIA-A100 GPU:

.. image:: _static/knn_libraries_comparison.png
   :width: 60%

For additional details, also consider:

* The `code repository <https://github.com/jstuecker/jztree>`_
* The arXiv preprint article: `arXiv:2604.05885 <https://arxiv.org/abs/2604.05885>`_
* Jens Stücker's `personal homepage <https://jstuecker.github.io/>`_

What's new in version 1.2
-------------------------

Version 1.2 of **jz-tree** is out now and brings some important changes. These are the main
ones; see the :doc:`changelog <changelog>` for all details.

* **Bounding boxes:** tree nodes now use fitted bounding boxes instead of Morton cells, which
  is faster in most cases and less prone to edge cases. If you build custom tree walks on
  **jz-tree**, we recommend using the node bounding boxes as well.
* **Error handling:** runtime and allocation errors now raise Python exceptions that you can
  catch, on single and multiple GPUs (all ranks raise the same error). Too small allocations
  can be fixed automatically with ``jz.apply_fix`` and ``jz.run_with_fixes``; see
  :doc:`error_handling`.
* **Changed defaults:** tree regularization is now off by default for kNN as well (it already
  was for FoF); switch it back on with ``cfg.tree.regularization = RegularizationConfig()``.
* **Interface changes:** shard-map arguments are keyword-only, and configs distinguish static
  compilation choices from runtime values; use the supplied ``.jit`` / ``.smap`` helpers
  instead of relying on hashing whole configs. kNN can return only the requested outputs.
* **Bug fixes:** in a niche multi-GPU case (many ranks requesting particles from the same
  rank, e.g. a Gaussian distribution on 8 GPUs with little padding), version 1.1 could
  silently return wrong FoF groups; this now raises an allocation error. kNN with separate
  query points could return wrong neighbours due to a leaf-detection bug, now fixed.

Related projects
----------------

* `jz-fmm <https://jstuecker.github.io/jzfmm/>`_:
  a GPU-native fast multipole method built on jz-tree for fast and
  differentiable gravitational N-body simulations, with single- and multi-GPU
  support.
* `ztree-pca-normals <https://github.com/aullrich-pc6/ztree-pca-normals>`_:
  an independent, MIT-licensed CUDA implementation based on jz-tree for
  estimating point-cloud normals, without a JAX dependency. This may be useful
  for applications that need a standalone CUDA implementation.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation.md
   quickstart.md
   error_handling.md
   multi_gpu_guide.md
   known_issues.md
   api.rst
   attribution.md
   changelog.md

.. toctree::
   :maxdepth: 2
   :caption: Developer guides:

   developer_guide.md
   custom_knn_reductions.md
