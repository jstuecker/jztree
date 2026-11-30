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

Version 1.2 brings the following changes compared with 1.1; see the
:doc:`changelog <changelog>` for details.

* **New search and density tools:** :ref:`query_ball <radius-queries-quickstart>` finds all neighbours
  within a supplied radius; :doc:`KDE <kde>` estimates weighted densities with fixed
  or adaptive bandwidths; the :doc:`custom reductions interface <custom_knn_reductions>`
  accumulates neighbour contributions without storing full neighbour lists, which
  can notably reduce memory usage for certain applications, with support for gradients.
* **Bounding boxes:** tree nodes now use fitted bounding boxes instead of Morton cells,
  improving speed in most cases and making searches less prone to edge cases. Custom
  tree walks can use these bounds too. Tree regularization stays on by default for
  kNN, where it still helps strongly concentrated distributions.
* **Error handling:** runtime and allocation errors now raise catchable Python
  exceptions on single and multiple GPUs, with all ranks raising the same error.
  ``jz.apply_fix`` and ``jz.run_with_fixes`` can increase insufficient allocations
  automatically.
* **Bug fixes:** fix cases in version 1.1 that could silently return wrong FoF groups
  when many ranks requested particles from the same rank, or wrong kNN neighbours
  when using separate query points.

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
   kde.md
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
