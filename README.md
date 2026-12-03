# jz-tree

**jz-tree** provides GPU-native Morton (z-order) trees for fast spatial algorithms in JAX, with a performance-critical CUDA backend.

It includes:

- Fast k-nearest-neighbour and radius searches (`query_ball`), and friends-of-friends group finding.
- [Kernel density estimation](docs/kde.md) with fixed or adaptive bandwidths, weighted fields and gradients. The KDE interface is experimental and may change in future versions.
- [Custom reductions](docs/custom_knn_reductions.md) over kNN or radius neighbours, which can notably reduce memory usage by avoiding full neighbour-list outputs.
- Single- and multi-GPU execution.
- Reusable tree construction and traversal routines for building other algorithms, such as [jz-fmm](https://jstuecker.github.io/jzfmm/).

**[Documentation](https://jstuecker.github.io/jztree/)** · [Installation](https://jstuecker.github.io/jztree/installation.html) · [Getting started](https://jstuecker.github.io/jztree/quickstart.html) · [Attribution](https://jstuecker.github.io/jztree/attribution.html)

## Performance

![Nearest-neighbour search performance compared with other libraries](docs/_static/knn_libraries_comparison.png)

Comparison of 30-nearest-neighbour searches in three dimensions on a single NVIDIA A100 GPU. See [benchmark conditions and provenance](docs/performance.md) for the measured revision, timing boundaries and limitations. These measurements precede the final v1.2 release commit.

## Attribution

If you publish work using **jz-tree**, please cite the paper: [arXiv:2604.05885](https://arxiv.org/abs/2604.05885). See the [attribution page](https://jstuecker.github.io/jztree/attribution.html) for author, funding, and license information.
