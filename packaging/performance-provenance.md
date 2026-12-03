# Internal performance-figure provenance

Maintainer notes only; not part of the user documentation.

The README and documentation landing page show the approved revised manuscript's
single-A100 kNN comparison (k=30, three-dimensional uniform random positions).
The jz-tree measurements use development commit
[`47e4a1f85f493c3769e3a953e7ec7064a9d165fe`](https://github.com/jstuecker/jztree/commit/47e4a1f85f493c3769e3a953e7ec7064a9d165fe),
not the final v1.2 release commit. This exact revision is forthcoming in the public
repository. Later features have not all been rebenchmarked against other libraries.

## Reading the comparison

- Solid lines are independent queries and dashed lines are self-queries. Collapsed
  curves are shown only once where the saved comparison supported that choice.
- Lines show arithmetic mean runtimes. jz-tree uses ten measured evaluations;
  ordinary external comparisons use five, with separately documented FAISS
  repetitions and a single evaluation at its largest displayed endpoint.
- Measurements include index/tree construction and search, and the requested
  outputs. Input generation, file I/O, JAX compilation, warm-up and allocation
  recovery are excluded. GPU work is synchronized.
- jz-tree uses fitted bounding boxes and regularization (90th percentile,
  maximum-volume factor 20). Independent and self-query modes are distinct.
- FAISS uses native unrefined GPU IndexFlatL2 through the host API: add/search and
  synchronization include host/device transfers. jz-tree/CuPy inputs are already
  device-resident. This timing boundary is not interchangeable with device-only
  FAISS measurements.
- CLOVER uses WarpSelect with 2048 hubs and self-queries. ArborX2 denotes the
  ArborX revision used by the paper. CPU library thread counts appear in the legend.
- Small correctness gates and saved validation scopes do not establish independent
  correctness validation of every large timing run. The final FAISS measurements
  are performance-only.

## Data and reproduction

The plotting code, selected repetitions, settings and provenance live in the
private `jstuecker/jztree-comparisons` repository. The approved renderer is
commit `6d576676950b6ef0abef2dc52bd337cd7dbd36b9`; the journal audit candidate
`8bb167d3b77284848f62bbaadfbc5656aa755651` additionally preserves collapsed
query-mode and periodicity comparisons. Run `python -m paper.replot` there with
NumPy and Matplotlib, or `./replot.sh` for the pinned CPU environment. This is
not a claim that the private repository is publicly accessible. The publication
artifact is being prepared separately.

`packaging/knn_libraries_comparison.provenance.json` identifies this exact
figure asset and the current manuscript reference. The older bounding-box figures
in the changelog are separate experiments on their explicitly described historical
baselines. Their speedup ranges must not be interpreted as measurements of the
final release or as a bounding-box-only ablation.
