# Version 1.2 release checklist

Prepared on `jztree-private/dev`; this is preparation, not a released-wheel sign-off.
The release owner builds and publishes the binaries. Do not copy older backend
wheels into this release: Python/FFI bindings changed together.

## Completed locally

- Interface, CUDA 12 and CUDA 13 package metadata and matching interface extras
  now declare 1.2.0. Root source builds keep SCM-derived versioning; tag the final
  tested source commit `v1.2.0`. Do not hand-edit `src/jztree/_version.py`.
- Release staging generates `_version.py` from the interface distribution's
  explicit version, avoiding stale editable-build versions in the Python wheel.
- README/docs comparison figure now matches the approved revised manuscript.
  Internal `packaging/performance-provenance.md` and the asset provenance JSON identify its earlier measured
  revision, mean statistics, timing boundaries and validation limitations.
- Unsupported blanket fastest-library claims removed from the landing page and
  quickstart. Historical bounding-box comparisons retain their baseline caveats.
- Allocation diagnostics separate local-tree and communication capacities;
  communication lower bounds are explicitly input-specific and lack a margin.
  No allocation defaults or algorithm kernels changed in this preparation.
- Obsolete numerical recovery transcripts replaced by explicitly schematic
  output; no GPU rerun of those examples is claimed.
- Both CUDA wheel families correctly documented as manylinux_2_28 x86-64.
- 13 CPU packaging/staging tests passed; two allocation diagnostic tests passed
  using actual pure Python config/stats modules, without importing a CUDA backend
  (JAX 0.8.2, 0.11.2 and 0.12.0; this is not GPU compatibility validation).
- Python source/metadata syntax checked. Strict HTML build passed with remote
  intersphinx inventories disabled. The ordinary network-enabled build completed
  but failed its warning-as-error check because the SciPy inventory timed out;
  other inventories loaded. This is not a successful external-link audit.

## Public-repository integration (3 December 2026)

- Merged public main `fe403cb` (FoF velocity dispersions) into private dev,
  retaining its history so public main can advance by fast-forward.
- Development tools require published `pytest-jax-bench>=0.5.1` and
  `jax-ffi-gen>=0.7.0`; generated CUDA bindings were not regenerated.
- Sphinx release metadata now reads 1.2.0; the changelog includes the merged
  velocity-dispersion outputs.
- Strict offline HTML build, 16 packaging/staging tests, and two pure Python
  allocation-diagnostic tests pass. Public CI/Pages deployment is pending the
  owner's public push. No new distributed or final-wheel test is claimed.
- CUDA 12 pre-SM60 double reductions now use a CAS fallback (SM52 full kNN
  compilation plus fallback/native atomic GPU smoke checks passed). Compatible
  CMake object directories survive source updates, while wheels remain keyed to
  the complete source fingerprint. Resume builds without deleting output caches.

## Owner verification update

The owner reports all tests passed after retesting the previously failed DISCO-DJ
and radius-query cases. No detailed environment or wheel manifest was supplied
with that report, so it is recorded as owner-reported testing rather than an
independent fresh-release-wheel certification. The owner explicitly chose to
skip further multi-GPU verification based on prior coverage; the list below
retains recommended coverage, not a requirement to repeat distributed tests.

## Remaining release checks and recommended coverage

1. Build the final wheels with the commands below. Inspect clean installs of
   these exact wheels, not a source checkout or an old editable extension.
2. Cover both CUDA families and each advertised Python version at least for
   package import/basic execution. Include current paper JAX 0.12.1 and the
   build baseline 0.8.3 on compatible Python versions. The advertised runtime
   lower bound `jax>=0.8.0` still needs binary validation or an explicit change
   before release. Do not assume compatibility from a successful compile.
3. Run single-GPU correctness tests, x64, radius queries, KDE, reductions and
   their gradients. From `checks`, use `python -m pytest tests --quick --jax-fixes`.
   Run non-quick kNN tests as well, including large-k/concentrated distributions.
   Independently verify k=64/128 on concentrated inputs with defaults first,
   recording any allocation recovery; uniform k=53/133 coverage alone is not that check.
4. Prior distributed coverage (no additional run requested by the owner):
   kNN/FoF, separate queries, varying axes, KDE/reductions,
   and catchable allocation failures on multiple GPUs. Use one GPU per task,
   exclusive nodes, all 32 CPUs/node (8/task with four GPUs/node). For relevant
   JAX versions apply the documented fixes before backend initialization.
   Never claim these tests passed based on the CPU diagnostics tests above.
5. Run the docs examples: `python checks/run_doc_examples.py kde`, `reductions`,
   `quickstart-timings`; run `multi-gpu-kde --jax-fixes` in the distributed setup.
6. Check runtime package versions against `importlib.metadata.version`, CUDA
   linkage/platform tags, and `twine check`. Keep manifests/resolved requirements
   and test logs with the release. Check embedded source links: builds from a
   private origin can record private repository URLs; use a checkout with the
   intended public origin for final artifacts if accessible public source links
   are required. Test source installation/sdist separately if
   distributing it; generated bindings are tracked, so ordinary users should not
   need an unpinned FFI generator. The developer generator requirement currently
   follows a revision newer than the old PyPI release; resolve its release pin
   before advertising regeneration as a pinned developer workflow.

An attempted import using the pre-existing local JAX/native editable environment
exited with SIGSEGV. Its compatibility with the current source was not established,
so it was not used for correctness tests. No extension was rebuilt, and the cause
was not isolated. Fresh-wheel import testing remains mandatory.

## Owner commands: build, select, then publish

Use a clean checkout of the final `dev` commit. Do not edit build inputs while
building. A subset build is useful first:

```bash
BUILD_PYTHONS=3.12 BUILD_JOBS=4 ./packaging/run-wheel-builds.sh cu13
BUILD_JOBS=4 ./packaging/run-wheel-builds.sh all
python3 packaging/stage-release.py
uvx --from twine twine check packaging/output/release-1.2.0/*.whl
```

The full build is eight wheels: one interface, four CUDA 13 (Python 3.11–3.14),
three CUDA 12 (3.11–3.13). `stage-release.py` verifies all three complete manifests,
matching source fingerprints, package versions and hashes. It refuses to overwrite
an existing staging directory. Its selected directory contains only those wheels,
checksums and a manifest. Metadata checks do not replace GPU execution tests.

After the tests pass, transfer the exact tested commit/history to the public
repository, retain the manuscript commit `47e4a1f...`, and create the release tag:

```bash
git tag -a v1.2.0 -m 'jz-tree 1.2.0'
# Push the tested branch and this tag to the intended public repository explicitly.
# Do not assume that origin (currently jztree-private) is the public destination.
uvx --from twine twine upload packaging/output/release-1.2.0/jztree_cu12-1.2.0-*.whl packaging/output/release-1.2.0/jztree_cu13-1.2.0-*.whl
uvx --from twine twine upload packaging/output/release-1.2.0/jztree-1.2.0-*.whl
```

Use the owner's configured PyPI authentication; do not put credentials in scripts.
Finish with fresh PyPI installs of `jztree[cuda12]==1.2.0` and
`jztree[cuda13]==1.2.0` in separate compatible environments, verify actual GPU
execution, and publish the release notes/docs. No command in this preparation has
built wheels, created a tag, uploaded to PyPI or changed the public repository.
