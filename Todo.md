# Todo

## Version 1.2 release

Use [the release checklist](packaging/RELEASE_CHECKLIST.md) for completed preparation
and required GPU/wheel checks. Packaging versions are prepared; binaries are not.

- Validate fresh CUDA 12/13 wheels and the advertised JAX minimum before publication.
- Independently check k=64/128 on concentrated inputs at current defaults; record
  capacity recovery. Existing uniform k=53/133 tests do not settle this.
- Measure `alloc_fac_distr_links` (0.01): clustered FoF loads previously needed up
  to 4x for almost fully linked Gaussians (two tests retain 0.1). Do not lower or
  raise defaults silently during release preparation.
- Regenerate recovery example transcripts/notebooks on a compatible GPU if exact
  numerical outputs are wanted. Markdown now labels its recovery output schematic.
- Resolve the developer `jax-ffi-gen` release pin before claiming reproducible
  regeneration; checked-in generated bindings remain the ordinary build inputs.

## Separate integration work (not a jztree release blocker)

- Consider whether jzfmm communication factors should match jztree; currently
  node/particle factors are 1.5/1.5 there versus 1.5/1.25 here. This does not imply
  they should be changed: verify capacities and `fix=` recovery in that project.

## Reconciled during release preparation

- Communication capacities are documented in the multi-GPU guide.
- Allocation statistics now distinguish local tree capacity from communication
  capacities, rather than suggesting local node changes for remote-buffer usage.
