# Todo

## Documentation

- Regenerate the example outputs in `docs/error_handling.md` and `docs/quickstart.md` (and the
  notebooks): they still show `cfg.alloc_fac_ilist: 256 -> 334.1`, from before the kNN default
  became 200 (and `alloc_fac_nodes` 1.1, regularization on).
- Document the comm factors (`alloc_fac_comm_nodes`, `alloc_fac_comm_particles`) in the
  multi-GPU guide, and that extreme distributions or large k may need larger factors.

## Allocation factors

- `stats.AllocStats.print_suggestions` still reports the node-exchange fill against
  `alloc_fac_nodes`; report it for `alloc_fac_comm_nodes` / `alloc_fac_comm_particles`.
- Check k > 16 (k=64, 128) at the new defaults (`alloc_fac_ilist` 200), also with the steep cusp.
- Measure `alloc_fac_distr_links` (0.01): clustered FoF loads needed up to 4x for almost fully
  linked Gaussians (two tests keep 0.1).
- Align the comm factors with jzfmm (`alloc_fac_comm_nodes/particles` 1.5/1.5 there, 1.5/1.25 here)
  and let jzfmm's checks use `fix=` names so `apply_fix` can recover automatically.
