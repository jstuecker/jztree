# Distributed termination probes

These intentionally failing tests are excluded from default discovery. Selecting
this directory enables fail-fast handling. Use only a bounded launcher with
peer termination, such as `srun --kill-on-bad-exit=1`.

Suites `fail-fast-4gpu` and `fail-fast-8gpu` run tree, kNN, FoF-label and
FoF-catalogue comparisons before and after isolated exception probes. Check
original tracebacks, nonzero exits, completed cleanup and complete scientific
rank reports. The deliberate hang must reach the external timeout and clean up.
The suite is expected to report FAILED; missing XML from killed ranks is not
a scientific pass. Coordinator and worker callbacks are both covered.

The shared implementation was first validated in jzfmm on four and eight GPUs.
Jztree-specific cluster results remain pending. Disabling cooperative preemption
is explicit and sacrifices checkpoint notifications; external timeouts remain
necessary for hangs that never return an exception to Python.
