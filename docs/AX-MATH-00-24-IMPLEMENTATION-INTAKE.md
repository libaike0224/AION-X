# AX-MATH-00.24 Implementation Intake & Static Gate

Status: OPEN — intake branch only. No confirmation experiment is authorized by this document.

Base: main @ e82e05a84128020072b9c9adb45e33e367005561
Protocol: docs/ax_math_00_24_statcal_protocol_v1.2.md
Purpose: receive the exact pilot implementation, map it to v1.2, and complete a static/minimal-test gate before any v1.2 calibration run.

## Current verified repository state

At branch creation, main contains the v1.2 protocol but the following expected implementation artifacts were not found in the main directory listings:

- aionx/envs/null_families.py
- aionx/primitives/pair_diff_se.py
- experiments/ax_math_00_24_statcal.py
- experiments/ax_math_00_24_calibrate.py
- experiments/ax_math_00_24_holdout.py
- dedicated 00.24 tests
- v1.2 per-run results, logs, manifest, and acceptance report

The external pilot ZIP reported in Issue #1 is not treated as repository evidence until its exact bytes and hashes are checked and the same source is committed here.

## Intake requirements — author must provide

1. Exact source tree corresponding to the reported pilot ZIP; do not silently rewrite it during intake.
2. ZIP SHA-256 and per-file SHA-256 manifest; verify both after transfer.
3. Python version, OS, dependency lock (including exact NumPy/SciPy versions), CPU/GPU details, and complete commands.
4. Raw per-run JSON and stdout/stderr for every claimed run; include seed, family, M, activation, statistic, threshold, false-edge decision, code commit, and environment.
5. Explicit mapping from each v1.2 clause B1–B7 to implementation function, test, and output field.
6. A declaration of whether any v1.2 seed in calibration, validation-dev, holdout, or C4 power sets has already been used. Any used seed must be disclosed and excluded from its registered role.

## Static gate P1–P4

### P1 — finite Monte Carlo threshold definition
- Correct the v1.2 typo “各自有一彡阈值”.
- Specify B=2000 quantile algorithm exactly: order-statistic index, interpolation policy, whether observed statistic is included, tie handling, RNG seed derivation, and conservative direction.
- Add deterministic tests proving the same input produces the same threshold.

### P2 — episode sign-flip assumptions
- State conditional block symmetry and between-block independence as assumptions, not empirically proven facts.
- Add stress tests for skewed residual blocks, heavy tails, time-varying variance, and outlier episodes.
- Identify the limitation that each do(j) source currently has one block; do not treat time points within a block as independent clusters.
- Propose a replicated-intervention design for a stronger follow-up.

### P3 — conditional-on-M implementation
- Record the observed-data rule that selects M.
- Persist the exact selected M indices and family-level M-size/activation summaries.
- During each permutation, keep that same M fixed and compute the complete prescribed max statistic across the declared source/pair set.
- Label all results conditional-on-M; do not claim unconditional full-pipeline FWER.

### P4 — code/protocol/result traceability
- Commit the exact code that generated each claimed result.
- Add tests for restricted-model residual construction, shared block signs, fixed M, complete max statistic, and seed separation.
- Bind every run to code SHA/commit, environment, command, and raw output hashes.
- Any difference between the ZIP and committed source must be documented and re-hashed.

## Required test groups

- Unit tests: null generators, design matrices, restricted fits, residuals, sign generation, t statistics, quantiles.
- Property tests: deterministic replay; shared sign per episode across all regressions; no cross-episode covariance leakage; fixed M under conditional permutation.
- Boundary tests: empty/degenerate M, singular design, zero residual variance, ties at quantile boundary, missing episodes, malformed seeds.
- Negative controls: no lag-2 edges; common-factor/no-edge cases; all registered null families.
- Stress tests: skew, heavy tails, heteroskedasticity, drift, observation noise, intervention replication.
- Seed-integrity tests: pairwise disjoint registered seed sets; reject accidental reuse.
- Reproducibility: clean checkout rerun and exact manifest verification.

## Authorization gates

1. Intake complete: exact source, hashes, environment, commands, raw outputs are present.
2. Static review complete: P1–P4 have no unresolved blocker.
3. Minimal tests pass: test report and logs committed.
4. Code/protocol commit frozen: no edits after freeze without a new version.
5. Only then may the project owner authorize calibration seeds.
6. Validation-dev and holdout remain separately gated; holdout requires explicit owner approval and can run only once.

## Explicit non-claims

- This intake branch does not mean 00.24 has passed.
- No v1.2 confirmation experiment has been run by creating this branch.
- No result in an external ZIP is independently reproduced merely because a checksum is supplied.
- Passing this gate would establish implementation readiness, not proof of a new general computation principle or AGI.

## Review record

Record each reviewer, date, exact commit, files inspected, tests executed, commands, environment, and unresolved objections. Keep author verification separate from independent review.
