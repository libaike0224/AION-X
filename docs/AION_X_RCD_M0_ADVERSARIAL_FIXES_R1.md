# AION-X RCD M0 adversarial fixes R1

## Status and evidence boundary

This patch addresses the three P0 defects and the immediately actionable P1 defects identified in the DeepSeek adversarial review of the original M0 generator. It is an engineering correction, not an M0 acceptance, C1 result, or evidence of a novel computation principle. No model training, 00.24 statistical calibration, holdout sampling, or GPU execution is part of this patch.

## P0-1: graph truth is the realized operator support

The adjacency matrix is now derived **after** coupling scaling:

\[
G=A-dI,\qquad \mathrm{Adj}_{ij}=\mathbf 1[G_{ij}\ne 0].
\]

This prevents zero-coupling and zero-available-budget configurations from retaining sampled-but-nonexistent edges. The implementation asserts exact support equality between adjacency and the off-diagonal component of the realized operator.

## P0-2: learner/oracle boundary

The learner-facing generate_episode() returns ObservableEpisode, whose fields are limited to observations, intervention mask, and intervention values. It does not expose seed, latent states, adjacency, or transition coefficients. Evaluator-only code must explicitly call generate_oracle_episode() and keep the resulting OracleEpisode outside the learner process/interface.

This is an API boundary and field audit, not a security sandbox: a production evaluation must still isolate evaluator and learner processes and avoid passing seeds or oracle objects through shared channels.

## P0-3: contraction contract

self_damping is restricted to [0, 0.90]. The off-diagonal matrix is scaled so that:

\[
\|A\|_2\le 0.90 < 1.
\]

The contract is deliberately stated as <= 0.90, not < 0.90, because the valid edge case self_damping=0.90 with zero couplings has norm exactly 0.90. This still gives a strict contraction relative to 1. Tests cover zero coupling, maximum damping, large raw coupling, and multiple dimensions.

## P1 corrections

- Reject NaN/Inf noise and coupling scales.
- Require integer node/time indices; reject float indices before array access.
- Reject intervention start/stop values when no intervention node is configured.
- Extend the Oracle predictor with destination-aligned intervention masks/values, so hard-clamped transitions are predicted correctly.
- Set default burn-in to 66 for the conservative 0.90 contraction bound at a 1e-3 transient tolerance, and expose recommended_burn_in(rho, tolerance) for explicit configuration. A user-specified shorter burn-in remains legal but is not a stationarity guarantee.
- Update this note to the actual test count and use one consistent contraction bound.

## Tests

python -m pytest -q tests/rcd/test_rcd_dynamics.py on the R2 test-layout working tree:

27 passed in 0.08s

The 27 targeted RCD tests cover reproducibility, shape/finite outputs, hard intervention indexing, RNG stream isolation, invalid inputs, graph support equality, contraction bounds across extreme configurations, learner-facing field restrictions, intervention-aware Oracle prediction, and burn-in recommendations.

This is a local targeted run in the current Python environment, not a full-repository test run. The review identified a module-name collision between the former tests/test_dynamics.py and the pre-existing tests/unit/test_dynamics.py; the R2 branch relocates the RCD suite to tests/rcd/test_rcd_dynamics.py and removes the colliding path. The full repository test suite and CI have not yet been run in a complete checkout, so no full-repository pass is claimed. This R2 test-layout change has not yet been independently reproduced on another machine or by DeepSeek. The original 14-test branch is preserved unchanged.

## R2 test-layout correction

The RCD test module now lives at `tests/rcd/test_rcd_dynamics.py`, avoiding the existing `tests/unit/test_dynamics.py` basename collision. One additional test verifies that changing the process-noise stream leaves the generated adjacency and coefficients unchanged while changing the latent trajectory. Targeted result: `27 passed in 0.08s`. A complete-repository `python -m pytest -q` result remains pending and is a hard gate before M0 acceptance.

## Still not complete

This patch does not implement the full C1 control suite or acceptance protocol. Still required before M0/C1 acceptance:

1. zero-coupling ablation as an end-to-end task control;
2. non-ancestor intervention negative control and ancestor-path positive control;
3. history/future time-mismatch negative control;
4. mechanism/parameter/intervention-combination split manifest with leakage checks;
5. explicit RNG-stream manifest and statistical independence diagnostics;
6. separate learner process test proving no seed/oracle channel is available;
7. strong baseline adapters and equal-information/equal-compute budget ledger.

No claim of M0 pass is made until these controls and their raw outputs are independently reviewed.
