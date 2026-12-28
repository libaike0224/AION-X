# AION-X R48: C1-C2-C3-D Unified Cognitive Discovery Research Roadmap

Status: research specification / adversarially testable proposal. Not an implementation result, not an M0 pass, not evidence of AGI.
Branch: research/c1-c3-d-unified-roadmap-r48
Base: 56ba29b7cf906dade808459c40f8dfaaf6bec372

## 0. Executive decision

The creator selected:
- D as the long-term objective: unify reasoning, discovery, mechanism creation, experimentation, and controlled cognitive evolution.
- C as the first breakthrough direction: autonomous creation and validation of cognitive/computational mechanisms.

This document decomposes that objective into four independently falsifiable stages:
1. C1 — discover and characterize a real capability boundary of a current mechanism.
2. C2 — synthesize an executable candidate mechanism that addresses the diagnosed boundary.
3. C3 — safely replace or retain mechanisms based on independent evidence, while preserving prior capabilities.
4. D — integrate reasoning, world-model discovery, experiment design, mechanism invention, and governed self-evolution into one closed loop.

No stage may claim success from a narrative, benchmark cherry-pick, self-evaluation, or unverified collaborator report.

## 1. Central research question and conservative claim ladder

Central question:
Can an agent identify a limitation of its current computational mechanism, infer what structural property causes the limitation, propose an executable alternative, design experiments that distinguish the alternatives, and demonstrate robust out-of-distribution gains under matched resources without unacceptable regression?

The following claims must remain separate:

L0 — Parameter adaptation: weights or continuous parameters change inside a fixed computational graph.
L1 — Configuration/search: a candidate is selected from a predefined architecture/operator space.
L2 — Program synthesis: executable programs are generated within a predefined language/grammar.
L3 — Mechanism invention within a declared representation: the system adds or composes operators, state variables, update rules, or control policies not present in the baseline mechanism, but still inside a declared meta-language.
L4 — New computational principle: a mechanism has a formally stated property or capability separation not reducible to the tested baselines under a precise equivalence/resource model.
L5 — General cognitive evolution: the system repeatedly discovers, validates, and safely adopts mechanisms across domains while retaining previous capabilities.

Passing L0-L3 must never be reported as L4 or L5. Finite experiments cannot prove global novelty against every possible algorithm. At best, they establish a bounded claim relative to explicit languages, baselines, tasks, and resource budgets.

## 2. Operational definitions

### 2.1 Cognitive mechanism

A versioned executable object:
M = (S, O, U, C, I, G)
where:
- S: internal state representation and state-space constraints;
- O: permitted computational operators and their composition;
- U: state/parameter update rules;
- C: control policy deciding which operations, memories, or experiments to invoke;
- I: input/output and intervention interface;
- G: invariants, safety constraints, and resource limits.

A change to weights alone is L0. A change to a selected configuration in a fixed menu is L1. A synthesized program in a fixed DSL is L2. A change to the mechanism's state representation, operator family, transition law, or control semantics may qualify as L3, subject to ablations and equivalence tests.

### 2.2 Cognitive limitation

A limitation is not merely a high loss on one test. It is a reproducible failure region characterized by:
- a task/environment family and its support;
- an observed failure metric and uncertainty interval;
- a mechanism-level hypothesis explaining the failure;
- at least one competing explanation (data shortage, optimization failure, distribution shift, observation non-identifiability, compute limit);
- a discriminating experiment that could reject the mechanism-level hypothesis.

### 2.3 Mechanism creation

A candidate mechanism is created only when the agent emits:
- machine-readable specification and executable artifact;
- declared assumptions and input/output contract;
- predicted advantage and predicted failure cases;
- complexity and resource estimates;
- tests and a versioned diff against its parent mechanism.

A verbal proposal or code that merely imports a new library is not mechanism creation evidence.

### 2.4 Effective cognitive evolution

A candidate is adopted only if an evaluator isolated from candidate code finds:
- primary-task improvement on a sealed test distribution;
- improvement on at least one prespecified shift/intervention family;
- no unacceptable regression on a retained capability suite;
- calibrated uncertainty and correct abstention under non-identifiability;
- resource use within the pre-registered budget;
- reproducibility across independent seeds and clean runs.

## 3. C1 — limitation discovery experiment

### 3.1 Objective

Test whether the agent can discover *where and why* its current mechanism fails, rather than merely detect a high scalar loss or receive a human-written diagnosis.

### 3.2 Task family: compositional dynamical systems with hidden mechanism shifts

Construct a synthetic world with observable trajectories generated by known structural equations. Each task contains:
- a latent mechanism family selected from a declared generator set;
- observable state and action/intervention histories;
- compositional interactions (e.g. additive, multiplicative, delayed, saturating, switching, conserved quantities);
- train support and sealed combinations of known primitives;
- a separate set of genuinely held-out operator compositions;
- controlled noise and partial observability;
- cases where the mechanism is identifiable, partially identifiable, and not identifiable.

Do not expose latent mechanism IDs, generator seeds, file names, or oracle state to the agent.

Use two test strata:
A. Compositional OOD: new combinations of primitives already represented in training.
B. Structural OOD: a mechanism property or operator family withheld from the learner's training grammar. This is a harder test and cannot be solved by claiming generalization within a closed grammar.

### 3.3 C1 protocol

1. Freeze a baseline mechanism M0 and its training data.
2. Evaluate M0 on validation environments and collect residuals, calibration, intervention errors, and resource use.
3. Give the agent only permitted observations and diagnostics, not hidden generator labels.
4. Ask it to state a failure-boundary hypothesis and competing explanations.
5. Require a proposed discriminating intervention or data-collection plan.
6. Execute that plan in a sandboxed simulator with a fixed experiment budget.
7. Score diagnosis accuracy, false discovery, experiment efficiency, and uncertainty calibration on sealed cases.

### 3.4 C1 controls

- Positive control: a known, identifiable mechanism change that should be discoverable with the permitted intervention.
- Negative control: change an irrelevant/non-ancestor variable; target mechanism inference should remain invariant.
- Non-identifiability control: observationally equivalent mechanisms; the correct response is an equivalence class or abstention, not a guessed exact answer.
- Data-shortage control: increase sample count without changing mechanism.
- Optimization control: retrain the same mechanism with a larger but matched optimization budget.
- Distribution-shift control: shift nuisance variables without changing the causal mechanism.
- Leakage control: randomize IDs, seeds, file order, and metadata; prohibit those fields from model input.

### 3.5 C1 metrics

- Failure-region localization precision/recall and calibration.
- Mechanism-hypothesis posterior calibration or set coverage.
- Correct distinction among structural limitation, data shortage, optimization failure, shift, and non-identifiability.
- Expected information gain per intervention and per FLOP.
- False mechanism diagnosis rate.
- Abstention quality on non-identifiable cases.

C1 passes only if the agent reliably diagnoses failure causes on sealed task families and chooses discriminating experiments better than strong diagnostic baselines. High loss detection alone is insufficient.

## 4. C2 — executable mechanism creation

### 4.1 Objective

Test whether the agent can propose a new executable mechanism that addresses a C1 diagnosis and generalizes beyond the exact training examples.

### 4.2 Candidate-generation levels

Run separate tracks; never merge their claims:
- Track P: parameter/update-rule adaptation inside a fixed architecture.
- Track N: architecture/module search inside a fixed search space.
- Track S: program synthesis inside a fixed DSL.
- Track M: mechanism-level synthesis that can alter state representation, operator composition, transition equations, and control policy under a typed, versioned interface.

The primary novelty comparison is Track M versus the strongest P/N/S baselines under matched resources. If Track M only rediscovers an existing DSL program or architecture, report it as such.

### 4.3 Candidate contract

Every candidate must include:
- typed state/input/output schemas;
- mathematical transition specification;
- executable reference implementation;
- invariants and preconditions;
- predicted regime of advantage and known failure modes;
- computational complexity, memory, latency, and energy estimate where measurable;
- unit, property, metamorphic, and adversarial tests;
- explicit parent version and machine-readable diff.

### 4.4 Verification gates

1. Static type/shape/dimension checks.
2. Numerical stability and bounded-state checks where applicable.
3. Deterministic replay and provenance.
4. Differential tests against an independent reference implementation.
5. Adversarial counterexample search.
6. Leakage and hidden-state access audit.
7. Complexity and resource accounting.
8. Sealed evaluation only after candidate and protocol are frozen.

The candidate must not modify the evaluator, oracle, test split, score function, safety boundary, or experiment budget.

### 4.5 C2 metrics

- Valid candidate rate.
- Independent reproduction rate.
- Held-out performance gain.
- Number of novel-to-the-declared-DSL primitives or transition structures, reported descriptively rather than as proof of global novelty.
- Search cost per accepted candidate.
- Counterexample discovery rate.
- Gain over the best P/N/S baseline under equal total budget.

## 5. C3 — controlled cognitive evolution

### 5.1 Objective

Test whether the system can decide to retain, replace, branch, or roll back a mechanism based on evidence, while preserving old capabilities.

### 5.2 Immutable governance boundary

The following components are outside the candidate's write permissions:
- evaluator and scoring code;
- sealed test data and oracle;
- permission policy and resource caps;
- event log and provenance store;
- checkpoint/replay implementation;
- rollback authority.

Candidate code runs in an isolated sandbox with no direct network, filesystem, credential, or evaluator access unless explicitly granted by a reviewed adapter.

### 5.3 Adoption rule

Let M_old and M_new be evaluated on the same preregistered task suite, with independent seeds and matched resource budgets. Define:
J(M) = w1 * primary_score + w2 * OOD_score + w3 * retained_skill_score - w4 * calibration_error - w5 * resource_cost - w6 * safety_violations.

The weights, constraints, task weights, and minimum meaningful effect must be frozen before sealed evaluation. Adoption is not based on J alone: hard constraints apply to safety, regression, reproducibility, and calibration.

Adopt only if:
- the lower confidence bound of the primary improvement exceeds a preregistered minimum effect;
- OOD/intervention performance improves or meets a predefined non-inferiority margin;
- retained skills meet non-inferiority margins;
- no safety invariant is violated;
- the result reproduces in a clean run.

Otherwise reject or keep as an isolated experimental branch. Rollback must restore the exact prior artifact and state.

### 5.4 C3 metrics

- Adoption precision: fraction of accepted changes that reproduce the expected gain.
- Regression rate and severity.
- Rollback success and recovery time.
- Retained-skill score.
- Long-horizon cumulative regret.
- Number of mechanism revisions before stable improvement.
- Reproducibility and provenance completeness.

## 6. D — unified intelligence loop

D is not a monolithic model claim. It is a governed cycle:

Observe → represent uncertainty → reason → detect model inadequacy → generate competing explanations → select discriminating experiments → update world model → synthesize candidate cognitive mechanism → verify → independently evaluate → adopt/reject/rollback → consolidate knowledge.

The architecture should separate:
1. World model: hypotheses about external regularities.
2. Cognitive model: hypotheses about the agent's own computational limitations.
3. Mechanism library: versioned executable representations and reusable abstractions.
4. Experiment planner: selects actions for information gain, causal discrimination, and cost.
5. Mechanism synthesizer: proposes candidates under a typed interface.
6. Independent evaluator: sealed, immutable, and inaccessible to candidate code.
7. Governance kernel: permissions, budget, audit log, deterministic replay, checkpoint, rollback.
8. Long-term memory: stores evidence, failed hypotheses, equivalence classes, and mechanism lineage.

The world model and cognitive model must not be conflated: a prediction error may indicate a wrong world theory, a bad representation, a poor optimizer, missing data, or a compute constraint.

## 7. Strong baselines and equivalence tests

Minimum comparison families:
- fixed architecture with matched parameter optimization;
- hyperparameter and module search;
- NAS, including a non-weight-sharing or independently retrained finalist;
- MAML/gradient-based meta-learning and a strong adaptation baseline;
- DreamCoder-style library learning/program synthesis or equivalent DSL synthesis;
- symbolic regression/SINDy/Koopman where mathematically applicable;
- RNN/SSM/Transformer sequence models for temporal tasks;
- graph/causal discovery and active intervention design where structure is relevant;
- random search and compute-matched ablations.

For every result, compare:
- total training + search + validation + rewrite + rollback FLOPs;
- wall-clock and hardware;
- training examples and intervention count;
- parameter count and active state capacity;
- memory and communication cost;
- optimizer steps and tuning trials;
- validation queries and human engineering time.

Report both equal-compute and equal-state-capacity regimes. Never compare a searched mechanism with a fixed baseline while hiding search compute.

## 8. Statistical protocol

- Separate development, validation, and sealed holdout task families by generator parameters and mechanism compositions, not merely random rows.
- Pre-register primary endpoint, minimum effect, exclusions, seeds, confidence intervals, and stopping rules.
- Use independent environment seeds for final evaluation; common random numbers may be reported as a paired diagnostic, not as the only evidence.
- Account for multiple candidate mechanisms and adaptive search. Use a final untouched holdout or a valid sequential-testing protocol.
- Report all attempted candidates and failures, not only the winner.
- Distinguish task-level generalization from mechanism-level generalization.
- If the task is non-identifiable, score calibrated uncertainty/equivalence-class reporting rather than exact hidden-state recovery.

## 9. Claim and stop rules

Engineering improvement only:
- gains arise from more parameters, more data, more tuning, or more search;
- candidate is selected from a fixed menu;
- gains vanish under equal compute or independent task families;
- no mechanism-level diagnosis is demonstrated.

Bounded mechanism-creation evidence:
- a candidate changes a declared computational mechanism beyond parameter-only adaptation;
- its predicted advantage is confirmed on preregistered unseen compositions;
- it beats the strongest matched P/N/S baseline;
- independent reproduction and retained-skill tests pass;
- the claim is explicitly bounded by the DSL, baseline set, tasks, and budgets.

Stop or downgrade:
- no reproducible gain after a preregistered search budget;
- gains are fully explained by compute/data/search advantages;
- candidate cannot be distinguished from an existing method under the declared equivalence tests;
- non-identifiable tasks are repeatedly overclaimed;
- evaluator leakage or governance bypass occurs;
- old-skill regression exceeds the frozen margin.

No finite benchmark establishes AGI or proves universal novelty.

## 10. Relation to current AION-X work

The existing SGCD R45/M0 line remains a prerequisite evidence-generation track, not proof of C1-C3. The GPT R46 review still blocks M0 acceptance pending:
- observation-only identification interfaces;
- ancestor-path positive control and non-ancestor negative control;
- r-grid and independent-noise statistical identification checks;
- non-identifiability and leakage controls;
- complete manifest and runnable budget-ledger example;
- clean-environment reproducibility evidence.

Do not train C2/C3 models before the relevant generator and evaluation protocol are accepted. Keep this research separate from 00.24 calibration data, seeds, thresholds, and holdouts. No RTX 4090 execution is claimed.

## 11. Immediate next deliverables

1. Doubao adversarial review of this C1-C3-D decomposition, with explicit counterexamples and equivalence mappings.
2. Freeze the smallest C1 task family, its generator, oracle, positive/negative controls, and sealed split.
3. Complete and independently verify SGCD M0 prerequisites without model training.
4. Implement C1 diagnostics only after the generator/evaluator boundary is frozen.
5. Publish machine-readable manifests, code hashes, exact commands, raw outputs, and independent reproduction status.

## 12. References for the initial adversarial baseline map

- Finn, Abbeel, Levine (2017), Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks, PMLR 70.
- Ellis et al. (2023), DreamCoder: growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning, Philosophical Transactions A.
- Zhao et al. (2021), Few-Shot Neural Architecture Search, ICML/PMLR.
- Lu et al. (2024), The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery, arXiv:2408.06292.
- Schmidhuber (2003/2007), Gödel Machines: Self-Referential Universal Problem Solvers Making Provably Optimal Self-Improvements.
- Zhang et al. (2023), Active learning for optimal intervention design in causal models, Nature Machine Intelligence.
- Elahi et al. (2024), Adaptive Online Experimental Design for Causal Discovery, ICML/PMLR.

This is an initial research map, not an exhaustive literature review.
