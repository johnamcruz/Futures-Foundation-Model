# FFM Machine-Learning Development Process

This is the mandatory development process for Futures Foundation Model work
(`ML-RIGOR-v1`). It
adapts the research-to-live rigor in Stefan Jansen's *Machine Learning for
Trading, Third Edition* to FFM's role: producing trustworthy,
strategy-agnostic market representations for downstream projects.

`MUST` and `MUST NOT` define requirements. `SHOULD` defines the expected
default. A deviation from a `SHOULD` or any temporary waiver of a `MUST`
requires the documented exception defined in `AGENTS.md`.

The process is deliberately agile and mandatory:

```text
contract -> integrity preflight -> smallest baseline -> smoke ->
chronological validation -> diagnose one gap -> change one component -> repeat
```

Every project MUST follow this loop. Rigor MUST protect it, not turn it into a
slow waterfall. Optional hardening, broad refactors, and speculative
architecture work MUST remain in the backlog until the MVP reaches promotion.
Only a blocker or a source-data, causality, label, split, or artifact-identity
failure may interrupt the active MVP path.

## 1. Ownership and evidence boundary

FFM owns:

- source-bar authentication and continuous-futures construction;
- causal OHLCV windows and strategy-agnostic objectives;
- reusable encoder and decoder checkpoints;
- representation, temporal-transfer, and control evidence;
- a versioned handoff contract for downstream consumers.

FFM does not own entry, exit, stop, target, sizing, portfolio, or brokerage
decisions. A downstream strategy can show that a representation is useful, but
its economic result does not convert private strategy logic into an FFM
objective.

Every experiment must identify its evidence boundary before compute:

| Contract field | Required declaration |
|---|---|
| Hypothesis | One falsifiable claim about what the representation should learn |
| Universe | Exact tickers, timeframes, sessions, and date range |
| Observation time | When every input bar becomes available |
| Objective | Exact corruption, prediction, or contrastive target and horizon |
| Split policy | Train/validation/test chronology, purge/reserve, sealed holdout |
| Incumbent | Exact parent checkpoint and SHA-256 |
| Controls | Matched REAL, time-SHUFFLE, RANDOM, or objective-specific ablations |
| Evidence | Primary and secondary metrics, per-stream and worst-stream views |
| Decision | Predeclared promote, revise, or stop rule |

Changing a contract field creates a new experiment. Do not rewrite the rule
after seeing test or holdout results.

## 2. Source data and continuous-contract gate

The repository's authenticated bar corpus is the data source of truth. Before
training or cache generation:

1. Verify every expected ticker/timeframe stream and integrity manifest exists.
2. Verify schema, timezone, timestamp ordering, uniqueness, finite OHLCV, valid
   high/low relationships, positive volume policy, session coverage, and date
   bounds.
3. Verify contract selection is outright-only and deterministic.
4. Verify each roll transition once: old contract end, new contract start,
   adjustment, session boundary, and absence of duplicated or overlapping bars.
5. Record source-file hashes, manifest hashes, builder version/config, roll
   policy, and resulting stream bounds.

Missing session bars are not automatically corruption. Classify gaps against
the trading calendar and session policy. Never repair, interpolate, splice, or
deduplicate data silently.

Appending data is allowed only through the same authenticated continuous-build
path. The resulting corpus must be equivalent to a clean rebuild for the
overlapping period. If equivalence cannot be proven, rebuild rather than append.

## 3. Causal window and objective contract

For every example, record four times:

```text
lookback start -> final observable bar -> decision/reference time -> target end
```

The final observable bar must be closed. Repository timestamps represent bar
opens unless an artifact explicitly declares otherwise, so availability is
`timestamp + timeframe`.

Required invariants:

- input windows never use a bar unavailable at the reference time;
- targets begin only after the defined anchor;
- input and full target reserve stay inside one temporal split;
- related-series inputs use only bars closed by the primary reference time;
- normalization, clipping, imputation, vocabularies, and dimensionality
  reduction are fitted on training data only;
- same-bar ambiguity, missingness, and invalid-row behavior are deterministic
  and tested;
- overlapping targets report concurrency or effective sample size when it
  affects inference.

Self-supervision does not excuse leakage. A target derived from a future candle
is still future information and must obey the same split and availability
rules.

FFM objectives must remain strategy-agnostic. Prefer raw-bar tasks that teach
local structure, temporal geometry, forward dynamics, regime, volatility,
cross-series context, or other reusable market state. Trading outcomes belong
in downstream repositories.

## 4. Cache identity and reuse

A cache is an immutable derived artifact, not anonymous temporary storage. Its
identity must include:

- source-data provenance hash;
- ticker/timeframe universe and date bounds;
- channel order, window length, stride, and target reserve;
- objective/label implementation and parameters;
- split and holdout policy;
- parent-checkpoint hash for embedding caches;
- normalization/preprocessing identity;
- relevant code and configuration version.

Reuse only on an exact identity match. Fail closed on partial files,
non-finite values, mismatched row keys, unknown provenance, or a cache that
crosses the holdout. Performance optimization begins only after a reference
implementation and the optimized path have exact causal-label parity.

## 5. Minimum viable experiment loop

Use the least expensive run that can invalidate the hypothesis:

1. **Unit proof** — test timestamps, boundary rows, target construction,
   deterministic controls, and artifact identity with synthetic examples.
2. **Data preflight** — seal the exact corpus and holdout.
3. **Smoke** — one small real-data slice proves the production path can load,
   train, validate, save, resume, and report.
4. **Baseline** — run the simplest credible incumbent under the frozen contract.
5. **Candidate** — change one component and rerun the matched experiment.
6. **Temporal validation** — use rolling/expanding walk-forward evidence.
7. **Promotion** — promote only if the predeclared rule passes.

Training duration, architecture, objective, stream sampler, and context are
experimental variables. Do not alter several together and attribute the result
to one of them.

The default 9-ticker x 4-timeframe corpus tests whether a representation
transfers. `bar_proportional` preserves natural exposure; `uniform_stream` is a
declared intervention for equal stream exposure. A sampler change requires a
new artifact identity and matched validation.

## 6. Training and selection

- Select epochs, learning rate, regularization, LoRA settings, and other
  hyperparameters with training/validation data only.
- Fit every transform independently inside each temporal fold.
- Save the best validation checkpoint atomically and support exact resume.
- Log epoch-level train and validation losses, learning rate, selected-best
  marker, representation dispersion, task diagnostics, and elapsed exposure.
- Use early stopping as a selection mechanism, not proof of generalization.
- Compare REAL and controls with matched seeds, samples per epoch, batches,
  optimizer, and compute budget.
- Record the full search set. Exploratory Optuna or architecture trials are
  discovery; a fresh chronological evaluation is confirmation.
- Prefer effect size and stability over a single best score.

Continually merged or staged fine-tuning can forget earlier capabilities. After
each stage, rerun the same retention atlas used on its parent. A new objective
must improve its intended capability without unacceptable regression in
previously promoted capabilities.

Temporary SSL projection heads, decoders, classifiers, or other auxiliary
modules MAY be used as optimization scaffolding, but an encoder MUST NOT depend
on them downstream. Best-checkpoint selection and promotion MUST include
matched validation on the saved native encoder representation with every
temporary module absent. A run MUST fail closed when an auxiliary head improves
but the native checkpoint does not. After successful finalization, auxiliary
modules, optimizer state, and resumable trainer state MUST be discarded; failed
or interrupted runs MAY retain trainer state only for exact resume.

## 7. Evaluation and checkpoint promotion

Use three distinct metric layers:

1. **Objective diagnostics** — reconstruction/forecast loss, skill over a
   causal baseline, correlation, balanced accuracy, or objective-specific
   metrics.
2. **Representation evidence** — frozen linear/shallow probes, control lift,
   retention, per-stream transfer, calibration where probabilities are exposed.
3. **Downstream evidence** — maintained in the consuming strategy or execution
   repository; never substituted for FFM representation evidence.

Required FFM reporting:

- chronological fold results rather than a pooled random split;
- sample counts and base rates;
- REAL versus matched time-SHUFFLE and RANDOM/ablation controls;
- ticker/timeframe metrics, median stream, and worst stream;
- fold stability and known regime failures;
- parent-versus-child retention deltas;
- uncertainty or calibration diagnostics for published probabilities;
- all searched configurations and the selection rule.

A pooled improvement cannot hide failed transfer. Promotion must satisfy the
declared minimum across required streams or explicitly narrow the artifact's
supported universe.

The final holdout is sealed during iteration. Nested walk-forward is required
when hyperparameters or operating points are tuned repeatedly: inner periods
select; outer periods measure. The sealed holdout is opened once only after the
entire pipeline and handoff contract are frozen. A failed holdout is evidence
to rescope and begin a new research cycle, not permission to tune against it.

## 8. Artifact and handoff contract

Promote a bundle, not a lone `.pt` file:

- encoder or decoder artifact and SHA-256;
- parent checkpoint and ordered lineage;
- source-data provenance;
- full training configuration and random seeds;
- temporal split and holdout declarations;
- objective and retention reports;
- input tensor schema: dtype, shape, OHLCV channel order, lookback, scaling;
- timestamp/bar-close availability semantics;
- output names, shape, range, calibration, and version;
- supported tickers/timeframes and known limitations;
- package/version compatibility and a deterministic inference fixture.

Downstream consumers must verify this identity before loading.
Consumers must not silently reinterpret normalization, output meaning, time
alignment, or channel order. Any incompatible change creates a new contract
version.

## 9. Production monitoring and feedback

FFM monitors the representation contract; downstream repositories monitor
strategy and execution behavior. At minimum, log:

- artifact and data-lineage identity;
- input freshness, missingness, schema, and distribution drift;
- embedding/output distribution and calibration drift;
- per-stream coverage and inference latency;
- divergence between batch and streaming inference;
- downstream feedback linked to the exact FFM version.

Retraining is triggered by a declared schedule or evidence threshold, not by one
bad day. A retrain repeats the same data gate, causal contract, temporal
validation, controls, and promotion decision. Never overwrite the incumbent
until the candidate passes.

## 10. Process gaps this policy closes

The repository already has strong causal controls, a declared pre-2026 clean
SSL boundary, provenance reports, per-stream Probe Atlas metrics, and distinct
checkpoint lineage. A declared boundary is not automatically a sealed
confirmation set: any period inspected to choose an objective, architecture,
threshold, or gate is development evidence for that research family. The
largest remaining process risks are:

1. **Research contracts are distributed across scripts and conversation.**
   Add a versioned experiment manifest before each material run.
2. **Exploration and confirmation can blur.** Record every attempted
   configuration and require a fresh outer temporal evaluation after selection.
3. **Cache identity is implemented unevenly across older paths.** Apply the
   exact cache contract above to every derived dataset and embedding.
4. **Continuous-data equivalence needs one canonical acceptance report.**
   Rebuild-versus-append parity, roll audits, calendar-aware gaps, and hashes
   should be emitted together.
5. **Probabilistic outputs need a uniform calibration contract.** Report
   reliability, calibration method, fit period, and per-stream degradation.
6. **Downstream handoff checks are not yet uniformly enforced.** Every consumer
   should fail closed on incompatible artifact, schema, or timestamp semantics.
7. **Search cost is not always visible.** Persist the complete trial family so
   attractive winners are interpreted in light of all attempted variants.
8. **Monitoring is less mature than training.** Define representation drift,
   inference parity, and retraining thresholds before declaring an artifact
   production-ready.

These gaps do not block every smoke run. They become mandatory at the stage
where they can invalidate evidence: data and causality before training, search
accounting before model selection, and handoff/monitoring before production.

## 11. Required run record

Every meaningful run must leave a durable Markdown summary plus structured
JSON/CSV containing:

- hypothesis and frozen contract;
- code revision and environment;
- input, cache, parent, and output hashes;
- exact command/configuration;
- training and validation history;
- controls and per-stream temporal results;
- deviations, failures, and known limitations;
- decision: `PROCEED`, `REVISE`, or `STOP`;
- one next experiment, if any.

The record is part of the artifact. If a future contributor cannot reproduce
why a checkpoint was promoted, the checkpoint is not production-ready.

## 12. Exceptions and process changes

This process is normative. A rule may be waived only through a written
exception created before the affected evidence is generated. The exception
must identify the rule, scope, reason, approver, expiration, risk, and recovery
plan. It must travel with the run record.

No exception may:

- legalize future or cross-split information;
- accept unknown or unauthenticated data/cache/checkpoint lineage;
- relabel inspected development data as a sealed holdout;
- change a reported result's gate after the result is observed; or
- silently alter a public artifact or inference contract.

Changing this process requires a version increment and a short migration note.
