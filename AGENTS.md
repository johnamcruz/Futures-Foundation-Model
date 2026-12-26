# FFM Engineering Contract

This repository owns the public, strategy-agnostic foundation layer for futures
bars. All human and AI contributors must follow
[`docs/ML_DEVELOPMENT_PROCESS.md`](docs/ML_DEVELOPMENT_PROCESS.md).

## Scope boundary

FFM may contain:

- source-data ingestion and continuous-contract construction;
- causal OHLCV windows and strategy-agnostic self-supervised objectives;
- reusable encoders, generic market-context probes, and public decoders;
- walk-forward representation checks, controls, checkpoint promotion, and
  inference contracts.

FFM must not contain private entry rules, stop or target logic, position sizing,
portfolio rules, proprietary strategy labels, or live brokerage behavior.

## Self-supervised only

FFM builds reusable foundation checkpoints. Every training target, grouping and loss weight is computed from the market data
itself. This applies to every coding agent and assistant, on any tool, and to every person.

**Allowed**

- Masked or block reconstruction.
- Forecasting a series' own future (prices, volume or any other raw channel).
- Consistency and contrastive objectives whose positives are augmentations of the same window.
- Contrastive or auxiliary objectives whose groups are states computed by a causal statistic of the window itself, with every
  threshold fitted on the training period only. The efficiency and range-dynamics stages are the reference examples.

**Not allowed, in training or in checkpoint selection**

- Entries, exits, stops, targets, trade outcomes or profit.
- A strategy's setups or rules, or hand-marked labels.
- Choosing a checkpoint, an epoch or a setting by how a strategy performs.

A quick test: could the target be computed by someone who has the bars and raw streams but has never heard of any strategy?
If yes, it is self-supervised here. If it needs to know what a trade did, it belongs downstream, in the strategy repositories.

Before adding or changing a training stage, read [`docs/SSL_STAGES.md`](docs/SSL_STAGES.md) and start from the nearest
existing stage; do not invent a new training layout. Replace a checkpoint only for a general gap that any downstream model
would benefit from, shown first by a small downstream experiment; keep the old checkpoint and give the new one its own adapter
name, contract and output folder. `CLAUDE.md` carries the same rule.

## Required working style

1. Contributors MUST start with the smallest end-to-end experiment that can falsify the stated
   hypothesis: preflight, smoke, temporal validation, then promotion.
2. Contributors MUST preserve that fast MVP path. They MUST NOT interrupt it
   for optional hardening, refactors, or adjacent experiments. Those items MUST
   wait in the backlog until promotion. Stop only for a blocker or a source-data,
   causality, label, split, or artifact-identity violation.
3. Before compute, contributors MUST freeze the data universe, decision-time observation contract,
   objective and horizon, split policy, controls, metrics, and promotion rule.
4. Contributors SHOULD change one causal component at a time. They MUST compare it with the incumbent under
   identical data, exposure, seeds, controls, and evaluation periods.
5. Contributors MUST treat training fit as a diagnostic, never as promotion
   evidence. Promotion MUST require chronological out-of-sample transfer, matched controls, and
   per-stream results.
6. Contributors MUST save every meaningful result in machine-readable reports and durable
   Markdown. A result that cannot be traced to exact data and parent artifacts
   is not reusable evidence.

## Non-negotiable integrity gates

- Raw source bars and their manifests are the source of truth.
- Continuous streams must pass timestamp, session, contract-switch, OHLCV,
  duplicate, overlap, and provenance checks before training.
- Every input and target must be observable inside its temporal split; no target
  reserve may cross a validation, test, or sealed-holdout boundary.
- Fitted transforms use training data only and are refit per fold.
- Caches are reusable only when their source hashes, window/target definition,
  split boundary, checkpoint hash, and code/config identity match.
- The sealed holdout is not an iteration surface. Use it only after the entire
  selection and promotion procedure is frozen.
- Do not promote pooled averages that hide weak ticker/timeframe transfer.
- Do not silently change tensor shape, channel order, normalization, timestamp
  semantics, or checkpoint format at a downstream handoff.

## Definition of done

An FFM artifact is done only when its tests pass and it ships with its encoder or
decoder artifact, configuration, source-data provenance, parent hash, validation
report, per-stream metrics, controls, and documented consumer contract.

## Exceptions

These rules are mandatory. `MUST` and `MUST NOT` are requirements. `SHOULD`
identifies the expected default; deviating from it requires a documented
exception. An exception MUST be written into the experiment record before the
affected run, identify the exact rule and reason, bound the affected data and
artifacts, state the evidence risk, name the approver, and define its expiry or
removal condition. An undocumented exception is a process failure. An exception
cannot authorize leakage, uncertain data lineage, or use of a previously
inspected period as a sealed holdout.
