# Chronos-2 order-flow cause SSL (`chronos2_flow_cause`)

Status: research stage, not promoted. Design of record: `ffm-study/DESIGN-OPTIONS.md` v2.1 plus its
v2.2 decisions (after DESIGN-REVIEW-1 and -2). The frozen contracts are data:
`configs/flow_cause/chronos2_flow_cause_stage_{a_v1,c_v1,b_v0}.json`. This document is force-added
(`docs/` is gitignored; precedent: `docs/chronos2_forecast_direction_ssl.md`,
`docs/related_series_fusion.md`).

## Question

How much does NQ order flow, with its size, explain the price action the frozen Mask checkpoint
(`de8dc18e`) encodes, beyond linear impact? Claims say "explains", never "causes".

- Stage A (masked cross-modal): hide the last 5 minutes of price from the price side and recover
  them from the same minutes' raw flow, beyond LIN and SCALAR.
- Stage C (temporal): the past hour's flow history explains the later response along or against
  the built-up pressure (d_h) and its magnitude (m_h) at 5, 15 and 30 minutes.
- Stage B (contrastive): design pending; refused by the orchestrator until redesigned.

Self-supervised only: every target, input, loss weight and selection criterion comes from the
data (masked/later price, flow, the frozen embedding). The owner's quadrant and build-up grids are
evaluation reports written after each fold's decision and gate nothing.

## Exception record (AGENTS.md "Exceptions"; written before any run)

| Field | Value |
|---|---|
| Rules | README rule 1 ("OHLCV is the model input", `README.md:34-35,246`); CLAUDE.md "no engineered indicators" for one fitted-normal channel |
| Scope | Research branch `research/orderflow-cause-effect`; NQ only; an optional, versioned order-flow stream feeding a separate flow encoder. The promoted 5-channel OHLCV contract and the incumbent adapter are unchanged (retention: adapter sha256 `a5d31166...` and a CPU fixture embedding within 1e-5, checked in every preflight) |
| Fitted-normal channel | `N_slot`: per-fold train median volume per ET minute-of-day slot, a normalization context, not an indicator |
| Disclosure | Every L1 year 2021-2025 has been read before (including Review 1/2 samples of 2022-06 -> 2024-06). No block inside 2021-2025 is a sealed holdout; fold 3 (2025) is a one-shot confirmation. The parent trained on bars to 2025-07-14 and early-stopped on windows after it; fold 3 is reported split at 2025-07-14 |
| Evidence risk | Development folds are an iteration surface; all decisions are made on folds 0-2; fold 3 is looked at once per frozen contract (`fold3_ledger.json`) |
| Approver | The owner (directed the order-flow stream and "use all data", 2026-12-16) |
| Expiry | Removed when the stage is promoted (README rule 1 rewritten and AGENTS scope extended) or abandoned |

## Layout (repo conventions; adjusted from DESIGN §3.8)

- Library: `futures_foundation/finetune/classifiers/chronos2/flow_cause/` (a Chronos-2 subpackage,
  like the other Chronos-2 SSL code), not `futures_foundation/flow/`.
- Orchestrator: `futures_foundation/orchestration/flow_cause.py` and `flow_cause_cli.py` (a plain
  resumable state machine; the existing `orchestration/ssl.py` loop gates on report fields and an
  LLM reasoning adapter, which cannot express the bootstrap pass rules and would spend credits).
- CLI: `scripts/chronos/chronos2_ssl_flow_cause.py` (one script, commands `run`, `run-all`,
  `fold3`, `final`); there is no shell script, as the repo has none.
- Contracts and run inputs: `configs/flow_cause/` (contracts, retention reference, environment).
- Tests: `tests/test_chronos2_flow_cause_*.py` (torch tests gated by `CHRONOS_TORCH_TESTS=1`).
- Run outputs: `temp/chronos2_flow_cause/` (gitignored), or `--work-dir`.

## Implementation notes (deviations from DESIGN v2.1, recorded)

- F's temporal module is the Chronos-2 Small encoder (Mask adapter merged, frozen) with a new LoRA
  adapter `flow` (owner's LoRA directive), not a fresh 4-layer d=128 Transformer. The encoder is
  bidirectional, but it only ever receives flow minutes that closed by t.
- Per-minute context ladders are centred on each minute's own vwap (location-free); every arm
  receives the context minutes' vwap/high/low offsets from the anchor as shared price inputs (N1),
  so the information equals v2.1's anchor-centred ladders while F itself reads no price.
- The ladder has 67 bins (1-tick to +-16, 2-tick to +-32, 4-tick to +-64, two overflow bins).
- GEOM arm added (minor 2); no TAB arm (coordinator, N4); LIN carries `delta/N_slot` beside the raw
  delta and sigma in ticks, still linear; LIN trains to a held-out plateau and a non-converged LIN
  STOPs the fold.
- The smoke power estimate (fold-0 fit data, inner split, seed 0) is recorded with its SE rescaled
  to the fold-0 test size and never gates (v2.2 N2); INCONCLUSIVE comes from each fold's own SE.
- Stage C has its own smoke (step time and budget) because its encoder sees 12 windows per row.
- Effect -> cause tools built: flow-explained slope by move-size decile and occlusion (ladder,
  print sizes). Integrated gradients, reverse reconstruction and kNN retrieval are backlog (they
  gate nothing).
- S7 matched pairs compare FLOW with SCALAR (Review 2 minor 5) and do not apply the ladder-distance
  criterion; report-only.

## Running (unattended)

Environment: a Python 3.12 venv (pins in
`configs/flow_cause/environment.txt`), `HF_HOME` on the SSD holding the pinned base snapshot,
`HF_HUB_OFFLINE=1`.

```bash
cd <worktree>
export HF_HOME=<dir holding the pinned chronos-2-small snapshot> HF_HUB_OFFLINE=1
PY=<venv>/bin/python
ARGS=(--data-dir <FFM data dir with NQ_1min.csv and derived/NQ> --l1-parquet <nq_l2_parquet>)
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id flow-v1 "${ARGS[@]}"
# read stage_A/fold_0inner/*/report.json (readout flag, alpha) and state.json smoke_A/power_A, then:
nohup "$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run-all --run-id flow-v1 "${ARGS[@]}" \
  > temp/chronos2_flow_cause/flow-v1.out 2>&1 &
# after stage A (and C) reached their development outcomes, once:
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py fold3 --run-id flow-v1 "${ARGS[@]}"
# after fold 3 passed: stage A first, then stage C
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py final --stage A --run-id flow-v1 "${ARGS[@]}"
```

A fold-3 look that crashed on a code bug cannot resume after the code is fixed (the run id refuses
changed code, and the ledger refuses other run ids). The procedure: record the crash in the run
record, mark the ledger entry `"status": "voided"` by hand with the reason, and start a new run id;
voided entries stop blocking and are disclosed in every later `fold3_summary.json`. Void only a
look that crashed before any fold-3 metric was written.

A stage that ends in ERROR (a crash, not a predeclared gate) is not terminal: re-run the same
command to resume it; if it cannot finish, the owner decides whether fold 3 proceeds without it.

Re-running the same command resumes from the last finished unit. Exit codes: 0 PASS, 2 FAIL or
STOP, 3 INCONCLUSIVE, 4 refused, 1 error. Results: `temp/chronos2_flow_cause/runs/<run-id>/`
(`RUN_SUMMARY.md`, `stage_<X>/SUMMARY.md`, `stage_<X>/fold_<k>/{metrics,decision,report}.json`
and `REPORT.md`, `log.txt`).

## Checkpoints and the consumer contract (same FFM output as the Mask checkpoint)

Every dev-fold run of the candidate (stage A `FLOW`, stage C `FLOW-history`, each seed) and every
final all-data run writes a checkpoint in the Mask checkpoint's format
(`futures_foundation/finetune/classifiers/chronos2/flow_cause/artifact.py`):

```text
<run>/stage_<X>/fold_<k>/checkpoints/chronos2_flow_cause_<x>_f<k>_s<seed>/
  adapter_config.json, adapter_model.safetensors, README.md   byte copies of the Mask adapter (de8dc18e)
  flow/adapter_config.json, flow/adapter_model.safetensors    the new LoRA 'flow' (PEFT), on Mask-merged weights
  flow/modules.safetensors   LadderNet, MinuteEmbed, type embeddings, z projection (C: + temporal module)
  flow/heads.safetensors     temporary SSL heads (inspection only)
  flow/normalizer.json       the fold's (or final) fitted normalizer
  flow/tables.npz            price-embedding whitening (mu, W) (C: + price-input scales, pressure-size scale)
  flow/flow_config.json      inputs, shapes, channel order, normalization, timing, outputs
<run>/stage_<X>/fold_<k>/checkpoints/chronos2_flow_cause_<x>_f<k>_s<seed>.report.json
```

The report keeps the Mask report's fields (`schema` `ffm_chronos2_flow_cause_masked_v1` with `stage`
`flow_cause_masked`, or `ffm_chronos2_flow_cause_temporal_v1` with `flow_cause_temporal`, `status`, `checkpoint.{path,sha256}` = tree sha256 of
the directory, `parent` = the Mask checkpoint `de8dc18e`, `config.context_length` 256,
`config.timeframes`, `data_identity_sha256`, `best_val_loss`, `history`) and adds `base_revision`,
`promotion` ("candidate; not promoted") and a `flow` block (contract name and sha256, code sha256,
git commit, run id, fold window and sessions hash, source hashes, normalizer and whitening sha256,
readout check, z_f fixture hash, the fold decision). The directory and report are written
atomically, made read-only and never overwritten. Promotion into `checkpoints/` needs the owner.

Consumers:
- OHLCV path, unchanged: the directory's top-level adapter is the Mask adapter, so
  `_embed_worker.embed_window_chunks(checkpoint=<dir>)` (and ffm-strategies'
  `load_chronos2_encoder_spec` + its embedder) returns the Mask REG embedding, bit-identical
  (tested). ffm-strategies' stage-report allowlist must learn the new schema: one entry per stage in
  `strategies/pivot/foundation/encoder.py` `CHRONOS2_STAGE_SCHEMAS`
  (`"ffm_chronos2_flow_cause_masked_v1": "flow_cause_masked"`,
  `"ffm_chronos2_flow_cause_temporal_v1": "flow_cause_temporal"`); without them the loader refuses
  the report. Through this path the checkpoint is the Mask embedding under a new identity
  (`price_embedding_checkpoint_sha256` names de8dc18e); no flow is used there.
- Flow path, new: `flow_cause.inference.FlowCauseEncoder.load(checkpoint, report, base_snapshot)`
  then `.embed_day(day, store_root=, parquet_root=, bars=)` returns per decision boundary t (UTC ms)
  `z_price` [2560], `z_flow` [128] (A) or `z_hist` [128] (C), `z_joint` [256], plus `z_price_w`
  (A) or `orientation` (C). CLI: `scripts/chronos/chronos2_flow_cause_embed.py` writes a table and a
  manifest. It reuses the training builders, so embeddings equal training's (the price embedding is
  rounded to float16 before whitening, as the training cache was). Sessions training masks (roll
  mismatch, L1 gap, L1 parity, RTH clock check) raise `SessionMasked`. The report's top-level
  `fold_outcome` says whether that fold passed; `flow.fold_info` gives the train, validation and
  test dates, so a consumer can embed only days outside the fit window.

## Probe Atlas (report-only; gates nothing)

The repo's Probe Atlas measures what a flow checkpoint learned, against the Mask baseline, after a
stage's dev folds finish. It never trains, selects or decides: its probe labels are built after the
fold decisions and never feed training, checkpoint selection or a fold decision
(`tests/test_chronos2_flow_cause_no_labels.py`, `tests/test_chronos2_flow_cause_atlas.py`). The code
is `futures_foundation/finetune/classifiers/chronos2/flow_cause_atlas.py` and
`scripts/chronos/chronos2_flow_cause_atlas.py`, outside the hashed `flow_cause` package, so it does
not change a run's code identity. `scripts/chronos/chronos2_probe_atlas.py` accepts both report
schemas (`CHRONOS2_STAGE_SCHEMAS`), finds `<name>.report.json` beside the checkpoint and binds a
flow report's base by revision (every other stage keeps its strict weights/config binding).

```bash
PY=<venv>/bin/python
COMMON=(--base-snapshot "$HF_HOME/hub/models--autogluon--chronos-2-small/snapshots/<revision>"
        --data-dir <FFM data dir: 9x4 CSVs + manifests, NQ_1min.csv(.manifest.json), derived/NQ>
        --l1-parquet <nq_l2_parquet>
        --labels <run>/probe_atlas/trend_lifecycle_labels_pre2026.npz)
# one checkpoint (inside a run directory it refuses until the stage's
# development outcome exists and the run has stopped; --allow-before-dev-outcome overrides)
"$PY" -I scripts/chronos/chronos2_flow_cause_atlas.py run "${COMMON[@]}" \
  --checkpoint temp/chronos2_flow_cause/runs/<run-id>/stage_A/fold_2/checkpoints/chronos2_flow_cause_a_f2_s0 \
  --out-dir temp/chronos2_flow_cause/atlas/<run-id>/stage_A/chronos2_flow_cause_a_f2_s0
# automatically after a stage's dev folds: polls state.json for the stage's development outcome
# and lock.pid for the run to stop, then runs every exported fold 0-2 checkpoint
nohup "$PY" -I scripts/chronos/chronos2_flow_cause_atlas.py after-folds "${COMMON[@]}" \
  --run-id <run-id> --stage A --wait > temp/chronos2_flow_cause/atlas-<run-id>-A.out 2>&1 &
```

Outputs per checkpoint: `flow_atlas.json` and `FLOW_ATLAS.md`, the 9x4 atlas results and caches
(`atlas_9x4/`) and the NQ order-flow atlas's Mask caches (`nq_order_flow/`). Exit codes: `run` 0,
2 when the retention check failed; `after-folds` 0 done, 1 a checkpoint failed or failed retention
(`error.txt`; an earlier failed report still counts on a rerun), 3 not ready (without `--wait`).

Two separate atlas runs, never pooled:

- 9x4 atlas, the retention check. The stock atlas (identical corpus, split, probe configuration,
  solver and seed) runs through the flow checkpoint directory and, independently, through the
  Mask directory under matched `real`, `shuffle` and `random` controls. Non-NQ streams have no
  flow, so the flow checkpoint's atlas there is the price embedding and must be bit-identical to
  the Mask baseline under every control (both caches are bound to the same pool hash). It is a
  loader and determinism check at float16: the atlas loads only the top-level adapter, so `flow/`
  cannot reach it. It reads 2025 OHLCV like any atlas run, and no flow.
- NQ order-flow atlas, its own NQ-only run (only NQ has order flow). Subset: the four NQ streams
  (1, 3, 5, 15 min; every pivot close is a minute boundary on the 1-min flow grid, so no timeframe
  is excluded), atlas pivot rows closing on the stage's ET decision grid (A 09:35-16:00, C
  10:30-15:30) between 2021-05-03 and 2025-11-30, sampled with the atlas's sampler and caps. Rows
  whose flow is missing or masked (roll mismatch, L1 gap or parity, RTH clock, incomplete
  minutes) are dropped for every arm identically; the report's `subset` states streams,
  timeframes, dates and per-stream sampled, kept and dropped row counts. On exactly those pivot
  rows: the Mask baseline (the atlas's own window of that timeframe, through the Mask directory),
  `z_joint` plus `z_flow` (A) or `z_hist` (C) (`--sources`), each with `real`, `shuffle` and
  `random`, and `z_price` (the encoder's 1-min Mask embedding at t) as a matched 1-min baseline.
  The flow vector is joined to the pivot by exact UTC ms (decision close = bar open + timeframe).
  Its AUCs and worst stream (over the four NQ streams) are reported as the NQ order-flow atlas,
  never in the 9x4 aggregate or its worst-stream numbers. The headline is a second run on the
  NQ@1min rows alone (probes refit on that stream: a like-for-like 1-min comparison); the run
  pooled over the four NQ streams is secondary.
- Windows: probes fit on rows closing 2021-05-03..2023-12-31. Scored by default on 2024 (dev fold
  2's test year). `--eval-through-2025-11` scores 2024-01..2025-11, which reads fold 3's one-shot
  window through a flow checkpoint; it is off by default, recorded in the report, and refused
  unless `<work>/fold3_ledger.json` records that stage's fold-3 look as complete for the same run
  (so it can never come before the one-shot look). A checkpoint
  whose fit reaches its eval rows (fold 3, final) is refused.
- Statistics per probe: the atlas's AUC, per-stream and worst-stream AUC for each arm and control;
  new here, the paired lift (arm minus Mask; real minus control), pooled and per stream, with a
  day-block bootstrap SE and one-sided 5% bounds on identical rows. Flow-arm controls corrupt only
  the flow inputs with the atlas's key-derived seeds: `shuffle` permutes minute order per row
  (stage C also the order of the 12 windows; the order-invariant pressure orientation is kept),
  `random` replaces them (and C's orientation) with standard normals. The price side of `z_joint`
  stays real, so a gain over the controls is the flow's.
- Flow probes, reported separately: retention of the recent signed delta (upper and lower
  tercile), aggressive volume against its time-of-day normal, large-print presence (prints of 50+
  contracts) and one-sidedness of the last five minutes; prediction, magnitude only, of a large
  forward move (the atlas's |forward_return|) after high effort and after an effort/result
  mismatch (high effort, small range). All from minutes that closed by t; every threshold and
  normal from the fit rows only. The Mask arm has no flow input: its flow-retention AUC is the
  reference floor, not a finding. Flow probes are not in the verdicts; one whose positive rate is
  within 5% of 0 or 1 is flagged `flow_probe_near_degenerate`.
- Reading (report-only): measured probes are retention (vol regime, squeeze, vol surge, day
  position, session; a probe whose positive rate on the subset is within 5% of 0 or 1, such as the
  session probe on RTH rows, is reported only) and forward magnitude, expansion and compression
  (`pred_fwd_large_move`, `pred_vol_expand`, `pred_mv_*`, `pred_trend_h*`, `pred_expansion_h*`).
  Direction probes (`pred_fwd_direction`, `ret_structural_direction`, `pred_direction_h*`,
  `pred_trend_direction_h*`) are reported and marked "not a success criterion". Per stream and
  pooled: `z_joint` should be >= Mask on the measured probes with no worst-stream regression beyond
  the paired SE; a claimed improvement needs a lower bound > 0 over Mask and over the arm's shuffle
  and random controls. On the 3/5/15-min streams the Mask arm reads that timeframe's window while
  the flow arms are 1-min objects (and in stage A `z_joint`'s price side is Z(t-5)), which is why
  NQ@1min is the headline and `z_price` is reported.

## Pass rules (frozen; contracts hold the exact text)

Stage A fold: positive control (FLOW's predicted median r0 monotone in deciles of signed
aggression within volume terciles, Spearman >= 0.9) else STOP; FLOW z_f collapse or a FLOW run whose
native readout did not improve else STOP; PASS needs FLOW over LIN (SESOI 0.02) and over SCALAR
(0.01) with one-sided 5% lower bound > 0 and every seed positive, the input-defined departure
slices (|A| top decile, |A| bottom tercile) FLOW over SCALAR, and the S6 readout (FLOW z_f over
SCALAR z_f). A non-pass whose failing primary test had < 80% power at its SESOI is INCONCLUSIVE:
it stops the stage and never counts as a pass. The smoke's power estimate on fold-0 fit data is
recorded only.

Stage C fold: the C-1 control (predicted m_15 rises with recent volume and range), no collapse,
native readout improved, d_15 FLOW-history over LIN-history (0.02) and SCALAR-history (0.01), and
the readout of d_15 from frozen z_hist (FLOW over SCALAR). The location-only statistic (C-3) is
reported beside pinball.

Every stage passes only if folds 0, 1 and 2 all pass. Fold 3 runs once for the frozen stages that
passed; the final all-data run follows a passed fold 3 and has no evaluation of its own.
