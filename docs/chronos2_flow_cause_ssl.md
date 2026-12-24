# Chronos-2 order-flow cause SSL (`chronos2_flow_cause`)

Status: research stage, not promoted. Design of record: `ffm-study/DESIGN-OPTIONS.md` v2.1 plus its
v2.2 decisions (after DESIGN-REVIEW-1 and -2). The frozen contracts are data:
`configs/flow_cause/chronos2_flow_cause_stage_{a_v2,c_v2,b_v0}.json` (v2 = v1 plus the fail-fast run
order below; the v1 files stay for the record). This document is force-added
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
ARGS=(--data-dir <FFM data dir with NQ_1min.csv and derived/NQ> --l1-parquet <nq_l2_parquet>
      --work-dir <existing work dir to reuse its feature and price caches and its fold-3 ledger>)
RUN=<a new run id: a run id started on other code or another contract version is refused>
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id $RUN "${ARGS[@]}"
# read stage_A/fold_0inner/*/report.json (readout flag, alpha) and state.json smoke_A/power_A, then:
nohup "$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run-all --run-id $RUN "${ARGS[@]}" \
  > temp/chronos2_flow_cause/$RUN.out 2>&1 &
# after stage A (and C) reached their development outcomes, once:
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py fold3 --run-id $RUN "${ARGS[@]}"
# after fold 3 passed: stage A first, then stage C
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py final --stage A --run-id $RUN "${ARGS[@]}"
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
- Flow and depth (contract v3 and later): the same `FlowCauseEncoder.load` returns `inference3.FlowCauseEncoder3`.
  `.embed_day(..., span=1)` needs the raw L2 book (or a prebuilt `depth=day_depth(...)`, the slow part) and returns per
  boundary, for the span that just closed: `z_flow` and `z_rev` (forward and reverse views), the 13 quantiles `q` of the
  price move given the flow beside the move `r0` (sigma units), and the flow and depth totals `rev` expected from the
  price path beside the totals `rev_y` (order `rev_targets`). It explains the closed span; it forecasts nothing. L2-gap
  sessions also raise `SessionMasked`. The atlas's controls do not support these checkpoints and refuse them.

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
        --data-dir <FFM data dir: NQ_{1,3,5,15}min.csv + manifests, derived/NQ>
        --l1-parquet <nq_l2_parquet>
        [--labels <existing atlas lifecycle corpus .npz>])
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

Outputs per checkpoint: `flow_atlas.json`, `FLOW_ATLAS.md` and the Mask arm's caches
(`nq_order_flow/`). Exit codes: `run` 0; `after-folds` 0 done, 1 a checkpoint failed
(`error.txt`), 3 not ready (without `--wait`).

Labels: without `--labels` (or when the file is missing) the atlas builds its own corpus with the
atlas's generator, `scripts/generate_trend_labels.py`, restricted to the four NQ streams (CPU only),
cached under `temp/chronos2_flow_cause/atlas_labels/` (`--labels-cache`) and keyed by the NQ source
hashes, the generator code and the label end. The generator labels each stream independently, so
these rows equal the 9x4 corpus's NQ rows (a fixture test checks it).

Only the NQ order-flow atlas runs. Price-side retention is not measured by an atlas run: the
checkpoint's top-level adapter is a frozen byte copy of the Mask adapter, and retention is
guaranteed by the adapter sha256 check and the CPU fixture embedding test of the flow_cause tests
(checked in every preflight and after training; see the exception record above).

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
  never in a 9x4 aggregate or its worst-stream numbers. The headline is a second run on the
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

## Fail-fast (contracts v2; owner 2026-12-16: "fail fast so we can make changes quicker")

v2 changes only the run order and when a fold stops; the objective, data, splits, SESOI and the pass
rule are v1's (`tests/test_chronos2_flow_cause_failfast.py` checks the contracts differ only in
`training.fail_fast` and `decision.fail_fast`). Code: `flow_cause/fail_fast.py`, `run_fold` in the
orchestrator.

- Order within a fold: LIN; FLOW seed 0; SCALAR seed 0; PROXY, SHUF, GEOM, PRICE, ORACLE on seed 0 only
  (paired with every FLOW seed as a fixed control, like LIN; their seed variance is no longer in the
  Holm intervals); then FLOW and SCALAR seeds 1-2 (stage C: the `-history` arms).
- Stops (each implies the fold cannot PASS, so fail-fast never stops a passable fold and never turns a
  fail into a pass): a departure slice with n < `min_slice_n` (stage A, before training); FLOW seed k
  below LIN on the primary (point < 0: that is the fold's `per_seed[k]`, so "every seed positive"
  fails) or its z collapsed; FLOW seed k below SCALAR seed k (and, stage A, per departure slice with
  n >= `min_slice_n`). The interim 90% interval is recorded; an upper bound below 0 with a
  non-negative point does not stop on its own. The v1 early stops stay (non-converged LIN, FLOW
  readout not improved).
- Fail-fast applies to development folds 0-2 only. Fold 3 (the one-shot look) and the final run always
  train their full v2 plan, also past the v1 early stops (a non-converged LIN or a FLOW readout that did
  not improve), which on fold 3 become STOP at the decision; so a stage C look always has stage A's
  warm-start encoders.
- Lost label: a fold that fail-fast stops is STOP (exit 2) with no `metrics.json`. Under v1 it would
  have been FAIL or INCONCLUSIVE (exit 3); which one cannot be known after a stop, because INCONCLUSIVE
  needs the fold's all-seed bootstrap SE (power at SESOI). `decision.json` records `v1_outcome` and the
  interim seed-level SE.
- A stopped fold is outcome STOP ("fail-fast: ..."), ends the stage (folds run 0, 1, 2 and the stage
  stops at the first non-PASS), and writes a REPORT.md with the reason, the interim numbers, the
  learning curves so far (every run writes `history.json` after each epoch) and the compute account.
- Per run (unchanged from v1): best validation SSL loss on the fit-internal validation tail, patience 3
  epochs, within `max_epochs` and the smoke-frozen budget.
- Compute (fail-fast contracts only): each started fold's decision and the stage `summary.json`/`SUMMARY.md`
  report runs trained against what v1 would have trained in that fold, and the flow-encoder runs saved x
  the smoke's per-run estimate (an upper bound). Folds never started are not counted, as v1 also stops at
  the first non-PASS.
- Code identity: any change under `flow_cause/` or the orchestrator changes `code_sha256`, so a run id
  started on older code is refused (`check_code`); start a new run id.

## Layer 2: did it learn the relationship? (report only; gates nothing)

`flow_cause/report_learning.py` (with `report_plot.py`, a numpy+zlib PNG writer: the pinned venv has no
matplotlib) adds a "Did it learn the relationship?" section at the top of every fold's `REPORT.md`
and of the stage `SUMMARY.md` (read from each fold's `report.json["layer2"]`), written after the fold
decision. Per fold and seed, FLOW (A) / FLOW-history (C) against named baselines, with a day-block
bootstrap that resamples seeds in the same draw (5%/95% bounds; "shown" = 5% bound > 0 and every
seed positive):

1. Beyond linear impact: the primary pinball skills over LIN and SCALAR, plus the median's
   squared-error skill.
2. Absorption vs translation: in the strong-effort slice (|A| or |60-min pressure| above the fit
   top-decile cut) the Spearman (average ranks) and Harrell's concordance of each arm's predicted
   magnitude (E|r0| or E[m_15] from its quantiles) with the realized magnitude; FLOW minus SCALAR,
   PROXY, SHUF, LIN and the price-only floor (GEOM / PRICE-history). Every arm shares the hidden
   window's geometry (N1), so LIN and GEOM are not at zero.
3. Vacuum: the same in the weak-effort slice (bottom tercile).
4. Reverse (price -> flow): not available in v1 (no reverse head in the frozen objective); proposed as
   the next single change.
5. Learning curves: per epoch, validation-tail SSL skill vs the price-only twin's best validation
   loss, and the native readout's skill vs init, for FLOW, SHUF, PROXY, SCALAR (from each run's
   `report.json` history; no interval, as no per-row validation losses are kept per epoch);
   `layer2_learning_curves.png`.
6. The effort -> result curve by volume tercile: realized, FLOW, LIN, SCALAR cell means over the
   fit effort deciles, with inner and outer slopes, flattening (outer/inner), the thin/heavy volume
   slope ratio and the curve error (FLOW vs LIN); `layer2_effort_result.png`.

Slices use inputs and fit cutpoints only; realized outcomes only score
(`tests/test_chronos2_flow_cause_layer2.py`: planted-effect and null fixtures, the no-labels closure).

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

## v3 (Stage A, depth, 1 minute, both directions)

Contract `configs/flow_cause/chronos2_flow_cause_stage_a_v3.json` (frozen). Headline: did the model learn the relationship well enough to use it? Forward: order flow and
order-book depth -> price at one minute, including OFI and depth-scaled impact. Reverse: price -> the
flow, depth and OFI behind it. Beating the paper's linear OFI model is not required. Stage
A v2 and stage C v2 are unchanged and stay the default (`tests/test_chronos2_flow_cause_v2_golden.py`
freezes the v2 batches). Stage C v3 is deferred. Code lives in new modules: `flow_cause/dataset3.py`,
`model3.py`, `train3.py`, `evaluate3.py`, `decision3.py`, `fail_fast3.py`, `stage_a3.py` and
`report3.py`. Shared code gained only additive hooks: `train.py` (`family.train_batch`,
`family.predict_and_save`), the orchestrator (`hooks.fail_fast`, `hooks.extra_run_seconds`,
`hooks.encoder_factory`/`export_config`, read-only cache reuse, `ensure_depth`, `ensure_ofi`, the
contract version)
and `artifact.export_checkpoint(config_extra=...)`.

### Rows and spans

- Decisions t = 09:35..16:00 ET. The span is s in {1, 2, 3, 5}, and the hidden span is minutes
  (t-s, t]. The token window is always t-64..t-1, with its last s minutes hidden.
- A row must be valid for every arm (paired):
  - v2 `flow_valid`;
  - every span's target is valid: sigma_s > 0, finite r0_s, Zw valid at t and at t-s, the span's
    bars finite and its trade aggregate present;
  - depth is valid at all 64 minutes;
  - the session is not an L2-gap day;
  - all of the above also holds for the donor at the same decision.
- Session masks are v2's. That keeps the v2 feature and price cache identities, so those caches are
  reused.
- Donors are a same-weekday derangement inside the block, over sessions with at least one valid row
  of their own.
- Training rows use stride 1, and each row draws its span from {1: 0.55, 2: 0.15, 3: 0.15, 5: 0.15}
  with a generator seeded by (seed, epoch, step).
- Validation and test rows use stride 1. Selection is at span 1. Span 1 is the headline and the pass
  rule; span 5 is a secondary report.
- Forward target: r0_s = (close_t - close_{t-s}) / sigma_s, and dZ_s = Zw(t) - Zw(t-s). The share of
  rows with r0_1 == 0 (tick discreteness) is reported in the smoke, the power split and every fold.

### Inputs (and what the hidden span keeps, and why)

- **Price inputs (every arm):** the v2 layout with HIDDEN = s (PRICE_DIM 182), anchored on the last
  context minute; z0 = Zw(t-s). The span's geometry columns (high-vwap, vwap-low) are zero (gate below).
- **Flow tokens (FLOW, FLOWD, SCALAR, DEPTH_SHUF, SHUF):**
  - v2 channels for all 64 minutes;
  - a hidden flag and a token type per row (context, hidden, aggregate, masked);
  - per-minute ladders zeroed in hidden minutes;
  - an aggregate token whose trade ladder is zero (gate below). At span 1 it would be the hidden
    minute's own ladder re-centred on its vwap.
- **Depth inputs (FLOWD, DEPTH_SHUF, SHUF only; FLOW and SCALAR have no depth module).** These are
  per-minute arrays from the depth cache (`depth_features.py`):

  | Block | Shape | Contents |
  |---|---|---|
  | Bins | `[8, 67]` | book_end bid/ask, obs_end bid/ask, flux bid add/rem and ask add/rem, minute-vwap frame |
  | Rel | `[6, 16]` | by tick distance from the touch: book_rel_end bid/ask; flux_rel bid add/rem and ask add/rem |
  | Touch series | `[10, 12]` | 5-second steps: sizes, same-level add/rem, touch-level changes, buy/sell aggressor volume |

  Scaling is log1p divided by a per-channel std fitted on the fold's training minutes; obs_end is
  raw. The depth module's per-minute embedding is added to the minute token. It is built after the
  head, so under one seed FLOW is FLOWD with the depth module removed. **Every depth block is zero in
  hidden minutes** (the leak rule below): FLOWD's depth is the context minutes' depth, including the
  book at the span start (the last context minute's book_end).
- **Leak rule (pre-registered by the owner, 2026-12-16, before the measurement).**
  - Why: levels behind the touch are consumed *because* price traverses them. Flux at distance >= 1
    in a hidden minute is the effect showing up in the inputs, not the cause. Refill and absorption
    at the touch (distance 0) is the cause we want, so distance 0 got a measured gate rather than a
    blanket zero.
  - Rule: drop hidden-minute flux_rel at distance >= 1. Keep the distance-0 channels (flux_rel d=0,
    same-level touch add/rem, buy/sell aggressor volume) only if their standalone R^2 of r0_1 is
    < 0.05 AND their gain over [delta + 5-second aggressor volumes] is < 0.01, on fold-0 fit sessions
    only. Otherwise zero all hidden-minute depth.
  - Measurement (fold-0 fit sessions 2021-05-03..12-31, chronological 70/30 inner split, 101 / 45
    sessions, span 1, ridge on train, R^2 held out):

    | Hidden-minute inputs | R^2 of r0_1 |
    |---|---|
    | flux_rel at distance >= 1, alone | 0.384 |
    | distance-0 channels, alone | 0.465 |
    | delta + 5-second aggressor volumes | 0.560 |
    | same + distance-0 channels | 0.636 (gain 0.076) |

  - Branch: **zero all hidden-minute depth** (both conditions failed). Pinned by
    `test_no_hidden_minute_depth_reaches_any_depth_arm`; keeping hidden flux_rel fails it.
  - Reverse: the span's depth stays a target. Recovering what happened in the book from the price is
    the point.
  - Review extension: the same gate, on the same split, was applied to the other span-derived inputs.

    | Input | Standalone R^2 | Gain | Result |
    |---|---|---|---|
    | span-1 aggregate trade ladder | 0.599 | 0.052 | zeroed |
    | span geometry | 0.272 | 0.044 | zeroed, in every arm |

    Kept, and measured: the hidden minutes' v2 trade channels and their L1 touch sizes (R^2 0.002 alone).
    The print-size buckets reach R^2 0.445 alone, with a gain of 0.026. They are kept on purpose,
    because they are signed trade aggression by print size: the same cause channel as the kept bv/sv
    (whose delta is the gate's baseline), and the v2 footprint hypothesis. The gate is for inputs that
    can carry the move as an effect: book consumption behind the touch, snapshots, the span's price
    range, and a price-located trade ladder. FLOW keeps the sizes too, so FLOWD vs FLOW and FLOWD vs
    DEPTH_SHUF are unaffected.
    For the record:
    - FLOWD's gating comparisons against SCALAR, LIN, LIN_OFI_DEPTH_P and PRICE can include this
      +0.026, because none of them sees print sizes.
    - The cause-vs-effect line was drawn after the pre-registered gate. That gate itself zeroed the
      hidden 5-second buy/sell aggressor volumes (also trade aggression), as part of the depth touch
      series.
    With the geometry zeroed, the GEOM arm is the head on Zw(t-s) and the context price (the name is
    kept from v2).
  - Other forward-view checks: `test_hidden_span_price_never_reaches_forward_inputs` (shift the
    span's prices) and `test_hidden_span_price_shape_never_reaches_forward_inputs` (change its shape:
    close, high, vwap, aggregate ladder); no input changes in either. `test_no_lookahead_minutes_at_or_after_t_never_reach_a_row`,
    `test_token_minute_k_is_minute_t_minus_64_plus_k` (window alignment). An earlier 70-session check
    (2021-05..08) first showed the distance >= 1 effect (R^2 0.54 alone, as much as the delta).
- **Arm controls:**
  - DEPTH_SHUF: own flow with the donor's depth at the same minute indices;
  - SHUF: flow and depth both from the donor;
  - price inputs stay real in both.
- **Fitted per fold, on training sessions or rows only:**
  - the v2 normalizer, whose cutpoints come from span-1 A and V;
  - the price scale, fitted over all four spans;
  - the depth scales;
  - the reverse-target and LIN standardization per span;
  - the ridges.

  `FoldTables3.fitted_sha256` hashes all of these into the run identity, and
  `test_fitted_quantities_use_training_sessions_only` checks that they ignore test sessions.

### Reverse objective (price -> flow + depth)

- The reverse view of the same row zeroes every hidden minute's flow and depth and the aggregate
  token, and types those tokens "masked". Both views go through the same encoder in one call.
- The reverse head reads [Zw(t), price inputs, the span price path ((o, h, l, c - anchor close) /
  sigma per span minute, padded to 5 with a flag), z_rev]. The path carries no volume, but Zw(t) embeds
  the span's OHLCV bar including its volume, so REV_LIN also gets Zw(t) (parity; review finding).
- Ten targets: log1p of the span's buy volume, sell volume and trades; log1p of the span's flux_rel
  totals for bid add/rem and ask add/rem; the signed depth change per side (book_rel_end sum at t-1
  minus at t-s-1); and the span's OFI (`ofi.py`). They are standardized per span with fold-train
  statistics, and the loss is per-row MSE. The span's depth stays a target: recovering what happened in
  the book from the price is the point.
- Total loss = forward (pinball + 0.5 dZ + VICReg) + 1.0 x reverse. Selection uses the same total at
  span 1.
- Closed-form baselines, fitted in the deterministic LIN unit on training rows:
  - REV_LIN: ridge on the price inputs, the path, log sigma, the last context minute's bv, sv,
    trades and flux_rel totals, and Zw(t);
  - REV_PRICE: ridge on [Zw(t), Zw(t-s)].

  The same unit also fits the forward linear baselines (pinball, spans 1 and 5): LIN, LIND (LIN plus
  the last context minute's depth, its book inside the ~10-level view) and the OFI baselines below.
- Disclosure: Zw(t) embeds OHLCV bars that include the hidden span's volume bar. FLOWD's reverse head,
  REV_PRICE and REV_LIN all read it.

### OFI and AD (baselines and targets, never inputs)

`flow_cause/ofi.py` implements Cont, Kukanov & Stoikov (2014, arXiv 1011.6402) on the L1 quote stream the depth
replay reads (the store day file's L1 row group; quotes forward-filled as best bid/ask price and size; trades
dropped):

e_n = 1{Pb_n >= Pb_{n-1}} qb_n - 1{Pb_n <= Pb_{n-1}} qb_{n-1} - 1{Pa_n <= Pa_{n-1}} qa_n + 1{Pa_n >= Pa_{n-1}} qa_{n-1}

OFI per minute is the sum of e_n over events with t_m <= ts < t_m + 60 s. AD per minute is the time-weighted
mean of (qb + qa) / 2, sampled each second at t_m + k + 0.5 s. `tests/test_chronos2_flow_cause_ofi.py` checks
each indicator case by hand (improvement, retreat, unchanged price with a size change), a brute-force
event-by-event reference, window alignment and no lookahead. The per-day cache is keyed by its own identity
(version, store manifest, ofi/depth_book/store/features code, days) and reused like the others (`ensure_ofi`).
Rows need AD > 0 over the span's minutes.

- **Information parity (owner, 2026-12-16).** The paper's OFI moves with the in-span touch price and queue
  events, the hidden-move information the leak rule removed from FLOWD's forward view. A baseline that uses it
  would rig non-inferiority against the model. So:
  - LIN_OFI_P and LIN_OFI_DEPTH_P (the pass-rule baselines) use only what the forward view has. They add to
    LIN's inputs:
    - qofi_P, the touch queue change from the tokens' end-of-minute L1 touch sizes (sizes only, no price);
    - delta / AD_P, delta x |delta| / AD_P and qofi_P / AD_P, with delta the span's trade-signed flow and
      AD_P the span-start depth (the last context minute's time-weighted touch sizes, a token channel).

    `test_parity_baselines_read_only_what_the_forward_view_gives_flowd` pins this: changing the OFI cache, the
    hidden minutes' depth or the span's bars leaves their inputs unchanged.
  - LIN_OFI and LIN_OFI_DEPTH (the paper's span OFI, and OFI/AD and OFI x |OFI|/AD) are a reference ceiling,
    reported only.
- **Reverse:** the span OFI is the 10th reverse target, and REV_LIN recovers it from price.

### Arms, fail-fast order, pass rule: did the model learn it well enough to use it?

The owner's goal: the model learns flow -> price, including OFI and depth-scaled impact, usably from the
checkpoint. Beating the paper's linear model is not required.

- **Arms:**
  - the deterministic LIN unit, first in every fold: LIN, LIND, LIN_OFI, LIN_OFI_DEPTH, LIN_OFI_P,
    LIN_OFI_DEPTH_P (spans 1 and 5), REV_LIN and REV_PRICE;
  - FLOWD (the candidate), FLOW and SCALAR on seeds 0, 1 and 2;
  - DEPTH_SHUF, SHUF, GEOM and PRICE on seed 0, paired with every FLOWD seed.
- **Fold pass at span 1 (`decision3.py`, `evaluate3.py`; fail closed).**
  - STOP if any of these hold:
    - the positive control fails;
    - any FLOWD z collapses;
    - a `FLOWD_seed<k>` report is missing or its `representation_not_improved` is not exactly False;
    - LIN or LIN_OFI_DEPTH_P did not converge (the flags must be exactly True);
    - any required metric or key is missing.
  - PASS needs all of:
    - **Non-inferiority.** Forward: the lower bound of FLOWD's skill over LIN_OFI_DEPTH_P is > -delta, with
      delta = 0.02 x S_b and S_b = 1 - sum L_baseline / sum L_climatology (pinball; climatology = the
      unconditional training quantiles of r0_1) on the same test rows. Reverse: the same over REV_LIN, with
      S_b against the training-mean predictor (MSE). delta <= 0 is FAIL. Beating the baseline is a reported
      bonus. An interval wholly below -delta is FAIL (confidently inferior). Metrics record the formula,
      S_b and delta.
    - **Superiority** (one-sided 5% lower bound > 0 and every FLOWD seed positive). Forward over LIN, FLOW,
      DEPTH_SHUF, SCALAR, PRICE and SHUF. Reverse over REV_PRICE, FLOW, DEPTH_SHUF, SHUF and SCALAR. Forward
      SESOIs (for power and reporting): LIN 0.02, FLOW 0.005, DEPTH_SHUF 0.005, SCALAR 0.01, PRICE 0.05,
      SHUF 0.02. Reverse SESOIs: REV_PRICE 0.02, FLOW 0.005, DEPTH_SHUF 0.005, SHUF 0.02, SCALAR 0.01.
    - **Learned it.** On test rows, with ridges fit on the run's fit rows only:
      - the span OFI and the span AD from FLOWD's frozen z_f beat the same ridge from the price-only Mask
        embedding Zw(t) (same 128 dimensions, same fit rows). The gate is the R^2 difference: day-block
        bootstrap with seeds resampled, lower bound > 0;
      - the reverse head's recovered OFI beats REV_PRICE's;
      - the impact slope matches. Within the fit AD quintiles, the slope of FLOWD's predicted median move (in
        ticks) on OFI tracks the realized slope: Spearman over the 5 bins >= 0.8, and median
        |log(model / realized)| <= log 2, with every bin's slopes of the same sign (a review fix). These
        thresholds were pre-registered before any real data. The PRICE
        arm is reported as a control, and the layer-2 plot `layer2_impact_by_depth.png` shows the 1/depth
        curve.
    - the departure slices (FLOWD over FLOW), the S6 readout (FLOWD z over FLOW z).
  - INCONCLUSIVE when every failing item is an underpowered primary (superiority below 0.8 power at its
    SESOI; non-inferiority below 0.8 power at a true skill of 0) and nothing else failed. Otherwise FAIL.
  - Reported, not gating:
    - OFI and AD from the reverse-view z_rev, against the context-only Zw(t-1). z_rev sees no span
      minute, so a Zw(t) control made the item unpassable (review finding 1).
    - FLOWD's z_f against FLOW's z_f. Span-1 AD equals the hidden token's time-weighted touch sizes,
      so "AD from z_f" is close to a passthrough. That is fine for "usable from the checkpoint";
      whether depth adds is this comparison (review finding 5, answered).
  - Holm secondaries (reported): FLOWD vs GEOM and LIND; dZ FLOWD vs FLOW; span-5 FLOWD vs LIN, SCALAR, FLOW.
- **Fail-fast order (dev folds 0-2; `fail_fast3.py`):** the LIN unit -> FLOWD s0 -> FLOW s0 -> SCALAR s0 ->
  DEPTH_SHUF, SHUF, GEOM, PRICE -> FLOWD, FLOW, SCALAR on seeds 1-2.
- **Fail-fast stops.** Each one implies the fold cannot pass; `test_fail_fast_never_stops_a_passable_fold`
  checks this.
  - After FLOWD sk: forward over LIN below 0; reverse over REV_PRICE below 0; z collapse.
  - After the last FLOWD seed: the fold's own non-inferiority tests (same rows, seeds, draws and bootstrap
    seed as the decision) are FAIL. An underpowered INCONCLUSIVE is left to the decision.
  - After FLOW / SCALAR sk: FLOWD sk below it, forward or reverse. After FLOW, also a departure slice below.
  - After DEPTH_SHUF and SHUF (forward and reverse) and PRICE (forward): FLOWD s0 below it.
  - Before training: a slice with n < 100.

  The v2 early stops also apply: LIN not converged, and a FLOWD readout that did not improve.
- **Stage:** PASS only if folds 0, 1 and 2 all pass.
- **Smoke:** from the inner split of fold-0 fit data, the smoke records the bar before training: every
  linear baseline's R^2 (median) and pinball at span 1, REV_LIN and REV_PRICE R^2 per reverse target, seed-0
  power, and the seed-0 non-inferiority tests.
- **Layer 2** (`report3.py`; report only; at the top of each fold's REPORT.md and of SUMMARY.md):
  1. use it: the numbers above, the impact plot, and the paper-OFI reference ceiling;
  2. absorption vs translation;
  3. vacuum;
  4. effect -> cause on big moves;
  5. a leak diagnostic: no hidden-minute depth is an input, so it reports the R^2 of r0_1 from the depth
     nearest the span (minute t-2) beside the hidden delta's;
  6. learning curves.

### Running v3

The smoke for v3 measures the step time with both views. Its per-run hours include the end-of-run
passes: validation, and the test rows at spans 1 and 5 with both views. It freezes the budget, adding
the span weights. In `power_A` it records the baseline bar (every linear baseline's R^2 and pinball at
span 1; REV_LIN and REV_PRICE R^2 per target), seed-0 power (forward FLOWD vs LIN, SCALAR and FLOW;
reverse vs REV_PRICE), the seed-0 non-inferiority tests, and the zero-move share.

Caches are reused read-only with `--reuse-cache-dir <root>` (repeatable). A root is a
`.../chronos2_flow_cause/cache` directory holding `features/`, `price/`, `depth/` or `ofi/<identity>`. A
cache is used only when its identity matches and its completion marker exists (`metas.json`, or
`complete.json` for price), and nothing is ever written there. A root that holds the identity without
the marker is refused, because a build may still be running. Without a match, the cache is built
under `--work-dir`; the depth and OFI caches are built with `--workers` processes. The OFI cache for
all 1169 days is already built in the depth worktree's cache root (`cache/ofi/<identity>`).

`--contract-version v3` is accepted only with `run --stage A`. `run-all`, `fold3`, `final` and stage C
refuse it, and a v3 run id refuses a v2 contract on resume (contract sha).

```bash
cd <REPO_DIR>
export HF_HOME=<HF_HOME> HF_HUB_OFFLINE=1
PY=.venv/bin/python
ARGS=(--data-dir <FFM_DATA_DIR>
      --l1-parquet <ORDERBOOK_PARQUET_DIR>
      --work-dir <WORK_DIR>
      --reuse-cache-dir <CACHE_ROOT>          # optional, repeatable, read-only
      --contract-version v3)
RUN=<new run id>
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id $RUN "${ARGS[@]}"
# read state.json smoke_A (seconds_per_step with both views, end_of_run_seconds, zero_move_share_train,
# span_weights) and power_A (baselines: the bar before training; noninferiority_seed0), then
# (same run id resumes past the smoke):
nohup "$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --run-id $RUN "${ARGS[@]}" \
  > "<WORK_DIR>/$RUN.out" 2>&1 &
```

The work dir is new. The v2 feature and price caches and the depth cache are only read from the two
reuse roots, and runs and anything built are written under the work dir. The depth and OFI caches must be
complete (their `metas.json` written) before the first v3 command.

## v3.1 (Stage A: v3 with the measured training fixes and a pre-fold smoke gate)

Contract `configs/flow_cause/chronos2_flow_cause_stage_a_v3_1.json` (v3 stays intact, the record of
flow-v3a). Observation, data, splits, arms, every SESOI, threshold and pass rule are v3's
(`test_v31_changes_only_the_recorded_training_and_model_keys`). What changes is recorded in the contract's
`v31_changes` with a reason each.

### Why v3 stopped (flow-v3a, fold 0) and what the saved checkpoints say

Fail-fast STOPped fold 0 after FLOWD seed 0: forward skill over LIN -0.045 (90% [-0.052, -0.039]) and
z collapse (effective rank 12.2 < 16). An independent leak audit found no leak: on the same forward inputs a
ridge reaches R^2 0.554 and a GBM about 0.60 against 0.536 for delta only, so the information is there.
Diagnostics on the saved fold_0inner checkpoints (fold-0 fit data only; no 2022 row read):

| | FLOWD | FLOW | SCALAR |
|---|---|---|---|
| forward skill over LIN (inner test) | -0.237 | -0.051 | -0.215 |
| effective rank of z_f (test) | 10.2 | 10.3 | 10.1 |
| tanh(alpha) | 0.028 | 0.028 | 0.026 |
| f output std (raw / x tanh(alpha)) vs g (q50) | 12.1 / 0.34 vs 0.43 | 15.1 / 0.42 vs 0.37 | 11.7 / 0.31 vs 0.36 |
| span-1 pinball train / val / test (LIN: 0.111 / - / 0.109) | 0.125 / 0.122 / 0.136 | 0.111 / 0.107 / 0.115 | 0.134 / 0.128 / 0.133 |
| VICReg variance hinge (val) | 0.74 | 0.65 | 0.72 |

- Shared across arms: every arm loses to LIN and every z sits at rank about 10; depth is not the cause.
- The alpha gate: tanh(alpha) stayed at about 0.027 in every arm, and f grew its raw output about 12 to 15
  times to compensate, so the flow path's scaled output is the size of g's. The gate does not cap the flow
  contribution; it slows the start (alpha = 0 gives f no gradient, f must grow a 30x output layer) and scales
  the forward gradient into the shared encoder by about 0.03 against the reverse head's unscaled one.
- Underfit, not overfit: FLOWD's train pinball (0.125) is above LIN's (0.111) and its train, val and test
  are close. 88 steps x 12 epochs = 1,056 updates of 128 rows (about 3.6 passes over the inner train
  rows, 55% of them at span 1); val was still falling at the epoch cap.
- Input scale: the token channels are log1p, winsorized and standardized; no channel is linear in the
  signed delta. A ridge on the hidden token's channels explains r0_1 with R^2 0.436; on the raw delta alone
  0.542, and with LIN's delta forms 0.554.
- Collapse threshold: 16 is reachable. z_f is 128-d, Zw(t-1) has effective rank 125 and dZ 91, the
  flattened token window 875; the variance hinge stayed at about 0.7 (std about 0.3 of its target 1), so the
  regulariser is not binding (weight 0.1 against forward, dZ and reverse). The threshold is unchanged.

### Attempts on fold_0inner (FLOWD seed 0; fold-0 fit data only, inner test 2021-10-20..2021-12-31)

Skill = 1 - pinball(FLOWD) / pinball(LIN) on r0_1, day-block bootstrap 90% interval. Rank = effective rank of
test z_f (gate 16). All runs use v3's budget (88 steps x 12 epochs, patience 3) and the inner LIN from flow-v3a.
Single seed unless stated; the choice was made on these rows (disclosed in the contract).

| run | change (from v3) | skill vs LIN [90%] | rank | tanh(alpha) | readout | reverse vs REV_LIN | min |
|---|---|---|---|---|---|---|---|
| v3 (flow-v3a smoke) | none | -0.237 [-0.282, -0.197] | 10.2 | 0.028 | 0.220 | n/a | 36 |
| A1 | alpha_init 1.0 | -0.005 [-0.020, 0.008] | 14.2 | 0.769 | 0.214 | +0.013 | 70* |
| A2 | vicreg_var 1.0 (alpha 0) | stopped at epoch 6 (readout 0.50) | 16.2 (epoch 6) | 0.024 | 0.500 | n/a | 30* |
| C1 | alpha 1.0 + delta channel | +0.045 [0.035, 0.054] | 14.8 | 0.768 | 0.209 | +0.032 | 41 |
| C2 | C1 + vicreg_cov 0.1 | stopped at epoch 3: var hinge 0.77 vs C1 0.55 (z shrinking) | - | - | 0.251 | - | 12 |
| C3 | C1 + vicreg_var 1.0, cov 0.1 | +0.004 [-0.008, 0.015] | 37.6 | 0.767 | 0.231 | -0.007 | 45 |
| **C4** | C1 + vicreg_var 0.3, cov 0.03 (chosen) | **+0.016 [0.003, 0.029]** | **21.5** | 0.768 | 0.220 | +0.028 | 41 |
| S1 | C4, FLOWD seed 1 | +0.026 [0.016, 0.035] | 19.5 | 0.770 | 0.222 | +0.039 | 41 |
| F1 | C4, FLOW seed 0 (no depth) | -0.022 [-0.035, -0.010] | 12.3 | 0.767 | 0.236 | -0.232 | 27 |

FLOWD vs FLOW seed 0 under C4 (paired, same rows): forward +0.038 [0.027, 0.049] (FLOWD s0), +0.047 [0.035, 0.059]
(FLOWD s1); reverse +0.211 [0.186, 0.236] and +0.220 [0.196, 0.245]. Under v3 (flow-v3a smoke) FLOWD was -0.177
below FLOW. FLOW itself stays below LIN and collapsed (rank 12.3): the fold's fail-fast pairs FLOWD with FLOW, so
this is only a control, but it shows the depth path is what lifts FLOWD's rank and skill.

\* run concurrently with another job (wall time inflated). Budget: not changed. With alpha 1.0 the runs reached
patience (A1, epoch 10) or flattened (C1 val terms flat from epoch 7); the v3 cap was binding only because the
zero-initialised gate slowed learning. Not tried: pooling changes (a design change), a separate alpha LR.


### What v3.1 changes

- `model.options` (required; `model3.check_model_options` refuses missing, extra or mistyped keys):
  `alpha_init` (the head's alpha starts there, so tanh(alpha) = 0.76 at 1.0) and `token_linear_delta`
  (one token channel per minute, (bv - sv) / N_slot divided by its fold-train std, before the hidden and
  auction flags; every flow arm gets it, so all comparisons stay paired; zeroed in the reverse view's
  hidden minutes; its scale is a fitted quantity in `fitted_sha256` and `tables.npz`). It is the same
  information as the kept bv and sv channels, in the linear form LIN already uses (no new indicator).
- `decision.smoke_gate` (required): after the smoke's fold_0inner arms and before any fold, STOP (terminal
  for the run id, `A/pre_fold_stop`) if FLOWD seed 0's forward skill over LIN (point) is below 0 or its z
  collapsed (effective rank below `evaluation.collapse.effective_rank_min` = 16, or the std rule). It runs
  before the `--smoke-only` return and again on every resume from the cached `power_A`; a missing,
  malformed or non-finite value is a STOP. Disclosure: v3.1's configuration was chosen on these same
  fold_0inner rows, so the gate is a necessary check, not an unbiased estimate; the folds decide.
- `evaluation.learned_it.ad_from_zf = "reported"`: span-1 AD is the hidden token's own time-weighted touch
  sizes, so the item is a near-passthrough that fails only with a collapsed or uninformative z_f (which the
  collapse check and the smoke gate already stop); it is reported, not gating. The
  decision accepts only the v3 set or the v3.1 set of gating items (anything else is a STOP). Noted, not
  changed: `ofi_from_zf`'s control (ridge from Zw(t)) is tilted, since Zw(t) embeds the span's own bar.
- Audit pins: `test_z0_is_the_embedding_at_the_span_start` (z0 = Zw(t-s), dZ = Zw(t) - Zw(t-s), LIN reads
  the same anchor) and `test_sigma_is_the_median_range_of_the_64_bars_before_the_span` (ramped ranges, so a
  window ending at t or t-1 fails); both mutations now fail.

### Running v3.1

Same arguments as v3 with `--contract-version v3_1` and a new run id (a v3 run id refuses the v3.1 contract). The
smoke trains LIN, FLOWD, FLOW and SCALAR seed 0 on fold_0inner, then applies the smoke gate; a gate STOP is
terminal for the run id (`A/pre_fold_stop`). MPS training is not bit-reproducible, and C4's margin on these rows
is +0.016 [0.003, 0.029], so a gate STOP on a fresh smoke is possible and is the gate working, not a fault. A
`--quick` v3.1 run will almost surely STOP at the gate. After the smoke, read `power_A.tests` (LIN, FLOW and
SCALAR points: the fold's fail-fast pairs FLOWD with FLOW and SCALAR seed by seed) and
`power_A.collapse_FLOWD_seed0`.

```bash
cd <REPO_DIR>
export HF_HOME=<HF_HOME> HF_HUB_OFFLINE=1
ARGS=(--data-dir <FFM_DATA_DIR>
      --l1-parquet <ORDERBOOK_PARQUET_DIR>
      --work-dir <WORK_DIR>
      --reuse-cache-dir <CACHE_ROOT>          # optional, repeatable, read-only
      --contract-version v3_1)
.venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id flow-v3b "${ARGS[@]}"
nohup .venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --run-id flow-v3b "${ARGS[@]}" \
  > "<WORK_DIR>/flow-v3b.out" 2>&1 &
```


## v3.2 (Stage A: walk-forward on two-year fits, the generalization gate, research applied)

Contract `configs/flow_cause/chronos2_flow_cause_stage_a_v3_2.json` (v3.1 stays the record of flow-v3b). Observation,
data, arms, every SESOI, threshold and fold pass rule are v3.1's (`test_v32_changes_only_the_recorded_keys`). What
changes is in the contract's `v32_changes`, each with its reason.

### Why v3.1 stopped (flow-v3b, fold 0) and what it means (H0-H3)

flow-v3b fold 0 (train 2021, test 2022) STOPped at fail-fast: FLOWD s0 explained less than DEPTH_SHUF, -0.024
[-0.028, -0.020], while beating LIN (+0.015), FLOW (+0.028) and SCALAR (+0.122). Diagnostics (fit data only unless
stated; 2022 inputs only, no 2022 target, for H1):

- **H0 (within 2021).** On fold_0inner (fit data only) a new DEPTH_SHUF s0 against flow-v3b's FLOWD s0: FLOWD +0.017
  [-0.000, +0.033]. On fold 0's own validation tail (2021-12-08..12-31, the flow-v3b checkpoints): FLOWD -0.022
  [-0.039, -0.007] against DEPTH_SHUF, as on 2022 (-0.024). The sign flips between run pairs on 2021 data, so the
  2022 loss is not a 2022 shift: FLOWD vs DEPTH_SHUF is dominated by run-to-run (training) variance of about 0.02.
  Paired inside one checkpoint (fold_0inner FLOWD s0, inference only), real depth beats the donor's by +0.015
  [+0.008, +0.023], and zeroing depth costs 0.24: the depth module carries a large content-independent component
  and a small content effect.
- **H1 (shift; inputs only).** The 2022 book near the touch is 0.59x 2021's (book within 5 ticks; touch sizes
  0.64x; log near-touch book -0.85 SD under the 2021-fitted scale). It is real but not the driver (H0). Relative to
  each size's own causal 30-minute level the 2022 shift is 0.11 SD (touch 0.02) and about 1-2% of 2022 values fall
  outside 2021's 0.5-99.5% range (lever R30). (2023-2024 input distributions were also read for H1, inputs only,
  before the owner's 2023-2025 rule; no target of those years was read.)
- **H2 (over/underfit).** No overfitting: on fold 0 FLOWD's train pinball was not below DEPTH_SHUF's; on
  fold_0inner train 0.1078 vs out-of-time 0.1075 (LIN 0.1112 / 0.1088). Underfitting: FLOWD is only 3% better than
  LIN on its own training rows, and on foldA_inner every arm's best epoch is the cap (11 of 12) with train and
  validation pinball still falling together.
- **H3 (presentation).** Context-minute depth carries little linear or tree signal for r0_1 at one minute
  (fold_0inner, ridge / GBM R^2 on the inner test): LIN 0.553 / 0.619; + relative linear touch replenishment and book
  ratios 0.554 / 0.624; + delta over relative near-touch book (impact) 0.558 / 0.630; + raw log depth of the last
  context minute 0.554 / 0.628; LIND 0.560. Upper bound for the book's content: about 0.005-0.01 R^2. The
  hidden-minute queue flow carries 0.09 (lever Q) but is the move's effect.

### Data accounting and the walk-forward (owner decisions, 2026-12-17)

- Gating folds fit on at least about two years, expanding from `splits.fit_start` (one parameter; the corpus extension
  to 2020-12 moves it without editing the folds): **A** fits 2020-12-01..2022-12-31 (25 months) and tests 2023, **B**
  fits to 2023-12-31 and tests 2024; each needs at least 700 calendar days and 400 training sessions, and the corpus must
  reach `fit_start` (`stage_a3.fold_plan_v32`, `check_corpus_start`). PASS needs A then B to pass, then **C** (fit to 2024-12-31, test 2025-01..11) on its single
  look after freezing (run separately; deferred for v3.x contracts like v3's fold 3).
- **Fold 0** (fit 2020-12-01..2021-12-31, about 13 months, test 2022) is a reported, non-gating "data-starved" diagnostic, run after the gating folds.
- Disclosure: the structure was selected on fold A's fit data (foldA_inner, through 2022-12-30), and 2022 was seen in
  flow-v3a and flow-v3b, so fold 0 is less independent than A, B and C. Nothing from 2023-2025 was viewed.
- Frozen runs (smoke, every fold, the final run) train on every decision minute (`splits.train_stride_minutes` = 1) of
  every fit session. The iteration harness below used stride 2 (a per-session offset seeded by the session date) only
  to keep attempts at about the old row count.

### The generalization scorecard (selection metric) and the v3.2 smoke gate

The smoke trains LIN, FLOWD, DEPTH_SHUF, FLOW and SCALAR seed 0 on **foldA_inner**: fold A's fit window with its last
63 trading days (about Oct-Dec 2022; on the iteration corpus 2022-09-29..12-30) as the out-of-time block, after the inner fit's own
validation tail (early stopping) and the 5-day purge (`stage_a3.inner_split_v32`). `power_A` logs:

- the scorecard (`evaluate3.scorecard`): FLOWD s0's forward skill over LIN, DEPTH_SHUF and FLOW for the whole block,
  per half-month window (n days, n rows, bootstrap 90% interval; a window under 5 trading days is merged) and per
  regime slice (causal-sigma terciles cut on training rows; open hour to 10:30, midday, last hour from 15:00 ET; up and
  down rows, report only). The selection metric is the worst window. A window whose interval spans 0 is
  uninformative (neither pass nor fail);
- train vs out-of-time diagnostics (`evaluate3.generalization`) for FLOWD, DEPTH_SHUF and FLOW: forward pinball on the
  run's fixed training rows, the validation tail and the out-of-time block, LIN's on the same rows, the gap, the
  skill over LIN on training rows (underfit when negative) and the out-of-time / train ratio over LIN's;
- per-epoch learning curves (train and validation forward pinball at span 1 on fixed rows; `train.py` epoch
  `curves`, report only), the best epoch, whether it is the cap, and whether validation rose while train fell after it.

The gate (`stage_a3.smoke_gate_reasons_v32`, fail closed) STOPs before any fold, terminal for the run id, on v3.1's
items (FLOWD s0 below LIN, z collapse) and on: the depth swap test failing on FLOWD s0 (next section; the trained
DEPTH_SHUF is reported); a window whose whole 90% interval is below 0 against LIN; underfit (FLOWD's train pinball above
LIN's on the same rows, or the cap, not patience, ended its run); out-of-time / train
ratio over LIN's above `max_oot_ratio_over_lin` = 1.06 (every measured run sat at 1.014-1.033 with train and validation falling together; 1.06 allows about twice the largest excess).

### The depth control (lead decision, reviewed)

The trained DEPTH_SHUF arm no longer gates on its own; the **depth swap test** does (`decision.depth_swap`,
`evaluate3.swap_test`): every trained FLOWD seed scored on the fold's test rows with its real depth and with the
donor's depth (another session, same decision minute; the DEPTH_SHUF donor rule), forward and reverse; PASS needs
the one-sided 5% lower bound > 0 and every seed positive in both directions, and the forward point >= 0.005 (the
DEPTH_SHUF SESOI as a size floor). FLOWD must also not be confidently worse than the trained DEPTH_SHUF, and FLOWD
over FLOW (information value) still gates. The independent review (round 3) adjudicated this as a narrower claim, not
a more precise test of the same one: it measures reliance on which session's depth the model is fed. A model that
ignores depth, or reads only its presence, fails it (skill exactly 0; `test_swap_test_fails_a_model_that_does_not_read_depth_content`),
but it cannot by itself separate the minute's book from a session/regime fingerprint or from the penalty of depth
that disagrees with the tokens, and its reverse direction is near-mechanical. Two reported diagnostics address those
limits: the shifted swap (the same session's depth 30 minutes earlier) and FLOW against FLOWD fed the donor's depth.
Disclosure: this replaces a pre-registered primary after flow-v3b's fold-0 loss to DEPTH_SHUF.

### Budget scaled to data

Frozen runs (`training`): max_epochs 40 and patience 5 until 2026-12-18 (since then 60 epochs with the stopping rule of
"Training stability") on the fit data's chronologically last validation tail, the
best-validation-epoch state kept, an epoch covering `epoch_rows_fraction` = 0.2 of the fold's training rows
(`stage_a3.fold_budget_v32`, inside `steps_per_epoch_bounds`). A fold refuses before training if 40 x (steps x the
smoke's seconds per step + its evaluation and learning-curve seconds) + end-of-run seconds exceeds 1.5 x
`budget_hours_per_run` (8.0 h; 12.0 h at 60 epochs), so the clock never binds before the cap: fold B (about 240-260k
training rows, about 400 steps per epoch at about 1.5 s) is up to about 8 h at 40 epochs (about 12 h at 60). The smoke's underfit check STOPs when the cap, not patience,
ended FLOWD s0's run (v3.1: it used every epoch and its best epoch is within `patience` of the cap; v3.2: the next section's
rule).

### Training stability (lead and owner decisions, 2026-12-18)

The sweep's first noise floor (the base design, 4 seeds, 20 epochs) had an objective seed SD of 0.143, far above any
spread the discrimination check could beat. The seed SD of the full out-of-time block's mean skill (0.039 forward over
LIN, 0.101 reverse over REV_LIN) matched the worst-2-month statistic's (0.041, 0.103), so the noise comes from
training, not window sampling (the 2023 fallback blocks would not fix it). Three seeds peaked at the 20-epoch cap
while still descending; the fourth was stopped by patience 5 on a temporary plateau (best epoch 7, stopped at 12,
validation 0.503 against 0.42-0.43; its reverse skill 0.017 against 0.18-0.24).

One setting in every run: the noise floor, the sweep trials, the re-score, the confirmation, the walk-forward and the
final run (`flow_cause/stability.py`; all from `training` in the contract, in every frozen budget and run identity):

- **max_epochs 60, 80 since the settings sweep** (the contract's value); early stopping on the EMA validation loss decides when a run ends.
- **LR schedule** (searched, 2026-12-18 evening): a 1-epoch linear warmup, then one of cosine or linear decay to
  0.05x the learning rate at epoch 60, or reduce-on-plateau (x0.5 after 3 epochs without a 0.2% relative improvement,
  down to 0.05x). The base design uses the cosine. The first 60-epoch floor ran the plateau schedule with a 1e-6
  improvement bar: the validation loss crept 0.1-0.5% per epoch, so the rate never dropped and both seeds ran at the
  full rate to the cap (one cut short). The sweep now picks the schedule.
- **Weight decay** (searched, log 0.01-1.0): AdamW on weight matrices only; none on the flow gate, biases or norms.
- **EMA weights**: an exponential moving average of the trainable weights with a 2.5-epoch time constant (per-step
  decay 1 - 1/(2.5 x steps per epoch): 0.999 at fold B's ~400 steps, 0.9965 at the sweep block's 114), warmed up.
  Every evaluation (validation loss, readout, learning curves), the best-epoch selection and the saved state use the
  EMA weights; the optimizer steps the raw ones.
- **Stop**: not before 20 epochs (`min_epochs`, fixed: it protects against plateau kills such as the seed above
  without forcing long runs); then when 8 epochs passed without a new best (`patience`; under the plateau schedule
  also the rate at its floor), or at 60. Under a decay schedule the cut-short
  rule below is a weak check (the last 20% of epochs carry ~3% of the rate); the train-vs-LIN underfit test stays.
- **Sweep order** (2026-12-18 evening, owner): **no seed approach**: one fixed training seed, no config repeated
  across seeds anywhere. The base, then two regularization corners (strongest decay and dropout; resumable), then
  TPE: 20 trials over the settings in the space file (learning rate, LR schedule, weight decay, dropout, LoRA rank,
  VICReg), multivariate TPE whose 8 start-up trials include the base and the corners, cost cap 96 h. If
  neither corner meets the constraints the search stops and reports. Re-score: the top 5 and the base on the second
  out-of-time block (2022-04..06); the pick is the best worse-block value, kept only above the base's. **Pruning**
  (owner): every trial may train up to 40 epochs (the full runs stay at 60); Optuna's MedianPruner wrapped in PatientPruner cuts a trial from
  epoch 10 when it is below the median of earlier trials at the same epoch and has had no new best for 4 epochs; a
  trial still improving runs on; the base and the corners are never pruned; multivariate TPE learns from the pruned
  curves. Sampler, pruner, epochs and trial count are in the space file. The chosen settings are then trained in
  full (every row) in the Stage A walk-forward, which is the confirmation and the real test.
- **Checkpoint selection** (`training.checkpoint_selection` balanced, review round 2): the checkpoint, patience and the
  plateau count use the validation forward pinball plus the reverse loss, each over its epoch-0 value (both
  directions count equally); the cut-short tail stays on the validation loss. Replayed on the two base runs it is
  close to a no-op (the forward overfit is train vs out-of-time); the oot_ratio cap rests on the searched
  regularization.
- **Search space is config**: `configs/flow_cause/chronos2_flow_cause_sweep_space_v3_2.json` (or `--space <file>`)
  lists each setting's type, range or choices, base value and the contract fields it writes, plus the corners. Add
  or change a setting there; no code change. The file's hash is in the study guard (a changed space needs a new
  `--study-dir`).
- `budget_hours_per_run` 12.0 (was 8.0 at 40 epochs): the fold refusal bound follows the 60-epoch upper bound.

"Cut short" (`best_at_cap`, `training.truncation_rule`): a run is cut short only if it reached max_epochs AND its
running-best validation loss fell by more than 1% (relative) over its last 20% of epochs (still descending at the
end; flagged and reported, expected to be rare). Contracts without the schedule keep the patience-window rule. The
other underfit test is unchanged (FLOWD must beat LIN on its own training rows). Overfit guard: early stopping on
the EMA validation loss, plus the unchanged train vs out-of-time gap constraint.
In the settings sweep (40-epoch trials, search and re-score) "cut short" is recorded (`hit_cap`, `tail_improvement`) but is not a constraint: the rule is written for 60-epoch runs, and the base trial was still learning at its 40-epoch cap (-2.6% over its last 8 epochs), so enforcing it would mark nearly every trial infeasible. The chosen settings' 60-epoch training judges it.

The sweep's overfit ceiling is the space file's `search.max_oot_ratio_over_lin` (1.15; owner 2026-12-19), not the contract's 1.06 (set on 12-epoch runs still learning at their cap). In the first study 1.06 passed only the corner that learned nothing (ratio 1.008, worse than LIN on its own training rows) and failed the base (1.091) and the other corner (1.082), both above LIN in every out-of-time month. The sweep selects on out-of-time skill itself (worst months, two blocks); the ratio is recorded, and 1.15 only rejects a run that fits its training rows alone.

Later the same day (owner): **no gates and no stop rules in the sweep.** The objective alone ranks trials (Optuna gets no constraints); every check (overfit ratio, skill vs LIN, depth swap, underfit, collapse, cut short) is recorded per trial for the report. Overfitting is handled inside each run by early stopping on the out-of-time EMA validation loss (best checkpoint kept), and the pruner cuts clear losers in epochs 10-19. The corners, the early-infeasible stop and the automatic 2023 fallback no longer stop the study; the re-score on block P and the 60-epoch training of the pick remain the checks.

The first 60-epoch study's noise floor (the base design at several seeds) and its stability targets are removed
(owner 2026-12-18: no seed approach); its two finished seeds are recorded in the contract's change log.

### Attempts (foldA_inner, seed 0 unless stated; stride 2; v3.1 budget 91 steps x 12 epochs)

One lever per attempt, each on top of v3.1's configuration; DEPTH_SHUF trained under the same lever (paired); FLOW
and LIN shared (no depth module). Skill = 1 - pinball(FLOWD) / pinball(control) on r0_1, out-of-time block.

| attempt | seed | FLOWD vs DS [90%] / worst window | vs LIN / worst window | vs FLOW / worst window | worst regime slice vs LIN | rank | train / OOT pinball (LIN) | skill vs LIN on train | OOT/train over LIN | best epoch (cap?) |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE (v3.1 presentation) | 0 | +0.001 [-0.005, +0.008] / -0.023 (loses 2022-10-b) | -0.004 [-0.016, +0.007] / -0.054 (loses 2022-10-b) | +0.004 [-0.003, +0.011] / -0.018 (loses 2022-10-b) | -0.037 | 25.07 | 0.1064 / 0.1115 (0.1084 / 0.111) | +0.019 | 1.0238 | 11 (True) |
| Q hidden queue flow* | 0 | -0.018 [-0.027, -0.008] / -0.042 (loses 2022-11-b, 2022-12-a, 2022-12-b) | -0.024 [-0.033, -0.016] / -0.040 (loses 2022-10-a, 2022-10-b, 2022-11-b, 2022-12-a) | - | -0.039 | 19.03 | 0.1091 / 0.1137 (0.1084 / 0.111) | -0.006 | 1.0177 | 7 (False) |
| LR5 linear relative best sizes | 0 | -0.016 [-0.026, -0.007] / -0.054 (loses 2022-10-b, 2022-11-a) | -0.000 [-0.011, +0.010] / -0.036 (loses 2022-10-b) | +0.008 [+0.001, +0.016] / -0.001 | -0.030 | 24.75 | 0.1069 / 0.111 (0.1084 / 0.111) | +0.014 | 1.0143 | 11 (True) |

\* Q: hidden-minute queue flow; its DEPTH_SHUF comparison is against BASE's trained DEPTH_SHUF (unpaired: Q was stopped
before its own); excluded by the leak rule (Research applied). Every run: foldA_inner, stride 2 (55,192 training
rows), v3.1's budget (91 steps x 12 epochs, patience 3). Best epochs: BASE FLOWD 11, DEPTH_SHUF 11, FLOW 10; LR5 FLOWD 11,
DEPTH_SHUF 8; Q FLOWD 7. Every run whose best epoch was 11 was stopped by the cap (underfit by the clock), so these
comparisons are not conclusive: the owner raised the cap to 40 epochs with patience 5, the 40-epoch reruns were
stopped by the freeze decision, and R30 / L5 were not run. Windows: half-month blocks of the out-of-time block
(2022-10-06..12-30); a window "loses" when its whole 90% interval is below 0.


### Research applied

Each paper: what it says, the design decision it drove, the attempt and number that tested it, and the outcome.

- **Cont, Kukanov & Stoikov 2014 (arXiv 1011.6402), "The price impact of order book events".** Over short intervals the
  mid-price change is about linear in the order-flow imbalance (OFI) at the best quotes, with a slope inversely
  proportional to the depth at the best quotes; the relation survives when only events that do not change the best
  price are counted.
  - Earlier versions (kept): OFI and AD are baselines and reverse targets, never inputs (`ofi.py`, cases checked by
    hand and against an event-by-event reference); the parity baselines LIN_OFI_P / LIN_OFI_DEPTH_P read only what
    the forward view has (OFI from end-of-minute touch sizes, delta / AD_P) while the paper's in-span OFI is a reported
    ceiling; the "learn it, don't beat it" rule (non-inferiority to LIN_OFI_DEPTH_P at 2% of its own skill); the
    1/depth impact-slope check (slope of the predicted median move on OFI by AD quintile tracks the realized slope);
    the time-bin alignment checks (`test_token_minute_k_is_minute_t_minus_64_plus_k`, the OFI window tests).
  - v3.2 lever **Q** (the exclusion test): re-admit, in hidden minutes only, the same-level queue add/remove at the
    unchanged best quote. Rule written before measuring (temp record, quoted in the contract): the original gate
    (standalone < 0.05, gain < 0.01), else the purpose test (invariance, path control >= 0.5, reviewer adjudication).
    Measured on fold-0 fit data: standalone R^2 0.365, gain over [hidden delta + 5-s aggressor] 0.091 (fails the
    gate); gain over that plus the zeroed path information 0.071 (ratio 0.78); invariance tests pass by
    construction. The independent review adjudicated it an EFFECT: the channel exists only while the touch persists
    (an emptied level is a death, a new one a birth), so its signed imbalance scales with the ticks moved (a synthetic
    up-walk of 2 / 5 ticks gives +54 / +165, the down-walk -54 / -165), `rem` mixes cancels with the fills already in
    delta, and it would break the parity of every LIN baseline and turn `ofi_from_zf` into a pass-through. Attempt
    (foldA_inner, FLOWD s0 only, stopped before its DEPTH_SHUF): FLOWD vs LIN -0.024 [-0.033, -0.016], stopped by patience at epoch 7 (not cap-limited). **Excluded** (`check_model_options`
    refuses it); hidden-minute depth stays all zero.
- **The atsez/lob-order-flow-imbalance replication.** Reproduces the OFI regression and scales impact by depth measured
  relative to normal: OFI over a causal trailing 300-second mean of best-level depth.
  - v3.2 lever **R30**: every depth size over its own causal trailing 30-minute level (per session, channel and bin;
    `dataset3.relative_denominators`), log scale. Input shift first (inputs only): with the 2021-fitted v3.1 scale the
    near-touch book (log book_rel) sat 0.79 SD below 2021 in 2022 (touch 0.28 SD); relative to its trailing level it
    is 0.11 SD (touch 0.02), and the share of values outside 2021's 0.5-99.5% range drops to about 1-2%. Attempt:
    not run to completion (its 12-epoch FLOWD finished; its DEPTH_SHUF and the 40-epoch rerun were stopped by the freeze). **Not pursued:** H0 found no 2021->2022 shift behind the fold-0 loss (training variance), which removes the reason for it.
  - v3.2 lever **LR5** (with Gould & Bonart): the best bid and ask sizes over their causal trailing 5-minute level,
    LINEAR (two extra touch-series channels, capped at 20x), beside the log channels. Attempt: FLOWD vs its trained DEPTH_SHUF -0.016 [-0.026, -0.007], vs LIN -0.000 [-0.011, +0.010], vs FLOW +0.008 [+0.001, +0.016] (12 epochs, FLOWD at the cap). **Not kept.**
- **Gould & Bonart 2016 (arXiv 1512.03492), "Queue imbalance as a one-tick-ahead price predictor".** The imbalance of
  the best queues predicts the next mid move, with the power concentrated at extreme imbalance. Decision: the
  imbalance itself is a hand feature and is not added; the span-start best-level sizes reach the model linearly
  (lever LR5) so the network can form it. Tested by LR5 above.
- **Multi-level OFI (Xu, Gould & Howison).** Levels beyond the first add explanatory power with sharply diminishing
  returns; most is in the first few levels. v3.2 lever **L5**: depth restricted to the first 5 levels per side from
  the touch (book and persisting-level flux) plus the touch series; the +-64-bin vwap-frame block is zeroed (fewer
  effective inputs: the overfitting lever). Attempt: not run (the owner froze one design before its attempt).. **Not pursued.**


### Data-scaling check (information only)

Skipped for now (owner); it can run later as information only (25 / 50 / 100% of foldA_inner's fit sessions, nested, seed 20261217, stride 1; FLOWD and DEPTH_SHUF seed 0).

### Chosen configuration

One design, with depth, fully trained (owner, 2026-12-17): v3.1's C4 configuration (alpha init 1.0, the linear delta
channel, VICReg var 0.3 / cov 0.03), the depth module as is (every presentation lever off), max_epochs 40 / patience 5 (from 2026-12-18 the 60-epoch
setting of "Training stability"),
the rows-scaled budget, the walk-forward from 2020-12-01 on the extended corpus. Why: the swap test showed the base
design reads depth content out of time (+0.015 [+0.008, +0.023]); H0 found no 2021->2022 shift (training variance),
removing the main reason for R30; every base attempt was cut at the 12-epoch cap, so its tie with LIN is
inconclusive.

Settings sweep (contract `settings_sweep`; `scripts/chronos/chronos2_flow_cause_sweep.py`, `flow_cause/sweep32.py`):
16 Optuna trials (lead, 2026-12-18; narrowed from 24 over seven settings) over the learning rate (0.3x-3x), LoRA rank
{4, 8, 16}, VICReg var [0.1, 1.0] (cov tied at 0.1 x var, the base design's ratio) and dropout [0, 0.2] on the token
embedding; the depth-module width (1.0) and the span-1 weight (0.55) are fixed at the base design's values. The
attempts showed VICReg and the learning-rate scale move the model (rank 14.8 -> 37.6, skill -0.24 -> -0.005).

**Sweep objective = out-of-time generalization (worst month, worst regime, worst period), both directions.** Per
direction, the mean of the two worst calendar months' skill on the out-of-time block (forward over LIN, reverse over
REV_LIN; months of at least 5 sessions; the mean of the two worst is smoother than the hard minimum, which is
reported) minus a regime penalty, max(0, -(mean of the two worst regime slices: causal-sigma terciles, open hour /
midday / last hour, up / down r0)); the value is the sum of the two directions and is always finite when the metrics
are (a missing metric FAILs the trial). The depth swap is NOT rewarded (a model fragile to wrong depth would raise
it without predicting better); it is a constraint. Constraints go to Optuna's constrained TPE as continuous margins
(rank, the overfit ratio, skill over LIN, the worst half-month window's upper bound, the forward swap's floor and
lower bound, the reverse swap, the reverse head over REV_PRICE, underfit, collapse, and the cut-short rule), so TPE
learns toward the feasible region; the re-score, the pick and the confirmation select only fully feasible runs.
Search trials: seed 0, stride 2, the contract's 60 epochs with the frozen runs' schedule, EMA, min epochs and
stopping rule, the cut-short constraint enforced (owner 2026-12-18; this replaced a 20-epoch search cap and its
fast-learner bias), not pruned. Hyperband considered (epochs 10 to 60, factor 3); rejected at n=16 because at 16
trials its two brackets hand the constrained TPE about 8 trials each (under TPE's 10 start-up trials: random search)
and a simulation left about 5 of 16 trials complete, starving the pre-registered discrimination check (8 completed)
and fallback rule (3 feasible after 12). Cost is bounded instead (`sweep32.cost_gate`): after the noise floor, its
mean measured hours per run x the remaining trials must be at most 72 h, else the search stops and reports. Trial 0 is the base design; then the base design runs at seeds 1-3 with the same scoring (the
noise floor: the seed SD of the objective and of each term; it must meet the stability targets of "Training
stability"). After 8 completed trials the objective's SD across
trials must be at least 2x the seed SD, else the search stops. The top 5 feasible trials are re-scored with seed 1 at
the contract's max_epochs (cap enforced) on block A and on a second out-of-time block from another period (block P); the pick is the
best MINIMUM of the two blocks among trials feasible on both; the pick is confirmed with seed 2 at stride 1 and the
contract's max_epochs on block A (the first feasible confirmation in the pick's order is frozen; if none, the base design stays).
Bias, noted: the equal-epoch pruner favours fast learners; the full-length two-block re-score is the
guard. Pre-registered: the walk-forward runs ONCE on the chosen settings; no retuning after any 2023-2025 result.

### Sweep data and its consequence for the walk-forward

Pre-registered before any sweep result (`settings_sweep.blocks`, `settings_sweep.fallback`):

| design | block A (fit / out of time) | block P (fit / out of time) | gating folds |
|---|---|---|---|
| primary | 2020-12-01..2022-09-30 / 2022-10..12 | ..2022-03-31 / 2022-04..06 | A (2023), B (2024); C one look |
| fallback | 2020-12-01..2023-06-30 / 2023-07..12 | ..2022-12-31 / 2023-01..03 | B (2024), C (2025, one look, gating); A reported |

The fallback triggers if the discrimination check fails or fewer than 3 trials are feasible after 12; it runs under a
new study name (the old study stays in the DB) with the noise floor re-run. 2024 and 2025 are never touched by the
sweep in either design; using 2024 is not allowed (it would leave only 2025 clean). The fold-role change is a
contract edit made only if the fallback triggers. Each block is a fold record from `splits.fit_start` with the purge
(`sweep32.sweep_blocks` refuses a block that reaches the design's first untouched fold or 2024).

### Running v3.2

Same arguments as v3.1 plus the extended data dir and caches, `--contract-version v3_2` and a new run id. The builder
refuses a corpus that does not reach `splits.fit_start` (2020-12-01) or a gating fold with fewer than 400 training
sessions, so the pre-extension data dir is refused.

```bash
cd <REPO_DIR>
export HF_HOME=<HF_HOME> HF_HUB_OFFLINE=1
COMMON=(--data-dir <EXTENDED_DATA_DIR> --l1-parquet <ORDERBOOK_PARQUET_DIR> --reuse-cache-dir <EXTENDED_CACHE_ROOT>)
# 1. the settings sweep (settings_sweep.blocks.primary), then the re-score, the confirmation and the summary; resumable
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_sweep.py search --n-trials 16 --study-dir <STUDY_DIR> --work-dir <WORK_DIR> "${COMMON[@]}"
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_sweep.py rescore --top 5 --study-dir <STUDY_DIR> --work-dir <WORK_DIR> "${COMMON[@]}"
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_sweep.py confirm --study-dir <STUDY_DIR> --work-dir <WORK_DIR> "${COMMON[@]}"
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_sweep.py summary --study-dir <STUDY_DIR> --work-dir <WORK_DIR> "${COMMON[@]}"
# 2. after the pick is written into the contract: the smoke (foldA_inner gate), then the walk-forward, once
ARGS=(--work-dir <WORK_DIR> "${COMMON[@]}" --contract-version v3_2)
.venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id <RUN_ID> "${ARGS[@]}"
nohup .venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --run-id <RUN_ID> "${ARGS[@]}" \
  > "<WORK_DIR>/<RUN_ID>.out" 2>&1 &
```

After the smoke read `power_A`: `depth_swap` (forward and reverse), `scorecard.pairs.LIN` (worst window and its
interval), `generalization_FLOWD_seed0` (train vs out of time, best epoch, cap) and `collapse_FLOWD_seed0`.

### The simple walk-forward and the full training (what was run)

`configs/flow_cause/simple_walk_forward.json` fixes the plan: the contract's settings are the sweep's trial 16; per year
only LIN, FLOWD and GEOM train, one seed; a year that does not pass ends the run. The dropped controls are listed under
`not_run`.

```bash
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_simple.py --run-id <RUN_ID> --reuse-run <CHECKPOINT_RUN_DIR> --work-dir <WORK_DIR> "${COMMON[@]}"
# after 2023, 2024 and 2025 all passed, in the same run id: the full 2021-2025 model
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_simple.py --final --run-id <RUN_ID> --work-dir <WORK_DIR> "${COMMON[@]}"
```

| test year | skill over LIN | skill over price only | weakest half-month over LIN | test / train error | outcome |
|---|---|---|---|---|---|
| 2023 | 13.0% | 46.8% | 9.2% | 1.03 | PASS |
| 2024 | 15.6% | 50.3% | 13.6% | 0.96 | PASS |
| 2025 | 15.0% | 45.2% | 7.4% | 1.10 | PASS |

Limits: one seed per year; the price-only parent saw prices up to mid-2025, so no year is fully unseen by the price side.
The full model holds out every 21st session for early stopping. Those days lie between training days, so their loss picks
the epoch and is not out-of-time evidence; the walk-forward is. The runner now exports it only if its features improved,
did not collapse and it was not cut short (`final_reasons`). That rule was added after the first full run started, which
checked only the first item: apply `final_reasons` to that run before using its checkpoint.

### Bring your own data

No market data is in the repository. `configs/flow_cause/` holds contracts, the retention reference (the embedding
of a synthetic fixture, `price_cache.retention_fixture()`) and `depth_check_reference.json` (per-day aggregate match
rates of the book reconstruction check: counts and fractions only). The tests use synthetic fixtures only
(`tests/flow_cause_synthetic.py`). Caches, checkpoints and run outputs are written under `--work-dir` and never
committed.

Every location is an argument or an environment variable (fallbacks in brackets, relative to `--data-dir` or the repo):

| What | CLI | Env | Fallback |
|---|---|---|---|
| data dir | `--data-dir` | `FFM_FLOW_DATA_DIR` | `<repo>/data` |
| 1-minute bars CSV | `--price-csv` | `FFM_FLOW_PRICE_CSV` | `<data-dir>/NQ_1min.csv` (+ `.manifest.json` beside it) |
| per-day flow store | `--store-root` | `FFM_FLOW_STORE_ROOT` | `<data-dir>/derived/NQ` |
| order-book parquet root | `--l1-parquet` | `FFM_FLOW_L1_PARQUET` | `<data-dir>/nq_l2_parquet` |
| work dir (caches, runs) | `--work-dir` | `FFM_FLOW_WORK_DIR` | `<repo>/temp/chronos2_flow_cause` |
| read-only cache roots | `--reuse-cache-dir` (repeatable) | - | none |
| Chronos-2 Small snapshot | `--base-snapshot` | `FFM_FLOW_BASE_SNAPSHOT` | `$HF_HOME/hub/models--autogluon--chronos-2-small/snapshots/<rev>` |
| Mask parent checkpoint | `--parent-dir` | `FFM_FLOW_PARENT` | `<repo>/checkpoints/chronos2_mask_full` |

`test_cli_reads_only_the_paths_it_is_given` runs the CLI on a synthetic tree in a temp dir with every path passed and
asserts that every file it opens is under those paths (or the repo's contracts and source).

Input schema:

- **1-minute bars CSV:** columns `datetime,open,high,low,close,volume`; `datetime` is the bar OPEN in UTC
  (`2021-04-25 22:00:00+00:00`), strictly increasing, back-adjusted continuous contract; a manifest JSON beside it
  (`<csv>.manifest.json`) whose `output_sha256` is the CSV's sha256 (checked at preflight).
- **Flow store** (`--store-root`, format 5): `manifest.json` (`flow.days`, per-day `contract`, `gaps.l1`/`gaps.l2`),
  `flow/<day>.json.gz` with per-minute `t, bv, sv, volume, trades, vwap, high, low, maxPrint, sizes, vap, sideless,
  auction, l1Events` (`store.py`), and `days/<day>.json.gz` naming each day's L1/L2 parquet file and row group.
- **Order-book parquet** (`--l1-parquet`): `l1/` and `l2/` monthly files, one row group per ET day. L1 columns
  `ts, type, price, vol` (type 0 bid quote, 1 ask quote, 2 trade); L2 columns `ts, side, price, vol, depth, act`; `ts` in UTC
  microseconds.

Instrument assumptions. Parameters: every path above, the contract's `universe` dates, `splits.fit_start`, the fold
dates, spans, decision window and every training and evaluation number. NQ-specific constants in code (not cheap to
lift; change them in one place for another instrument): `store.TICK = 0.25`, the ET clock (`store.ET`,
America/New_York), the 08:00-16:00 ET minute grid and RTH decisions 09:35-16:00 (`features.py`: `GRID_START`,
`GRID_MINUTES`, `RTH_START_INDEX`, `FIRST_DECISION`, `LAST_DECISION`), the CSV contract-code rule
(`store.csv_contract_code`, `NQ` + month + year digit), the CSV load boundary (`Runner.bars`, 2025-12-01) and the
default file names (`NQ_1min.csv`, `derived/NQ`, `nq_l2_parquet`).

Check the book reconstruction on your own data first (positive control; writes aggregate match rates only):

```bash
.venv/bin/python -I scripts/chronos/chronos2_flow_cause_depth_check.py --parquet <ORDERBOOK_PARQUET_DIR> \
  --days 2021-03-11 2021-06-15 --out <WORK_DIR>/depth_check.json
```

Extending the corpus backward from your own order-book parquet (`scripts/chronos/chronos2_flow_cause_data_ext.py`,
`futures_foundation/flow_data_ext/`; every path an argument): `bars` groups prints into open-labelled 1-minute bars
over Globex hours, back-adjusts them by offset(old) = offset(new) + spread at each roll, validates them against the
existing CSV on an overlap window and refuses to write if the pre-registered agreement gate fails; `store` merges the
replay stores; `datadir` lays out `<dir>/NQ_1min.csv` (+ manifest) and `derived/NQ`; `caches` and `price` build the
feature, depth, OFI and price caches for the new universe (new identities, so nothing is silently reused).

Compare its rank and hand-off match rates with `configs/flow_cause/depth_check_reference.json` (rank match about
0.999 at every depth for a sound book).


## Order-book reconstruction (v3)

Code: `flow_cause/depth_book.py` (book), `flow_cause/depth_features.py` (per-minute arrays and cache),
positive control `scripts/chronos/chronos2_flow_cause_depth_check.py` (reference output
`configs/flow_cause/depth_check_reference.json`).

Source semantics, established from the data (not assumed):

- `l2` never carries the touch. Its `depth` d is the rank of the price behind the L1 touch: depth 1 is
  the first level behind the best bid/ask (in RTH, 97-99% of depth-d events sit d ticks behind the L1
  touch). The full book is the L1 touch plus the L2 levels behind it. The literal check "reconstructed
  best bid/ask == L1 quote" is therefore impossible by construction, and positional (MBP-style)
  replays fail (27% price match, ordering violations in most states).
- L2 is keyed by price: `add` and `update` upsert the size at a price, `remove` deletes it. `depth` is
  only the rank at that moment and is not re-announced when the touch moves.
- When the touch improves, the old touch level moves behind it (seeded with its last L1 size until an
  L2 upsert arrives); when the touch retreats onto a price, that price migrates from L2 to the touch,
  and L2 entries at or through the touch are stale and dropped.
- The view is about ten levels: adds/removes of new prices at depth >= 9 are visibility edges, not
  liquidity. Bins beyond the tenth level are unobserved (an observed mask is cached), not zero.
- L1 and L2 timestamps are synchronised to well under a millisecond (shifting either stream by 0.1 ms
  lowers every consistency score).

Positive control (RTH 09:30-16:00 ET, replay from 00:00 ET), raw and "quiet" (no touch change, resp. no
L2 event at that price, within +-tau):

| day | rank check raw (n) | rank, quiet 20 ms | handoff raw (n) | handoff, quiet 20 / 200 ms |
|---|---|---|---|---|
| 2021-03-11 | 99.99% (1.17M) | 100.00% | 96.0% (161k) | 97.7% / 98.9% |
| 2022-01-18 | 99.94% (4.06M) | 100.00% | 98.0% (937k) | 98.9% / 98.7% |
| 2022-06-07 | 99.30% (2.63M) | 100.00% | 97.4% (673k) | 99.1% / 99.3% |
| 2023-11-13 | 99.97% (2.08M) | 100.00% | 97.5% (369k) | 98.8% / 98.9% |
| 2025-09-09 | 99.95% (2.66M) | 100.00% | 98.0% (554k) | 99.0% / 99.0% |

- Rank check: every L2 `update` behind the touch names a depth; it must equal the price's rank among
  the reconstructed live levels behind the touch.
- Handoff check: when the touch retreats onto a price, the new L1 size must equal the reconstructed L2
  size there just before (the only place where L1 and L2 describe the same level).
- Reading: the semantics are right (rank 100% when quiet); the residual (about 1% of handoffs even when
  quiet, 2-4% raw) is the two streams' asynchrony at the instant a level changes hands, and it does
  not block. The touch itself is always the L1 quote, so the touch sizes match L1 by construction.

Depth cache: 1169 days (2021-05-03..2025-11-30, the store's flow days), 513 MB on the SSD
(`<work>/cache/depth/<identity>`), built in 2.9 h with 7 workers (about 26 s per day per worker; the
replay is pure Python). Per day: `book_end [480,2,67]`, `obs_end [480,2,67]`, `book_rel_end [480,2,16]`,
`touch_off_end [480,2]`, `flux [480,4,67]`, `flux_rel [480,4,16]`, `touch [480,12,10]` (5-second steps),
`valid [480]`, `agg_sp [386,4,4]`, `agg_ladder_sp [386,4,3,67]` (spans 1, 2, 3, 5; span 5 equals the v2
cache). Every snapshot is the state after events with `ts <` its time; minute m holds events in
`[t_m, t_m + 60 s)`.
