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
cd "/Volumes/CRUZ SSD/ffm-orderflow-depth"
export HF_HOME="/Volumes/CRUZ SSD/ffm-flow-work/hf" HF_HUB_OFFLINE=1
PY=.venv/bin/python
ARGS=(--data-dir "/Volumes/CRUZ SSD/Futures-Foundation-Model/data"
      --l1-parquet "/Volumes/CRUZ SSD/nq_orderbook/nq_l2_parquet"
      --work-dir "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause_v3"
      --reuse-cache-dir "/Volumes/CRUZ SSD/ffm-orderflow/temp/chronos2_flow_cause/cache"
      --reuse-cache-dir "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause/cache"
      --contract-version v3)
RUN=<new run id>
"$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id $RUN "${ARGS[@]}"
# read state.json smoke_A (seconds_per_step with both views, end_of_run_seconds, zero_move_share_train,
# span_weights) and power_A (baselines: the bar before training; noninferiority_seed0), then
# (same run id resumes past the smoke):
nohup "$PY" -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --run-id $RUN "${ARGS[@]}" \
  > "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause_v3/$RUN.out" 2>&1 &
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
cd "/Volumes/CRUZ SSD/ffm-orderflow-depth"
export HF_HOME="/Volumes/CRUZ SSD/ffm-flow-work/hf" HF_HUB_OFFLINE=1
ARGS=(--data-dir "/Volumes/CRUZ SSD/Futures-Foundation-Model/data"
      --l1-parquet "/Volumes/CRUZ SSD/nq_orderbook/nq_l2_parquet"
      --work-dir "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause_v3"
      --reuse-cache-dir "/Volumes/CRUZ SSD/ffm-orderflow/temp/chronos2_flow_cause/cache"
      --reuse-cache-dir "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause/cache"
      --contract-version v3_1)
.venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --smoke-only --run-id flow-v3b "${ARGS[@]}"
nohup .venv/bin/python -I scripts/chronos/chronos2_ssl_flow_cause.py run --stage A --run-id flow-v3b "${ARGS[@]}" \
  > "/Volumes/CRUZ SSD/ffm-orderflow-depth/temp/chronos2_flow_cause_v3/flow-v3b.out" 2>&1 &
```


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
