#!/usr/bin/env python3
"""Probe Atlas for flow-cause checkpoints (report-only; gates nothing).

``run``: one exported checkpoint. (1) Retention: the stock 9x4 atlas through the flow checkpoint
directory and, independently, through the Mask directory, matched real/shuffle/random controls;
non-NQ rows must be bit-identical (exit 2 otherwise). (2) The NQ order-flow atlas, its own NQ-only
run: the Mask REG embedding vs ``z_joint`` and ``z_flow`` (A) / ``z_hist`` (C), plus ``z_price``
as a matched 1-min baseline, on identical NQ pivot rows where flow exists, fit on 2021-05..2023,
scored on 2024 (through 2025-11 only with ``--eval-through-2025-11``, which reads fold 3's
one-shot window). Logic and rules:
``futures_foundation/finetune/classifiers/chronos2/flow_cause_atlas.py``.

``after-folds``: waits until a run's stage has its development outcome and the run is no longer
running, then runs ``run`` on every exported dev-fold checkpoint (folds 0-2). It only reads the
run directory and writes elsewhere.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from futures_foundation.finetune.classifiers.chronos2 import flow_cause_atlas as fa  # noqa: E402

WRAPPER = ROOT / "scripts" / "chronos" / "chronos2_probe_atlas.py"
ATLAS = ROOT / "scripts" / "probe_atlas.py"
DEFAULT_WORK = ROOT / "temp" / "chronos2_flow_cause"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _atlas_module(args, *, eval_start: str, extra: dict | None = None):
    env = {"FFM_ROOT": str(ROOT), "DATA_DIR": str(args.data_dir), "TREND_LABELS": str(args.labels),
           "ATLAS_BACKBONE": "chronos2", "ATLAS_WINDOW": "256", "ATLAS_POOL": "reg", "ATLAS_EVAL_START": eval_start,
           "ATLAS_BATCH": str(args.batch_series), "ATLAS_CHUNK": str(args.chunk_windows), "DEVICE": args.device,
           "PYTORCH_ENABLE_MPS_FALLBACK": "1", "ATLAS_TRAIN_PER_STREAM": "6000", "ATLAS_EVAL_PER_STREAM": "3000",
           "ATLAS_HORIZONS": "5,10,20,50", "ATLAS_CONTROL": "real", **(extra or {})}
    os.environ.update(env)
    os.environ.pop("ATLAS_OUT", None)
    return _load(f"flow_atlas_probe_atlas_{eval_start}", ATLAS)


def retention(args, ckpt: Path, out: Path) -> dict:
    atlas_dir = out / "atlas_9x4"
    runs = []
    for item in fa.retention_plan(ckpt, args.mask_checkpoint):
        cmd = [sys.executable, str(WRAPPER), "--checkpoint", item["checkpoint"], "--base-snapshot", str(args.base_snapshot),
               "--name", item["name"], "--data-dir", str(args.data_dir), "--labels", str(args.labels),
               "--out-dir", str(atlas_dir), "--device", args.device, "--control", item["control"], "--window", "256"]
        print(f"[flow-atlas] retention atlas {item['name']} control={item['control']}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        runs.append({**item, "result": str(atlas_dir / f"{item['name']}_{item['control']}.json"),
                     "cache": str(atlas_dir / f"{item['name']}_{item['control']}_emb.npy")})
    atlas = _atlas_module(args, eval_start="2025-01-01")
    _, keys, fields = atlas._load_pool()
    pool_sha = atlas._pool_sha256(keys)
    per_control = {}
    for control in fa.CONTROLS:
        flow_run, mask_run = [r for r in runs if r["control"] == control]
        for item in (flow_run, mask_run):                       # stream labels bound to both caches
            fa.check_cache_pool(Path(item["cache"] + ".pool.json"), pool_sha)
        per_control[control] = fa.compare_retention(np.load(flow_run["cache"]), np.load(mask_run["cache"]),
                                                    fields["stream"])
    return {"runs": runs, "per_control": per_control,
            "non_flow_bit_identical": all(c["non_flow_bit_identical"] for c in per_control.values()),
            "pool_sha256": pool_sha,
            "statement": "non-NQ streams have no flow: the flow checkpoint's 9x4 atlas there is the price embedding "
                         "through its top-level adapter (a byte copy of the Mask adapter) and must be bit-identical "
                         "to the Mask baseline, embedded independently, under every control. It is a loader and "
                         "determinism check at float16 (the atlas loads only the top-level adapter, so flow/ cannot "
                         "reach it); it runs the stock 9x4 atlas, 2025 OHLCV included, and reads no flow"}


def nq_order_flow_atlas(args, ckpt: Path, report_path: Path, stage: str, sources: tuple, out: Path,
                        eval_window: tuple) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
    wrapper = _load("flow_atlas_wrapper", WRAPPER)
    base = wrapper._base_identity(str(args.mask_checkpoint), args.base_snapshot)
    mask_sha = wrapper._tree_sha256(Path(args.mask_checkpoint))
    atlas = _atlas_module(args, eval_start=eval_window[0], extra={
        "CKPT_SHA256": mask_sha, **{f"ATLAS_{k.upper()}": base[k] for k in
                                    ("base_revision", "base_weights_sha256", "base_config_sha256")}})
    bars, keys, fields, close_ms, counts = fa.build_nq_pool(atlas, stage, eval_window=eval_window)
    encoder = fa.controlled_encoder_class().load(ckpt, report_path, args.base_snapshot, device=args.device)
    flow_dir = args.flow_data_dir or args.data_dir
    kwargs = {"store_root": flow_dir / "derived" / "NQ", "parquet_root": args.l1_parquet,
              "bars": fx.load_csv_bars(flow_dir / "NQ_1min.csv", eval_window[1]),
              "roll_adjustments": json.loads((flow_dir / "NQ_1min.csv.manifest.json").read_text())["roll_adjustments"]}
    flow = fa.embed_flow_rows(encoder, close_ms, sources, controls=fa.CONTROLS, embed_day_kwargs=kwargs)
    keep = flow["matched"]
    keys, fields, close_ms = fa.subset_pool(keys, fields, close_ms, keep)
    arms = {"mask": {}, **{s: {c: flow["embeddings"][c][s][keep] for c in fa.CONTROLS} for s in sources},
            "z_price": {"real": flow["z_price"][keep]}}   # price only: the flow controls do not touch it
    for control in fa.CONTROLS:
        atlas.CONTROL = control
        atlas.EMB_CACHE = out / "nq_order_flow" / f"mask_{control}_emb.npy"
        with wrapper._runtime_checkpoint(str(args.mask_checkpoint), base_revision=base["base_revision"],
                                         base_snapshot=args.base_snapshot) as runtime:
            atlas.LOAD_CKPT_PATH = str(runtime)
            arms["mask"][control] = np.asarray(atlas._embeddings(bars, keys))
    one = fields["stream"] == "NQ@1min"
    zp, mk = flow["z_price"][keep][one], arms["mask"]["real"][one].astype(np.float32)
    cos = (zp * mk).sum(1) / np.maximum(np.linalg.norm(zp, axis=1) * np.linalg.norm(mk, axis=1), 1e-12)
    probes, train, evaluate = fa.capture_probes(atlas, bars, keys, fields, eval_window=eval_window)
    result = fa.paired_probes(atlas, probes, train, evaluate, arms, fields["stream"], fa.et_days(close_ms),
                              draws=args.draws)
    state = {k: v[keep] for k, v in flow["flow_state"].items()}
    flow_probes = fa.flow_probe_table(state, fields["forward_return"], close_ms, train, evaluate)
    flow_result = fa.paired_probes(atlas, flow_probes, train, evaluate, arms, fields["stream"],
                                   fa.et_days(close_ms), draws=args.draws)
    # headline: NQ@1min rows only, probes refit on that stream alone (like-for-like 1-min comparison)
    keys_1m, fields_1m, close_1m = fa.subset_pool(keys, fields, close_ms, one)
    arms_1m = {a: {c: m[one] for c, m in by_c.items()} for a, by_c in arms.items()}
    probes_1m, train_1m, eval_1m = fa.capture_probes(atlas, bars, keys_1m, fields_1m, eval_window=eval_window)
    state_1m = {k: v[one] for k, v in state.items()}
    days_1m = fa.et_days(close_1m)
    headline = {
        "stream": fa.HEADLINE_STREAM,
        **fa.paired_probes(atlas, probes_1m, train_1m, eval_1m, arms_1m, fields_1m["stream"], days_1m, draws=args.draws),
        "flow_probes": fa.paired_probes(atlas, fa.flow_probe_table(state_1m, fields_1m["forward_return"], close_1m,
                                                                   train_1m, eval_1m),
                                        train_1m, eval_1m, arms_1m, fields_1m["stream"], days_1m,
                                        draws=args.draws)["probes"],
    }
    kept = {s: {"fit": int((train & (fields["stream"] == s)).sum()), "eval": int((evaluate & (fields["stream"] == s)).sum())}
            for s in sorted(set(fields["stream"]))}
    return {"headline_1min": headline, "pooled_nq": result, "probes": result["probes"],
            "verdicts": {"headline_1min": headline["verdicts"], "pooled_nq": result["verdicts"]},
            "headline_stream": fa.HEADLINE_STREAM, "arms": [*sources, "z_price"],
            "flow_probes": {"probes": flow_result["probes"],
                            "note": "flow probes: generic causal retention/prediction probes from the flow at t; "
                                    "thresholds and time-of-day normals from fit rows only; evaluation-only. The "
                                    "Mask arm has no flow input: its flow-retention AUC is the reference floor, "
                                    "not a finding. Not part of the measured-probe verdicts."},
            "subset": fa.subset_description(stage, counts, kept, flow["skipped_days"], eval_window),
            "skipped_days": flow["skipped_days"],
            "z_price_vs_atlas_mask_nq1min_cosine": {"n": int(one.sum()), "median": float(np.median(cos)) if len(cos) else None,
                                                    "min": float(cos.min()) if len(cos) else None,
                                                    "note": "diagnostic only: same 1-min bars, two code paths"}}


def run(args, ckpt: Path, report_path: Path | None, out: Path) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
    report_path = report_path or ckpt.with_name(ckpt.name + ".report.json")
    report = artifact.verify_checkpoint(ckpt, report_path)
    stage = "A" if report["stage"] == "flow_cause_masked" else "C"
    sources = fa.parse_sources(args.sources, stage)
    eval_window = fa.FLOW_EVAL_WINDOW_THROUGH_2025_11 if args.eval_through_2025_11 else fa.PAIRED_EVAL_WINDOW
    fa.check_fit_window(report, eval_window, fold3_acknowledged=args.eval_through_2025_11)
    dev_outcome = None if args.allow_before_dev_outcome else fa.require_dev_outcome(ckpt, stage)
    fold3_look = fa.require_fold3_look(ckpt, stage) if args.eval_through_2025_11 else None
    payload = {"schema": fa.REPORT_SCHEMA, "stage": stage, "sources": list(sources), "written": fa.now(),
               "checkpoint": {"name": ckpt.name, "path": str(ckpt), "sha256": report["checkpoint"]["sha256"],
                              "report_sha256": fa._sha(report_path), "fold_outcome": report.get("fold_outcome"),
                              "fold_info": (report.get("flow") or {}).get("fold_info")},
               "mask_checkpoint": str(args.mask_checkpoint),
               "adapter_byte_identity": fa.adapter_byte_identity(ckpt, args.mask_checkpoint),
               "dev_outcome_at_run": dev_outcome, "fold3_look": fold3_look,
               "nq_windows": {"fit": fa.PAIRED_FIT_WINDOW, "eval": eval_window,
                              "reads_fold3_window": bool(args.eval_through_2025_11)},
               "report_only": True}
    payload["retention"] = retention(args, ckpt, out)
    payload["nq_order_flow_atlas"] = nq_order_flow_atlas(args, ckpt, report_path, stage, sources, out, eval_window)
    payload["notes"] = [
        "Probe labels are evaluation-only: built after the checkpoint exists; they never feed training, checkpoint "
        "selection or a fold decision. This report gates nothing.",
        payload["retention"]["statement"],
        "Timeframes: every NQ timeframe (1/3/5/15 min) maps to the flow grid: a pivot's decision close (bar open + "
        "timeframe) is a minute boundary, joined to the flow boundary t by exact UTC ms; only closes on the stage's "
        "ET decision grid (A 09:35-16:00, C 10:30-15:30) on sessions the encoder embeds have a flow row. The Mask arm "
        "is the atlas's own window of that timeframe; z_joint's price side is the 1-min Mask embedding; z_flow/z_hist "
        "read 1-min flow (C: 12 five-minute windows). No timeframe was excluded.",
        ("NQ order-flow atlas eval rows run through 2025-11 (fold 3's one-shot window, acknowledged)."
         if args.eval_through_2025_11 else
         "NQ order-flow atlas eval rows are 2024 (dev fold 2's test year); no 2025 flow is read."),
        "The NQ order-flow atlas is its own NQ-only run: its AUCs and worst stream (over the four NQ streams) are "
        "never mixed into the 9x4 aggregate. Rows without flow (masked sessions, missing files, incomplete "
        "windows) are dropped for every arm identically; counts in subset.rows_dropped_no_flow.",
        "Lift SE and bounds are new (day-block bootstrap on identical rows); AUC, per-stream and worst-stream AUC are "
        "the atlas's own. Flow-arm controls corrupt flow inputs only (C: also window order; random also orient); "
        "z_joint's price side stays real. z_price is the encoder's 1-min Mask embedding at t (real only); in stage "
        "A z_joint's price side is Z(t-5). NQ@1min is the headline stream; verdicts are per stream and pooled.",
    ]
    payload["status"] = "ok" if payload["retention"]["non_flow_bit_identical"] else "RETENTION_FAILED"
    fa.write_json(out / "flow_atlas.json", payload)
    (out / "FLOW_ATLAS.md").write_text(fa.markdown(payload))
    print(f"[flow-atlas] {payload['status']} -> {out / 'flow_atlas.json'}", flush=True)
    return payload


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "after-folds"):
        q = sub.add_parser(name)
        q.add_argument("--base-snapshot", type=Path, required=True)
        q.add_argument("--data-dir", type=Path, required=True, help="atlas data dir (9x4 CSVs and manifests)")
        q.add_argument("--flow-data-dir", type=Path, help="dir with NQ_1min.csv and derived/NQ (default --data-dir)")
        q.add_argument("--l1-parquet", type=Path, required=True)
        q.add_argument("--labels", type=Path, required=True, help="the atlas's pre-2026 lifecycle corpus (.npz)")
        q.add_argument("--mask-checkpoint", type=Path, default=ROOT / "checkpoints" / "chronos2_mask_full")
        q.add_argument("--sources", help="comma list; default z_joint plus z_flow (A) or z_hist (C)")
        q.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
        q.add_argument("--batch-series", type=int, default=320)
        q.add_argument("--chunk-windows", type=int, default=1024)
        q.add_argument("--draws", type=int, default=2000)
        q.add_argument("--eval-through-2025-11", action="store_true",
                       help="score the NQ order-flow atlas on 2024-01..2025-11: reads fold 3's one-shot window")
        if name == "run":
            q.add_argument("--checkpoint", type=Path, required=True)
            q.add_argument("--report", type=Path)
            q.add_argument("--out-dir", type=Path, required=True)
            q.add_argument("--allow-before-dev-outcome", action="store_true",
                           help="score a run-directory checkpoint before its stage's fold decisions exist")
        else:
            q.add_argument("--run-id", required=True)
            q.add_argument("--stage", choices=("A", "C"), required=True)
            q.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
            q.add_argument("--wait", action="store_true", help="poll until the dev outcome exists and the run stopped")
            q.add_argument("--poll-seconds", type=int, default=600)
    return p


def after_folds(args) -> int:
    run_dir = args.work_dir / "runs" / args.run_id
    while True:
        state = json.loads((run_dir / "state.json").read_text()) if (run_dir / "state.json").is_file() else {}
        outcome = fa.dev_folds_finished(state, args.stage)
        if outcome is not None and not fa.run_locked(run_dir):
            break
        if not args.wait:
            print(f"[flow-atlas] stage {args.stage}: dev outcome {outcome}, running={fa.run_locked(run_dir)}; not ready")
            return 3
        time.sleep(args.poll_seconds)
    failures = 0
    for ckpt, report in fa.dev_checkpoints(run_dir, args.stage):
        out = args.work_dir / "atlas" / args.run_id / f"stage_{args.stage}" / ckpt.name
        if (out / "flow_atlas.json").is_file():
            if json.loads((out / "flow_atlas.json").read_text()).get("status") != "ok":
                failures += 1                                   # an earlier RETENTION_FAILED stays a failure
            continue
        args.allow_before_dev_outcome = False
        try:
            if run(args, ckpt, report, out)["status"] != "ok":
                failures += 1
        except Exception as error:  # noqa: BLE001 - report-only: record and continue
            failures += 1
            out.mkdir(parents=True, exist_ok=True)
            (out / "error.txt").write_text(repr(error) + "\n")
    print(f"[flow-atlas] stage {args.stage} ({outcome}): done, {failures} failed")
    return 1 if failures else 0


def main() -> int:
    args = parser().parse_args()
    if args.command == "after-folds":
        return after_folds(args)
    return 0 if run(args, args.checkpoint, args.report, args.out_dir)["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
