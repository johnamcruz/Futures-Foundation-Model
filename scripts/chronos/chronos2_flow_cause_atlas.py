#!/usr/bin/env python3
"""Probe Atlas for flow-cause checkpoints (report-only; gates nothing).

``run``: one exported checkpoint. (1) Retention: the 9x4 atlas through the flow checkpoint
directory and through the Mask directory, matched real/shuffle/random controls; non-NQ rows must
be bit-identical. (2) Paired NQ probes: the Mask REG embedding vs ``z_joint`` and ``z_flow``
(A) / ``z_hist`` (C) on identical NQ rows at the atlas's pivot closes, fit on 2021-05..2023,
scored on 2024 (never 2025, fold 3's one-shot window). Logic and rules:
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
           "PYTORCH_ENABLE_MPS_FALLBACK": "1", **(extra or {})}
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
    _, _, fields = atlas._load_pool()
    per_control = {}
    for control in fa.CONTROLS:
        flow_run, mask_run = [r for r in runs if r["control"] == control]
        per_control[control] = fa.compare_retention(np.load(flow_run["cache"]), np.load(mask_run["cache"]),
                                                    fields["stream"])
    return {"runs": runs, "per_control": per_control,
            "non_flow_bit_identical": all(c["non_flow_bit_identical"] for c in per_control.values()),
            "statement": "non-NQ streams have no flow: the flow checkpoint's atlas there is the price embedding "
                         "through its top-level adapter (a byte copy of the Mask adapter) and must be bit-identical "
                         "to the Mask baseline, embedded independently, under every control"}


def paired(args, ckpt: Path, report_path: Path, stage: str, sources: tuple, out: Path) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import features as fx
    wrapper = _load("flow_atlas_wrapper", WRAPPER)
    base = wrapper._base_identity(str(args.mask_checkpoint), args.base_snapshot)
    mask_sha = wrapper._tree_sha256(Path(args.mask_checkpoint))
    atlas = _atlas_module(args, eval_start=fa.PAIRED_EVAL_WINDOW[0], extra={
        "CKPT_SHA256": mask_sha, **{f"ATLAS_{k.upper()}": base[k] for k in
                                    ("base_revision", "base_weights_sha256", "base_config_sha256")}})
    bars, keys, fields, close_ms, counts = fa.build_nq_pool(atlas, stage)
    encoder = fa.controlled_encoder_class().load(ckpt, report_path, args.base_snapshot, device=args.device)
    flow_dir = args.flow_data_dir or args.data_dir
    kwargs = {"store_root": flow_dir / "derived" / "NQ", "parquet_root": args.l1_parquet,
              "bars": fx.load_csv_bars(flow_dir / "NQ_1min.csv", "2025-01-02"),
              "roll_adjustments": json.loads((flow_dir / "NQ_1min.csv.manifest.json").read_text())["roll_adjustments"]}
    flow = fa.embed_flow_rows(encoder, close_ms, sources, controls=fa.CONTROLS, embed_day_kwargs=kwargs)
    keep = flow["matched"]
    keys, fields, close_ms = fa.subset_pool(keys, fields, close_ms, keep)
    arms = {"mask": {}, **{s: {c: flow["embeddings"][c][s][keep] for c in fa.CONTROLS} for s in sources}}
    for control in fa.CONTROLS:
        atlas.CONTROL = control
        atlas.EMB_CACHE = out / "paired" / f"mask_{control}_emb.npy"
        with wrapper._runtime_checkpoint(str(args.mask_checkpoint), base_revision=base["base_revision"],
                                         base_snapshot=args.base_snapshot) as runtime:
            atlas.LOAD_CKPT_PATH = str(runtime)
            arms["mask"][control] = np.asarray(atlas._embeddings(bars, keys))
    one = fields["stream"] == "NQ@1min"
    zp, mk = flow["z_price"][keep][one], arms["mask"]["real"][one].astype(np.float32)
    cos = (zp * mk).sum(1) / np.maximum(np.linalg.norm(zp, axis=1) * np.linalg.norm(mk, axis=1), 1e-12)
    probes, train, evaluate = fa.capture_probes(atlas, bars, keys, fields, eval_window=fa.PAIRED_EVAL_WINDOW)
    result = fa.paired_probes(atlas, probes, train, evaluate, arms, fields["stream"], fa.et_days(close_ms),
                              draws=args.draws)
    kept = {s: {"fit": int((train & (fields["stream"] == s)).sum()), "eval": int((evaluate & (fields["stream"] == s)).sum())}
            for s in sorted(set(fields["stream"]))}
    return {**result, "rows_sampled": counts, "rows_with_flow": kept, "skipped_days": flow["skipped_days"],
            "z_price_vs_atlas_mask_nq1min_cosine": {"n": int(one.sum()), "median": float(np.median(cos)) if len(cos) else None,
                                                    "min": float(cos.min()) if len(cos) else None,
                                                    "note": "diagnostic only: same 1-min bars, two code paths"}}


def run(args, ckpt: Path, report_path: Path | None, out: Path) -> dict:
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
    report_path = report_path or ckpt.with_name(ckpt.name + ".report.json")
    report = artifact.verify_checkpoint(ckpt, report_path)
    stage = "A" if report["stage"] == "flow_cause_masked" else "C"
    sources = fa.parse_sources(args.sources, stage)
    fa.check_fit_window(report, fa.PAIRED_EVAL_WINDOW)
    payload = {"schema": fa.REPORT_SCHEMA, "stage": stage, "sources": list(sources), "written": fa.now(),
               "checkpoint": {"name": ckpt.name, "path": str(ckpt), "sha256": report["checkpoint"]["sha256"],
                              "report_sha256": fa._sha(report_path), "fold_outcome": report.get("fold_outcome"),
                              "fold_info": (report.get("flow") or {}).get("fold_info")},
               "mask_checkpoint": str(args.mask_checkpoint),
               "adapter_byte_identity": fa.adapter_byte_identity(ckpt, args.mask_checkpoint),
               "paired_windows": {"fit": fa.PAIRED_FIT_WINDOW, "eval": fa.PAIRED_EVAL_WINDOW},
               "report_only": True}
    payload["retention"] = retention(args, ckpt, out)
    payload["paired"] = paired(args, ckpt, report_path, stage, sources, out)
    payload["notes"] = [
        "Probe labels are evaluation-only: built after the checkpoint exists; they never feed training, checkpoint "
        "selection or a fold decision. This report gates nothing.",
        payload["retention"]["statement"],
        "Timeframes: every NQ timeframe (1/3/5/15 min) maps to the flow grid: a pivot's decision close (bar open + "
        "timeframe) is a minute boundary, joined to the flow boundary t by exact UTC ms; only closes on the stage's "
        "ET decision grid (A 09:35-16:00, C 10:30-15:30) on sessions the encoder embeds have a flow row. The Mask arm "
        "is the atlas's own window of that timeframe; z_joint's price side is the 1-min Mask embedding; z_flow/z_hist "
        "read 1-min flow (C: 12 five-minute windows). No timeframe was excluded.",
        "Eval rows are 2024 (dev fold 2's test year); 2025 is fold 3's one-shot window and is not read here.",
        "Lift SE and bounds are new (day-block bootstrap on identical rows); AUC, per-stream and worst-stream AUC are "
        "the atlas's own. Flow-arm controls corrupt flow inputs only; z_joint's price side stays real.",
    ]
    fa.write_json(out / "flow_atlas.json", payload)
    (out / "FLOW_ATLAS.md").write_text(fa.markdown(payload))
    print(f"[flow-atlas] -> {out / 'flow_atlas.json'}", flush=True)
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
        if name == "run":
            q.add_argument("--checkpoint", type=Path, required=True)
            q.add_argument("--report", type=Path)
            q.add_argument("--out-dir", type=Path, required=True)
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
            continue
        try:
            run(args, ckpt, report, out)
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
    run(args, args.checkpoint, args.report, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
