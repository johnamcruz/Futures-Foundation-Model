#!/usr/bin/env python3
"""Order-flow cause -> price-action effect SSL: unattended stage runner.

Commands (all resumable; re-run the same command to resume):
  run --stage A|C       preflight, caches, smoke, folds 0-2, decision, reports
  run-all               A, then C if A passed; B is design pending and refused
  fold3                 one look at fold 3 (2025) for every frozen stage whose dev folds passed
  final --stage A|C     all-data run with the frozen procedure (after fold 3 passed)

Contract v3 (stage A only: flow + depth <-> price at 1 minute, both directions):
  run --stage A --contract-version v3 [--smoke-only] [--reuse-cache-dir DIR ...]
  (stage C v3 is deferred: run-all, fold3, final and stage C refuse --contract-version v3)
Contract v3.1 (v3 plus the measured training fixes and the pre-fold smoke gate):
  run --stage A --contract-version v3_1 [--smoke-only] [--reuse-cache-dir DIR ...]
Contract v3.2 (v3.1 plus the DEPTH_SHUF smoke gate: the smoke also trains DEPTH_SHUF seed 0 on fold_0inner):
  run --stage A --contract-version v3_2 [--smoke-only] [--reuse-cache-dir DIR ...]
Stage C v3 (flow + depth history -> the later move; after stage A v3.2 passed in the same run id):
  run --stage C --contract-version v3_2 --stage-c-version v3 [--smoke-only] [--reuse-cache-dir DIR ...]

Exit codes: 0 PASS, 2 FAIL/STOP, 3 INCONCLUSIVE, 4 refused, 1 error.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from futures_foundation.orchestration.flow_cause import EXIT, Runner, default_paths  # noqa: E402
from futures_foundation.orchestration.flow_cause_cli import (  # noqa: E402
    fold3, final, hooks_for, run_all,
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("run", "run-all", "fold3", "final"))
    p.add_argument("--stage", choices=("A", "B", "C"))
    p.add_argument("--run-id", required=True)
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--data-dir", type=Path, help="FFM data dir (NQ_1min.csv, derived/NQ)")
    p.add_argument("--l1-parquet", type=Path, help="raw L1/L2 parquet root (nq_l2_parquet)")
    p.add_argument("--base-snapshot", type=Path, help="Chronos-2 Small snapshot dir (default: $HF_HOME/hub/...)")
    p.add_argument("--price-csv", type=Path, help="1-minute bar CSV (default <data-dir>/NQ_1min.csv; env FFM_FLOW_PRICE_CSV)")
    p.add_argument("--store-root", type=Path, help="per-day flow store (default <data-dir>/derived/NQ; env FFM_FLOW_STORE_ROOT)")
    p.add_argument("--parent-dir", type=Path, help="Mask parent checkpoint (default checkpoints/chronos2_mask_full; "
                                                   "env FFM_FLOW_PARENT)")
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--contract-version", choices=("v2", "v3", "v3_1", "v3_2"), default="v2",
                   help="stage A contract version (v3: depth, 1 minute, both directions; v3_1: v3 with the measured "
                        "training fixes and the smoke gate; v3_2: v3.1 plus the DEPTH_SHUF smoke gate; run --stage A only)")
    p.add_argument("--stage-c-version", choices=("v2", "v3"), default="v2",
                   help="stage C contract version (v3: the 60-minute flow + depth history; run --stage C with "
                        "--contract-version v3_2 only)")
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[],
                   help="read-only cache root (<root>/features|price|depth/<identity>) reused when its identity "
                        "matches and its completion marker exists; never written to (repeatable)")
    p.add_argument("--quick", action="store_true",
                   help="proof-of-pipeline smoke with a tiny budget; never use for a real run id")
    return p


def main() -> int:
    args = parser().parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    paths = default_paths(ROOT, args.work_dir, args.data_dir, args.l1_parquet, args.base_snapshot,
                          price_csv=args.price_csv, store_root=args.store_root, parent=args.parent_dir)
    paths.reuse_cache_dirs = tuple(args.reuse_cache_dir)
    version = None if args.contract_version == "v2" else args.contract_version
    c_version = None if args.stage_c_version == "v2" else args.stage_c_version
    stage_c3 = bool(c_version) and args.command == "run" and args.stage == "C" and version == "v3_2"
    if (c_version and not stage_c3) or (version and not (args.command == "run" and (args.stage == "A" or stage_c3))):
        print(json.dumps({"run_id": args.run_id, "outcome": "REFUSED",
                          "reason": f"--contract-version {version} is stage A only (run --stage A), except stage C v3 "
                                    "(run --stage C --contract-version v3_2 --stage-c-version v3); run-all, fold3 and "
                                    "final for v3 are deferred"}))
        return EXIT["REFUSED"]
    versions = ({"A": version} if version else {}) | ({"C": c_version} if c_version else {})
    runner = Runner(paths, args.run_id, device=args.device, quick=args.quick, workers=args.workers,
                    contract_versions=versions or None)
    if args.quick and not args.run_id.startswith("quick"):
        print("--quick needs a run id starting with 'quick' so a real run never inherits its budget")
        return EXIT["REFUSED"]
    from futures_foundation.orchestration.flow_cause import Refused  # noqa: E402
    try:
        runner.lock()
    except Refused as refused:
        print(json.dumps({"run_id": args.run_id, "outcome": "REFUSED", "reason": str(refused)}))
        return EXIT["REFUSED"]
    try:
        if args.command == "run":
            if not args.stage:
                raise SystemExit("--stage is required")
            outcome = runner.run_stage(args.stage, hooks_for(args.stage, c_version if stage_c3 else version),
                                       smoke_only=args.smoke_only, preflight_only=args.preflight_only)
        elif args.command == "run-all":
            outcome = run_all(runner)
        elif args.command == "fold3":
            outcome = fold3(runner)
        else:
            outcome = final(runner, args.stage)
    except Exception as error:  # noqa: BLE001 - unattended: always leave a record
        import traceback
        runner.log(traceback.format_exc())
        (runner.run_dir / "ERROR.txt").write_text(traceback.format_exc())
        print(json.dumps({"run_id": args.run_id, "outcome": "ERROR", "reason": repr(error)}))
        return EXIT["ERROR"]
    finally:
        runner.unlock()
    print(json.dumps({"run_id": args.run_id, "outcome": outcome}))
    return EXIT[outcome]


if __name__ == "__main__":
    raise SystemExit(main())
