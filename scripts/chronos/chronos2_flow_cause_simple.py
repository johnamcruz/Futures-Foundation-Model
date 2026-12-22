#!/usr/bin/env python3
"""The simple walk-forward of the frozen stage A v3.2 design (configs/flow_cause/simple_walk_forward.json): checkpoint, then
test years 2023, 2024 and 2025; --final trains the full model once all passed. Resumable: re-run the same command. Exit codes: 0 PASS, 2 STOP, 4 refused, 1 error."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from futures_foundation.orchestration.flow_cause import EXIT, Refused, Runner, default_paths  # noqa: E402
from futures_foundation.orchestration.flow_cause_cli import hooks_for  # noqa: E402
from futures_foundation.orchestration.flow_cause_simple import load_plan, run_final, run_simple  # noqa: E402

PLAN = ROOT / "configs/flow_cause/simple_walk_forward.json"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    for name in ("--work-dir", "--data-dir", "--l1-parquet", "--base-snapshot", "--parent-dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--reuse-run", type=Path, help="a run dir whose finished checkpoint LIN and FLOWD are reused")
    p.add_argument("--final", action="store_true", help="the full 2021-2025 training, after every test year passed")
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[])
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = p.parse_args()
    paths = default_paths(ROOT, args.work_dir, args.data_dir, args.l1_parquet, args.base_snapshot, parent=args.parent_dir)
    paths.reuse_cache_dirs = tuple(args.reuse_cache_dir)
    version = load_plan(PLAN)["contract_version"]
    runner = Runner(paths, args.run_id, device=args.device, contract_versions={"A": version})
    try:
        runner.lock()
    except Refused as refused:
        print(json.dumps({"run_id": args.run_id, "outcome": "REFUSED", "reason": str(refused)}))
        return EXIT["REFUSED"]
    try:
        runner.environment()
        hooks = hooks_for("A", version)
        outcome = run_final(runner, hooks, PLAN) if args.final else run_simple(runner, hooks, PLAN, args.reuse_run)
    except Refused as refused:
        runner.log(f"refused: {refused}")
        outcome = "REFUSED"
    except Exception:  # noqa: BLE001 - unattended: always leave a record
        runner.log(traceback.format_exc())
        outcome = "ERROR"
    finally:
        runner.unlock()
    os.sync()
    print(json.dumps({"run_id": args.run_id, "outcome": outcome}))
    return EXIT[outcome]


if __name__ == "__main__":
    raise SystemExit(main())
