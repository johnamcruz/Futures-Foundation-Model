#!/usr/bin/env python3
"""Stage C v3 pre-check ``stage_c_needed`` (pre-registered: contract ``chronos2_flow_cause_stage_c_v3`` pre_check).

Does a ridge on stage A's FROZEN FLOWD embedding (the smoke's foldA_inner encoder, seed 0: it never saw the tail) over
the 60 history tokens, plus the price side, predict the later |move| (m_h, h = 1, 5, 15, 30) better than the price side
alone? Fit on foldA_inner's fit rows, scored on fold A's fit-internal out-of-time tail (no test year is read).
``stage_a_carries_forward`` true -> skip Stage C by default (the owner may choose to run it); false -> run Stage C.
Writes <work-dir>/<run-id>/stage_C/stage_c_needed.json. Needs the stage A v3.2 run id whose smoke trained
fold_Ainner. Every path is an argument (as the stage runner).

  chronos2_flow_cause_stage_c_needed.py --run-id RUN --work-dir W --data-dir D --l1-parquet P [--reuse-cache-dir C]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from futures_foundation.orchestration.flow_cause import Runner, _atomic_json, default_paths  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-id", required=True)
    for name in ("--work-dir", "--data-dir", "--l1-parquet", "--base-snapshot", "--price-csv", "--store-root",
                 "--parent-dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[])
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--fit-rows", type=int, default=60_000, help="fit rows subsampled (seeded) for the ridge")
    return p


def embed(model, builder, block, index, device, batch=256):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import to_device
    model.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(index), batch):
            b = to_device(builder.batch(block, index[lo:lo + batch], "FLOWD-history"), device)
            out.append(model.encoder(*(b.get(k) for k in ("tok", "lad", "types", "dbin", "drel", "dtouch")))
                       .float().cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    args = parser().parse_args()
    paths = default_paths(ROOT, args.work_dir, args.data_dir, args.l1_parquet, args.base_snapshot,
                          price_csv=args.price_csv, store_root=args.store_root, parent=args.parent_dir)
    paths.reuse_cache_dirs = tuple(args.reuse_cache_dir)
    runner = Runner(paths, args.run_id, device=args.device, contract_versions={"A": "v3_2", "C": "v3"})
    runner.environment()
    runner.lock()                      # never beside a live stage run of the same run id
    try:
        return _run(args, runner)
    finally:
        runner.unlock()


def _run(args, runner) -> int:
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import temporal3 as tc
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.contract import load_contract
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import inner_split_v32
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_c3 import fold_builder_c3
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.temporal_model3 import build_history_model
    contract_a = runner.contract("A")
    # stage C's contract is read, never pinned: its parent sha is recorded after this pre-check
    contract_c = load_contract(runner.paths.contracts_dir / runner.contract_file("C"))
    runner.preflight(contract_a); runner.ensure_features(contract_a); runner.sessions(contract_a)
    runner.ensure_price_cache(contract_a)
    inner = inner_split_v32(contract_a, runner.sessions(contract_a)["calendar"])
    path = runner.run_dir / "stage_A" / f"fold_{inner['id']}" / "FLOWD_seed0" / "flow_encoder.pt"
    if not path.is_file():
        raise SystemExit(f"stage A's frozen foldA_inner FLOWD encoder is missing: {path} (run stage A's smoke first)")
    builder, split, info, _ = fold_builder_c3(runner, contract_c, inner["id"], inner, check=False)
    model = build_history_model("FLOWD-history", runner.backbone_factory(contract_a), args.device, builder.model_options)
    model.encoder.load_flow_state(torch.load(path, map_location="cpu", weights_only=False)["state"])
    rows = builder.tab.rows
    fit_idx = tc._subset(len(rows["train"]["s"]), args.fit_rows, seed=11)
    test_idx = np.arange(len(rows["test"]["s"]))

    def block(name, idx):
        r = rows[name]
        base = np.concatenate([builder.zw(r["s"][idx], r["t"][idx]), builder.price(r["s"][idx], r["t"][idx], r["sigma"][idx]),
                               r["side"][idx][:, None]], 1)
        return {"base": base, "zf": embed(model, builder, name, idx, args.device), "y": r["y"][idx]}
    skills = tc.precheck_skills(block("train", fit_idx), block("test", test_idx), rows["test"]["day"],
                                draws=contract_c["evaluation"]["bootstrap_draws"])
    result = tc.stage_a_carries_forward(skills) | {
        "skills": {str(h): v for h, v in skills.items()}, "encoder": str(path), "inner_split": inner,
        "parent_contract_sha256": contract_a["_sha256"], "stage_c_contract_sha256": contract_c["_sha256"],
        "rows": {"fit": int(len(fit_idx)), "test": int(len(test_idx))}}
    out = runner.run_dir / "stage_C" / "stage_c_needed.json"
    _atomic_json(out, result)
    print(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
