#!/usr/bin/env python3
"""Contract v3.2 settings sweep on foldA_inner (Optuna TPE, SQLite study, median pruner; one job on the GPU).

  search   --n-trials 24            seed 0, 20 epochs (the cap recorded, not a constraint), pruned on the per-epoch
                                    validation pinball (warm-up 6); trial 0 the frozen base design; resumable
  rescore  --top 5                  the top feasible trials with seed 1 at the contract's 40 epochs (cap enforced);
                                    the pick = best mean of seeds 0 and 1
  confirm                           the pick with seed 2 at stride 1 and 40 epochs (cap enforced)
  summary                           top trials, parameter importances (JSON + PNG), the pick and its confirmation

Every path is an argument (as the stage runner). Nothing from 2023 on is read: foldA_inner ends 2022-12-30.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from futures_foundation.finetune.classifiers.chronos2.flow_cause import sweep32  # noqa: E402
from futures_foundation.orchestration.flow_cause import Runner, default_paths  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("search", "rescore", "confirm", "summary"))
    for name in ("--work-dir", "--data-dir", "--l1-parquet", "--base-snapshot", "--price-csv", "--store-root",
                 "--parent-dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[])
    p.add_argument("--study-dir", type=Path, required=True, help="the study's SQLite file and trial outputs live here")
    p.add_argument("--n-trials", type=int, default=24)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--warmup", type=int, default=sweep32.SEARCH_WARMUP)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--tiny", action="store_true", help="pre-launch pipeline check only: 2 epochs of 5 steps (throwaway "
                                                       "--study-dir; never for the real sweep)")
    return p


def open_study(args, n_hint: int = 0):
    import optuna
    storage = f"sqlite:///{args.study_dir / 'study.db'}"
    try:
        n = len(optuna.load_study(study_name=STUDY, storage=storage).trials)
    except KeyError:
        n = 0
    return optuna.create_study(
        study_name=STUDY, storage=storage, direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sweep32.sampler_seed(20261217, n)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=args.warmup))


def trial_rows(study) -> list:
    return [{"number": t.number, "state": t.state.name, "value": t.value,
             "params": t.params or t.system_attrs.get("fixed_params", {}), "attrs": t.user_attrs} for t in study.trials]


STUDY = "flow_cause_v32_settings"


class Sweep:
    def __init__(self, args):
        import optuna
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks, inner_split_v32
        self.optuna, self.args = optuna, args
        paths = default_paths(ROOT, args.work_dir, args.data_dir, args.l1_parquet, args.base_snapshot,
                              price_csv=args.price_csv, store_root=args.store_root, parent=args.parent_dir)
        paths.reuse_cache_dirs = tuple(args.reuse_cache_dir)
        self.runner = Runner(paths, "sweep-v32", device=args.device, contract_versions={"A": "v3_2"})
        self.hooks = StageA32Hooks()
        r = self.runner
        self.contract = r.contract("A")
        r.check_code(); r.environment(); r.preflight(self.contract); r.ensure_features(self.contract)
        r.sessions(self.contract); r.ensure_price_cache(self.contract)
        inner = inner_split_v32(self.contract, r.sessions(self.contract)["calendar"])
        self.builder, self.split, self.info, _ = self.hooks.builder(r, self.contract, inner["id"], inner)
        self.full_train = self.builder.tab.rows["train"]
        self.study = open_study(args)
        guard = {"stride": args.stride, "warmup": args.warmup, "search_epochs": sweep32.SEARCH_EPOCHS, "tiny": args.tiny,
                 "contract_sha256": self.contract["_sha256"], "code_sha256": r.code_sha()}
        held = {k: self.study.user_attrs.get(k) for k in guard}
        if all(v is None for v in held.values()):
            for k, v in guard.items():
                self.study.set_user_attr(k, v)
        elif held != guard:              # a resume with other settings would mix incomparable trials (fail closed)
            raise SystemExit(f"study settings {held} differ from this invocation's {guard}: use a new --study-dir")

    def _budget(self, contract, stride, max_epochs=None):
        tr = dict(contract["training"])
        if max_epochs is not None:
            tr["max_epochs"] = int(max_epochs)
        self.builder.tab.rows["train"] = sweep32.iteration_stride(self.full_train, stride)
        n = len(self.builder.tab.rows["train"]["s"])
        lo, hi = tr["steps_per_epoch_bounds"]
        steps = int(min(max(math.ceil(n * tr["epoch_rows_fraction"] / tr["batch_size"]), lo), hi))
        out = {k: tr[k] for k in ("batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "val_rows",
                                  "readout_rows")} | {"steps_per_epoch": steps, "span_weights": dict(tr["span_weights"]),
                                                      "train_rows": n, "stride": stride}
        if self.args.tiny:
            out.update(max_epochs=2, steps_per_epoch=5, val_rows=500, readout_rows=1000)
        return out

    def run_trial(self, params, seed, out, stride, report=None, max_epochs=None, enforce_cap=True) -> dict:
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import load_preds
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import run_identity, train_arm
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
        contract, budget = sweep32.apply(params, self.contract, self._budget(self.contract, stride, max_epochs))
        b = self.builder
        b.tab.options = dict(contract["model"]["options"])
        out.mkdir(parents=True, exist_ok=True)
        ident = lambda arm: run_identity(params=params, seed=seed, arm=arm, budget=budget, code=self.runner.code_sha())
        train = partial(train_arm, builder=b, budget=budget, weights=contract["objective"]["weights"],
                        device=self.args.device, backbone_factory=self.runner.backbone_factory(contract),
                        family=StageA32Family, log=self.runner.log)
        train(arm="LIN", seed=0, out_dir=out / "LIN_seed0", identity=ident("LIN"))
        train(arm="FLOWD", seed=seed, out_dir=out / f"FLOWD_seed{seed}", identity=ident("FLOWD"), on_epoch=report)
        ev = contract["evaluation"]
        sc = evaluate3.scorecard(out, b, {"LIN": (("FLOWD", seed), ("LIN", 0))}, draws=ev["bootstrap_draws"])
        sw = evaluate3.swap_test(out, b, [seed], draws=ev["bootstrap_draws"], sesoi=ev["sesoi"]["forward"]["DEPTH_SHUF"])
        days = b.tab.rows["test"]["day"]
        rev = evaluate3.paired_skill([evaluate3.reverse_loss(out, b, "FLOWD", seed)],
                                     [evaluate3.reverse_loss(out, b, "REV_PRICE", 0)], days, draws=ev["bootstrap_draws"])
        gen = evaluate3.generalization(out, b, "FLOWD", seed, max_epochs=budget["max_epochs"], patience=budget["patience"])
        col = ev["collapse"]
        col_check = collapse_check(load_preds(out, "FLOWD", [seed])[0]["test_zf"], rank_min=col["effective_rank_min"],
                                   std_min=col["std_min"], std_frac=col["std_frac"])
        rank = col_check["effective_rank"]
        res = sweep32.evaluate(worst_window_vs_lin=sc["pairs"]["LIN"]["worst_window"],
                               swap_forward=sw["forward"]["point"], swap_reverse=sw["reverse"]["point"], rank=float(rank),
                               rank_min=col["effective_rank_min"], best_at_cap=gen.get("best_at_cap"),
                               oot_ratio_over_lin=gen["oot_ratio_over_lin"],
                               max_ratio=self.contract["decision"]["smoke_gate"]["max_oot_ratio_over_lin"],
                               enforce_cap=enforce_cap, collapse_ok=col_check["ok"],
                               gate={"skill_vs_lin": sc["pairs"]["LIN"]["all"]["point"],
                                     "worst_window_upper_vs_lin": sc["pairs"]["LIN"]["worst_window_upper"],
                                     "swap_forward_lower": sw["forward"]["lower"],
                                     "swap_floor": ev["sesoi"]["forward"]["DEPTH_SHUF"],
                                     "swap_reverse_lower": sw["reverse"]["lower"], "underfit": gen["underfit"],
                                     "reverse_vs_rev_price": rev["point"]})
        res.update(seed=seed, stride=stride, max_epochs=budget["max_epochs"], best_epoch=gen.get("best_epoch"), skill_vs_lin=sc["pairs"]["LIN"]["all"],
                   skill_vs_lin_train=gen["skill_over_lin_on_train"], train_rows=budget["train_rows"])
        (out / f"result_seed{seed}.json").write_text(json.dumps(res, indent=1, default=float))
        return res

    def objective(self, trial):
        params = sweep32.suggest(trial)
        out = self.args.study_dir / f"trial_{trial.number:03d}" / "search_seed0"      # one dir per phase (review)

        def report(epoch, record):
            trial.report(sweep32.pruner_value(record), epoch)
            if trial.should_prune():
                raise self.optuna.TrialPruned(f"pruned at epoch {epoch}")
        res = self.run_trial(params, 0, out, self.args.stride, report, max_epochs=sweep32.SEARCH_EPOCHS,
                             enforce_cap=False)
        for k, v in res.items():
            trial.set_user_attr(k, v if not isinstance(v, float) or math.isfinite(v) else str(v))
        return res["value"]

    def trials(self):
        return trial_rows(self.study)


def main() -> int:
    args = parser().parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.study_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "summary":           # reads the study only (no Runner: the contract may already hold the pick)
        return summary(args)
    s = Sweep(args)
    if args.mode == "search":
        if sweep32.needs_base_trial(s.trials()):
            s.study.enqueue_trial(dict(sweep32.CURRENT))
        done = sum(t.state.name in ("COMPLETE", "PRUNED") for t in s.study.trials)
        s.study.optimize(s.objective, n_trials=max(args.n_trials - done, 0), catch=(RuntimeError,))
    elif args.mode == "rescore":
        path = args.study_dir / "rescore.json"
        scores = json.loads(path.read_text()) if path.is_file() else {}

        def run(t):
            res = s.run_trial(t["params"], 1, args.study_dir / f"trial_{t['number']:03d}" / "rescore_seed1", args.stride)
            scores[str(t["number"])] = [t["value"], res["value"]]
            path.write_text(json.dumps(scores, indent=1))
            return res
        sweep32.rescore(sweep32.top_feasible(s.trials(), args.top), run, scores)
        chosen = sweep32.pick({int(k): v for k, v in scores.items()})
        rows = {t["number"]: t for t in s.trials()}
        chosen["params"] = {n: rows[n]["params"] for n in chosen["order"]}
        (args.study_dir / "chosen.json").write_text(json.dumps(chosen, indent=1))
    else:                                 # confirm, with the fallback order
        chosen = json.loads((args.study_dir / "chosen.json").read_text())
        params = {int(k): v for k, v in chosen["params"].items()}

        def run(number):
            res = s.run_trial(params[number], 2, args.study_dir / f"trial_{number:03d}" / "confirm_seed2", 1)
            return res
        out = sweep32.confirm_with_fallback([int(n) for n in chosen["order"]], run)
        if out["frozen"] is not None:
            out["params"] = params[out["frozen"]]
        (args.study_dir / "confirm.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


def summary(args) -> int:
    import optuna
    study = open_study(args)
    trials = trial_rows(study)
    out = {"top": sweep32.top_feasible(trials, 5), "n": len(trials), "settings": dict(study.user_attrs),
           "states": {st: sum(t["state"] == st for t in trials) for st in {t["state"] for t in trials}}}
    try:
        out["importance"] = optuna.importance.get_param_importances(study)
        from optuna.visualization.matplotlib import plot_param_importances
        plot_param_importances(study).figure.savefig(args.study_dir / "importance.png", dpi=120, bbox_inches="tight")
    except (RuntimeError, ValueError, ImportError) as error:
        out["importance_error"] = repr(error)
    for name in ("chosen.json", "confirm.json", "rescore.json"):
        if (args.study_dir / name).is_file():
            out[name] = json.loads((args.study_dir / name).read_text())
    (args.study_dir / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
