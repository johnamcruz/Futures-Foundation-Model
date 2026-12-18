#!/usr/bin/env python3
"""Contract v3.2 settings sweep (Optuna constrained TPE, SQLite study, no pruner; one job on the GPU).

  search   --n-trials 16   trial 0 = the base design (seed 0); then the noise floor (the base design at seeds 1-3,
                           extra measured runs; it must meet sweep32.stability_targets); then TPE trials (seed 0, the
                           contract's max_epochs, the cut-short constraint enforced); after 8 completed
                           trials the discrimination check, and the pre-registered fallback trigger, may STOP the search
  rescore  --top 5         the top feasible trials with seed 1 at max_epochs (cap enforced) on block A and block P;
                           the pick = the best MINIMUM of the two blocks among trials feasible on both
  confirm                  the pick (then the fallback order) with seed 2 at stride 1 and max_epochs on block A
  summary                  top trials, pruned trials and their epochs, importances, noise floor, discrimination, pick

Objective (settings_sweep.objective): out-of-time generalization, both directions. The blocks come from
settings_sweep.blocks[--design] (primary: out of time 2022-10..12, second block 2022-04..06); nothing from 2024 on in
any design. Every path is an argument (as the stage runner).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from futures_foundation.finetune.classifiers.chronos2.flow_cause import sweep32  # noqa: E402
from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import (  # noqa: E402
    carry)
from futures_foundation.orchestration.flow_cause import Runner, default_paths  # noqa: E402

STUDY_BASE = "flow_cause_v32_settings_s"     # stability fix (schedule, EMA, min epochs); earlier studies stay in the DB


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("search", "rescore", "confirm", "summary"))
    for name in ("--work-dir", "--data-dir", "--l1-parquet", "--base-snapshot", "--price-csv", "--store-root",
                 "--parent-dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[])
    p.add_argument("--study-dir", type=Path, required=True, help="the study's SQLite file and trial outputs live here")
    p.add_argument("--design", choices=("primary", "fallback"), default="primary")
    p.add_argument("--n-trials", type=int, default=sweep32.N_TRIALS)
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--tiny", action="store_true", help="pre-launch pipeline check only: 2 epochs of 5 steps (throwaway "
                                                       "--study-dir; never for the real sweep)")
    return p


def study_name(args) -> str:
    return f"{STUDY_BASE}_{args.design}"


def open_study(args):
    import optuna
    storage = f"sqlite:///{args.study_dir / 'study.db'}"
    try:
        n = len(optuna.load_study(study_name=study_name(args), storage=storage).trials)
    except KeyError:
        n = 0
    return optuna.create_study(
        study_name=study_name(args), storage=storage, direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sweep32.sampler_seed(20261217, n),
                                           constraints_func=sweep32.constraints_func),
        pruner=optuna.pruners.NopPruner())        # sweep32.PRUNING: no pruner (contract settings_sweep.pruning)


def trial_rows(study) -> list:
    return [{"number": t.number, "state": t.state.name, "value": t.value, "last_step": t.last_step,
             "params": t.params or t.system_attrs.get("fixed_params", {}), "attrs": t.user_attrs} for t in study.trials]


class Sweep:
    def __init__(self, args):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stage_a3 import StageA32Hooks
        self.args = args
        paths = default_paths(ROOT, args.work_dir, args.data_dir, args.l1_parquet, args.base_snapshot,
                              price_csv=args.price_csv, store_root=args.store_root, parent=args.parent_dir)
        paths.reuse_cache_dirs = tuple(args.reuse_cache_dir)
        self.runner = Runner(paths, f"sweep-v32-{args.design}", device=args.device, contract_versions={"A": "v3_2"})
        self.hooks = StageA32Hooks()
        r = self.runner
        self.contract = r.contract("A")
        r.check_code(); r.environment(); r.preflight(self.contract); r.ensure_features(self.contract)
        r.sessions(self.contract); r.ensure_price_cache(self.contract)
        self.blocks = sweep32.sweep_blocks(self.contract, args.design)
        self.built = {}
        self.dir = args.study_dir / study_name(args)
        self.study = open_study(args)
        guard = {"design": args.design, "stride": args.stride, "pruner": sweep32.PRUNING, "tiny": args.tiny,
                 "search_epochs": self.contract["training"]["max_epochs"], "contract_sha256": self.contract["_sha256"],
                 "code_sha256": r.code_sha(), "blocks": json.dumps(self.blocks, sort_keys=True)}
        held = {k: self.study.user_attrs.get(k) for k in guard}
        if all(v is None for v in held.values()):
            for k, v in guard.items():
                self.study.set_user_attr(k, v)
        elif held != guard:              # a resume with other settings would mix incomparable trials (fail closed)
            raise SystemExit(f"study settings {held} differ from this invocation's {guard}: use a new --study-dir")

    def builder(self, block: str):
        if block not in self.built:      # fit and test rows come from the block's own dates only
            rec = self.blocks[block]
            b, split, info, _ = self.hooks.builder(self.runner, self.contract, rec["id"], rec)
            self.built[block] = (b, split, b.tab.rows["train"])
        return self.built[block]

    def _budget(self, contract, stride, max_epochs, full_train):
        tr = dict(contract["training"])
        if max_epochs is not None:
            tr["max_epochs"] = int(max_epochs)
        rows = sweep32.iteration_stride(full_train, stride)
        lo, hi = tr["steps_per_epoch_bounds"]
        steps = int(min(max(math.ceil(len(rows["s"]) * tr["epoch_rows_fraction"] / tr["batch_size"]), lo), hi))
        out = {k: tr[k] for k in ("batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "val_rows",
                                  "readout_rows")} | {"steps_per_epoch": steps, "span_weights": dict(tr["span_weights"]),
                                                      "train_rows": len(rows["s"]), "stride": stride}
        out = carry(out, tr, required=True)          # v3.2: LR schedule, EMA weights, min epochs (fail closed)
        if self.args.tiny:
            out.update(max_epochs=2, steps_per_epoch=5, val_rows=500, readout_rows=1000)
        return out, rows

    def run_trial(self, params, seed, out, stride, block="A", report=None, max_epochs=None, enforce_cap=True) -> dict:
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import evaluate3
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import collapse_check
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.evaluate import load_preds
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import run_identity, train_arm
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA32Family
        b, split, full_train = self.builder(block)
        budget, rows = self._budget(self.contract, stride, max_epochs, full_train)
        contract, budget = sweep32.apply(params, self.contract, budget)
        b.tab.rows["train"] = rows
        b.tab.options = dict(contract["model"]["options"])
        out.mkdir(parents=True, exist_ok=True)
        ident = lambda arm: run_identity(params=params, seed=seed, arm=arm, budget=budget, block=self.blocks[block],
                                         code=self.runner.code_sha())
        train = partial(train_arm, builder=b, budget=budget, weights=contract["objective"]["weights"],
                        device=self.args.device, backbone_factory=self.runner.backbone_factory(contract),
                        family=StageA32Family, log=self.runner.log)
        train(arm="LIN", seed=0, out_dir=out / "LIN_seed0", identity=ident("LIN"))
        train(arm="FLOWD", seed=seed, out_dir=out / f"FLOWD_seed{seed}", identity=ident("FLOWD"), on_epoch=report)
        evaluated = time.time()             # the run's training time comes from its persisted history (resume-safe)
        ev = contract["evaluation"]
        draws = ev["bootstrap_draws"]
        truth = evaluate3.reverse_truth(b)
        lf, ll = evaluate3.forward_loss(out, b, "FLOWD", seed), evaluate3.forward_loss(out, b, "LIN", 0)
        rf = evaluate3.reverse_loss(out, b, "FLOWD", seed, truth)
        forward = evaluate3.direction_card(lf, ll, b)
        reverse = evaluate3.direction_card(rf, evaluate3.reverse_loss(out, b, "REV_LIN", 0, truth), b)
        sc = evaluate3.scorecard(out, b, {"LIN": (("FLOWD", seed), ("LIN", 0))}, draws=draws)
        sw = evaluate3.swap_test(out, b, [seed], draws=draws, sesoi=ev["sesoi"]["forward"]["DEPTH_SHUF"])
        rev_price = 1 - rf.sum() / evaluate3.reverse_loss(out, b, "REV_PRICE", 0, truth).sum()
        gen = evaluate3.generalization(out, b, "FLOWD", seed, max_epochs=budget["max_epochs"], patience=budget["patience"],
                                       truncation=evaluate3.truncation_rule(contract["training"]))
        col = ev["collapse"]
        cc = collapse_check(load_preds(out, "FLOWD", [seed])[0]["test_zf"], rank_min=col["effective_rank_min"],
                            std_min=col["std_min"], std_frac=col["std_frac"])
        res = sweep32.evaluate(
            forward=forward, reverse=reverse, swap_forward=sw["forward"]["point"], swap_reverse=sw["reverse"]["point"],
            rank=float(cc["effective_rank"]), rank_min=col["effective_rank_min"], best_at_cap=gen.get("best_at_cap"),
            oot_ratio_over_lin=gen["oot_ratio_over_lin"],
            max_ratio=self.contract["decision"]["smoke_gate"]["max_oot_ratio_over_lin"], enforce_cap=enforce_cap,
            collapse_ok=cc["ok"],
            gate={"skill_vs_lin": sc["pairs"]["LIN"]["all"]["point"],
                  "worst_window_upper_vs_lin": sc["pairs"]["LIN"]["worst_window_upper"],
                  "swap_forward_lower": sw["forward"]["lower"], "swap_floor": ev["sesoi"]["forward"]["DEPTH_SHUF"],
                  "swap_reverse_lower": sw["reverse"]["lower"], "underfit": gen["underfit"],
                  "reverse_vs_rev_price": float(rev_price)})
        history = json.loads((out / f"FLOWD_seed{seed}" / "history.json").read_text())["history"]
        res.update(epochs_run=gen.get("epochs_run"), stop_reason=gen.get("stop_reason"),
                   tail_improvement=gen.get("tail_improvement"), best_at_cap=gen.get("best_at_cap"),
                   min_epochs=budget["min_epochs"], hours=sweep32.run_hours(history, time.time() - evaluated))
        res.update(seed=seed, stride=stride, block=block, max_epochs=budget["max_epochs"], best_epoch=gen.get("best_epoch"),
                   gap_trend=sweep32.gap_trend(history), forward_windows=forward["windows"],
                   reverse_windows=reverse["windows"], forward_slices=forward["slices"], reverse_slices=reverse["slices"],
                   skill_vs_lin=forward["all"], reverse_vs_rev_lin=reverse["all"], train_rows=budget["train_rows"],
                   skill_vs_lin_train=gen["skill_over_lin_on_train"], test_rows=int(len(lf)))
        (out / f"result_seed{seed}.json").write_text(json.dumps(res, indent=1, default=float))
        return res

    def objective(self, trial):
        params = sweep32.suggest(trial)
        out = self.dir / f"trial_{trial.number:03d}" / "search_seed0"
        first = dict(self.reference() or {})        # a common reference: the base trial's epoch 0 (review)
        if not first and params != sweep32.CURRENT:
            raise RuntimeError("no base-trial reference for the pruner: only the base design may run first")

        def report(epoch, record):
            if epoch == 0 and not first:
                first.update(record)                  # the base trial itself
            trial.report(sweep32.pruner_value_both(record, first), epoch)
            if params != sweep32.CURRENT and trial.should_prune():     # the base design's trial is never pruned
                import optuna
                raise optuna.TrialPruned(f"pruned at epoch {epoch}")
        res = self.run_trial(params, 0, out, self.args.stride, "A", report, sweep32.SEARCH_EPOCHS)
        for k, v in json.loads(json.dumps(res, default=float)).items():       # plain JSON types (numpy -> float)
            trial.set_user_attr(k, v if not isinstance(v, float) or math.isfinite(v) else str(v))
        if res["value"] is None:          # a missing or non-finite metric: FAIL the trial (excluded), never a value
            raise RuntimeError(f"trial {trial.number}: {res['infeasible_reasons']}")
        return res["value"]

    def trials(self):
        return trial_rows(self.study)

    def base_trial(self):
        done = [t for t in self.trials() if t["state"] == "COMPLETE" and t["params"] == sweep32.CURRENT]
        return done[0] if done else None

    def reference(self) -> dict | None:
        base = self.base_trial()             # located by its params (it may not be trial 0 after a crash)
        if base is None:
            return None
        path = self.dir / f"trial_{base['number']:03d}" / "search_seed0" / "FLOWD_seed0" / "history.json"
        return json.loads(path.read_text())["history"][0] if path.is_file() else None

    def verdict_path(self) -> Path:
        return self.dir / "discrimination.json"

    def require_discrimination(self) -> None:
        if not sweep32.discrimination_passed(self.verdict_path()):
            raise SystemExit("the discrimination check has not run and passed (checked, no trigger): re-score and "
                             "confirmation refused")

    def refuse_if_triggered(self) -> None:
        fired = sweep32.sticky(self.verdict_path())
        if fired is not None:
            raise SystemExit(f"the pre-registered fallback trigger fired ({fired.get('why')}): this study is closed; "
                             "run --design fallback (and apply the fold-role change in the contract)")


def noise_floor(s: Sweep) -> dict:
    path = s.dir / "noise.json"
    if path.is_file():
        return json.loads(path.read_text())
    base = [t for t in s.trials() if t["state"] == "COMPLETE" and t["params"] == sweep32.CURRENT]
    if not base:
        raise SystemExit("noise floor: the base design's trial 0 has not completed")
    runs = [base[0]["attrs"]]
    for seed in range(1, sweep32.NOISE_SEEDS):           # extra measured runs, not trials
        runs.append(s.run_trial(dict(sweep32.CURRENT), seed, s.dir / f"noise_base_seed{seed}", s.args.stride, "A", None,
                                sweep32.SEARCH_EPOCHS))
    floor = sweep32.noise_floor(runs)
    rows = [{"seed": r.get("seed"), **{k: r.get(k) for k in sweep32.SEED_ROW}} for r in runs]
    out = floor | {"runs": rows, "targets": sweep32.stability_targets(floor, rows)}
    path.write_text(json.dumps(out, indent=1, default=float))
    return out


def search(s: Sweep, args) -> None:
    s.refuse_if_triggered()
    if args.design == "fallback" and sweep32.sticky(args.study_dir / f"{STUDY_BASE}_primary" / "discrimination.json") is None:
        raise SystemExit("--design fallback needs the primary study's fired trigger (pre-registered): refused")
    if sweep32.needs_base_trial(s.trials()):
        s.study.enqueue_trial(dict(sweep32.CURRENT))
    finished = lambda: sum(t.state.name in ("COMPLETE", "PRUNED") for t in s.study.trials)
    if not any(t["state"] == "COMPLETE" and t["params"] == sweep32.CURRENT for t in s.trials()):
        s.study.optimize(s.objective, n_trials=1, catch=(RuntimeError,))        # trial 0: the base design
    floor = noise_floor(s)
    refusal = sweep32.floor_gate(floor, args.tiny)       # lead 2026-12-18: no TPE trial on an unstable floor
    if refusal:
        raise SystemExit(refusal)
    if not floor.get("targets", {}).get("met"):
        s.runner.log(f"TINY: the stability targets are not met ({floor.get('targets')}); continuing for plumbing only")
    cost = sweep32.cost_gate([r.get("hours") for r in floor["runs"]], max(args.n_trials - finished(), 0))
    s.runner.log(f"sweep cost: {cost}")
    (s.dir / "cost.json").write_text(json.dumps(cost, indent=1, default=float))
    if not cost["ok"] and not args.tiny:            # lead 2026-12-18: over about 3 days, report before starting
        raise SystemExit(f"expected sweep time over the limit: {cost}; report back before starting the trials")
    seed_sd = floor["seed_sd"]["value"]

    def check(study, trial):
        rows = trial_rows(study)
        done = [t for t in rows if t["state"] == "COMPLETE" and t["value"] is not None]
        feas = sum((t["attrs"] or {}).get("feasible") is True for t in done)
        fin = sum(t["state"] in ("COMPLETE", "PRUNED") for t in rows)
        verdict = sweep32.fallback_trigger([t["value"] for t in done], feas, fin, seed_sd)
        if sweep32.sticky(s.verdict_path()) is None:     # a fired trigger is never overwritten (terminal)
            s.verdict_path().write_text(json.dumps(verdict, indent=1, default=float))
        if verdict["trigger"]:
            s.runner.log(f"sweep STOP (pre-registered fallback trigger): {verdict}")
            study.stop()
    s.study.optimize(s.objective, n_trials=max(args.n_trials - finished(), 0), catch=(RuntimeError,), callbacks=[check])


def main() -> int:
    args = parser().parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.study_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "summary":           # reads the study only (no Runner: the contract may already hold the pick)
        return summary(args)
    s = Sweep(args)
    s.dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "search":
        search(s, args)
    elif args.mode == "rescore":
        s.refuse_if_triggered()
        s.require_discrimination()
        path = s.dir / "rescore.json"
        scores = json.loads(path.read_text()) if path.is_file() else {}

        def run(t, block):
            return s.run_trial(t["params"], 1, s.dir / f"trial_{t['number']:03d}" / f"rescore_seed1_{block}",
                               args.stride, block)
        top = sweep32.top_feasible(s.trials(), args.top)
        base = [t for t in s.trials() if t["state"] == "COMPLETE" and t["params"] == sweep32.CURRENT][:1]
        for t in top + [b for b in base if b["number"] not in {x["number"] for x in top}]:
            if str(t["number"]) not in scores:            # the base design is always re-scored the same way
                sweep32.rescore([t], run, scores)
                path.write_text(json.dumps(scores, indent=1))
        current = {str(t["number"]) for t in top}         # the pick is over the CURRENT top only
        chosen = sweep32.pick({int(k): v for k, v in scores.items() if k in current})
        base_min = min(scores[str(base[0]["number"])]) if base else float("nan")
        chosen = sweep32.pick_over_base(chosen, base_min, json.loads((s.dir / "noise.json").read_text())["seed_sd"]["value"],
                                        base_number=base[0]["number"] if base else None)
        rows = {t["number"]: t for t in s.trials()}
        chosen["params"] = {n: rows[n]["params"] for n in chosen["order"]}
        (s.dir / "chosen.json").write_text(json.dumps(chosen, indent=1))
    else:                                 # confirm, with the fallback order
        s.refuse_if_triggered()
        s.require_discrimination()
        chosen = json.loads((s.dir / "chosen.json").read_text())
        if chosen.get("beats_base") is not True or not chosen.get("eligible"):
            (s.dir / "confirm.json").write_text(json.dumps({"frozen": None, "note": "the pick does not beat the base "
                                                            "design by 2 x the seed SD: the base design stays"}, indent=1))
            return 0
        params = {int(k): v for k, v in chosen["params"].items()}
        out = sweep32.confirm_with_fallback(
            [int(n) for n in chosen["eligible"]],           # only trials that beat the base by 2 x the seed SD
            lambda n: s.run_trial(params[n], 2, s.dir / f"trial_{n:03d}" / "confirm_seed2", 1, "A"))
        if out["frozen"] is not None:
            out["params"] = params[out["frozen"]]
        (s.dir / "confirm.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


def summary(args) -> int:
    import optuna
    study = open_study(args)
    d = args.study_dir / study_name(args)
    trials = trial_rows(study)
    pruned = [t for t in trials if t["state"] == "PRUNED"]
    out = {"top": sweep32.top_feasible(trials, 5), "n": len(trials), "settings": dict(study.user_attrs),
           "states": {st: sum(t["state"] == st for t in trials) for st in {t["state"] for t in trials}},
           "pruned": {"n": len(pruned), "epochs": {t["number"]: t["last_step"] for t in pruned}},
           "feasible": sum((t["attrs"] or {}).get("feasible") is True for t in trials)}
    try:
        out["importance"] = optuna.importance.get_param_importances(study)
        from optuna.visualization.matplotlib import plot_param_importances
        plot_param_importances(study).figure.savefig(d / "importance.png", dpi=120, bbox_inches="tight")
    except (RuntimeError, ValueError, ImportError) as error:
        out["importance_error"] = repr(error)
    for name in ("noise.json", "discrimination.json", "rescore.json", "chosen.json", "confirm.json"):
        if (d / name).is_file():
            out[name] = json.loads((d / name).read_text())
    (d / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
