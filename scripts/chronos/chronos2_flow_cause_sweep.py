#!/usr/bin/env python3
"""Contract v3.2 settings sweep (Optuna constrained TPE, SQLite study, TPE with a median pruner; one job on the GPU).

  search   --n-trials 20   trial 0 = the base design, the regularization corners, then multivariate TPE over the
                           space file (--space). Owner 2026-12-19: no gates and no stop rules: the objective alone
                           ranks trials; overfitting is handled inside each run (early stopping on out-of-time EMA
                           validation keeps the best checkpoint) and the pruner cuts losers in epochs 10-19. Every
                           check is recorded for the report. No seed approach: one fixed training seed.
  rescore  --top 5         the top trials by objective and the base on the second out-of-time block P; the pick is
                           the best worse-block value (block A from the search, block P), reported against the base's
  summary                  top trials, states, importances, corners, cost, re-score, pick
Every sweep run trains up to the space file's search.max_epochs (40; min_epochs 20): the sweep only searches; the
chosen settings are then trained in full (60 epochs, every row) in the Stage A walk-forward (owner 2026-12-18).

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
    p.add_argument("mode", choices=("search", "rescore", "summary"))
    for name in ("--work-dir", "--data-dir", "--l1-parquet", "--base-snapshot", "--price-csv", "--store-root",
                 "--parent-dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--reuse-cache-dir", type=Path, action="append", default=[])
    p.add_argument("--study-dir", type=Path, required=True, help="the study's SQLite file and trial outputs live here")
    p.add_argument("--design", choices=("primary", "fallback"), default="primary")
    p.add_argument("--n-trials", type=int, default=None, help="default: the space file's search.n_trials")
    p.add_argument("--max-sweep-hours", type=float, default=None,
                   help="expected-time limit for the remaining trials (default: the library's MAX_SWEEP_HOURS); raise "
                        "it with --n-trials (owner 2026-12-19: 20 trials is not enough)")
    p.add_argument("--space", type=Path, default=sweep32.DEFAULT_SPACE_PATH,
                   help="the search space (JSON: settings with ranges/choices, base values, the fields they write, "
                        "corners); edit it or pass your own to search other settings")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    p.add_argument("--tiny", action="store_true", help="pre-launch pipeline check only: 2 epochs of 5 steps (throwaway "
                                                       "--study-dir; never for the real sweep)")
    return p


def study_name(args) -> str:
    return f"{STUDY_BASE}_{args.design}"


MAX_REPLACED_FAILS = 5                         # failed search trials replaced per run
HEARTBEAT_SECONDS, GRACE_SECONDS = 60, 300     # Optuna's stale-trial detection (RDBStorage heartbeat)


def open_study(args, space):
    """The study, the way Optuna is designed to be resumed: an RDB storage with a heartbeat, so a trial left RUNNING by
    a killed process is failed at the next optimize() and queued once more (RetryHeartbeatStaleTrialCallback); the
    sampler from the space file (TPE); no constraints (owner 2026-12-19: the objective alone ranks)."""
    import optuna
    storage = optuna.storages.RDBStorage(
        f"sqlite:///{args.study_dir / 'study.db'}", heartbeat_interval=HEARTBEAT_SECONDS, grace_period=GRACE_SECONDS,
        heartbeat_stale_trial_callback=optuna.storages.RetryHeartbeatStaleTrialCallback(max_retry=1))
    try:
        n = len(optuna.load_study(study_name=study_name(args), storage=storage).trials)
    except KeyError:
        n = 0
    return optuna.create_study(
        study_name=study_name(args), storage=storage, direction="maximize", load_if_exists=True,
        sampler=sweep32.make_sampler(space, n),
        pruner=sweep32.make_pruner(space))       # owner 2026-12-18: short-circuit the losers (space file's pruner)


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
        self.space = sweep32.load_space(args.space)       # owner 2026-12-18: the search space is config (fail closed)
        self.built = {}
        self.dir = args.study_dir / study_name(args)
        self.study = open_study(args, self.space)
        guard = {"design": args.design, "stride": args.stride, "pruner": json.dumps(self.space.pruner, sort_keys=True), "tiny": args.tiny,
                 "search_epochs": self.space.max_epochs, "contract_sha256": self.contract["_sha256"],
                 "code_sha256": r.code_sha(), "blocks": json.dumps(self.blocks, sort_keys=True),
                 "space_sha256": self.space.sha256}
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
        tr["max_epochs"] = int(self.space.max_epochs)      # owner 2026-12-18: a short search; full training afterwards
        rows = sweep32.iteration_stride(full_train, stride)
        lo, hi = tr["steps_per_epoch_bounds"]
        steps = int(min(max(math.ceil(len(rows["s"]) * tr["epoch_rows_fraction"] / tr["batch_size"]), lo), hi))
        out = {k: tr[k] for k in ("batch_size", "learning_rate", "weight_decay", "max_epochs", "patience", "val_rows",
                                  "readout_rows")} | {"steps_per_epoch": steps, "span_weights": dict(tr["span_weights"]),
                                                      "train_rows": len(rows["s"]), "stride": stride}
        out = carry(out, tr, required=True)          # v3.2: LR schedule, EMA weights, min epochs (fail closed)
        out["min_epochs"] = int(self.space.min_epochs)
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
        contract, budget = sweep32.apply(params, self.contract, budget, self.space)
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
            max_ratio=self.space.max_oot_ratio, enforce_cap=enforce_cap,     # the space file's ceiling (owner 2026-12-19)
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
        import optuna
        params = sweep32.suggest(trial, self.space)
        out = self.dir / f"trial_{trial.number:03d}" / "search_seed0"
        first = dict(self.reference() or {})        # a common reference: the base trial's epoch 0 (review)
        if not first and params != self.space.base:
            raise RuntimeError("no base-trial reference for the pruner: only the base design may run first")

        def report(epoch, record):
            if epoch == 0 and not first:
                first.update(record)                  # the base trial itself
            trial.report(sweep32.pruner_value_both(record, first), epoch)
            protected = params == self.space.base or params in self.space.corners   # the base and corners run in full
            # review 2026-12-18: the pruner acts only before min_epochs (epochs 10-19), where it saves real time; after
            # that, early stopping ends a stalled trial and the trial keeps its objective and feasibility verdict
            if not protected and epoch + 1 < self.space.min_epochs and trial.should_prune():
                raise optuna.TrialPruned(f"pruned at epoch {epoch}")
        try:
            # 2026-12-18 23:30: "cut short" (best_at_cap) is recorded, not a constraint, in the sweep: its rule is written for
            # 60-epoch runs, and a 40-epoch search trial still learning at its cap is expected (the base: -2.6% over its
            # last 8 epochs); the 60-epoch training of the pick judges it (owner: the sweep only finds the settings)
            res = self.run_trial(params, 0, out, self.args.stride, "A", report, enforce_cap=False)
        except optuna.TrialPruned:
            raise
        except Exception as error:        # a real failure (decided); Ctrl-C leaves no "error" (interrupted, re-queued)
            trial.set_user_attr("error", f"{type(error).__name__}: {error}"[:500])
            raise
        for k, v in json.loads(json.dumps(res, default=float)).items():       # plain JSON types (numpy -> float)
            trial.set_user_attr(k, v if not isinstance(v, float) or math.isfinite(v) else str(v))
        if res["value"] is None:          # a missing or non-finite metric: FAIL the trial (excluded), never a value
            trial.set_user_attr("error", f"missing metric: {res['infeasible_reasons']}")
            raise RuntimeError(f"trial {trial.number}: {res['infeasible_reasons']}")
        return res["value"]

    def trials(self):
        return trial_rows(self.study)

    def base_trial(self):
        done = [t for t in self.trials() if t["state"] == "COMPLETE" and t["params"] == self.space.base]
        return done[0] if done else None

    def reference(self) -> dict | None:
        base = self.base_trial()             # located by its params (it may not be trial 0 after a crash)
        if base is None:
            return None
        path = self.dir / f"trial_{base['number']:03d}" / "search_seed0" / "FLOWD_seed0" / "history.json"
        return json.loads(path.read_text())["history"][0] if path.is_file() else None

    def verdict_path(self) -> Path:
        return self.dir / "fallback.json"

    def refuse_if_triggered(self) -> None:
        fired = sweep32.sticky(self.verdict_path())
        if fired is not None:
            raise SystemExit(f"the pre-registered fallback trigger fired ({fired.get('why')}): this study is closed; "
                             "run --design fallback (and apply the fold-role change in the contract)")


def search(s: Sweep, args) -> None:
    import optuna
    optuna.storages.fail_stale_trials(s.study)     # review: a trial killed hard is failed (and retried) on every resume
    s.refuse_if_triggered()
    if args.design == "fallback" and sweep32.sticky(args.study_dir / f"{STUDY_BASE}_primary" / "fallback.json") is None:
        raise SystemExit("--design fallback needs the primary study's fired trigger (pre-registered): refused")
    def enqueue(params):                                 # Optuna's dedupe (once, in any state); again after a Ctrl-C
        s.study.enqueue_trial(dict(params), skip_if_exists=not sweep32.interrupted_only(s.trials(), params))
    enqueue(s.space.base)
    finished = lambda: sum(t.state.name in ("COMPLETE", "PRUNED") for t in s.study.trials)
    waiting = lambda: sum(t.state.name == "WAITING" for t in s.study.trials)
    if not any(t["state"] == "COMPLETE" and t["params"] == s.space.base for t in s.trials()):
        s.study.optimize(s.objective, n_trials=max(waiting(), 1), catch=(Exception,))   # trial 0: the base design
    if not any(t["state"] == "COMPLETE" and t["params"] == s.space.base for t in s.trials()):
        raise SystemExit("the base design's trial did not complete: if it was killed, resume after the 5-minute "
                         "heartbeat grace; if it failed (an 'error' attribute), fix it, then use a new --study-dir")
    for c in s.space.corners:                            # the regularization corners, before the search trials
        enqueue(c)
    if waiting():
        s.study.optimize(s.objective, n_trials=waiting(), catch=(Exception,))
    # owner 2026-12-19: no gates: the corners are recorded (report), never a stop; the objective ranks every trial
    (s.dir / "corners.json").write_text(json.dumps(sweep32.corner_results(s.trials(), s.space.corners), indent=1,
                                                   default=float))
    base_hours = [t["attrs"].get("hours") for t in s.trials() if t["state"] == "COMPLETE" and t["params"] == s.space.base]
    n_trials = args.n_trials or s.space.n_trials
    limit = getattr(args, "max_sweep_hours", None)
    cost = sweep32.cost_gate(base_hours[:1], max(n_trials - finished(), 0),   # the base trial's measured hours
                             **({} if limit is None else {"max_hours": float(limit)}))
    s.runner.log(f"sweep cost: {cost}")
    (s.dir / "cost.json").write_text(json.dumps(cost, indent=1, default=float))
    if not cost["ok"] and not args.tiny:
        raise SystemExit(f"expected sweep time over the limit: {cost}; report back before starting the trials")

    # review 2026-12-19: run until n_trials have FINISHED (completed or pruned): a failed trial (any error) is recorded
    # and replaced by a new TPE draw, at most MAX_REPLACED_FAILS times (a systematic bug cannot loop forever)
    failed = lambda: sum(t.state.name == "FAIL" for t in s.study.trials)
    fails_at_start = failed()
    def stop_on_fails(study, trial):                     # the cap holds inside one optimize pass too
        if failed() - fails_at_start >= MAX_REPLACED_FAILS:
            study.stop()
    while finished() < n_trials and failed() - fails_at_start < MAX_REPLACED_FAILS:
        s.study.optimize(s.objective, n_trials=n_trials - finished(), catch=(Exception,), callbacks=[stop_on_fails])
    done = {"finished": finished(), "n_trials": n_trials, "failed_this_run": failed() - fails_at_start,
            "complete": finished() >= n_trials}
    (s.dir / "search_done.json").write_text(json.dumps(done, indent=1))
    s.runner.log(f"sweep search done: {done}")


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
        path = s.dir / "rescore.json"
        scores = json.loads(path.read_text()) if path.is_file() else {}

        errors_path = s.dir / "rescore_errors.json"
        errors = json.loads(errors_path.read_text()) if errors_path.is_file() else {}

        def run(t):                                       # the second out-of-time block P (no seed approach)
            # review 2026-12-19: a failed block-P run is retried once (a transient error never drops a top trial); a
            # second failure is recorded (rescore_errors.json) and scores -inf, except the base's: its score is the
            # bar every pick must beat, so then nothing is picked (fail closed; a rerun retries it)
            for attempt in (1, 2):
                try:
                    return s.run_trial(t["params"], 0, s.dir / f"trial_{t['number']:03d}" / "rescore_P", args.stride,
                                       "P", enforce_cap=False)   # as the search: recorded, judged by the 60-epoch run
                except Exception as error:
                    msg = f"{type(error).__name__}: {error}"[:500]
                    s.runner.log(f"rescore: trial {t['number']} failed on block P (attempt {attempt}): {msg}")
            errors[str(t["number"])] = msg
            errors_path.write_text(json.dumps(errors, indent=1))
            if base and t["number"] == base[0]["number"]:
                (s.dir / "chosen.json").write_text(json.dumps({"beats_base": False, "eligible": [], "base_error": msg,
                                                               "note": "the base failed on block P: no pick"}, indent=1))
                raise SystemExit(f"the base trial failed on block P twice ({msg}): no pick; rerun rescore to retry")
            return {"value": None, "error": msg}
        top = sweep32.top_trials(s.trials(), args.top)   # owner 2026-12-19: the objective alone ranks (no gate)
        base = [t for t in s.trials() if t["state"] == "COMPLETE" and t["params"] == s.space.base][:1]
        if not top:                                       # review: report before training anything on block P
            (s.dir / "chosen.json").write_text(json.dumps({"beats_base": False, "eligible": [],
                                                           "note": "no completed trial: nothing to re-score"}, indent=1))
            raise SystemExit("no completed trial in the study: nothing to re-score; report back")
        for t in top + [b for b in base if b["number"] not in {x["number"] for x in top}]:
            if str(t["number"]) not in scores:            # the base design is always re-scored the same way
                sweep32.rescore([t], run, scores)
                path.write_text(json.dumps(scores, indent=1))
        current = {str(t["number"]) for t in top}         # the pick is over the CURRENT top only
        try:
            chosen = sweep32.pick({int(k): v for k, v in scores.items() if k in current})
        except RuntimeError as error:
            if not args.tiny:
                raise
            (s.dir / "chosen.json").write_text(json.dumps({"tiny": True, "note": str(error)}, indent=1))
            return 0                                      # tiny: the re-score path ran end to end
        base_min = min(scores[str(base[0]["number"])]) if base else float("nan")
        chosen = sweep32.over_base(chosen, base_min, base_number=base[0]["number"] if base else None)
        rows = {t["number"]: t for t in s.trials()}
        chosen["params"] = {n: rows[n]["params"] for n in chosen["order"]}
        chosen["block_p_errors"] = errors                 # trials scored -inf after two failed block-P runs
        (s.dir / "chosen.json").write_text(json.dumps(chosen, indent=1))
    return 0


def summary(args) -> int:
    import optuna
    study = open_study(args, sweep32.load_space(args.space))
    d = args.study_dir / study_name(args)
    trials = trial_rows(study)
    pruned = [t for t in trials if t["state"] == "PRUNED"]
    out = {"top": sweep32.top_trials(trials, 5), "n": len(trials), "settings": dict(study.user_attrs),
           "states": {st: sum(t["state"] == st for t in trials) for st in {t["state"] for t in trials}},
           "pruned": {"n": len(pruned), "epochs": {t["number"]: t["last_step"] for t in pruned}},
           "feasible": sum((t["attrs"] or {}).get("feasible") is True for t in trials)}
    try:
        out["importance"] = optuna.importance.get_param_importances(study)
        from optuna.visualization.matplotlib import plot_param_importances
        plot_param_importances(study).figure.savefig(d / "importance.png", dpi=120, bbox_inches="tight")
    except (RuntimeError, ValueError, ImportError) as error:
        out["importance_error"] = repr(error)
    for name in ("cost.json", "corners.json", "fallback.json", "early_stop.json", "rescore.json", "chosen.json",
                 ):
        if (d / name).is_file():
            out[name] = json.loads((d / name).read_text())
    (d / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
