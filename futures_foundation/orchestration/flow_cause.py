"""Unattended, resumable orchestrator for the order-flow cause SSL stages.

A plain state machine (no LLM reasoning adapter, unlike :mod:`.ssl`): every
unit of work is checkpointed to ``state.json`` and skipped on restart; any
gate failure writes its reason and ends the stage with a non-zero exit code.

Per stage: preflight -> feature cache -> price cache -> sessions/masks ->
smoke (cost measured, per-run budget frozen, power on fold-0 fit data) ->
folds 0..2 x arms x seeds -> evaluation -> predeclared decision -> reports.
Fold 3 is a separate command (one look for every frozen stage); the final
all-data run is another. Stage B is design pending and refuses to run.

Exit codes: 0 PASS, 2 FAIL or STOP, 3 INCONCLUSIVE, 4 refused, 1 error.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

from futures_foundation.finetune.classifiers.chronos2.flow_cause import (
    contract as fc_contract, dataset as ds, features as fx, folds as fc_folds,
    normalize as fc_norm, store as fc_store,
)
from futures_foundation.finetune.classifiers.chronos2.flow_cause import fail_fast as ff
from futures_foundation.finetune.classifiers.chronos2.flow_cause.sessions import session_mask_reasons

EXIT = {"PASS": 0, "SMOKE_OK": 0, "FAIL": 2, "STOP": 2, "INCONCLUSIVE": 3, "REFUSED": 4, "ERROR": 1}
LIB = Path(__file__).resolve().parents[1] / "finetune/classifiers/chronos2/flow_cause"
STAGE_CONTRACTS = {"A": "chronos2_flow_cause_stage_a_v2.json",
                   "C": "chronos2_flow_cause_stage_c_v2.json",
                   "B": "chronos2_flow_cause_stage_b_v0.json"}


@dataclass
class Paths:
    data_dir: Path
    store_root: Path
    parquet_root: Path
    parent: Path
    base_snapshot: Path
    work_dir: Path
    contracts_dir: Path
    reuse_cache_dirs: tuple = ()      # read-only cache roots (<root>/<kind>/<identity>); never built into
    price_csv: Path | None = None     # the 1-minute bar CSV (None: <data_dir>/NQ_1min.csv); its manifest sits beside it

    @property
    def bars_csv(self) -> Path:
        return Path(self.price_csv) if self.price_csv is not None else self.data_dir / "NQ_1min.csv"

    @property
    def bars_manifest(self) -> Path:
        return self.bars_csv.with_name(self.bars_csv.name + ".manifest.json")


class Refused(RuntimeError):
    pass


class GateStop(RuntimeError):
    """A predeclared gate. ``terminal_before_folds`` marks a measured pre-fold outcome (the smoke
    budget rule) that ends the stage for this run id; environment stops (preflight) are retryable."""

    def __init__(self, outcome: str, reasons: list[str], *, terminal_before_folds: bool = False,
                 extra: dict | None = None):
        super().__init__("; ".join(reasons))
        self.outcome, self.reasons = outcome, reasons
        self.terminal_before_folds = terminal_before_folds
        self.extra = extra or {}


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_default) + "\n")
    tmp.replace(path)


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


class Runner:
    def __init__(self, paths: Paths, run_id: str, *, device: str = "mps", quick: bool = False,
                 workers: int = 6, contract_versions: dict | None = None):
        self.paths, self.run_id, self.device, self.quick, self.workers = paths, run_id, device, quick, workers
        self.contract_versions = dict(contract_versions or {})     # stage -> "v3"; default: STAGE_CONTRACTS
        self.run_dir = paths.work_dir / "runs" / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {"units": {}}
        self.log_path = self.run_dir / "log.txt"
        self._corpus = None
        self._bars = None
        self._sessions = None
        self._emb = None

    # ------------------------------------------------------------------ utils
    def log(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with self.log_path.open("a") as handle:
            handle.write(line + "\n")

    def done(self, unit: str):
        return self.state["units"].get(unit)

    def mark(self, unit: str, result) -> None:
        self.state["units"][unit] = result
        _atomic_json(self.state_path, self.state)

    def lock(self) -> None:
        path = self.run_dir / "lock.pid"
        if path.is_file():
            text = path.read_text().strip()
            pid = int(text) if text.isdigit() else 0
            if pid > 0:
                try:
                    os.kill(pid, 0)
                    raise Refused(f"run {self.run_id} is already running (pid {pid})")
                except ProcessLookupError:
                    pass
                except PermissionError:
                    raise Refused(f"run {self.run_id} is locked by pid {pid} (another user)")
        path.write_text(str(os.getpid()))

    def unlock(self) -> None:
        (self.run_dir / "lock.pid").unlink(missing_ok=True)

    def contract_file(self, stage: str) -> str:
        version = self.contract_versions.get(stage)
        return STAGE_CONTRACTS[stage] if version is None else f"chronos2_flow_cause_stage_{stage.lower()}_{version}.json"

    def contract(self, stage: str) -> dict:
        contract = fc_contract.load_contract(self.paths.contracts_dir / self.contract_file(stage))
        key = f"contract_sha_{stage}"
        recorded = self.state.get(key)
        if recorded and recorded != contract["_sha256"]:
            raise Refused(f"contract {stage} changed since this run started; use a new run id")
        self.state[key] = contract["_sha256"]
        _atomic_json(self.state_path, self.state)
        return contract

    # -------------------------------------------------------------- preflight
    def environment(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise Refused("HF_HUB_OFFLINE must be 1 for unattended runs")

    def preflight(self, contract: dict) -> dict:
        unit = f"preflight_{contract['stage']}"
        if self.done(unit):
            return self.done(unit)
        self.environment()
        fc_contract.require_frozen(contract)
        from futures_foundation.finetune.classifiers.chronos2.ssl_stages import tree_sha256
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
        checks = {}
        parent = contract["parent"]
        checks["parent_tree_sha256"] = tree_sha256(self.paths.parent)
        if checks["parent_tree_sha256"] != parent["tree_sha256"]:
            raise GateStop("STOP", [f"parent tree sha {checks['parent_tree_sha256']} != contract"])
        snap = self.paths.base_snapshot
        if snap.name != parent["base_revision"] or not (snap / "model.safetensors").is_file():
            raise GateStop("STOP", ["pinned base snapshot missing or revision mismatch"])
        reference = json.loads((self.paths.contracts_dir / "retention_reference.json").read_text())
        checks["retention"] = pc.retention_check(self.paths.parent, parent["base_revision"], snap, reference)
        if not checks["retention"]["ok"]:
            raise GateStop("STOP", [f"retention check failed: {checks['retention']}"])
        csv = self.paths.bars_csv
        manifest = json.loads((self.paths.bars_manifest).read_text())
        checks["csv_sha256"] = fc_store.sha256_file(csv)
        if checks["csv_sha256"] != manifest["output_sha256"]:
            raise GateStop("STOP", ["NQ_1min.csv sha256 does not match its manifest"])
        store = fc_store.StoreIndex.open(self.paths.store_root)
        checks["store_manifest_sha256"] = store.manifest_sha256
        checks["code_sha256"] = fx.code_identity(list(LIB.glob("*.py")))
        checks["contract_sha256"] = contract["_sha256"]
        import torch
        checks["torch"] = torch.__version__
        checks["mps"] = bool(torch.backends.mps.is_available())
        if self.device == "mps" and not checks["mps"]:
            raise GateStop("STOP", ["MPS requested but not available"])
        self.log(f"preflight {contract['stage']}: ok (retention max abs {checks['retention']['fixture_max_abs']:.2e})")
        self.mark(unit, checks)
        return checks

    # ----------------------------------------------------------------- data
    @property
    def bars(self) -> dict:
        if self._bars is None:
            self._bars = fx.load_csv_bars(self.paths.bars_csv, "2025-12-01")
        return self._bars

    def candidate_days(self, contract: dict) -> list[str]:
        store = fc_store.StoreIndex.open(self.paths.store_root)
        u = contract["universe"]
        days = fc_store.trading_weekdays(store.flow_days, u["data_start"], u["data_end"])
        return [d for d in days if store.day_path(d).is_file()] , days

    def reuse(self, kind: str, ident: str, marker: str) -> Path | None:
        """A finished cache ``<root>/<kind>/<ident>`` under a read-only reuse root (never written to).
        A root holding the identity without its completion marker is refused (a build may be running)."""
        for root in self.paths.reuse_cache_dirs:
            path = Path(root) / kind / ident
            if (path / marker).is_file():
                return path
            if path.is_dir():
                raise Refused(f"{kind} cache {path} exists but has no {marker} (incomplete or still building); "
                              "wait for it or drop that --reuse-cache-dir")
        return None

    def ensure_features(self, contract: dict) -> Path:
        unit = "features"
        cache = self.paths.work_dir / "cache" / "features"
        if self.done(unit):
            return Path(self.done(unit).get("dir") or cache / self.done(unit)["identity"])
        days, _ = self.candidate_days(contract)
        store = fc_store.StoreIndex.open(self.paths.store_root)
        ident = fx.feature_identity(
            store_manifest_sha=store.manifest_sha256,
            csv_sha=fc_store.sha256_file(self.paths.bars_csv),
            code_sha=fx.code_identity([LIB / "features.py", LIB / "touch.py", LIB / "store.py"]),
            days=days)
        found = self.reuse("features", ident, "metas.json")
        if found is not None:
            self.log(f"feature cache: reusing {found} (read-only)")
            self.mark(unit, {"identity": ident, "days": len(days), "dir": str(found), "reused": True})
            return found
        out = cache / ident
        self.log(f"feature cache: {len(days)} days -> {out}")
        t0 = time.time()
        paths = fx.BuildPaths(str(self.paths.store_root), str(self.paths.parquet_root))
        metas = fx.build_feature_cache(days, paths, self.bars, out, workers=self.workers)
        _atomic_json(out / "metas.json", metas)
        self.mark(unit, {"identity": ident, "days": len(days), "seconds": time.time() - t0})
        return out

    def sessions(self, contract: dict) -> dict:
        unit = "sessions"
        if self.done(unit):
            return self.done(unit)
        cache = self.ensure_features(contract)
        metas = json.loads((cache / "metas.json").read_text())
        store = fc_store.StoreIndex.open(self.paths.store_root)
        candidates, calendar = self.candidate_days(contract)
        manifest = json.loads((self.paths.bars_manifest).read_text())
        roll = fc_store.roll_mismatch_days(store, manifest["roll_adjustments"], candidates)
        l1_gaps = store.l1_gaps()
        reasons = {}
        for day in calendar:
            why = []
            if day not in metas:
                why.append("no store day file (quarantine) or not built")
            else:
                why += session_mask_reasons(metas[day], in_l1_gaps=day in l1_gaps, roll_mismatch=day in roll)
            if why:
                reasons[day] = why
        usable = [d for d in calendar if d not in reasons]
        result = {"calendar": calendar, "usable": usable, "masked": reasons,
                  "l2_gaps": sorted(store.l2_gaps()), "n_usable": len(usable), "n_masked": len(reasons)}
        self.log(f"sessions: {len(usable)} usable, {len(reasons)} masked")
        self.mark(unit, result)
        return result

    @property
    def corpus(self):
        if self._corpus is None:
            contract = self.contract("A")
            sess = self.sessions(contract)
            self._corpus = ds.load_corpus(self.ensure_features(contract), sess["usable"])
            self.log(f"corpus loaded: {self._corpus.n} sessions")
        return self._corpus

    def ensure_price_cache(self, contract: dict):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
        if self._emb is not None:
            return self._emb
        days = self.sessions(contract)["usable"]
        parent = contract["parent"]
        ident = pc.identity(csv_sha=self.preflight(contract)["csv_sha256"],
                            parent_tree_sha=parent["tree_sha256"], adapter_sha=parent["adapter_sha256"],
                            base_revision=parent["base_revision"], days=days,
                            code_sha=fx.code_identity([LIB / "price_cache.py", LIB / "dataset.py"]))
        out = self.reuse("price", ident["sha256"], "complete.json") or self.paths.work_dir / "cache" / "price" / ident["sha256"]
        if not (out / "complete.json").is_file():
            self.log(f"price cache: {len(days)} sessions x {ds.N_ANCHORS} anchors -> {out}")
            pc.build_price_cache(out, days, self.bars, ident, parent=self.paths.parent, device=self.device,
                                 base_revision=parent["base_revision"],
                                 base_snapshot=self.paths.base_snapshot, log=self.log)
        self._emb = pc.open_price_cache(out, days, ident)
        self.mark("price_cache", {"identity": ident["sha256"], "dir": str(out)})
        return self._emb

    def ensure_depth(self, contract: dict) -> Path:
        """The depth cache of the candidate days (contract v3): reused read-only when a reuse root holds
        it, else built under the work dir (``depth_features.ensure_depth_cache``, ``--workers``)."""
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import depth_features as dfx
        unit = "depth_cache"
        if self.done(unit):
            return Path(self.done(unit)["dir"])
        days, _ = self.candidate_days(contract)
        store = fc_store.StoreIndex.open(self.paths.store_root)
        ident = dfx.depth_identity(store_manifest_sha=store.manifest_sha256,
                                   code_sha=fx.code_identity(dfx.code_paths()), days=list(days))
        out = self.reuse("depth", ident, "metas.json")
        if out is None:
            out = dfx.ensure_depth_cache(self.paths.work_dir, self.paths.store_root, self.paths.parquet_root,
                                         list(days), workers=self.workers, log=self.log)
        missing = [d for d in self.sessions(contract)["usable"] if not (Path(out) / f"{d}.npz").is_file()]
        if missing:
            raise GateStop("STOP", [f"depth cache {out} misses {len(missing)} usable sessions (e.g. {missing[:3]})"])
        self.mark(unit, {"identity": ident, "dir": str(out), "days": len(days)})
        return Path(out)

    def ensure_ofi(self, contract: dict) -> Path:
        """The OFI/AD cache of the candidate days (contract v3 baselines and targets): reused read-only from a
        reuse root, else built under the work dir (``ofi.ensure_ofi_cache``, ``--workers``)."""
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import ofi as fc_ofi
        unit = "ofi_cache"
        if self.done(unit):
            return Path(self.done(unit)["dir"])
        days, _ = self.candidate_days(contract)
        store = fc_store.StoreIndex.open(self.paths.store_root)
        ident = fc_ofi.ofi_identity(store_manifest_sha=store.manifest_sha256,
                                    code_sha=fx.code_identity(fc_ofi.code_paths()), days=list(days))
        out = self.reuse("ofi", ident, "metas.json")
        if out is None:
            out = fc_ofi.ensure_ofi_cache(self.paths.work_dir, self.paths.store_root, self.paths.parquet_root,
                                          list(days), workers=self.workers, log=self.log)
        missing = [d for d in self.sessions(contract)["usable"] if not (Path(out) / f"{d}.npz").is_file()]
        if missing:
            raise GateStop("STOP", [f"ofi cache {out} misses {len(missing)} usable sessions (e.g. {missing[:3]})"])
        self.mark(unit, {"identity": ident, "dir": str(out), "days": len(days)})
        return Path(out)

    # ------------------------------------------------------------ fold tables
    def fold_builder(self, contract: dict, fold_id: str, fold_override: dict | None = None):
        corpus = self.corpus
        sess = self.sessions(contract)
        record = fold_override or fc_contract.fold_record(contract, fold_id)
        split = fc_folds.make_fold(record, sess["calendar"], set(sess["usable"]),
                                   purge=contract["splits"]["purge_trading_days"],
                                   val_fraction=contract["training"]["val_fraction"])
        emb, emb_valid = self.ensure_price_cache(contract)
        rows, donors = ds.build_rows(corpus, split, emb_valid=emb_valid,
                                     eval_stride=contract["splits"]["eval_stride_minutes"])
        train_idx = corpus.index_of(split.train)
        stub = ds.FoldTables(norm=None, zw=None, rows=rows, donors=donors, lin_stats=None)
        price_raw = ds.rows_price_raw(corpus, rows["train"])
        norm = fc_norm.fit_normalizer(corpus, str(fold_id), train_idx,
                                      {"A": rows["train"]["A"], "volume": rows["train"]["V"],
                                       "price": price_raw})
        whitening = fc_norm.fit_whitening_rows(emb, rows["train"]["s"], rows["train"]["t"] - ds.HIDDEN - ds.ANCHOR0,
                                               contract["features"]["whiten_dim"])
        zw = np.zeros((corpus.n, ds.N_ANCHORS, contract["features"]["whiten_dim"]), np.float32)
        for lo in range(0, corpus.n, 64):
            zw[lo:lo + 64] = fc_norm.apply_whitening(np.asarray(emb[lo:lo + 64], np.float32), whitening)
        stub.norm, stub.zw = norm, zw
        stub.export_tables = {"mu": whitening["mu"], "W": whitening["W"]}
        builder = ds.BatchBuilder(corpus, stub)
        stub.lin_stats = ds.fit_lin_stats(builder, rows["train"])
        info = {"fold": str(fold_id), "split": {k: len(getattr(split, k)) for k in ("train", "validation", "test")},
                "purged": list(split.purged), "rows": {k: (ds.describe_rows(v) if v else None) for k, v in rows.items()},
                "normalizer_sha256": norm.sha256(), "whitening_explained": whitening["explained"],
                "whitening_sha256": fc_norm.whitening_sha(whitening),
                "train_sessions_sha256": norm.train_sessions_sha256,
                "test_first": split.test[0] if split.test else None, "test_last": split.test[-1] if split.test else None,
                "train_first": split.train[0] if split.train else None, "train_last": split.train[-1] if split.train else None,
                "validation_first": split.validation[0] if split.validation else None,
                "validation_last": split.validation[-1] if split.validation else None,
                "fold_record": record}
        return builder, split, info, norm

    # ---------------------------------------------------------------- training
    def backbone_factory(self, contract: dict):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import load_flow_backbone
        if "parent_stage_a" in contract:               # stage C v3: the LoRA (and every model option) is stage A's
            contract = self.contract("A")
        parent = contract["parent"]
        options = contract.get("model", {}).get("options") or {}
        lora = None
        if "lora_rank" in options:                     # contract v3.2: the flow LoRA rank is a frozen setting
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import lora_config
            lora = lora_config(options)
        return lambda: load_flow_backbone(self.paths.parent, self.device, parent["base_revision"],
                                          self.paths.base_snapshot, lora=lora)

    def train_unit(self, contract, stage_dir: Path, fold_id: str, arm: str, seed: int, builder,
                   budget: dict, info: dict, warm=None, trainer=None):
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import run_identity, train_arm
        unit = f"{contract['stage']}/{fold_id}/{arm}/{seed}"
        if self.done(unit):
            return self.done(unit)
        identity = run_identity(contract=contract["_sha256"], fold=fold_id, arm=arm, seed=seed,
                                normalizer=info["normalizer_sha256"], rows=info["rows"], budget=budget,
                                code=self.state.get("code_sha256"), price_cache=(self.done("price_cache") or {}).get("identity"),
                                whitening=info.get("whitening_sha256"), warm=None if warm is None else _state_sha(warm))
        out = stage_dir / f"fold_{fold_id}" / f"{arm}_seed{seed}"
        self.log(f"train {unit}")
        trainer = trainer or train_arm
        summary = trainer(arm=arm, seed=seed, builder=builder, out_dir=out, budget=budget,
                          weights=contract["objective"]["weights"], device=self.device,
                          backbone_factory=self.backbone_factory(contract), identity=identity,
                          warm_state=warm, log=self.log)
        self.mark(unit, summary)
        return summary

    # ------------------------------------------------------------------ smoke
    def smoke(self, contract: dict, stage_dir: Path, hooks) -> dict:
        """Measure this stage's cost and freeze its per-run budget (before any fold)."""
        unit = f"smoke_{contract['stage']}"
        if self.done(unit):
            return self.done(unit)
        import torch
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import set_train_mode, to_device
        tr = contract["training"]
        builder, split, info, _ = hooks.builder(self, contract, "0", None)
        family = hooks.family()
        arm = hooks.timing_arm
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.train import build_for
        model = build_for(family, arm, self.backbone_factory(contract), self.device, builder)
        set_train_mode(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tr["learning_rate"])
        rng = np.random.default_rng(0)
        n = len(builder.tab.rows["train"]["s"])
        times = []
        for _ in range(8 if self.quick else 25):
            t0 = time.time()
            batch = to_device(builder.batch("train", np.sort(rng.integers(0, n, tr["batch_size"])), arm), self.device)
            loss = family.terms(model, batch, contract["objective"]["weights"], train=True)["total"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            if self.device == "mps":
                torch.mps.synchronize()
            times.append(time.time() - t0)
        step_s = float(np.median(times[3:]))
        t0 = time.time()
        idx = np.arange(min(2000, len(builder.tab.rows["validation"]["s"])))
        model.eval()
        with torch.no_grad():
            for lo in range(0, len(idx), 512):
                model(to_device(builder.batch("validation", idx[lo:lo + 512], arm), self.device))
        if self.device == "mps":
            torch.mps.synchronize()
        infer_per_row = (time.time() - t0) / max(len(idx), 1)
        views = getattr(hooks, "eval_views", 1)        # v3: the validation loss runs both views
        eval_s = (tr["val_rows"] * (1 + views) + tr["readout_rows"] * 2) * infer_per_row
        end_s = hooks.extra_run_seconds(builder, contract, infer_per_row) if hasattr(hooks, "extra_run_seconds") else 0.0
        budget_s = tr["budget_hours_per_run"] * 3600
        lo_b, hi_b = tr["steps_per_epoch_bounds"]
        steps = int(((budget_s * 0.9 - end_s) / tr["max_epochs"] - eval_s) / step_s)
        steps = int(min(max(steps, lo_b), hi_b))
        budget = {k: tr[k] for k in ("batch_size", "learning_rate", "weight_decay", "max_epochs",
                                     "patience", "val_rows", "readout_rows")}
        budget["steps_per_epoch"] = steps
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stability import carry
        budget = carry(budget, tr)            # contract v3.2: LR schedule, EMA weights, min epochs (others: unchanged)
        if self.quick:
            budget.update({"steps_per_epoch": 30, "max_epochs": 2, "val_rows": 1500, "readout_rows": 2000})
        est_run_h = budget["max_epochs"] * (budget["steps_per_epoch"] * step_s + eval_s) / 3600 + end_s / 3600
        result = {"seconds_per_step": step_s, "inference_seconds_per_row": infer_per_row,
                  "eval_seconds_per_epoch": eval_s, "budget": budget, "timing_arm": arm,
                  "estimated_hours_per_flow_run_upper": est_run_h, "fold0_rows": info["rows"],
                  "quick": self.quick}
        if end_s:
            result["end_of_run_seconds"] = end_s
        if self.device == "mps":
            result["mps_peak_gb"] = float(torch.mps.driver_allocated_memory() / 1e9)
        del model, opt
        result.update(hooks.smoke_extra(builder, contract))
        if not self.quick and est_run_h > 1.5 * tr["budget_hours_per_run"]:
            raise GateStop("STOP", [f"smoke: a run would take {est_run_h:.2f} h even at the minimum "
                                    "steps per epoch; the budget rule cannot be met"], terminal_before_folds=True)
        self.log(f"smoke {contract['stage']}: {step_s:.3f} s/step, steps/epoch frozen at "
                 f"{budget['steps_per_epoch']}, <= {est_run_h:.2f} h per run")
        self.mark(unit, result)
        return result

    def power(self, contract: dict, stage_dir: Path, budget: dict, hooks) -> dict:
        """Inner chronological split of fold-0 fit data: SE of each primary test -> power at SESOI.

        Recorded before fold 0 and never gating (v2.2 N2). The inner test block is smaller than
        fold 0's test year, so the SE is also reported rescaled by sqrt(n_inner / n_fold0 test days).
        """
        unit = f"power_{contract['stage']}"
        if self.done(unit):
            return self.done(unit)
        sess = self.sessions(contract)
        if hasattr(hooks, "inner_split"):          # contract v3.2: the contract names the inner fold and its tail
            inner = hooks.inner_split(contract, sess["calendar"])
            record = dict(fc_contract.fold_record(contract, inner["outer_fold"]))
        else:                                      # v2 / v3 / v3.1: fold 0, chronological 70/30 (unchanged)
            record = dict(fc_contract.fold_record(contract, "0"))
            fit_days = [d for d in sess["calendar"] if record["fit_start"] <= d <= record["fit_end"]]
            cut = fit_days[int(len(fit_days) * 0.7)]
            inner = {"id": "0inner", "fit_start": record["fit_start"], "fit_end": cut,
                     "test_start": fc_store.add_days(cut, 1), "test_end": record["fit_end"]}
        fid = inner["id"]
        builder, split, info, _ = hooks.builder(self, contract, fid, inner)
        if hasattr(hooks, "fold_budget"):           # v3.2: the epoch scales with the fold's training rows
            budget = hooks.fold_budget(budget, builder, contract)
        for arm in hooks.power_arms:
            self.train_unit(contract, stage_dir, fid, arm, 0, builder, budget, info,
                            warm=hooks.warm(self, contract, fid, arm, 0), trainer=hooks.trainer)
        result = hooks.power(stage_dir / f"fold_{fid}", builder, contract)
        fold0 = [d for d in sess["usable"] if record["test_start"] <= d <= record["test_end"]]
        ratio = np.sqrt(len(split.test) / max(len(fold0) - contract["splits"]["purge_trading_days"], 1))
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.stats import power_at
        for test in result["tests"].values():
            test["se_rescaled_to_fold0"] = test["se"] * ratio
            test["power_rescaled"] = power_at(test["sesoi"], test["se_rescaled_to_fold0"])
        result["underpowered"] = [k for k, v in result["tests"].items()
                                  if v["power_rescaled"] < contract["evaluation"]["power_min"]]
        result["inner_split"] = inner
        result["quick"] = self.quick
        self.log(f"power: {json.dumps({k: round(v['power_rescaled'], 3) for k, v in result['tests'].items()})}")
        self.mark(unit, result)
        return result

    # ------------------------------------------------------------------ stage
    def code_sha(self) -> str:
        files = list(LIB.glob("*.py")) + [Path(__file__), Path(__file__).with_name("flow_cause_cli.py")]
        return fx.code_identity(files)

    def check_code(self) -> None:
        current = self.code_sha()
        recorded = self.state.get("code_sha256")
        if recorded and recorded != current:
            raise Refused("the flow-cause code changed since this run id started; use a new run id")
        self.state["code_sha256"] = current
        _atomic_json(self.state_path, self.state)

    def retention_after(self, contract: dict) -> None:
        """Re-check, after training, that the incumbent adapter and its embedding are unchanged."""
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
        reference = json.loads((self.paths.contracts_dir / "retention_reference.json").read_text())
        check = pc.retention_check(self.paths.parent, contract["parent"]["base_revision"],
                                   self.paths.base_snapshot, reference)
        _atomic_json(self.run_dir / f"stage_{contract['stage']}" / "retention_after.json", check)
        self.mark(f"{contract['stage']}/retention_after", {"ok": bool(check["ok"])})
        if not check["ok"]:
            raise GateStop("STOP", [f"retention failed after training: {check}"])

    def dev_outcome(self, stage: str) -> str | None:
        """Terminal development outcome, from fold decision units and the post-training
        retention unit only (never a smoke, ERROR or REFUSED summary)."""
        pre = self.done(f"{stage}/pre_fold_stop")
        if pre is not None:
            return pre["outcome"]
        gating = (self.state.get("gating_folds") or {}).get(stage, ["0", "1", "2"])    # v3.2: the contract's
        outcomes = [(self.done(f"{stage}/{k}/decision") or {}).get("outcome") for k in gating]
        for o in outcomes:
            if o in ("FAIL", "STOP", "INCONCLUSIVE"):
                return o
        if all(o == "PASS" for o in outcomes):
            retention = self.done(f"{stage}/retention_after")
            if retention is None:
                return None
            return "PASS" if retention.get("ok") else "STOP"
        return None

    def run_stage(self, stage: str, hooks, *, dev_folds=("0", "1", "2"), smoke_only=False,
                  preflight_only=False) -> str:
        stage_dir = self.run_dir / f"stage_{stage}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            before = getattr(hooks, "before_contract", None)
            if before is not None:     # stage C v3: refuse (parent, pre-check) BEFORE this run id pins the contract sha
                before(self, fc_contract.load_contract(self.paths.contracts_dir / self.contract_file(stage)))
            contract = self.contract(stage)
            fc_contract.require_frozen(contract)       # stage B: design pending -> refused
        except (RuntimeError, OSError, ValueError) as error:
            return self._finish(stage_dir, stage, "REFUSED", [str(error)], {})
        try:
            self.check_code()
            hooks.requires(self)
            self.preflight(contract)
            self.ensure_features(contract)
            self.sessions(contract)
            if preflight_only:
                return self._finish(stage_dir, stage, "SMOKE_OK", ["preflight only"], {})
            self.ensure_price_cache(self.contract("A"))
            pre = self.done(f"{stage}/pre_fold_stop")
            if pre is not None:
                raise GateStop(pre["outcome"], pre["reasons"] + ["(terminal for this run id; use a new run id)"])
            smoke = self.smoke(contract, stage_dir, hooks)
            if bool(smoke.get("quick", False)) != bool(self.quick):
                raise Refused(f"the recorded smoke of this run id was {'quick' if smoke.get('quick') else 'full'}; "
                              "resume it with the same --quick setting (or use a new run id)")
            budget = hooks.budget(smoke)
            power = self.power(contract, stage_dir, budget, hooks)
            gate = getattr(hooks, "smoke_gate", None)
            if gate is not None:                # contract v3.1: before any fold (and before the smoke-only return)
                reasons = gate(contract, power)
                if reasons:
                    raise GateStop("STOP", reasons, terminal_before_folds=True)
            if smoke_only:
                return self._finish(stage_dir, stage, "SMOKE_OK", ["smoke only"], {"smoke": smoke, "power": power})
            if power["underpowered"]:
                self.log(f"WARNING smoke power (rescaled) below {contract['evaluation']['power_min']} for "
                         f"{power['underpowered']}: recorded only (v2.2 N2); folds decide on their own SE")
            folds = {}
            self._in_folds = True
            if hasattr(hooks, "fold_plan"):     # contract v3.2: gating and reported folds come from the contract
                gating, reported = hooks.fold_plan(contract)
            else:
                gating, reported = tuple(dev_folds), ()
            self.state.setdefault("gating_folds", {})[stage] = list(gating)
            _atomic_json(self.state_path, self.state)
            every = tuple(gating) + tuple(reported)
            for fold_id in gating:              # in order; the first non-PASS of a gating fold ends the stage
                folds[fold_id] = self.run_fold(contract, stage_dir, fold_id, budget, hooks)
                if folds[fold_id]["outcome"] != "PASS":
                    raise GateStop(folds[fold_id]["outcome"],
                                   [f"fold {fold_id}: {r}" for r in folds[fold_id]["reasons"]],
                                   extra={"folds": folds} | self.compute_account(contract, hooks, every))
            for fold_id in reported:            # v3.2 diagnostics after every gating fold passed: never gate
                try:
                    folds[fold_id] = dict(self.run_fold(contract, stage_dir, fold_id, budget, hooks), gating=False)
                except Refused as refused:      # e.g. stage C: a parent encoder of the reported fold is missing
                    folds[fold_id] = {"outcome": "NOT_RUN", "reasons": [str(refused)], "gating": False}
                    self.log(f"stage {stage} reported fold {fold_id}: not run ({refused})")
            self.retention_after(contract)
            notes = [f"fold {k} {folds[k]['outcome']}" for k in reported]
            passed = "folds 0-2 passed" if not reported and tuple(gating) == ("0", "1", "2") else (
                f"gating folds {', '.join(gating)} passed" + (f"; reported, not gating: {', '.join(notes)}" if notes else ""))
            return self._finish(stage_dir, stage, "PASS", [passed],
                                {"folds": folds} | self.compute_account(contract, hooks, every))
        except GateStop as stop:
            if stop.terminal_before_folds and not getattr(self, "_in_folds", False):
                # the measured smoke budget gate: terminal for this stage in this run id
                self.mark(f"{stage}/pre_fold_stop", {"outcome": stop.outcome, "reasons": stop.reasons})
            return self._finish(stage_dir, stage, stop.outcome, stop.reasons, stop.extra)
        except Refused as refused:
            return self._finish(stage_dir, stage, "REFUSED", [str(refused)], {})
        except Exception as error:  # noqa: BLE001 - unattended: record every failure
            self.log(traceback.format_exc())
            return self._finish(stage_dir, stage, "ERROR", [repr(error)], {})
        finally:
            self._in_folds = False

    def run_fold(self, contract, stage_dir: Path, fold_id: str, budget: dict, hooks) -> dict:
        stage = contract["stage"]
        unit = f"{stage}/{fold_id}/decision"
        if self.done(unit):
            if self.done(f"{stage}/{fold_id}/export") is None and self.done(unit)["outcome"] not in ("STOP",) \
                    and any((stage_dir / f"fold_{fold_id}" / f"{hooks.timing_arm}_seed{s_}" / "best_state.pt").is_file()
                            for s_ in contract["training"]["seeds"]):
                builder, split, info, norm = hooks.builder(self, contract, fold_id, None)
                self._safe_export(contract, stage_dir, fold_id, builder, norm, info, hooks, self.done(unit))
            fold_dir = stage_dir / f"fold_{fold_id}"
            if self.done(unit)["outcome"] != "STOP" and not (fold_dir / "report.json").is_file() \
                    and (fold_dir / "metrics.json").is_file() and (fold_dir / "decision.json").is_file():
                self._write_report(stage, fold_id, fold_dir, contract, hooks, None)    # crashed before the report
            return self.done(unit)
        builder, split, info, norm = hooks.builder(self, contract, fold_id, None)
        if hasattr(hooks, "fold_budget"):           # v3.2: the epoch scales with the fold's training rows
            budget = hooks.fold_budget(budget, builder, contract)
        fold_dir = stage_dir / f"fold_{fold_id}"
        _atomic_json(fold_dir / "fold_info.json", info)
        (fold_dir / "normalizer.json").write_text(norm.to_json())
        ffm = _ff(hooks)
        runs = ffm.plan(contract, hooks)
        stops = ffm.stops_apply(contract, fold_id)           # dev folds only; fold 3 runs its full plan
        one_shot = ffm.enabled(contract) and str(fold_id) in ("3", "final")
        interim = {}
        early = (ffm.before_training(contract, hooks, builder) or [None])[0] if stops else None
        for arm, seed in ([] if early else runs):
            summary = self.train_unit(contract, stage_dir, fold_id, arm, seed, builder, budget, info,
                                      warm=hooks.warm(self, contract, fold_id, arm, seed), trainer=hooks.trainer)
            if one_shot:
                continue                # fold 3 runs its full plan; decision.py STOPs on both v1 conditions
            if hooks.deterministic(arm) and not summary.get("converged", False):
                early = f"{arm} did not converge (fold {fold_id})"
            elif arm == hooks.timing_arm and summary.get("representation_not_improved"):
                early = (f"{arm} seed {seed}: native readout did not improve over init (fold {fold_id}); "
                         "fail closed (N5)")
            elif stops:
                reasons, numbers = ffm.after_run(contract, hooks, fold_dir, builder, arm, seed)
                interim.update(numbers)
                early = "; ".join(reasons) or None
            if early:
                break
        if early:
            decision = {"outcome": "STOP", "reasons": [early]}
            if ff.enabled(contract):
                decision.update({"fail_fast": early.startswith("fail-fast"), "interim": interim,
                                 "compute": self.fold_compute(contract, hooks, fold_id)})
                if decision["fail_fast"]:
                    decision["v1_outcome"] = ("FAIL or INCONCLUSIVE, not determinable: INCONCLUSIVE needs the "
                                              "fold's all-seed bootstrap SE (power at SESOI), which fail-fast "
                                              "does not train for; the interim 'se' is seed-level only")
            _atomic_json(fold_dir / "decision.json", decision)
            result = {"outcome": "STOP", "reasons": decision["reasons"], "info": info}
            if "compute" in decision:
                result["compute"] = decision["compute"]
            self.mark(unit, result)
            self._stopped_report(stage, fold_id, fold_dir, contract, decision, hooks)
            self.log(f"stage {stage} fold {fold_id}: STOP {decision['reasons']}")
            return result
        metrics = hooks.metrics(fold_dir, builder, contract)
        reports = {f"{arm}_seed{seed}": json.loads((fold_dir / f"{arm}_seed{seed}" / "report.json").read_text())
                   for arm in hooks.arms for seed in contract["training"]["seeds"]
                   if (fold_dir / f"{arm}_seed{seed}" / "report.json").is_file()}
        decision = hooks.decide(metrics, reports)
        if ff.enabled(contract):
            decision["interim"] = interim
            decision["compute"] = self.fold_compute(contract, hooks, fold_id)
        _atomic_json(fold_dir / "metrics.json", metrics)
        _atomic_json(fold_dir / "decision.json", decision)
        result = {"outcome": decision["outcome"], "reasons": decision["reasons"], "info": info}
        if "compute" in decision:
            result["compute"] = decision["compute"]
        self.mark(unit, result)
        # evaluation-only reports, strictly after the decision is written; they gate nothing
        self._write_report(stage, fold_id, fold_dir, contract, hooks, (builder, split))
        if decision["outcome"] != "STOP" or any((fold_dir / f"{hooks.timing_arm}_seed{s_}" / "best_state.pt").is_file()
                                                for s_ in contract["training"]["seeds"]):
            self._safe_export(contract, stage_dir, fold_id, builder, norm, info, hooks, decision)
        self.log(f"stage {stage} fold {fold_id}: {decision['outcome']} {decision['reasons']}")
        return result

    def _write_report(self, stage, fold_id, fold_dir: Path, contract, hooks, built) -> None:
        """Evaluation-only reports, after the decision is written; a failure never changes it."""
        try:
            metrics = json.loads((fold_dir / "metrics.json").read_text())
            decision = json.loads((fold_dir / "decision.json").read_text())
            builder, split = built if built else hooks.builder(self, contract, fold_id, None)[:2]
            report = hooks.report(self, fold_dir, builder, contract, metrics, decision, split)
            (fold_dir / "REPORT.md").write_text(hooks.markdown(stage, fold_id, metrics, decision, report))
        except Exception:  # noqa: BLE001 - a report failure never changes the decision
            (fold_dir / "report_error.txt").write_text(traceback.format_exc())
            self.log(f"stage {stage} fold {fold_id}: report failed (decision kept); see report_error.txt")

    # ------------------------------------------------------------ fail-fast
    def fold_compute(self, contract, hooks, fold_id: str) -> dict:
        stage = contract["stage"]
        ffm = _ff(hooks)
        v1 = ffm.v1_plan(contract, hooks)
        done = {(a, s) for a, s in v1 if self.done(f"{stage}/{fold_id}/{a}/{s}") is not None}
        hours = (self.done(f"smoke_{stage}") or {}).get("estimated_hours_per_flow_run_upper")
        return ffm.compute_account(v1, ffm.plan(contract, hooks), done, hooks.flow_arms, hours)

    def compute_account(self, contract, hooks, dev_folds) -> dict:
        """Stage compute (fail-fast contracts only): the folds that started, each against what v1 would
        have trained in it. Folds never started are not counted (v1 also stops at the first non-PASS)."""
        if not _ff(hooks).enabled(contract):
            return {}
        stage = contract["stage"]
        folds = {k: self.fold_compute(contract, hooks, k) for k in dev_folds
                 if self.done(f"{stage}/{k}/decision") is not None}
        total = {key: sum(f[key] for f in folds.values()) for key in ("v1_planned", "trained", "flow_runs_saved")}
        hours = [f["hours_saved_upper"] for f in folds.values()]
        total["hours_saved_upper"] = None if any(h is None for h in hours) else float(sum(hours))
        return {"compute": {"folds": folds, "total": total}}

    def _stopped_report(self, stage, fold_id, fold_dir: Path, contract, decision, hooks) -> None:
        """REPORT.md for a fold stopped before its evaluation: the reason, compute and the learning
        curves so far (evaluation-only, after the decision; a failure never changes it)."""
        try:
            from futures_foundation.finetune.classifiers.chronos2.flow_cause import report_learning as rl
            names = hooks.layer2
            hist = rl.load_histories(fold_dir, (names["candidate"],) + tuple(names["controls"]) + (names["reference"],),
                                     contract["training"]["seeds"])
            curves = rl.learning_curves(hist, candidate=names["candidate"], controls=names["controls"],
                                        reference=names["reference"])
            png = rl.plot_learning_curves(curves, fold_dir / "layer2_learning_curves.png",
                                          candidate=names["candidate"]) if curves["per_seed"] else None
            _atomic_json(fold_dir / "report.json", {"decision": decision,
                                                    "layer2": {"stopped": True, "learning_curves": curves}})
            c = decision.get("compute")
            lines = [f"# Stage {stage}, fold {fold_id}: STOP", "",
                     "## Did it learn the relationship? (layer 2; report only, gates nothing)", "",
                     "- The fold stopped before its evaluation, so items 1-4 and 6 were not computed.",
                     f"- 5. Learning curves so far: {rl.learning_curves_line(curves, names['candidate'])}"
                     f" Plot: {png or 'not written'}.", "", "## Decision", ""]
            lines += [f"- {r}" for r in decision["reasons"]]
            if decision.get("v1_outcome"):
                lines.append(f"- under v1 this fold would have been: {decision['v1_outcome']}")
            if c:
                lines += ["", "## Compute", "",
                          f"- trained {c['trained']} runs; v1 would have trained {c['v1_planned']} in this fold "
                          f"(v2 plan {c['v2_planned']}); not trained vs v1: {', '.join(c['not_trained_vs_v1']) or 'none'}",
                          f"- flow-encoder runs saved vs v1: {c['flow_runs_saved']}, about "
                          f"{_hours(c['hours_saved_upper'])} (upper bound from the smoke's per-run estimate)", ""]
            if decision.get("interim"):
                lines += ["## Interim numbers (fail-fast)", "", "```", json.dumps(decision["interim"], indent=1,
                                                                                default=float), "```", ""]
            (fold_dir / "REPORT.md").write_text("\n".join(lines))
        except Exception:  # noqa: BLE001
            (fold_dir / "report_error.txt").write_text(traceback.format_exc())

    def _safe_export(self, contract, stage_dir, fold_id, builder, norm, info, hooks, decision) -> None:
        """Checkpoint export never changes a decision; a failure is recorded and retried on resume."""
        if getattr(hooks, "exports", True) is False:     # stage C v3: its encoder is stage A's (no export)
            return
        try:
            self.export_fold_checkpoints(contract, stage_dir, fold_id, builder, norm, info, hooks, decision)
        except Exception:  # noqa: BLE001
            (stage_dir / f"fold_{fold_id}" / "export_error.txt").write_text(traceback.format_exc())
            self.log(f"stage {contract['stage']} fold {fold_id}: checkpoint export failed; see export_error.txt")

    def export_fold_checkpoints(self, contract, stage_dir: Path, fold_id: str, builder, norm, info, hooks,
                                decision: dict | None) -> list:
        """Write a Mask-format checkpoint per candidate seed (never promoted; see artifact.py)."""
        from futures_foundation.finetune.classifiers.chronos2.flow_cause import artifact
        stage = contract["stage"]
        unit = f"{stage}/{fold_id}/export"
        if self.done(unit) is not None:
            return self.done(unit)
        import torch
        written = []
        fold_dir = stage_dir / f"fold_{fold_id}"
        family = hooks.family()
        for seed in contract["training"]["seeds"] if fold_id != "final" else contract["training"]["seeds"][:1]:
            run = fold_dir / f"{hooks.timing_arm}_seed{seed}"
            if not (run / "best_state.pt").is_file():
                continue
            best = torch.load(run / "best_state.pt", map_location="cpu", weights_only=False)
            train_report = json.loads((run / "report.json").read_text())
            pre = self.done("preflight_A") or {}
            data_identity = {"features": (self.done("features") or {}).get("identity"),
                             "price_cache": (self.done("price_cache") or {}).get("identity"),
                             "csv_sha256": pre.get("csv_sha256"), "store_manifest_sha256": pre.get("store_manifest_sha256"),
                             "train_sessions_sha256": info.get("train_sessions_sha256"), "split": info.get("split")}
            fields = {
                "fold_outcome": (decision or {}).get("outcome", "final (no evaluation)"),
                "parent": {"path": "checkpoints/chronos2_mask_full", "sha256": contract["parent"]["tree_sha256"],
                           "adapter_sha256": contract["parent"]["adapter_sha256"]},
                "base_revision": contract["parent"]["base_revision"],
                "config": {"context_length": 256, "timeframes": ["1min", "3min", "5min", "15min"],
                           "price_adapter": "incumbent Mask adapter, byte copy, never updated",
                           "flow_timeframe": "1min", "flow_ticker": "NQ", "seed": seed, "arm": hooks.timing_arm,
                           "fold": fold_id},
                "data_identity_sha256": __import__("hashlib").sha256(
                    json.dumps(data_identity, sort_keys=True, default=str).encode()).hexdigest(),
                "best_val_loss": train_report.get("best_val_ssl"),
                "elapsed_seconds": train_report.get("elapsed_seconds"),
                "history": train_report.get("history"),
                "flow": {"contract": contract["name"], "contract_sha256": contract["_sha256"],
                         "code_sha256": self.state.get("code_sha256"),
                         "git": artifact.git_commit(Path(__file__).resolve().parents[2]),
                         "run_id": self.run_id, "fold_info": info, "data_identity": data_identity,
                         "normalizer_sha256": norm.sha256(), "whitening_sha256": info.get("whitening_sha256"),
                         "readout": {k: train_report.get(k) for k in ("readout_val_mse_init", "readout_val_mse_best",
                                                                       "representation_not_improved")},
                         "zf_fixture": train_report.get("zf_fixture"),
                         "fold_decision": decision},
            }
            report = artifact.export_checkpoint(
                out_dir=fold_dir / "checkpoints", name=f"chronos2_flow_cause_{stage.lower()}_f{fold_id}_s{seed}",
                stage=stage, best_state=best["state"],
                encoder_factory=(hooks.encoder_factory(self, contract) if hasattr(hooks, "encoder_factory") else
                                 lambda scalar=False: __import__(
                                     "futures_foundation.finetune.classifiers.chronos2.flow_cause.model",
                                     fromlist=["FlowEncoder"]).FlowEncoder(self.backbone_factory(contract)())),
                normalizer=norm, tables=builder.tab.export_tables, incumbent=self.paths.parent,
                report_fields=fields,
                config_extra=hooks.export_config(contract) if hasattr(hooks, "export_config") else None)
            if not (report.get("checkpoint") or {}).get("sha256"):
                raise RuntimeError(f"checkpoint export for seed {seed} produced no authenticated report")
            written.append(report["checkpoint"])
        self.mark(unit, written)
        return written

    def _finish(self, stage_dir: Path, stage: str, outcome: str, reasons: list[str], extra: dict) -> str:
        if outcome == "REFUSED" and (stage_dir / "summary.json").is_file():
            # keep the finished stage's summary; record the refusal beside it
            with (stage_dir / "refused.log").open("a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.run_id}: {'; '.join(reasons)}\n")
            self.log(f"stage {stage}: REFUSED {reasons} (summary kept)")
            return outcome
        summary = {"stage": stage, "run_id": self.run_id, "outcome": outcome, "reasons": reasons,
                   "exit_code": EXIT[outcome], "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        _atomic_json(stage_dir / "summary.json", summary)
        lines = [f"# Stage {stage} ({self.run_id}): {outcome}", ""] + _layer2_summary(stage_dir, stage, extra)
        lines += [f"- {r}" for r in reasons]
        total = (extra.get("compute") or {}).get("total")
        if total:
            lines += ["", "## Compute (fail-fast)", "",
                      f"- over the folds that started: trained {total['trained']} runs where v1 would have trained "
                      f"{total['v1_planned']}; flow-encoder runs saved: {total['flow_runs_saved']}, about "
                      f"{_hours(total['hours_saved_upper'])} (upper bound from the smoke's per-run estimate; "
                      "folds never started are not counted, as v1 also stops at the first non-PASS)", ""]
        for fold_id, fold in (extra.get("folds") or {}).items():
            lines.append(f"- fold {fold_id}: {fold['outcome']} (see fold_{fold_id}/REPORT.md)")
        (stage_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")
        self.log(f"stage {stage}: {outcome} {reasons}")
        return outcome


def _hours(h) -> str:
    return "unknown h" if h is None else f"{h:.1f} h"


def _layer2_summary(stage_dir: Path, stage: str, extra: dict) -> list[str]:
    """The stage SUMMARY's 'Did it learn the relationship?' section from each fold's report.json
    (evaluation-only, read after every fold decision; a failure never changes the outcome)."""
    folds = {str(k): stage_dir / f"fold_{k}" for k in (extra.get("folds") or {})}
    if not folds:      # a stage stopped by a fold: summarize every development fold that has a report
        folds = {p.name[5:]: p for p in sorted(stage_dir.glob("fold_[0-9]")) if (p / "report.json").is_file()}
    if not folds:
        return []
    try:
        if _layer2_version(folds) == 3:
            from futures_foundation.finetune.classifiers.chronos2.flow_cause.report3 import stage_summary_section3
            return stage_summary_section3(stage, folds) + ["## Outcome", ""]
        from futures_foundation.finetune.classifiers.chronos2.flow_cause.report_learning import stage_summary_section
        return stage_summary_section(stage, folds) + ["## Outcome", ""]
    except Exception as exc:  # noqa: BLE001
        return [f"(layer-2 summary not available: {exc!r})", ""]


def _layer2_version(folds: dict) -> int | None:
    """The layer-2 report version of the folds (3 for contract v3; v2 reports carry none)."""
    for fold_dir in folds.values():
        path = Path(fold_dir) / "report.json"
        if path.is_file():
            try:
                return (json.loads(path.read_text()).get("layer2") or {}).get("version")
            except (OSError, ValueError):
                return None
    return None


def _ff(hooks):
    """The fail-fast rules of the hooks' contract family (v3 hooks carry their own; v2 uses fail_fast)."""
    return getattr(hooks, "fail_fast", None) or ff


def _state_sha(state: dict) -> str:
    import hashlib
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def default_paths(root: Path, work_dir: Path | None = None, data_dir: Path | None = None,
                  parquet_root: Path | None = None, base_snapshot: Path | None = None, *,
                  price_csv: Path | None = None, store_root: Path | None = None,
                  parent: Path | None = None) -> Paths:
    """Every data location from an argument or an environment variable; the fallbacks are relative to the data dir
    or the repo (documented in docs/chronos2_flow_cause_ssl.md, "Bring your own data")."""
    data_dir = Path(data_dir or os.environ.get("FFM_FLOW_DATA_DIR", root / "data"))
    price_csv = price_csv or os.environ.get("FFM_FLOW_PRICE_CSV")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    snapshot = Path(base_snapshot or os.environ.get(
        "FFM_FLOW_BASE_SNAPSHOT",
        hf_home / "hub/models--autogluon--chronos-2-small/snapshots/ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"))
    return Paths(
        data_dir=data_dir,
        store_root=Path(store_root or os.environ.get("FFM_FLOW_STORE_ROOT", data_dir / "derived" / "NQ")),
        parquet_root=Path(parquet_root or os.environ.get("FFM_FLOW_L1_PARQUET", data_dir / "nq_l2_parquet")),
        parent=Path(parent or os.environ.get("FFM_FLOW_PARENT", root / "checkpoints" / "chronos2_mask_full")),
        base_snapshot=snapshot,
        work_dir=Path(work_dir or os.environ.get("FFM_FLOW_WORK_DIR", root / "temp" / "chronos2_flow_cause")),
        contracts_dir=root / "configs" / "flow_cause",
        price_csv=Path(price_csv) if price_csv else None,
    )


def today() -> str:
    return date.today().isoformat()
