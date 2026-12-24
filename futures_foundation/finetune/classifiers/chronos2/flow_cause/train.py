"""Seeded, resumable training of one arm (torch).

Selection is on the validation tail's SSL loss (pinball on r0 + weighted dZ0
MSE), with patience. For arms with a flow encoder the native-representation
check of ML process §6 is applied (Review 2 N5): a fresh ridge readout of r0
from frozen ``[Z, price, z_f]`` is scored on the validation tail before
training and at the selected epoch; the run fails closed
(``representation_not_improved``) when the head improved but the readout did
not. Training reads only self-supervised quantities (r0, dZ0, the flow and
price inputs); it never imports :mod:`.report`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .lin import fit_lin, predict_lin
from .model import F_ARMS, ArmModel, FlowEncoder, assert_only_flow_trainable, loss_terms
from .stability import (STABILITY_KEYS, Ema, at_floor, check_stability, decay_factor, ema_decay, is_cosine,
                        balanced_select, may_stop, plateau_update, schedule_improved,
                        stop_reason, warmup_factor)
from .stats import ridge_fit_cv, ridge_predict


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n")
    tmp.replace(path)


def _atomic_torch(path: Path, payload) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_npz(path: Path, **arrays) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def to_device(batch: dict, device: str) -> dict:
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in batch.items()}


def subset(n: int, cap: int, seed: int) -> np.ndarray:
    if n <= cap:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


@torch.no_grad()
def infer(model: ArmModel, builder, block: str, index: np.ndarray, arm: str, device: str,
          batch: int = 512, want_zf: bool = False) -> dict:
    model.eval()
    qs, dzs, zfs = [], [], []
    for lo in range(0, len(index), batch):
        b = to_device(builder.batch(block, index[lo:lo + batch], arm), device)
        q, dz, zf = model(b)
        qs.append(q.float().cpu().numpy())
        dzs.append(dz.float().cpu().numpy())
        if want_zf and zf is not None:
            zfs.append(zf.float().cpu().numpy())
    out = {"q": np.concatenate(qs), "dz": np.concatenate(dzs)}
    if want_zf and zfs:
        out["zf"] = np.concatenate(zfs)
    return out


def readout_features(builder, block: str, index: np.ndarray, zf: np.ndarray) -> np.ndarray:
    rows = builder.tab.rows[block]
    s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma"][index]
    return np.concatenate([builder.zw(s, t - 5), builder.price(s, t, sigma), zf], 1)


def readout_mse(builder, model, arm, device, fit_idx, val_idx, family=None) -> float:
    """Ridge readout of the SSL target from frozen [price-side, z]: train rows -> validation rows."""
    family = family or StageAFamily
    zf_fit = infer(model, builder, "train", fit_idx, arm, device, want_zf=True)["zf"]
    zf_val = infer(model, builder, "validation", val_idx, arm, device, want_zf=True)["zf"]
    ridge = ridge_fit_cv(family.readout_features(builder, "train", fit_idx, zf_fit),
                      family.readout_target(builder, "train", fit_idx))
    pred = ridge_predict(ridge, family.readout_features(builder, "validation", val_idx, zf_val))
    READOUT_LAMBDAS.append(float(ridge["lam"]))
    return float(np.mean((pred - family.readout_target(builder, "validation", val_idx)) ** 2))


READOUT_LAMBDAS: list[float] = []      # penalties chosen by the readout CV, recorded per run


def set_train_mode(model) -> None:
    """Train mode for the trainable modules; the frozen Chronos backbone stays in eval mode
    (no dropout: deterministic, and MPS SDPA has no dropout support). LoRA still trains."""
    model.train()
    if getattr(model, "encoder", None) is not None:
        model.encoder.backbone.eval()


def decay_groups(params: list, weight_decay: float) -> list[dict]:
    """v3.2 (review 2026-12-18): weight decay on weight matrices only (ndim >= 2); none on scalars and vectors (the
    flow gate ``alpha``, biases, norm gains), so decay regularizes the maps and never pulls the flow gate shut."""
    mats = [p for p in params if p.ndim >= 2]
    rest = [p for p in params if p.ndim < 2]
    return [{"params": mats, "weight_decay": float(weight_decay)}, {"params": rest, "weight_decay": 0.0}]


def run_identity(**fields) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def _stability(budget: dict) -> dict | None:
    """The budget's stability settings (contract v3.2), validated; None when it carries none (older contracts train
    as before). Some but not all of the keys is malformed (fail closed)."""
    present = [k for k in STABILITY_KEYS if k in budget]
    return check_stability(budget) if present else None


def build_for(family, arm: str, backbone_factory, device: str, builder):
    """The family's model; contract v3.1 passes the fold's model options (from the contract via the builder)."""
    options = getattr(builder, "model_options", None)
    if options is None:
        return family.build(arm, backbone_factory, device)
    return family.build(arm, backbone_factory, device, options=options)


def build_model(arm: str, backbone_factory, device: str) -> ArmModel:
    encoder = None
    if arm in F_ARMS:
        scalar = arm == "SCALAR"
        encoder = FlowEncoder(backbone_factory(), use_ladder=not scalar, use_sizes=not scalar)
    model = ArmModel(arm, encoder).to(device)
    assert_only_flow_trainable(model)
    return model


class StageAFamily:
    """Stage A model family: what the generic loop needs to train and score one arm."""
    lin_arm = "LIN"
    occlusion_arm = "FLOW"

    @staticmethod
    def build(arm, backbone_factory, device):
        return build_model(arm, backbone_factory, device)

    @staticmethod
    def terms(model, batch, weights, *, train: bool):
        q, dz, zf = model(batch)
        return loss_terms(q, dz, zf if train else None, batch, weights)

    @staticmethod
    def readout_features(builder, block, index, z):
        return readout_features(builder, block, index, z)

    @staticmethod
    def readout_target(builder, block, index):
        return builder.tab.rows[block]["r0"][index]

    @staticmethod
    def fit_lin(builder, out_dir, seed, budget, identity):
        return _train_lin(builder, out_dir, seed, budget, identity)


CURVE_ROWS = 4000          # fixed training rows scored each epoch (learning curves; report only, never selection)


def train_arm(*, arm: str, seed: int, builder, out_dir: str | Path, budget: dict, weights: dict,
              device: str, backbone_factory=None, identity: str, warm_state: dict | None = None,
              log=print, family=None, on_epoch=None) -> dict:
    family = family or StageAFamily
    out_dir = Path(out_dir)
    done = out_dir / "done.json"
    if done.is_file():
        summary = json.loads(done.read_text())
        if summary.get("identity") != identity:
            raise RuntimeError(f"{done}: finished under a different identity; use a fresh run id")
        return summary
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = builder.tab.rows
    if arm == family.lin_arm:
        return family.fit_lin(builder, out_dir, seed, budget, identity)
    torch.manual_seed(seed)
    model = build_for(family, arm, backbone_factory, device, builder)
    if warm_state is not None and model.encoder is not None:
        model.encoder.load_flow_state(warm_state)
    params = [p for p in model.parameters() if p.requires_grad]
    stab = _stability(budget)                   # contract v3.2: LR schedule, EMA weights, min epochs (else None)
    opt = torch.optim.AdamW(decay_groups(params, budget["weight_decay"]) if stab else params,
                            lr=budget["learning_rate"], weight_decay=budget["weight_decay"])
    ema = Ema(model, ema_decay(stab["ema_tau_epochs"], budget["steps_per_epoch"])) if stab else None
    min_ep = stab["min_epochs"] if stab else 0
    sched = stab["lr_schedule"] if stab else None
    lr_scale, plateau_bad = 1.0, 0              # reduce-on-plateau state (v3.2), saved with the trainer state

    def floor_now() -> bool:                    # older contracts: no schedule, the stop rule is patience alone
        return at_floor(lr_scale, sched) if sched and not is_cosine(sched) else True   # cosine: patience alone
    n_train = len(rows["train"]["s"])
    val_idx = subset(len(rows["validation"]["s"]), budget["val_rows"], seed=7)
    fit_idx = subset(n_train, budget["readout_rows"], seed=11)
    curve_idx = subset(n_train, budget.get("curve_rows", CURVE_ROWS), seed=17)   # fixed train rows: per-epoch curves
    state_path = out_dir / "trainer.pt"
    history, start, best, bad, best_state = [], 0, math.inf, 0, None
    readout_init = None
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise RuntimeError(f"{state_path}: identity mismatch; refusing to resume")
        _load_trainable(model, saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, start, best, bad = saved["history"], saved["epoch"], saved["best"], saved["bad"]
        best_state, readout_init = saved["best_state"], saved["readout_init"]
        if ema is not None:
            ema.load_state_dict(saved["ema"])
            lr_scale, plateau_bad = float(saved["lr_scale"]), int(saved["plateau_bad"])
        log(f"{arm} seed {seed}: resumed at epoch {start}")
    has_flow = model.encoder is not None
    READOUT_LAMBDAS.clear()
    if has_flow and readout_init is None:
        readout_init = readout_mse(builder, model, arm, device, fit_idx, val_idx, family)
    clock = time.time()
    stopped = start > 0 and may_stop(start, bad, budget["patience"], min_ep, floor_now())
    for epoch in range(start, start if stopped else budget["max_epochs"]):
        set_train_mode(model)
        rng = np.random.default_rng(seed * 100_003 + epoch)
        totals = {}
        t0 = time.time()
        for step in range(budget["steps_per_epoch"]):
            index = np.sort(rng.integers(0, n_train, budget["batch_size"]))
            if hasattr(family, "train_batch"):          # contract v3: a span per row, seeded (seed, epoch, step)
                batch = to_device(family.train_batch(builder, index, arm, seed=seed, epoch=epoch, step=step,
                                                     budget=budget), device)
            else:
                batch = to_device(builder.batch("train", index, arm), device)
            if stab:                            # warmup (global step) x the plateau scale (trainer state) or the cosine
                g, w = epoch * budget["steps_per_epoch"] + step, round(sched["warmup_epochs"] * budget["steps_per_epoch"])
                shape = (decay_factor(sched, g, w, budget["max_epochs"] * budget["steps_per_epoch"])
                         if is_cosine(sched) else lr_scale)
                rate = budget["learning_rate"] * shape * warmup_factor(g, w)
                for group in opt.param_groups:
                    group["lr"] = rate
            terms = family.terms(model, batch, weights, train=True)
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            for k, v in terms.items():
                totals[k] = totals.get(k, 0.0) + float(v)
        train_terms = {k: v / budget["steps_per_epoch"] for k, v in totals.items()}
        if ema is not None:
            ema.swap(model)                     # evaluate, select and save the EMA weights; train the raw ones
        val = _validation_loss(model, builder, val_idx, arm, device, weights, family)
        if not (np.isfinite(train_terms["total"]) and np.isfinite(val)):
            raise RuntimeError(f"{arm} seed {seed} epoch {epoch}: non-finite loss (train "
                               f"{train_terms['total']}, val {val}); stopping this run")
        record = {"epoch": epoch, "train": train_terms, "val_ssl": val,
                  "seconds": time.time() - t0, "alpha": _alpha(model)}
        if stab:
            record["lr_end"] = float(opt.param_groups[0]["lr"])
        if has_flow:
            record["readout_val_mse"] = readout_mse(builder, model, arm, device, fit_idx, val_idx, family)
        if hasattr(family, "epoch_curves"):     # report only: forward pinball at span 1, fixed train rows vs val
            record["curves"] = family.epoch_curves(model, builder, arm, device, curve_idx, val_idx)
        sel = val                                # the checkpoint / patience / plateau metric
        if budget.get("checkpoint_selection") == "balanced" and has_flow:   # review round 2: both directions over epoch 0
            # (arms without a flow encoder have no reverse view: they keep the total validation loss)
            ref = (history[0] if history else record).get("curves")
            sel = balanced_select(record.get("curves"), ref)
            if sel is None:
                raise RuntimeError(f"{arm} seed {seed} epoch {epoch}: balanced selection needs forward and reverse "
                                   "validation curves (fail closed)")
            record["select"] = sel
        improved = sel < best - 1e-6
        sched_progress = schedule_improved(sel, best, sched)     # before ``best`` moves (plateau count only)
        if improved:
            best, bad, best_state = sel, 0, _trainable_state(model)
            record["best"] = True
        else:
            bad += 1
        if sched and not is_cosine(sched):      # reduce-on-plateau on the EMA validation loss, for the next epoch
            lr_scale, plateau_bad = plateau_update(lr_scale, plateau_bad, sched_progress, sched)
            record["lr_scale_next"] = lr_scale
        if ema is not None:
            ema.swap(model)                     # raw weights back for the next epoch's steps
        record["epoch_seconds"] = time.time() - t0      # wall time incl. readout and curves (persisted: survives resume)
        history.append(record)
        # per-epoch curve on disk, so a run that is stopped or interrupted still shows how far it got
        _atomic_json(out_dir / "history.json", {"arm": arm, "seed": seed, "history": history,
                                                 "readout_val_mse_init": readout_init})
        log(f"{arm} seed {seed} epoch {epoch}: train {train_terms['total']:.4f} val {val:.4f}"
            + (f" readout {record['readout_val_mse']:.4f}" if has_flow else "")
            + f" ({record['seconds']:.0f}s)")
        _atomic_torch(state_path, {"identity": identity, "model": _trainable_state(model),
                                   "optimizer": opt.state_dict(), "history": history,
                                   "epoch": epoch + 1, "best": best, "bad": bad,
                                   "best_state": best_state, "readout_init": readout_init,
                                   "ema": ema.state_dict() if ema is not None else None,
                                   "lr_scale": lr_scale, "plateau_bad": plateau_bad})
        if on_epoch is not None:                # v3.2 sweep: report the epoch to a pruner (may raise to stop the run)
            on_epoch(epoch, record)
        if may_stop(epoch + 1, bad, budget["patience"], min_ep, floor_now()):
            break
    if best_state is None:
        raise RuntimeError(f"{arm} seed {seed}: no finite validation epoch to select")
    _load_trainable(model, best_state)
    best_epoch = [h["epoch"] for h in history if h.get("best")][-1]
    report = {"arm": arm, "seed": seed, "identity": identity, "history": history,
              "best_epoch": best_epoch, "best_val_ssl": best,
              "elapsed_seconds": time.time() - clock,
              "epochs_run": len(history), "stop_reason": stop_reason(len(history), budget["max_epochs"])}
    if stab:
        report.update(min_epochs=min_ep, ema_decay=ema.decay, stability=stab)
    if has_flow:
        readout_best = readout_mse(builder, model, arm, device, fit_idx, val_idx, family)
        from .stats import RIDGE_GRID
        if READOUT_LAMBDAS and READOUT_LAMBDAS[-1] >= max(RIDGE_GRID):
            log(f"WARNING {arm} seed {seed}: readout ridge penalty at the grid maximum "
                "(readout near the mean predictor; the N5 comparison may be noise)")
        report.update({"readout_ridge_penalties": list(READOUT_LAMBDAS),
                       "readout_val_mse_init": readout_init, "readout_val_mse_best": readout_best,
                       # fail closed: NaN or no improvement both count as not improved
                       "representation_not_improved": not bool(readout_best < readout_init)})
        _atomic_torch(out_dir / "flow_encoder.pt", {"state": model.encoder.flow_state(),
                                                    "identity": identity, "arm": arm})
        # the selected modules (encoder flow state + temporal module + heads) for the checkpoint export
        _atomic_torch(out_dir / "best_state.pt", {"state": _trainable_state(model), "identity": identity,
                                                  "arm": arm, "best_epoch": [h["epoch"] for h in history if h.get("best")][-1]})
        from .checks import zf_fixture_hash
        report["zf_fixture"] = zf_fixture_hash(model.encoder)
    getattr(family, "predict_and_save", _predict_and_save)(model, builder, out_dir, arm, device, fit_idx, family)
    _atomic_json(out_dir / "report.json", report)
    state_path.unlink(missing_ok=True)          # trainer state is discarded after finalization
    summary = {k: report[k] for k in report if k != "history"}
    _atomic_json(done, summary)
    return summary


def _predict_and_save(model, builder, out_dir, arm, device, fit_idx, family) -> None:
    arrays = {}
    for block in ("validation", "test"):
        if builder.tab.rows.get(block) is None:
            continue
        index = np.arange(len(builder.tab.rows[block]["s"]))
        out = infer(model, builder, block, index, arm, device, want_zf=True)
        arrays[f"{block}_q"] = out["q"]
        arrays[f"{block}_dz"] = out["dz"].astype(np.float16)
        if "zf" in out:
            arrays[f"{block}_zf"] = out["zf"]
    if model.encoder is not None:
        arrays["fit_zf"] = infer(model, builder, "train", fit_idx, arm, device, want_zf=True)["zf"]
        arrays["fit_index"] = fit_idx
    if arm == family.occlusion_arm and builder.tab.rows.get("test") is not None:
        index = np.arange(len(builder.tab.rows["test"]["s"]))
        for part in ("ladder", "sizes"):
            arrays[f"test_q_occ_{part}"] = _occluded(model, builder, index, part, device)
    _atomic_npz(Path(out_dir) / "pred.npz", **arrays)


@torch.no_grad()
def _occluded(model, builder, index, part, device, batch: int = 512) -> np.ndarray:
    """Occlusion (post hoc, report only): the ladder or the print sizes swapped for the
    price-derived stand-in (uniform over the real support / fold mean size profile)."""
    from .normalize import SIZE_SLICE
    model.eval()
    out = []
    for lo in range(0, len(index), batch):
        b = builder.batch("test", index[lo:lo + batch], "FLOW")
        proxy = builder.batch("test", index[lo:lo + batch], "PROXY")
        if part == "ladder":
            b["lad"] = proxy["lad"]
        else:
            b["tok"][..., SIZE_SLICE] = proxy["tok"][..., SIZE_SLICE]
        q, _, _ = model(to_device(b, device))
        out.append(q.float().cpu().numpy())
    return np.concatenate(out)


def _validation_loss(model, builder, val_idx, arm, device, weights, family) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for lo in range(0, len(val_idx), 512):
            batch = to_device(builder.batch("validation", val_idx[lo:lo + 512], arm), device)
            terms = family.terms(model, batch, weights, train=False)
            n = len(next(iter(batch.values())))
            total += float(terms["total"]) * n
            count += n
    return total / max(count, 1)


def _alpha(model) -> float | None:
    alpha = getattr(getattr(model, "head", model), "alpha", None)
    return None if alpha is None else float(alpha.detach().cpu())


def _trainable_state(model) -> dict:
    """Everything trainable: the temporary modules plus the encoder's flow artifact state."""
    state = {f"m.{k}": v.detach().cpu().clone() for k, v in model.state_dict().items()
             if not k.startswith("encoder.")}
    if model.encoder is not None:
        state.update({f"enc.{k}": v for k, v in model.encoder.flow_state().items()})
    return state


def _load_trainable(model, state: dict) -> None:
    own = {k[2:]: v for k, v in state.items() if k.startswith("m.")}
    result = model.load_state_dict(own, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("encoder.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"trainable state mismatch: {missing} {result.unexpected_keys}")
    if model.encoder is not None:
        model.encoder.load_flow_state({k[4:]: v for k, v in state.items() if k.startswith("enc.")})


def _train_lin(builder, out_dir: Path, seed: int, budget: dict, identity: str) -> dict:
    rows = builder.tab.rows
    index = np.arange(0, len(rows["train"]["s"]), budget.get("lin_train_stride", 1))
    x = np.concatenate([builder.batch("train", index[lo:lo + 8192], "LIN")["lin"]
                        for lo in range(0, len(index), 8192)])
    params = fit_lin(x, rows["train"]["r0"][index], seed=0)   # rows are chronological
    arrays = {}
    for block in ("validation", "test"):
        if rows.get(block) is None:
            continue
        idx = np.arange(len(rows[block]["s"]))
        xb = np.concatenate([builder.batch(block, idx[lo:lo + 8192], "LIN")["lin"]
                             for lo in range(0, len(idx), 8192)])
        arrays[f"{block}_q"] = predict_lin(params, xb)
    _atomic_npz(out_dir / "pred.npz", **arrays)
    np.savez(out_dir / "lin_params.npz", weight=params["weight"], bias=params["bias"])
    summary = {"arm": "LIN", "seed": seed, "identity": identity, "history": params["history"],
               "deterministic": True, "converged": params["converged"],
               "heldout_pinball": params["heldout_pinball"], "epochs": params["epochs"]}
    _atomic_json(out_dir / "report.json", summary)
    _atomic_json(out_dir / "done.json", summary)
    return summary
