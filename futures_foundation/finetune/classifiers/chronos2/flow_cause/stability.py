"""Training stability for contract v3.2 (lead and owner 2026-12-18, after the sweep's noise floor): the base design's
seed SD of the sweep objective was 0.143 at 20 epochs. Three seeds peaked at the cap (cut mid-descent) and one was
stopped by patience on a temporary plateau. The levers, all read from ``training`` in the contract and carried in the
frozen budget (so in every run identity), the same in every run (noise floor, sweep, re-score, confirmation, frozen
runs):

- ``lr_schedule`` (``warmup_plateau``): a linear warmup over ``warmup_epochs``, then reduce-on-plateau on the EMA
  validation loss: after ``plateau_patience`` consecutive epochs without a new best the rate is multiplied by
  ``factor``, down to ``min_fraction`` x the base rate. The scale is part of the trainer state; the warmup is a pure
  function of the global step.
- ``ema_tau_epochs``: an exponential moving average of the trainable weights with a time constant in epochs
  (per-step decay ``1 - 1 / (tau x steps_per_epoch)``: 0.999 at fold B's ~400 steps per epoch with tau 2.5, 0.9965 at
  the sweep block's 114), warmed up as ``min(decay, (1 + n) / (10 + n))``. Every evaluation (validation loss, readout,
  learning curves), the best-epoch selection and the saved state read the EMA weights; training steps the raw ones.
- ``min_epochs``: no stop before this many epochs (protects against plateau kills such as the seed stopped at epoch
  12 after a plateau from epoch 7).
- stop: after ``min_epochs``, when the rate is at its floor AND ``patience`` epochs passed without a new best; or at
  ``max_epochs``. Best-checkpoint selection is unchanged (best validation loss, improvement > 1e-6).

Pure helpers here (no torch at import); :class:`Ema` imports torch lazily. Contracts before v3.2 carry none of the keys
and train exactly as before."""
from __future__ import annotations

import copy
import math

STABILITY_KEYS = ("lr_schedule", "ema_tau_epochs", "min_epochs")


def _num(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"training.{name} {value!r} must be a finite number")
    return float(value)


def check_stability(training: dict) -> dict:
    """The stability settings from a contract's ``training`` (or a frozen budget), validated. Fails closed on a
    missing key or a malformed value."""
    missing = [k for k in STABILITY_KEYS if k not in training]
    if missing:
        raise ValueError(f"training is missing the stability settings {missing} (contract v3.2; fail closed)")
    sched = training["lr_schedule"]
    if not isinstance(sched, dict) or sched.get("kind") != "warmup_plateau":
        raise ValueError(f"training.lr_schedule {sched!r} must be {{'kind': 'warmup_plateau', ...}}")
    warm = _num(sched.get("warmup_epochs"), "lr_schedule.warmup_epochs")
    factor = _num(sched.get("factor"), "lr_schedule.factor")
    pat = sched.get("plateau_patience")
    floor = _num(sched.get("min_fraction"), "lr_schedule.min_fraction")
    tau = _num(training["ema_tau_epochs"], "ema_tau_epochs")
    min_ep = training["min_epochs"]
    if isinstance(pat, bool) or not isinstance(pat, int) or isinstance(min_ep, bool) or not isinstance(min_ep, int):
        raise ValueError(f"lr_schedule.plateau_patience {pat!r} and min_epochs {min_ep!r} must be integers")
    if not (0 <= warm and 0 < factor < 1 and pat >= 1 and 0 < floor <= 1 and tau > 0 and min_ep >= 0):
        raise ValueError(f"stability settings out of range: {sched}, ema_tau_epochs {tau}, min_epochs {min_ep}")
    return {"lr_schedule": {"kind": "warmup_plateau", "warmup_epochs": warm, "factor": factor,
                            "plateau_patience": pat, "min_fraction": floor},
            "ema_tau_epochs": tau, "min_epochs": min_ep}


def carry(budget: dict, training: dict, *, required: bool = False) -> dict:
    """``budget`` plus the contract's stability settings (validated) when ``training`` has any, so they ride in the
    frozen budget and every run identity; unchanged for a contract without them unless ``required`` (fail closed)."""
    if not required and not any(k in training for k in STABILITY_KEYS):
        return dict(budget)
    check_stability(training)
    return dict(budget) | {k: copy.deepcopy(training[k]) for k in STABILITY_KEYS}


def warmup_factor(step: int, warmup_steps: int) -> float:
    """Linear warmup ``(step + 1) / warmup_steps`` over the first ``warmup_steps`` global steps (0-based), then 1."""
    return (step + 1) / warmup_steps if step < warmup_steps else 1.0


def plateau_update(scale: float, plateau_bad: int, improved: bool, sched: dict) -> tuple[float, int]:
    """Reduce-on-plateau after an epoch: a new best resets the count; ``plateau_patience`` epochs in a row without one
    multiply ``scale`` by ``factor`` (floored at ``min_fraction``) and reset the count."""
    plateau_bad = 0 if improved else plateau_bad + 1
    if plateau_bad >= sched["plateau_patience"] and not at_floor(scale, sched):
        scale, plateau_bad = max(scale * sched["factor"], sched["min_fraction"]), 0
    return scale, plateau_bad


def at_floor(scale: float, sched: dict) -> bool:
    return scale <= sched["min_fraction"] * (1 + 1e-9)


def ema_decay(tau_epochs: float, steps_per_epoch: int) -> float:
    """Per-step EMA decay for a time constant of ``tau_epochs`` epochs."""
    return 1.0 - 1.0 / max(float(tau_epochs) * int(steps_per_epoch), 1.0)


def may_stop(epochs_done: int, bad: int, patience: int, min_epochs_: int, floor_reached: bool = True) -> bool:
    """Stop only after ``min_epochs_`` epochs, with ``patience`` epochs without a new best and (v3.2) the learning
    rate at its floor."""
    return epochs_done >= min_epochs_ and bad >= patience and floor_reached


def stop_reason(epochs_run: int, max_epochs: int) -> str:
    return "cap" if epochs_run >= max_epochs else "patience"


class Ema:
    """Shadow copy of the trainable parameters (float32, on their device)."""

    def __init__(self, model, decay: float):
        import torch
        self.decay, self.updates = float(decay), 0
        with torch.no_grad():
            self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    def update(self, model) -> None:
        import torch
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1 - d)

    def swap(self, model) -> None:
        """Exchange the model's trainable weights with the shadow (call twice to restore)."""
        import torch
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    raw = p.detach().clone().float()
                    p.copy_(self.shadow[n].to(p.dtype))
                    self.shadow[n] = raw

    def state_dict(self) -> dict:
        return {"decay": self.decay, "updates": self.updates,
                "shadow": {n: v.detach().cpu().clone() for n, v in self.shadow.items()}}

    def load_state_dict(self, state: dict) -> None:
        if set(state["shadow"]) != set(self.shadow):
            raise RuntimeError("EMA state does not match the model's trainable parameters")
        self.decay, self.updates = float(state["decay"]), int(state["updates"])
        for n, v in state["shadow"].items():
            self.shadow[n] = v.to(self.shadow[n].device).float()
