"""Probe Atlas for flow-cause checkpoints: the NQ order-flow atlas plus the 9x4 retention check.

Evaluation only. The atlas's probe labels are built here, after a checkpoint exists, and never
feed training, checkpoint selection or a fold decision. This module lives outside the hashed
``flow_cause`` package on purpose: no flow-cause training, selection or orchestrator module
imports it (``tests/test_chronos2_flow_cause_atlas.py``), and adding it does not change a
running flow-cause run's code identity.

Two sections, never pooled (a 2560-d price row and a 256-d ``z_joint`` row cannot share a probe):

1. Retention (non-flow streams). The ordinary 9x4 atlas runs twice per control, once through
   the flow checkpoint directory (its top-level adapter is a byte copy of the Mask adapter) and
   once through the Mask checkpoint directory, each embedded independently. Every non-NQ row
   must be bit-identical. NQ rows are reported too; on the OHLCV path they are also the Mask's.
   This is a loader/determinism check at float16: the atlas exposes only the top-level adapter,
   so ``flow/`` cannot reach either run. It runs the stock 9x4 atlas (2025 eval rows included),
   which reads OHLCV only; no flow input is read for 2025.
2. The NQ order-flow atlas: its own NQ-only atlas run, never mixed into the 9x4 aggregate or its
   worst-stream numbers. Corpus: the four NQ streams (every NQ timeframe maps onto the 1-min flow
   windows), rows whose pivot closes between 2021-05-03 and 2025-11-30 (where flow exists). One
   fixed row set: atlas corpus rows on the four NQ streams whose
   decision close (pivot bar open + timeframe, UTC ms) is a decision boundary of the stage's
   flow grid on a session the flow encoder embeds. For those exact rows the Mask arm is the
   atlas's own window embedding through the Mask directory, and the flow arms are ``z_joint``
   and ``z_flow`` (stage A) or ``z_hist`` (stage C) at that boundary. Labels, thresholds and
   masks come from the atlas's own probe table, computed once; every arm is fitted by the
   atlas's own ``_fit_probe`` (solver, seed, subsample, thresholds unchanged).

Rows whose flow is missing or masked (roll mismatch, L1 gap or parity, RTH clock, incomplete
minutes) are dropped for every arm identically and counted per stream.

Windows: probes fit on rows closing in [2021-05-03, 2024-01-01) (flow starts 2021-05-03; the
atlas fit end). Scored by default on [2024-01-01, 2025-01-01): the dev-fold-2 test year, already
a development surface. Scoring through 2025-11-30 reads fold 3's one-shot window through a flow
checkpoint and needs an explicit acknowledgement (``--eval-through-2025-11``); a checkpoint whose
fit window reaches its eval rows (fold 3, final) is refused. ``run`` on a checkpoint inside a
run directory waits for that stage's development outcome (no atlas number before the decisions).

Flow probes (NQ order-flow atlas only, reported separately as "flow probes"): generic, causal
probes in the atlas's retention/prediction style built from the flow at each row's boundary t
(minutes that closed by t): retention of the recent signed delta (upper and lower tercile),
aggressive volume against its time-of-day normal, large-print presence and one-sidedness of the
last five minutes; prediction, magnitude only, of a large forward move (the atlas's
|forward_return|) after high effort and after an effort/result mismatch (high effort, small
range). Every threshold and normal comes from the fit rows only. The Mask arm has no flow input,
so its score on the flow-retention probes is the reference floor, not a finding.

Statistics: the atlas's AUC, per-stream AUC and worst-stream AUC per arm and control. New here
(the atlas has no SE): the paired lift (arm AUC - Mask AUC, or real - control on the same arm)
with a day-block bootstrap SE and one-sided 5% bounds, on identical evaluation rows.

Controls: ``real`` / ``shuffle`` / ``random`` with the atlas's rules. The Mask arm's control is
the atlas's own OHLCV-window control. A flow arm's control corrupts only the flow inputs (minute
tokens and ladders) with the same key-derived seed rule: ``shuffle`` permutes the minute order
per row, keeping each minute's token and ladder together (order-free aggregate ladders kept);
``random`` replaces them with standard normals. Stage C rows hold 12 five-minute windows:
``shuffle`` also permutes the window order per row (minutes within each window and the windows
themselves; ``orient``, the 60-minute summed pressure, is order-invariant and kept), and
``random`` also replaces ``orient``. The price side of ``z_joint`` (and stage A's shared
vwap/high/low inputs) stays real, so a flow arm's gain over its controls is the flow's.
``z_price`` (the encoder's own 1-min Mask embedding at t) is reported beside the atlas-window
Mask arm as a matched 1-min baseline; NQ@1min is the headline stream.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

FLOW_TICKER = "NQ"
CONTROLS = ("real", "shuffle", "random")
PAIRED_FIT_WINDOW = ("2021-05-03", "2024-01-01")
PAIRED_EVAL_WINDOW = ("2024-01-01", "2025-01-01")
FLOW_EVAL_WINDOW_THROUGH_2025_11 = ("2024-01-01", "2025-12-01")
FLOW_DATES = ("2021-05-03", "2025-11-30")
FOLD3_START = "2025-01-01"
HEADLINE_STREAM = "NQ@1min"
DEGENERATE_POS_RATE = 0.05
FLOW_WINDOW, FLOW_RECENT = 15, 5               # minutes closed by t
LARGE_PRINT_MIN = 50                           # contracts: SIZE_FINE_EDGES bins from 50 up
TOD_BUCKET_MINUTES = 30
REPORT_SCHEMA = "ffm_chronos2_flow_cause_atlas_v1"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
RETENTION_PROBES = ("ret_vol_regime", "ret_squeeze", "ret_vol_surge", "ret_day_position", "ret_ny_session")
MEASURED_PREFIXES = ("pred_fwd_large_move", "pred_vol_expand", "pred_mv_", "pred_trend_h", "pred_expansion_h")


# ------------------------------------------------------------------------------ sources, roles
def embedding_sources(stage: str) -> tuple[str, ...]:
    return ("z_joint", "z_flow") if stage == "A" else ("z_joint", "z_hist")


def parse_sources(text: str | None, stage: str) -> tuple[str, ...]:
    allowed = embedding_sources(stage)
    if not text:
        return allowed
    chosen = tuple(item.strip() for item in text.split(",") if item.strip())
    bad = [item for item in chosen if item not in allowed]
    if bad or not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(f"stage {stage} embedding sources are {allowed} (the Mask arm is always the baseline); got {chosen}")
    return chosen


def probe_role(name: str, pos_rate: float | None = None) -> str:
    """Coordinator rule: direction probes are reported but are not a success criterion.

    A probe whose positive rate on this subset is within 5% of 0 or 1 (e.g. the session probe on
    RTH-only rows) is reported, not measured.
    """
    if name.startswith("flow_"):
        degenerate = pos_rate is not None and not DEGENERATE_POS_RATE <= pos_rate <= 1 - DEGENERATE_POS_RATE
        return "flow_probe_near_degenerate" if degenerate else "flow_probe"
    if "direction" in name:
        return "direction_not_success"
    if pos_rate is not None and not DEGENERATE_POS_RATE <= pos_rate <= 1 - DEGENERATE_POS_RATE:
        return "reported_near_degenerate"
    if name in RETENTION_PROBES or name.startswith(MEASURED_PREFIXES):
        return "measured"
    return "reported"


# ------------------------------------------------------------------------------ time and join
def decision_close_ms(bar_opens, timeframe: str) -> np.ndarray:
    import pandas as pd
    opens = pd.DatetimeIndex(bar_opens)
    return ((opens + pd.Timedelta(timeframe)).as_unit("ns").asi8 // 1_000_000).astype(np.int64)


def in_decision_window(close_ms: np.ndarray, stage: str) -> np.ndarray:
    """True where a UTC-ms close is a minute boundary on the stage's ET decision grid."""
    import pandas as pd
    from .flow_cause import features as fx
    from .flow_cause import temporal as tc
    close_ms = np.asarray(close_ms, np.int64)
    et = pd.DatetimeIndex(pd.to_datetime(close_ms, unit="ms", utc=True)).tz_convert("America/New_York")
    start_h, start_m = (int(x) for x in fx.GRID_START.split(":"))
    grid = (et.hour.to_numpy() * 60 + et.minute.to_numpy()) - (start_h * 60 + start_m)
    boundaries = fx.DECISIONS if stage == "A" else tc.DECISIONS_C
    return (close_ms % 60_000 == 0) & np.isin(grid, boundaries)


def et_days(close_ms: np.ndarray) -> np.ndarray:
    import pandas as pd
    et = pd.DatetimeIndex(pd.to_datetime(np.asarray(close_ms, np.int64), unit="ms", utc=True)).tz_convert(
        "America/New_York")
    return np.asarray(et.strftime("%Y-%m-%d"))


def join_rows(atlas_close_ms: np.ndarray, flow_t_ms: np.ndarray) -> np.ndarray:
    """Index into ``flow_t_ms`` of the boundary equal to each atlas close (exact ms), else -1."""
    flow_t_ms = np.asarray(flow_t_ms, np.int64)
    if len(np.unique(flow_t_ms)) != len(flow_t_ms):
        raise ValueError("flow boundaries are not unique")
    order = np.argsort(flow_t_ms)
    ordered = flow_t_ms[order]
    atlas_close_ms = np.asarray(atlas_close_ms, np.int64)
    pos = np.searchsorted(ordered, atlas_close_ms)
    hit = (pos < len(ordered)) & (ordered[np.minimum(pos, len(ordered) - 1)] == atlas_close_ms) if len(ordered) \
        else np.zeros(len(atlas_close_ms), bool)
    out = np.full(len(atlas_close_ms), -1, np.int64)
    out[hit] = order[pos[hit]]
    return out


# ------------------------------------------------------------------------------------ controls
def _seed(key: str, control: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{key}|{control}".encode()).digest()[:8], "little")


def corrupt_flow_batch(batch: dict, control: str, keys: list[str]) -> dict:
    """The atlas's input controls applied to the flow inputs (``tok``, ``lad``) only."""
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}")
    out = dict(batch)
    if control == "real":
        return out
    tok, lad = np.array(batch["tok"], copy=True), np.array(batch["lad"], copy=True)
    if len(tok) % len(keys) or len(lad) != len(tok):
        raise ValueError("flow batch does not divide into its rows")
    per = len(tok) // len(keys)
    width = tok.shape[1]
    if per > 1 and control == "shuffle":           # stage C: permute each row's window order too
        for r, key in enumerate(keys):
            order = np.random.default_rng(_seed(f"{key}|windows", control)).permutation(per)
            block = slice(r * per, (r + 1) * per)
            tok[block], lad[block] = tok[block][order], lad[block][order]
    if "orient" in batch and control == "random":   # flow-derived pressure side and size
        orient = np.array(batch["orient"], copy=True)
        for r, key in enumerate(keys):
            orient[r] = np.random.default_rng(_seed(f"{key}|orient", control)).standard_normal(
                orient.shape[1:]).astype(orient.dtype)
        out["orient"] = orient
    for i in range(len(tok)):
        rng = np.random.default_rng(_seed(f"{keys[i // per]}|{i % per}", control))
        if control == "shuffle":
            perm = rng.permutation(width)
            tok[i] = tok[i][perm]
            lad[i, :width] = lad[i][perm]           # the same minute order; trailing aggregate kept
        else:
            tok[i] = rng.standard_normal(tok.shape[1:]).astype(tok.dtype)
            lad[i] = rng.standard_normal(lad.shape[1:]).astype(lad.dtype)
    out["tok"], out["lad"] = tok, lad
    return out


class ControlledBuilder:
    """Wraps a flow-cause batch builder; batches come out with the control applied."""

    def __init__(self, builder, control: str, rows: dict, *, day: str):
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}")
        self._builder, self._control, self._rows, self._day = builder, control, rows, day

    def batch(self, block, index, arm):
        out = self._builder.batch(block, index, arm)
        keys = [f"{self._day}|{int(self._rows['t'][i])}" for i in np.asarray(index)]
        return corrupt_flow_batch(out, self._control, keys)

    def __getattr__(self, name):
        return getattr(self._builder, name)


def controlled_encoder_class():
    """``FlowCauseEncoder`` with a ``control`` attribute and a per-day price-embedding memo."""
    from .flow_cause.inference import FlowCauseEncoder

    class ControlledFlowEncoder(FlowCauseEncoder):
        control = "real"
        _memo: tuple | None = None
        _day: str | None = None

        def _price_embeddings(self, bars, day):
            if self._memo is None or self._memo[0] != day:
                self._memo = (day, super()._price_embeddings(bars, day))
            return self._memo[1]

        def _embed_built(self, day, built, grid0, *args, **kwargs):
            self._day, self._built, self._grid0 = day, built, grid0      # flow state for the flow probes
            return super()._embed_built(day, built, grid0, *args, **kwargs)

        def _rows_a(self, *args):
            builder, rows = super()._rows_a(*args)
            return ControlledBuilder(builder, self.control, rows, day=self._day), rows

        def _rows_c(self, *args):
            builder, rows = super()._rows_c(*args)
            return ControlledBuilder(builder, self.control, rows, day=self._day), rows

    return ControlledFlowEncoder


# ------------------------------------------------------------ the atlas's probe table and solver
@contextmanager
def atlas_window(atlas, eval_window: tuple[str, str]):
    import pandas as pd
    saved = (atlas.EVAL_START, atlas.EVAL_END)
    start, end = (pd.Timestamp(x, tz="UTC") for x in eval_window)
    if not atlas.FIT_END <= start < end:
        raise ValueError("paired eval window must start at or after the atlas fit end")
    atlas.EVAL_START, atlas.EVAL_END = start, end
    try:
        yield
    finally:
        atlas.EVAL_START, atlas.EVAL_END = saved


def capture_probes(atlas, bars_by_stream: dict, keys: list, fields: dict, *, eval_window: tuple[str, str]):
    """Run the atlas's own ``main`` on a given pool and record its probe table (no fitting)."""
    captured = []
    names = ("_load_pool", "_embeddings", "_fit_probe", "ATLAS_OUT")
    saved = {name: getattr(atlas, name) for name in names}

    def capture(name, family, labels, valid, train, evaluate, embeddings, streams):
        captured.append({"name": name, "family": family, "labels": np.asarray(labels), "valid": np.asarray(valid),
                         "train": np.asarray(train), "evaluate": np.asarray(evaluate)})
        return None

    atlas._load_pool = lambda: (bars_by_stream, keys, fields)
    atlas._embeddings = lambda bars, rows: np.zeros((len(rows), 1), np.float32)
    atlas._fit_probe = capture
    atlas.ATLAS_OUT = None
    try:
        with atlas_window(atlas, eval_window):
            atlas.main()
    finally:
        for name, value in saved.items():
            setattr(atlas, name, value)
    if not captured:
        raise RuntimeError("the atlas produced no probe table")
    train, evaluate = captured[0]["train"], captured[0]["evaluate"]
    for probe in captured:
        if not (np.array_equal(probe["train"], train) and np.array_equal(probe["evaluate"], evaluate)):
            raise RuntimeError("atlas probes disagree on the split")
    return captured, train, evaluate


def fit_probe(atlas, probe: dict, train, evaluate, embeddings, streams) -> dict | None:
    """The atlas's ``_fit_probe`` unchanged; its evaluation probabilities are recorded on the way."""
    import sklearn.linear_model as linear
    from sklearn.metrics import roc_auc_score
    recorded = []
    original = linear.LogisticRegression

    class Recording(original):
        def predict_proba(self, X):
            out = super().predict_proba(X)
            recorded.append(out[:, 1].copy())
            return out

    linear.LogisticRegression = Recording
    try:
        result = atlas._fit_probe(probe["name"], probe["family"], probe["labels"], probe["valid"], train, evaluate,
                                  embeddings, streams)
    finally:
        linear.LogisticRegression = original
    if result is None:
        return None
    if len(recorded) != 1:
        raise RuntimeError("the atlas solver changed: expected one probability call")
    rows = np.flatnonzero(evaluate & probe["valid"])
    y = np.asarray(probe["labels"], int)[rows]
    auc = float(roc_auc_score(y, recorded[0]))
    if round(auc, 4) != result["auc"]:
        raise RuntimeError(f"{probe['name']}: recorded probabilities do not reproduce the atlas AUC")
    return {"atlas": result, "prob": recorded[0], "y": y, "rows": rows, "auc_exact": auc}


# --------------------------------------------------------------------------- paired statistics
def weighted_auc(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUC (ties count half) for each row of ``weights`` [draws, n]."""
    y = np.asarray(y, bool)
    order = np.argsort(np.asarray(p), kind="mergesort")
    ps, ys = np.asarray(p)[order], y[order]
    w = np.asarray(weights, float)[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(ps)) + 1]
    gp = np.add.reduceat(w * ys, starts, axis=1)
    gn = np.add.reduceat(w * ~ys, starts, axis=1)
    below = np.cumsum(gn, 1) - gn
    num = (gp * (below + 0.5 * gn)).sum(1)
    den = gp.sum(1) * gn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def paired_lift(y, p_a, p_b, days, *, draws: int = 2000, seed: int = 0, alpha: float = 0.05,
                chunk: int = 200) -> dict:
    """AUC(a) - AUC(b) on identical rows with a day-block bootstrap (same days in both arms)."""
    y = np.asarray(y, bool)
    ones = np.ones((1, len(y)))
    point = float(weighted_auc(y, p_a, ones)[0] - weighted_auc(y, p_b, ones)[0])
    _, codes = np.unique(np.asarray(days), return_inverse=True)
    n_days = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    diffs = []
    for lo in range(0, draws, chunk):
        size = min(chunk, draws - lo)
        picks = rng.integers(0, n_days, (size, n_days))
        counts = np.stack([np.bincount(row, minlength=n_days) for row in picks]).astype(float)
        w = counts[:, codes]
        diffs.append(weighted_auc(y, p_a, w) - weighted_auc(y, p_b, w))
    diffs = np.concatenate(diffs)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) < 2:
        raise ValueError("bootstrap produced no finite AUC differences (one class on every draw)")
    return {"lift": round(point, 6), "se": round(float(diffs.std(ddof=1)), 6),
            "lower": round(float(np.quantile(diffs, alpha)), 6), "upper": round(float(np.quantile(diffs, 1 - alpha)), 6),
            "n_rows": int(len(y)), "n_days": n_days, "draws": int(len(diffs))}


def verdict(probes: dict, arm: str, stream: str | None = None) -> dict:
    """Report-only reading of the coordinator's rule for one flow arm (gates nothing).

    Pooled (``stream`` None): pooled AUC >= Mask and the NQ worst-stream AUC no lower than Mask's
    beyond the paired SE on Mask's worst stream (a missing SE counts as 0). Per stream: that
    stream's paired lift >= 0. A claimed improvement needs the one-sided 5% lower bound > 0 over
    Mask and over the arm's own shuffle and random controls (pooled or on that stream).
    """
    measured = {name: p for name, p in probes.items() if p["role"] == "measured" and arm in p["vs_mask"]}
    if stream is not None:
        measured = {n: p for n, p in measured.items() if stream in p["per_stream_lift"].get(arm, {})}
    regressions, improves = [], []
    for name, p in measured.items():
        if stream is None:
            lift, controls = p["vs_mask"][arm], p["vs_controls"].get(arm, {})
            mine, base = p["arms"][arm].get("worst_stream_auc"), p["arms"]["mask"].get("worst_stream_auc")
            worst_delta = None if mine is None or base is None else round(mine - base, 4)
            se = p["worst_stream_se"].get(arm) or 0.0
            worse = lift["lift"] < 0 or (worst_delta is not None and worst_delta < -se)
            detail = {"worst_stream_delta": worst_delta, "worst_stream_se": se}
        else:
            lift = p["per_stream_lift"][arm][stream]
            controls = p["per_stream_controls"].get(arm, {}).get(stream, {})
            worse, detail = lift["lift"] < 0, {}
        if worse:
            regressions.append({"probe": name, "lift": lift["lift"], "se": lift["se"], **detail})
        if lift["lower"] > 0 and all(controls.get(c, {}).get("lower", -1) > 0 for c in ("shuffle", "random")):
            improves.append(name)
    return {
        "arm": arm, "stream": stream or "pooled NQ", "measured_probes": sorted(measured),
        "not_worse_than_mask": not regressions and bool(measured), "regressions": regressions,
        "improves": sorted(improves),
        "rule": "measured probes only; direction probes are reported, not a success criterion; report-only",
    }

# ----------------------------------------------------------------------------------- retention
def compare_retention(candidate: np.ndarray, mask: np.ndarray, streams: np.ndarray) -> dict:
    """Bitwise equality of two atlas embedding caches, split into non-flow and NQ rows."""
    candidate, mask, streams = np.asarray(candidate), np.asarray(mask), np.asarray(streams)
    if candidate.shape != mask.shape or candidate.dtype != mask.dtype or len(streams) != len(mask):
        raise ValueError("retention caches differ in shape, dtype or rows")
    flat_c = candidate.reshape(len(candidate), -1).view(np.uint8)
    flat_m = mask.reshape(len(mask), -1).view(np.uint8)
    equal = (flat_c == flat_m).all(1)
    flow = np.asarray([s.split("@")[0] == FLOW_TICKER for s in streams])
    return {
        "non_flow_bit_identical": bool((~flow).any() and equal[~flow].all()),
        "flow_streams_bit_identical": bool(equal[flow].all()),
        "non_flow_rows": int((~flow).sum()), "flow_stream_rows": int(flow.sum()),
        "differing_streams": sorted(set(streams[~flow & ~equal])),
        "differing_flow_streams": sorted(set(streams[flow & ~equal])),
    }


def check_cache_pool(identity_path: Path, pool_sha256: str) -> None:
    """Bind an atlas embedding cache to the pool whose stream labels are compared."""
    identity = json.loads(Path(identity_path).read_text())
    if identity.get("pool_sha256") != pool_sha256:
        raise ValueError(f"atlas cache {identity_path} was built on a different pool")


def retention_plan(flow_checkpoint: Path, mask_checkpoint: Path, *, controls=CONTROLS) -> list[dict]:
    flow, mask = Path(flow_checkpoint).resolve(), Path(mask_checkpoint).resolve()
    if flow == mask:
        raise ValueError("retention needs two independent embeddings: the flow and Mask directories are the same")
    plan = []
    for control in controls:
        plan.append({"control": control, "checkpoint": str(flow), "name": f"flow_{flow.name}"})
        plan.append({"control": control, "checkpoint": str(mask), "name": f"mask_{mask.name}"})
    return plan


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adapter_byte_identity(flow_checkpoint: Path, mask_checkpoint: Path) -> dict:
    files = {name: {"flow": _sha(Path(flow_checkpoint) / name), "mask": _sha(Path(mask_checkpoint) / name)}
             for name in ADAPTER_FILES}
    return {"identical": all(v["flow"] == v["mask"] for v in files.values()), "files": files}


# ------------------------------------------------------------------------- windows and folds
def check_fit_window(report: dict, eval_window: tuple[str, str], *, fold3_acknowledged: bool = False) -> None:
    """Refuse a checkpoint whose fit reaches the eval rows, and an unacknowledged read of fold 3's window."""
    if eval_window[1] > FOLD3_START and not fold3_acknowledged:
        raise ValueError("the eval window reaches fold 3's one-shot window (2025); pass the explicit acknowledgement")
    info = (report.get("flow") or {}).get("fold_info") or {}
    last = [info[k] for k in ("train_last", "validation_last") if info.get(k)]
    if not last:
        raise ValueError("checkpoint report has no fit window (flow.fold_info); refused")
    if max(last) >= eval_window[0]:
        raise ValueError(f"checkpoint fit runs to {max(last)}, inside the paired eval window {eval_window}")


def dev_folds_finished(state: dict, stage: str) -> str | None:
    """The orchestrator's development outcome, read from ``state.json`` (read-only)."""
    units = state.get("units") or {}
    pre = units.get(f"{stage}/pre_fold_stop")
    if pre is not None:
        return pre["outcome"]
    outcomes = [(units.get(f"{stage}/{k}/decision") or {}).get("outcome") for k in ("0", "1", "2")]
    for outcome in outcomes:
        if outcome in ("FAIL", "STOP", "INCONCLUSIVE"):
            return outcome
    if all(o == "PASS" for o in outcomes):
        retention = units.get(f"{stage}/retention_after")
        if retention is None:
            return None
        return "PASS" if retention.get("ok") else "STOP"
    return None


def run_locked(run_dir: Path) -> bool:
    path = Path(run_dir) / "lock.pid"
    if not path.is_file():
        return False
    text = path.read_text().strip()
    pid = int(text) if text.isdigit() else 0
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def require_dev_outcome(checkpoint: Path, stage: str) -> str | None:
    """A checkpoint inside ``<work>/runs/<id>/stage_X/fold_k/checkpoints/`` is scored only after the
    stage's development outcome exists and the run has stopped. Outside a run directory: None."""
    parents = Path(checkpoint).resolve().parents
    run_dir = parents[3] if len(parents) > 3 else parents[-1]
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        return None
    outcome = dev_folds_finished(json.loads(state_path.read_text()), stage)
    if outcome is None or run_locked(run_dir):
        raise ValueError(f"stage {stage} of {run_dir.name} has no development outcome yet (or is running); "
                         "the atlas runs after the fold decisions")
    return outcome


def require_fold3_look(checkpoint: Path, stage: str) -> dict:
    """Scoring 2025 flow needs the stage's fold-3 look already recorded complete for this run
    (``<work>/fold3_ledger.json``); a checkpoint outside a run directory cannot be verified."""
    parents = Path(checkpoint).resolve().parents
    if len(parents) < 6 or not (parents[3] / "state.json").is_file():
        raise ValueError("2025 flow can be scored only for a run-directory checkpoint after its fold-3 look")
    run_dir = parents[3]
    ledger_path = run_dir.parents[1] / "fold3_ledger.json"
    looks = json.loads(ledger_path.read_text()).get("looks", []) if ledger_path.is_file() else []
    for look in looks:
        if look.get("stage") == stage and look.get("run_id") == run_dir.name and look.get("status") == "complete":
            return look
    raise ValueError(f"stage {stage} of run {run_dir.name} has no completed fold-3 look; 2025 stays unread")


def dev_checkpoints(run_dir: Path, stage: str) -> list[tuple[Path, Path]]:
    out = []
    for fold in ("0", "1", "2"):
        root = Path(run_dir) / f"stage_{stage}" / f"fold_{fold}" / "checkpoints"
        for ckpt in sorted(root.glob(f"chronos2_flow_cause_{stage.lower()}_f{fold}_s*")):
            report = ckpt.with_name(ckpt.name + ".report.json")
            if ckpt.is_dir() and report.is_file():
                out.append((ckpt, report))
    return out


# --------------------------------------------------------------------------------- NQ pool
def build_nq_pool(atlas, stage: str, *, fit_window=PAIRED_FIT_WINDOW, eval_window=PAIRED_EVAL_WINDOW):
    """The atlas's NQ pool restricted to the stage's flow grid, with the atlas's sampler and caps."""
    if fit_window[0] < FLOW_DATES[0] or eval_window[1] > FLOW_EVAL_WINDOW_THROUGH_2025_11[1]:
        raise ValueError(f"the NQ order-flow atlas is restricted to flow dates {FLOW_DATES}")
    import pandas as pd
    if pd.Timestamp(fit_window[1], tz="UTC") != atlas.FIT_END:
        raise ValueError("paired fit window must end at the atlas fit end")
    corpus = np.load(atlas.CORPUS, allow_pickle=False)
    corpus_ticker, corpus_tf = corpus["ticker"].astype(str), corpus["tf"].astype(str)
    corpus_ts = pd.to_datetime(corpus["ts"], utc=True).as_unit("ns")
    fit0, fit1 = (pd.Timestamp(x, tz="UTC") for x in fit_window)
    ev0, ev1 = (pd.Timestamp(x, tz="UTC") for x in eval_window)
    names = ("atr_pct", "squeeze", "vol_z", "day_pos", "hour", "forward_return", "atr_forward", "mv_strength",
             "mv_expansion", "mv_state", *atlas.MULTI_HORIZON_FIELDS)
    rows = {k: [] for k in ("timestamp", "trend_dir", "is_start", "ended", "stream", *names)}
    keys, close_all, bars_by_stream, counts = [], [], {}, {}
    with atlas_window(atlas, eval_window):
        for timeframe in atlas.TIMEFRAMES:
            bars = atlas._load_bars(FLOW_TICKER, timeframe)
            bars_by_stream[(FLOW_TICKER, timeframe)] = bars
            fields = atlas._stream_fields(bars)
            selected = np.where((corpus_ticker == FLOW_TICKER) & (corpus_tf == timeframe))[0]
            confirms = np.asarray(corpus["confirm"][selected], np.int64)
            stamps = pd.DatetimeIndex(corpus_ts[selected])
            ok = (confirms >= atlas.WINDOW - 1) & (confirms + atlas.MAX_FORWARD < len(bars["c"]))
            selected, confirms, stamps = selected[ok], confirms[ok], stamps[ok]
            if len(selected) and not np.array_equal(bars["ts"].asi8[confirms], stamps.asi8):
                raise RuntimeError(f"corpus/bar index mismatch for NQ@{timeframe}")
            duration = pd.Timedelta(timeframe)
            close = bars["ts"][confirms] + duration
            target = bars["ts"][confirms + atlas.MAX_FORWARD] + duration
            close_ms = decision_close_ms(bars["ts"][confirms], timeframe)
            grid = in_decision_window(close_ms, stage)
            fit_rows = atlas._even_sample(np.where(grid & (close >= fit0) & (close < fit1) & (target < fit1))[0],
                                          atlas.TRAIN_PER_STREAM)
            eval_rows = atlas._even_sample(np.where(grid & (close >= ev0) & (target < ev1))[0], atlas.EVAL_PER_STREAM)
            stream = f"{FLOW_TICKER}@{timeframe}"
            counts[stream] = {"fit": int(len(fit_rows)), "eval": int(len(eval_rows))}
            for local in np.concatenate([fit_rows, eval_rows]):
                row, confirm = int(selected[local]), int(confirms[local])
                keys.append((FLOW_TICKER, timeframe, confirm))
                close_all.append(int(close_ms[local]))
                rows["timestamp"].append(close[local])
                rows["trend_dir"].append(int(corpus["trend_dir"][row]))
                rows["is_start"].append(bool(corpus["is_start"][row]))
                rows["ended"].append(bool(corpus["ended"][row]))
                rows["stream"].append(stream)
                for name in names:
                    rows[name].append(fields[name][confirm])
    if not keys:
        raise RuntimeError("no NQ atlas rows fall on the flow decision grid")
    return bars_by_stream, keys, {k: np.asarray(v) for k, v in rows.items()}, np.asarray(close_all, np.int64), counts


def subset_description(stage: str, counts: dict, kept: dict, skipped_days: list, eval_window) -> dict:
    """The NQ order-flow atlas subset, stated in every report."""
    dropped = {s: {"fit": counts[s]["fit"] - kept.get(s, {}).get("fit", 0),
                   "eval": counts[s]["eval"] - kept.get(s, {}).get("eval", 0)} for s in counts}
    kinds: dict = {}
    for item in skipped_days:
        kinds[item.get("kind", "error")] = kinds.get(item.get("kind", "error"), 0) + 1
    return {
        "streams": sorted(counts), "timeframes": sorted({s.split("@")[1] for s in counts}, key=lambda t: int(t[:-3])),
        "excluded_timeframes": [], "flow_dates": list(FLOW_DATES),
        "decision_grid_et": "09:35-16:00" if stage == "A" else "10:30-15:30",
        "fit_window": list(PAIRED_FIT_WINDOW), "eval_window": list(eval_window),
        "rows_sampled": counts, "rows_with_flow": kept, "rows_dropped_no_flow": dropped,
        "rows_dropped_total": int(sum(v["fit"] + v["eval"] for v in dropped.values())),
        "skipped_days": len(skipped_days), "skipped_day_kinds": kinds,
    }


def subset_pool(keys, fields, close_ms, keep: np.ndarray):
    keep = np.asarray(keep, bool)
    return ([k for k, m in zip(keys, keep) if m], {k: v[keep] for k, v in fields.items()}, close_ms[keep])


# ------------------------------------------------------------------------------ flow embedding
def embed_flow_rows(encoder, close_ms: np.ndarray, sources: tuple[str, ...], *, controls, embed_day_kwargs: dict,
                    log=print, max_error_share: float = 0.05) -> dict:
    """Flow embeddings at each atlas close for every control; unmatched rows stay NaN.

    A masked session (``SessionMasked``) or a day without flow files drops its rows; any other
    error drops the day too but is counted, and more than ``max_error_share`` of days failing
    that way raises (a systematic fault must not silently shrink the row set).
    """
    from .flow_cause.inference import SessionMasked
    days = et_days(close_ms)
    unique_days = sorted(set(days))
    out = {c: {s: None for s in sources} for c in controls}
    matched = {c: np.zeros(len(close_ms), bool) for c in controls}
    z_price = None
    flow_state: dict = {}
    skipped, errors = [], 0
    for k, day in enumerate(unique_days):
        idx = np.flatnonzero(days == day)
        for control in controls:
            encoder.control = control
            try:
                result = encoder.embed_day(day, **embed_day_kwargs)
            except (SessionMasked, FileNotFoundError) as error:
                if control == controls[0]:
                    skipped.append({"day": day, "kind": type(error).__name__, "reason": repr(error)[:300]})
                break
            except (OSError, RuntimeError, ValueError) as error:
                if control != controls[0]:
                    raise RuntimeError(f"{day}: control {control} failed after {controls[0]} succeeded") from error
                errors += 1
                skipped.append({"day": day, "kind": "error", "reason": repr(error)[:300]})
                break
            hit = join_rows(close_ms[idx], result["timestamps_ms"])
            ok = hit >= 0
            for source in sources:
                block = result[source]
                if out[control][source] is None:
                    out[control][source] = np.full((len(close_ms), block.shape[1]), np.nan, np.float32)
                out[control][source][idx[ok]] = block[hit[ok]]
            if control == "real" and getattr(encoder, "_built", None) is not None:
                state = flow_state_at(encoder._built, encoder._grid0, close_ms[idx[ok]])
                for key, values in state.items():
                    flow_state.setdefault(key, np.full(len(close_ms), np.nan))[idx[ok]] = values
            if control == "real":
                if z_price is None:
                    z_price = np.full((len(close_ms), result["z_price"].shape[1]), np.nan, np.float32)
                z_price[idx[ok]] = result["z_price"][hit[ok]]
            matched[control][idx[ok]] = True
        if k % 25 == 0:
            log(f"[flow-atlas] embedded {k + 1}/{len(unique_days)} days")
    if errors > max_error_share * max(len(unique_days), 1):
        raise RuntimeError(f"{errors} of {len(unique_days)} days failed with errors other than a masked session")
    first = matched[controls[0]]
    if any(not np.array_equal(matched[c], first) for c in controls):
        raise RuntimeError("controls changed which rows have a flow embedding")
    if not first.any() or any(out[c][s] is None for c in controls for s in sources):
        raise RuntimeError("no atlas row has a flow embedding")
    if not flow_state:
        raise RuntimeError("the encoder exposed no flow state for the flow probes")
    return {"embeddings": out, "matched": first, "z_price": z_price, "skipped_days": skipped,
            "flow_state": flow_state}


# --------------------------------------------------------------------------------- flow probes
def flow_state_at(built: dict, grid0: int, t_ms: np.ndarray) -> dict:
    """Flow state from the minutes that closed by each boundary t (grid minute m opens at grid0 + 60 s m)."""
    from .flow_cause.features import SC, SIZE_FINE_EDGES
    t = (np.asarray(t_ms, np.int64) - int(grid0)) // 60_000
    scal, sizes = np.asarray(built["scal"], float), np.asarray(built["sizes"], float)
    present, csv = np.asarray(built["present"], bool), np.asarray(built["csv"], float)
    large = np.asarray(SIZE_FINE_EDGES) >= LARGE_PRINT_MIN
    out = {k: np.full(len(t), np.nan) for k in ("delta", "volume", "one_sided", "large_prints", "range")}
    for i, end in enumerate(t):
        if end < FLOW_WINDOW or end > len(scal):
            continue
        w, r = slice(end - FLOW_WINDOW, end), slice(end - FLOW_RECENT, end)
        if not present[w].all():
            continue
        bv, sv = scal[w, SC["bv"]], scal[w, SC["sv"]]
        total = bv.sum() + sv.sum()
        recent = scal[r, SC["bv"]].sum() + scal[r, SC["sv"]].sum()
        out["delta"][i] = (bv.sum() - sv.sum()) / total if total > 0 else np.nan
        out["volume"][i] = total
        out["one_sided"][i] = abs(scal[r, SC["bv"]].sum() - scal[r, SC["sv"]].sum()) / recent if recent > 0 else np.nan
        out["large_prints"][i] = sizes[w][:, :, large].sum()
        out["range"][i] = np.nanmax(csv[w, 1]) - np.nanmin(csv[w, 2])
    return out


def _tod_normal(values, bucket, fit):
    """Each row's value over the fit-row median of its time-of-day bucket (fit rows only)."""
    out = np.full(len(values), np.nan)
    for b in np.unique(bucket):
        sel = fit & (bucket == b) & np.isfinite(values)
        if sel.sum() >= 20:
            med = np.median(values[sel])
            if med > 0:
                rows = bucket == b
                out[rows] = values[rows] / med
    return out


def flow_probe_table(state: dict, forward_return: np.ndarray, close_ms: np.ndarray, train: np.ndarray,
                     evaluate: np.ndarray) -> list[dict]:
    """The flow probes in the atlas's probe format; thresholds and normals from the fit rows only."""
    import pandas as pd
    fit = np.asarray(train, bool)
    et = pd.DatetimeIndex(pd.to_datetime(np.asarray(close_ms, np.int64), unit="ms", utc=True)).tz_convert(
        "America/New_York")
    bucket = (et.hour.to_numpy() * 60 + et.minute.to_numpy()) // TOD_BUCKET_MINUTES
    effort = _tod_normal(state["volume"], bucket, fit)
    result = _tod_normal(state["range"], bucket, fit)
    move = np.abs(np.asarray(forward_return, float))

    def q(values, level, rows=None):
        sel = fit & np.isfinite(values) & (rows if rows is not None else True)
        return float(np.quantile(values[sel], level)) if sel.any() else np.nan

    fin = np.isfinite
    high_effort = fin(effort) & (effort >= q(effort, 2 / 3))
    mismatch = high_effort & fin(result) & (result <= q(result, 1 / 3, high_effort))
    common = fin(move)
    table = [
        ("flow_ret_delta_upper_tercile", "flow_retention", state["delta"] >= q(state["delta"], 2 / 3), fin(state["delta"])),
        ("flow_ret_delta_lower_tercile", "flow_retention", state["delta"] <= q(state["delta"], 1 / 3), fin(state["delta"])),
        ("flow_ret_aggressive_volume", "flow_retention", effort >= q(effort, 2 / 3), fin(effort)),
        ("flow_ret_large_print", "flow_retention", state["large_prints"] > 0, fin(state["large_prints"])),
        ("flow_ret_one_sided", "flow_retention", state["one_sided"] >= q(state["one_sided"], 2 / 3), fin(state["one_sided"])),
        ("flow_pred_move_after_effort", "flow_prediction", move > q(move, 0.5, high_effort), common & high_effort),
        ("flow_pred_move_after_effort_result_mismatch", "flow_prediction", move > q(move, 0.5, common),
         common & mismatch),
    ]
    return [{"name": n, "family": f, "labels": np.nan_to_num(np.asarray(lab, float)) > 0, "valid": np.asarray(v, bool),
             "train": fit, "evaluate": np.asarray(evaluate, bool)} for n, f, lab, v in table]

# ----------------------------------------------------------------------------- paired probes
def paired_probes(atlas, probes, train, evaluate, arms: dict, streams, days, *, draws: int = 2000) -> dict:
    """``arms[arm][control]`` -> embedding matrix on the identical pool rows. ``mask`` is the baseline.

    Every non-mask arm (the flow sources and the ``z_price`` 1-min baseline) gets its paired lift
    over Mask pooled and per stream, and real-minus-control lifts pooled and per stream.
    """
    others = [a for a in arms if a != "mask"]
    report = {}
    for probe in probes:
        fitted = {arm: {c: fit_probe(atlas, probe, train, evaluate, emb, streams) for c, emb in by_c.items()}
                  for arm, by_c in arms.items()}
        if fitted["mask"]["real"] is None:
            report[probe["name"]] = {"role": probe_role(probe["name"]), "family": probe["family"],
                                     "skipped": "degenerate (atlas thresholds: fit >= 2000, eval >= 500, both classes)"}
            continue
        base = fitted["mask"]["real"]
        y, rows = base["y"], base["rows"]
        row_days, row_streams = np.asarray(days)[rows], np.asarray(streams)[rows]
        per_stream_rows = {s: row_streams == s for s in sorted(set(row_streams))}
        per_stream_rows = {s: m for s, m in per_stream_rows.items() if m.sum() >= 100 and 0 < y[m].mean() < 1}
        entry = {"role": probe_role(probe["name"], base["atlas"]["pos_rate"]), "family": probe["family"],
                 "n_eval": int(len(rows)), "pos_rate": base["atlas"]["pos_rate"],
                 "arms": {arm: fitted[arm]["real"]["atlas"] for arm in arms},
                 "controls": {arm: {c: fitted[arm][c]["atlas"] for c in fitted[arm] if c != "real"} for arm in arms},
                 "vs_mask": {}, "vs_controls": {}, "per_stream_controls": {}, "worst_stream_se": {},
                 "per_stream_lift": {}}
        worst = base["atlas"].get("per_stream_auc") or {}
        worst_stream = min(worst, key=worst.get) if worst else None
        for arm in arms:
            real = fitted[arm]["real"]
            if not np.array_equal(real["rows"], rows):
                raise RuntimeError(f"{probe['name']}: arm {arm} scored different rows")
            ctrl = [c for c in fitted[arm] if c != "real"]
            entry["vs_controls"][arm] = {c: paired_lift(y, real["prob"], fitted[arm][c]["prob"], row_days, draws=draws)
                                         for c in ctrl}
            entry["per_stream_controls"][arm] = {
                s: {c: paired_lift(y[m], real["prob"][m], fitted[arm][c]["prob"][m], row_days[m], draws=draws)
                    for c in ctrl} for s, m in per_stream_rows.items()}
            if arm == "mask":
                continue
            entry["vs_mask"][arm] = paired_lift(y, real["prob"], base["prob"], row_days, draws=draws)
            per = {s: paired_lift(y[m], real["prob"][m], base["prob"][m], row_days[m], draws=draws)
                   for s, m in per_stream_rows.items()}
            entry["per_stream_lift"][arm] = per
            entry["worst_stream_se"][arm] = (per.get(worst_stream) or {}).get("se")
        entry["worst_stream_mask"] = worst_stream
        report[probe["name"]] = entry
    scored = {k: v for k, v in report.items() if "skipped" not in v}
    stream_names = sorted(set(np.asarray(streams)))
    return {"probes": report,
            "verdicts": {arm: {"pooled": verdict(scored, arm),
                               **{s: verdict(scored, arm, s) for s in stream_names}} for arm in others},
            "headline_stream": HEADLINE_STREAM}

def write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_default) + "\n")
    os.replace(tmp, path)


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def _probe_table(lines: list, probes: dict, arms: list) -> None:
    lines += ["| probe | role | n | Mask | " + " | ".join(f"{a} | lift (SE)" for a in arms) + " |",
              "|---|---|---|---|" + "---|---|" * len(arms)]
    for name, p in probes.items():
        if "skipped" in p:
            lines.append(f"| {name} | {p['role']} | - | skipped | " + " | ".join("- | -" for _ in arms) + " |")
            continue
        cells = [f"{p['arms'][a]['auc']:.4f} | {p['vs_mask'][a]['lift']:+.4f} ({p['vs_mask'][a]['se']:.4f})"
                 for a in arms]
        lines.append(f"| {name} | {p['role']} | {p['n_eval']} | {p['arms']['mask']['auc']:.4f} | " + " | ".join(cells) + " |")
    lines.append("")


def markdown(report: dict) -> str:
    nq = report["nq_order_flow_atlas"]
    arms = nq["arms"]
    lines = [f"# Flow-cause Probe Atlas: {report['checkpoint']['name']}", "",
             f"Stage {report['stage']}; written {report['written']}. Report-only: gates nothing.", "",
             "## 9x4 atlas: retention check (separate run)", ""]
    for control, check in (report.get("retention") or {}).get("per_control", {}).items():
        lines.append(f"- {control}: non-NQ bit-identical to Mask = {check['non_flow_bit_identical']} "
                     f"({check['non_flow_rows']} rows); NQ rows identical = {check['flow_streams_bit_identical']}")
    lines += ["", "## NQ order-flow atlas (its own NQ-only run; not part of the 9x4 aggregate)", "",
              f"Subset: {json.dumps(nq['subset'], sort_keys=True)}", "",
              "Lift = arm AUC - Mask AUC on identical rows; SE = day-block bootstrap.", "",
              f"### Headline: {nq['headline_stream']} only (probes fit on that stream alone)", ""]
    _probe_table(lines, nq["headline_1min"]["probes"], arms)
    lines += ["### Flow probes, NQ@1min (Mask = reference floor, no flow input)", ""]
    _probe_table(lines, nq["headline_1min"]["flow_probes"], arms)
    lines += ["### Secondary: pooled over the four NQ streams", ""]
    _probe_table(lines, nq["pooled_nq"]["probes"], arms)
    lines += ["### Flow probes, pooled NQ", ""]
    _probe_table(lines, nq["flow_probes"]["probes"], arms)
    lines += ["## Verdicts (report-only)", ""]
    for section, by_arm in nq["verdicts"].items():
        for arm, by_scope in by_arm.items():
            for scope, v in by_scope.items():
                lines.append(f"- {section} / {arm} [{scope}]: not worse than Mask = {v['not_worse_than_mask']}; "
                             f"improves (over Mask, shuffle and random) = {v['improves'] or 'none'}")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    return "\n".join(lines) + "\n"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
