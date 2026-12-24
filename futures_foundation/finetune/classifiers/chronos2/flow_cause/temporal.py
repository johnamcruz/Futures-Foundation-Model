"""Stage C: pressure build-up -> later displacement (temporal predictive SSL).

Inputs at decision t (10:30..15:30 ET): the frozen price embedding Z(t), the
last 12 flow windows of 5 minutes (each encoded by Stage A's F, warm-started
from A's same fold and seed: C-2), a small causal temporal module, and the
price-shaped inputs every arm shares (sigma_t in ticks, each window's vwap,
high and low offsets from the reference vwap, each window's geometry).
Orientation is given to every arm: the pressure side s(t) = sign of the
60-minute summed delta, and its size.

Targets are the series' own later windows (self-supervised): d_h, the
response along (+) or against (-) the built-up pressure, and m_h, its
magnitude, at h = 5, 15, 30 minutes (sigma_t units), plus the whitened
Z(t+15) - Z(t). Reports never call a direction; they say "response along /
against the built-up pressure" and always show m_h beside d_h (C-4).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import dataset as ds
from . import features as fx
from .features import SC, LADDER_BINS
from .normalize import FLOW_CHANNELS, bucket_sizes, fit_normalizer, transform_channels, fit_price_scale
from .store import TICK
from .stats import classify, paired_skill, pinball_rows, spearman, ridge_fit_cv, ridge_predict, holm

T_FIRST, T_LAST = 150, 450          # 10:30 .. 15:30 ET (grid boundaries)
N_WIN, WIN = 12, 5
HORIZONS = (5, 15, 30)
TARGETS = ("d5", "d15", "d30", "m5", "m15", "m30")
PRIMARY = 1                         # d15
PRICE_C_DIM = 1 + 3 * N_WIN + 2 * N_WIN
ORACLE_C_DIM = 5 * 15
SUMMARY_DIM = 3
ARMS_C = ("LIN-history", "FLOW-history", "SCALAR-history", "PROXY-history", "SHUF-history",
          "PRICE-history", "ORACLE-history")
F_ARMS_C = {"FLOW-history": "FLOW", "SCALAR-history": "SCALAR", "PROXY-history": "PROXY",
            "SHUF-history": "SHUF"}
DECISIONS_C = np.arange(T_FIRST, T_LAST + 1)


def window_ends(t: np.ndarray) -> np.ndarray:
    """``[B, 12]`` window end boundaries, oldest first (window k covers opens end-5..end-1)."""
    return t[:, None] - WIN * np.arange(N_WIN - 1, -1, -1)[None, :]


def minute_ok(corpus) -> np.ndarray:
    return (corpus.present & (np.nan_to_num(corpus.scal[..., SC["sideless"]], nan=1) == 0)
            & (np.nan_to_num(corpus.scal[..., SC["l1Events"]], nan=0) > 0)
            & np.isfinite(corpus.touch).all(-1) & np.isfinite(corpus.scal[..., SC["vwap"]]))


def build_rows_c(corpus, split, *, emb_valid, eval_stride: int = 15, seed: int = 0):
    ok_min = minute_ok(corpus)
    csum = np.concatenate([np.zeros((corpus.n, 1), np.int64), np.cumsum(ok_min, 1)], 1)
    t_all = DECISIONS_C
    hist_ok = (csum[:, t_all] - csum[:, t_all - WIN * N_WIN]) == WIN * N_WIN
    agg_ok = np.ones_like(hist_ok)
    for k in range(N_WIN):
        agg_ok &= np.isfinite(corpus.agg[:, t_all - WIN * k - fx.DECISIONS[0], 0])
    s_all = np.arange(corpus.n)[:, None]
    tt = t_all[None, :].repeat(corpus.n, 0)
    sigma = ds.sigma_points(corpus.csv, tt)
    close_t = corpus.csv[s_all, tt - 1, 3]
    fut = np.stack([corpus.csv[s_all, tt + h - 1, 3] for h in HORIZONS], -1)
    emb_ok = emb_valid[s_all, tt - ds.ANCHOR0] & emb_valid[s_all, tt + 15 - ds.ANCHOR0]
    oracle_ok = np.isfinite(np.stack([corpus.csv[s_all, tt + k] for k in range(15)], -1)).all((-1, -2))
    valid = hist_ok & agg_ok & np.isfinite(sigma) & (sigma > 0) & np.isfinite(close_t) \
        & np.isfinite(fut).all(-1) & emb_ok & oracle_ok
    weekday = np.asarray([np.datetime64(d).astype("datetime64[D]").astype(int) % 7 for d in corpus.days])
    rng = np.random.default_rng(seed)
    rows, donors = {}, {}
    for block in ("train", "validation", "test"):
        sessions = corpus.index_of(getattr(split, block))
        if len(sessions) == 0:
            rows[block], donors[block] = None, {}
            continue
        donor = ds.derangement(sessions, weekday[sessions], rng)
        donors[block] = dict(zip(sessions.tolist(), donor.tolist()))
        stride = 1 if block == "train" else eval_stride
        cols = np.arange(0, len(t_all), stride)
        ok = valid[sessions][:, cols] & hist_ok[donor][:, cols] & agg_ok[donor][:, cols]
        si, ci = np.nonzero(ok)
        s, j = sessions[si], cols[ci]
        t = t_all[j]
        minutes = (t - WIN * N_WIN)[:, None] + np.arange(WIN * N_WIN)[None, :]
        delta = (corpus.scal[s[:, None], minutes, SC["bv"]] - corpus.scal[s[:, None], minutes, SC["sv"]])
        pressure = delta.sum(1)
        side = np.where(pressure >= 0, 1.0, -1.0)
        move = fut[s, j] - close_t[s, j][:, None]
        rows[block] = {
            "s": s, "t": t, "day": corpus.days[s], "sigma": sigma[s, j], "side": side,
            "pressure": pressure, "A": pressure,
            "V": corpus.scal[s[:, None], minutes, SC["volume"]].sum(1),
            "y": np.concatenate([side[:, None] * move / sigma[s, j][:, None],
                                 np.abs(move) / sigma[s, j][:, None]], 1),
        }
        rows[block]["r0"] = rows[block]["y"][:, PRIMARY]
        ds.assert_rows_inside(rows[block], getattr(split, block))
        if (t + max(HORIZONS) > fx.LAST_DECISION).any():
            raise RuntimeError("stage C target reserve crosses the session close")
    return rows, donors


@dataclass
class CTables:
    norm: object
    zw: np.ndarray
    rows: dict
    donors: dict
    price_scale: dict
    lin_stats: dict
    size_stats: tuple


class TemporalBuilder:
    def __init__(self, corpus, tables: CTables):
        self.c, self.tab = corpus, tables
        self.n_slot = self.ladder_scale = None          # set once the fold's normalizer is fitted
        if tables.norm is not None:
            self.n_slot = np.asarray(tables.norm.n_slot)
            self.ladder_scale = np.asarray(tables.norm.ladder_scale)[None, None, :, None]

    def zw(self, s, anchor_t):
        return self.tab.zw[s, anchor_t - ds.ANCHOR0]

    def price_raw(self, s, t, sigma):
        c = self.c
        sigma_ticks = sigma / TICK
        ref = c.scal[s, t - 1, SC["vwap"]]
        ends = window_ends(t)
        j = ends - fx.DECISIONS[0]
        agg = c.agg[s[:, None], j]
        offsets = (agg[..., :3] - ref[:, None, None]) / TICK / sigma_ticks[:, None, None]
        geom = np.stack([(agg[..., 1] - agg[..., 0]), (agg[..., 0] - agg[..., 2])], -1) / TICK / sigma_ticks[:, None, None]
        return np.concatenate([np.log(sigma_ticks)[:, None], offsets.reshape(len(s), -1),
                               geom.reshape(len(s), -1)], 1)

    def price(self, s, t, sigma):
        st = self.tab.price_scale
        return ((self.price_raw(s, t, sigma) - np.asarray(st["mean"])) / np.asarray(st["std"])).astype(np.float32)

    def orient(self, rows, index):
        size = np.log1p(np.abs(rows["pressure"][index]))
        mean, std = self.tab.size_stats
        return np.stack([rows["side"][index], (size - mean) / std], 1).astype(np.float32)

    def window_geometry(self, s, t, sigma):
        p = self.price_raw(s, t, sigma)
        offsets = p[:, 1:1 + 3 * N_WIN].reshape(len(s), N_WIN, 3)
        geom = p[:, 1 + 3 * N_WIN:].reshape(len(s), N_WIN, 2)
        return np.concatenate([offsets, geom], -1).astype(np.float32)

    def window_tokens(self, s, t, *, arm: str, block: str):
        """``tok [B*12, 5, C]`` and ``lad [B*12, 6, 3, BINS]`` (5 minute tokens + window ladder)."""
        c, norm = self.c, self.tab.norm
        src = np.asarray([self.tab.donors[block][int(x)] for x in s]) if arm == "SHUF" else s
        ends = window_ends(t).reshape(-1)
        rep = np.repeat(np.arange(len(s)), N_WIN)
        minutes = ends[:, None] - WIN + np.arange(WIN)[None, :]
        fs, fm = np.broadcast_to(src[rep][:, None], minutes.shape).reshape(-1), minutes.reshape(-1)
        rs = np.broadcast_to(s[rep][:, None], minutes.shape).reshape(-1)
        if arm == "PROXY":
            bar = c.csv[rs, fm]
            vol = np.nan_to_num(c.scal[rs, fm, SC["volume"]])
            rng_ = bar[:, 1] - bar[:, 2]
            clv = np.where(rng_ > 0, (bar[:, 3] - bar[:, 2]) / np.where(rng_ > 0, rng_, 1), 0.5)
            buy, sell = vol * clv, vol * (1 - clv)
            profile = np.asarray(norm.size_profile)
            raw = np.concatenate([np.stack([buy, sell, vol * norm.trades_per_contract], 1),
                                  profile[0][None] * buy[:, None], profile[1][None] * sell[:, None],
                                  np.broadcast_to(np.asarray(norm.touch_mean), (len(vol), 4)),
                                  self.n_slot[fm][:, None]], 1)
            auction = np.zeros(len(vol))
            agg = c.agg[s[rep], ends - fx.DECISIONS[0]]
            last = c.csv[s[rep], ends - 1, 3]
            span = agg[:, 1] - agg[:, 2]
            wclv = np.where(span > 0, (last - agg[:, 2]) / np.where(span > 0, span, 1), 0.5)
            uni = ds.proxy_ladder(agg[:, 0], agg[:, 1], agg[:, 2], agg[:, 3])   # 50/50 halves
            agg_ladder = np.stack([uni[:, 0] * 2 * wclv[:, None], uni[:, 1] * 2 * (1 - wclv[:, None]),
                                   uni[:, 2] * 2 * (1 - wclv[:, None])], 1)
        else:
            scal = c.scal[fs, fm]
            raw = np.concatenate([scal[:, [SC["bv"], SC["sv"], SC["trades"]]],
                                  bucket_sizes(c.sizes[fs, fm], norm.size_bucket_of_fine),
                                  c.touch[fs, fm], self.n_slot[fm][:, None]], 1)
            auction = (np.nan_to_num(scal[:, SC["auction"]]) > 0).astype(np.float64)
            agg_ladder = c.agg_ladder[src[rep], ends - fx.DECISIONS[0]].astype(np.float64)
        n = len(ends)
        chan = transform_channels(raw, norm).reshape(n, WIN, -1)
        tok = np.concatenate([chan, np.ones((n, WIN, 1), np.float32),
                              auction.reshape(n, WIN, 1).astype(np.float32)], 2)
        lad = np.zeros((n, WIN + 1, 3, LADDER_BINS))
        lad[:, -1] = agg_ladder
        lad = (np.log1p(lad) / self.ladder_scale).astype(np.float32)
        return tok.astype(np.float32), lad

    def summaries(self, s, t, sigma):
        """PRICE-history: per window range, net move and close location (sigma units), from CSV bars."""
        ends = window_ends(t)
        out = np.zeros((len(s), N_WIN, SUMMARY_DIM), np.float32)
        for k in range(N_WIN):
            minutes = ends[:, k:k + 1] - WIN + np.arange(WIN)[None, :]
            bars = self.c.csv[s[:, None], minutes]
            high, low = bars[..., 1].max(1), bars[..., 2].min(1)
            rng_ = np.maximum(high - low, 1e-9)
            out[:, k, 0] = (high - low) / sigma
            out[:, k, 1] = (bars[:, -1, 3] - bars[:, 0, 0]) / sigma
            out[:, k, 2] = (bars[:, -1, 3] - low) / rng_
        return out

    def oracle(self, s, t, sigma):
        bars = np.stack([self.c.csv[s, t + k] for k in range(15)], 1)
        ref = self.c.csv[s, t - 1, 3]
        rel = (bars[..., :4] - ref[:, None, None]) / sigma[:, None, None]
        return np.concatenate([rel, np.log1p(bars[..., 4:5]) - 6.0], 2).reshape(len(s), -1).astype(np.float32)

    def lin_raw(self, s, t, sigma):
        ends = window_ends(t)
        cols = []
        for k in range(N_WIN):
            minutes = ends[:, k:k + 1] - WIN + np.arange(WIN)[None, :]
            cols.append(np.log1p(self.c.scal[s[:, None], minutes, SC["bv"]].sum(1)))
            cols.append(np.log1p(self.c.scal[s[:, None], minutes, SC["sv"]].sum(1)))
        minutes = (t - WIN * N_WIN)[:, None] + np.arange(WIN * N_WIN)[None, :]
        delta = (self.c.scal[s[:, None], minutes, SC["bv"]] - self.c.scal[s[:, None], minutes, SC["sv"]]).sum(1)
        volume = self.c.scal[s[:, None], minutes, SC["volume"]].sum(1)
        slot = self.n_slot[minutes].sum(1)
        cols += [delta, np.sign(delta) * np.sqrt(np.abs(delta)), delta / slot, np.log1p(volume),
                 np.log1p(slot), sigma / TICK]
        return np.stack(cols, 1)

    def lin(self, s, t, sigma, rows, index):
        st = self.tab.lin_stats
        flow = (self.lin_raw(s, t, sigma) - st["mean"]) / st["std"]
        return np.concatenate([self.zw(s, t), self.orient(rows, index), self.price(s, t, sigma), flow], 1).astype(np.float32)

    def batch(self, block, index, arm):
        rows = self.tab.rows[block]
        s, t, sigma = rows["s"][index], rows["t"][index], rows["sigma"][index]
        z = self.zw(s, t)
        out = {"z0": z, "dz": self.zw(s, t + 15) - z, "orient": self.orient(rows, index),
               "price": self.price(s, t, sigma), "y": rows["y"][index].astype(np.float32),
               "r0": rows["y"][index, PRIMARY].astype(np.float32),
               "wgeom": self.window_geometry(s, t, sigma)}
        if arm in F_ARMS_C:
            out["tok"], out["lad"] = self.window_tokens(s, t, arm=F_ARMS_C[arm], block=block)
        elif arm == "PRICE-history":
            out["summ"] = self.summaries(s, t, sigma)
        elif arm == "ORACLE-history":
            out["oracle"] = self.oracle(s, t, sigma)
        elif arm == "LIN-history":
            out["lin"] = self.lin(s, t, sigma, rows, index)
        return out


def fold_builder_c(runner, contract, fold_id, override):
    """Per-fold refit for stage C on its own rows (normalizer, whitening, scales, cutpoints)."""
    from . import contract as fc_contract
    from .folds import make_fold
    from .normalize import apply_whitening, fit_whitening_rows, whitening_sha
    corpus = runner.corpus
    sess = runner.sessions(contract)
    record = override or fc_contract.fold_record(contract, fold_id)
    split = make_fold(record, sess["calendar"], set(sess["usable"]),
                      purge=contract["splits"]["purge_trading_days"],
                      val_fraction=contract["training"]["val_fraction"])
    emb, emb_valid = runner.ensure_price_cache(runner.contract("A"))
    rows, donors = build_rows_c(corpus, split, emb_valid=emb_valid,
                                eval_stride=contract["splits"]["eval_stride_minutes"])
    train_idx = corpus.index_of(split.train)
    tables = CTables(norm=None, zw=None, rows=rows, donors=donors, price_scale=None, lin_stats=None, size_stats=None)
    builder = TemporalBuilder(corpus, tables)
    tr = rows["train"]
    # the A-style normalizer supplies channel statistics; its price block is unused here
    norm = fit_normalizer(corpus, str(fold_id), train_idx,
                          {"A": tr["pressure"], "volume": tr["V"], "price": np.zeros((len(tr["s"]), 1))})
    tables.norm = norm
    builder.n_slot = np.asarray(norm.n_slot)
    builder.ladder_scale = np.asarray(norm.ladder_scale)[None, None, :, None]
    whitening = fit_whitening_rows(emb, tr["s"], tr["t"] - ds.ANCHOR0, contract["features"]["whiten_dim"])
    zw = np.zeros((corpus.n, ds.N_ANCHORS, contract["features"]["whiten_dim"]), np.float32)
    for lo in range(0, corpus.n, 64):
        zw[lo:lo + 64] = apply_whitening(np.asarray(emb[lo:lo + 64], np.float32), whitening)
    tables.zw = zw
    tables.price_scale = fit_price_scale(builder.price_raw(tr["s"], tr["t"], tr["sigma"]))
    size = np.log1p(np.abs(tr["pressure"]))
    tables.size_stats = (float(size.mean()), float(max(size.std(), 1e-6)))
    raw = builder.lin_raw(tr["s"], tr["t"], tr["sigma"])
    tables.lin_stats = {"mean": raw.mean(0), "std": np.maximum(raw.std(0), 1e-6)}
    tables.export_tables = {"mu": whitening["mu"], "W": whitening["W"],
                            "price_mean": np.asarray(tables.price_scale["mean"]),
                            "price_std": np.asarray(tables.price_scale["std"]),
                            "size_mean": np.asarray(tables.size_stats[0]), "size_std": np.asarray(tables.size_stats[1])}
    info = {"fold": str(fold_id), "split": {k: len(getattr(split, k)) for k in ("train", "validation", "test")},
            "purged": list(split.purged), "rows": {k: (ds.describe_rows(v) if v else None) for k, v in rows.items()},
            "normalizer_sha256": norm.sha256(), "whitening_explained": whitening["explained"],
            "whitening_sha256": whitening_sha(whitening), "train_sessions_sha256": norm.train_sessions_sha256,
            "train_first": split.train[0] if split.train else None, "train_last": split.train[-1] if split.train else None,
            "validation_first": split.validation[0] if split.validation else None,
            "validation_last": split.validation[-1] if split.validation else None,
            "test_first": split.test[0] if split.test else None, "test_last": split.test[-1] if split.test else None,
            "fold_record": record}
    return builder, split, info, norm


# ----------------------------------------------------------------- evaluation
def _losses_c(preds, y, k):
    return [pinball_rows(p["test_q"][:, k], y[:, k]) for p in preds]


def positive_control_c(median_m15: np.ndarray, builder, rows, spearman_min: float) -> dict:
    """C-1: predicted median m_15 rises with recent volume (vs N_slot) and recent range (vs sigma).

    Known answer (volatility clustering); input-defined quintiles, fit-fold cutpoints.
    """
    c = builder.c
    s, t = rows["s"], rows["t"]
    minutes = (t - 15)[:, None] + np.arange(15)[None, :]
    rel_volume = c.scal[s[:, None], minutes, SC["volume"]].sum(1) / builder.n_slot[minutes].sum(1)
    rel_range = (c.scal[s[:, None], minutes, SC["high"]].max(1) - c.scal[s[:, None], minutes, SC["low"]].min(1)) \
        / rows["sigma"]
    out, ok = {}, True
    for name, x in (("recent_volume", rel_volume), ("recent_range", rel_range)):
        cuts = builder.tab.control_cuts[name]
        q = np.searchsorted(cuts, x)
        means = [float(median_m15[q == k].mean()) if (q == k).any() else np.nan for k in range(5)]
        valid = np.isfinite(means)
        rho = spearman(np.arange(5)[valid], np.asarray(means)[valid]) if valid.sum() >= 4 else 0.0
        ok &= rho >= spearman_min
        out[name] = {"spearman": rho, "quintile_mean_pred_m15": means,
                     "realized_share": [float((q == k).mean()) for k in range(5)]}
    out["ok"] = bool(ok)
    return out


def control_cuts(builder, rows) -> dict:
    c = builder.c
    s, t = rows["s"], rows["t"]
    minutes = (t - 15)[:, None] + np.arange(15)[None, :]
    vol = c.scal[s[:, None], minutes, SC["volume"]].sum(1) / builder.n_slot[minutes].sum(1)
    rng_ = (c.scal[s[:, None], minutes, SC["high"]].max(1) - c.scal[s[:, None], minutes, SC["low"]].min(1)) / rows["sigma"]
    q = np.arange(1, 5) / 5
    return {"recent_volume": np.quantile(vol, q), "recent_range": np.quantile(rng_, q)}


def fold_metrics_c(fold_dir: Path, builder, contract) -> dict:
    from .evaluate import load_preds
    from .checks import collapse_check, cross_seed_cka
    ev = contract["evaluation"]
    seeds = contract["training"]["seeds"]
    rows = builder.tab.rows["test"]
    y, days = rows["y"], rows["day"]
    builder.tab.control_cuts = control_cuts(builder, builder.tab.rows["train"])
    arms = ("FLOW-history", "SCALAR-history", "PROXY-history", "SHUF-history", "PRICE-history", "ORACLE-history")
    from .evaluate import replicate, seeds_for
    primary_arms = ("FLOW-history", "SCALAR-history")
    preds = {arm: load_preds(fold_dir, arm, seeds_for(contract, arm, primary_arms)) for arm in arms}
    lin = load_preds(fold_dir, "LIN-history", [0])[0]
    draws = ev["bootstrap_draws"]

    def loss(arm, k):
        if arm == "LIN-history":
            return [pinball_rows(lin["test_q"][:, k], y[:, k])] * len(seeds)
        return replicate(_losses_c(preds[arm], y, k), len(seeds))

    primary = {name: classify(paired_skill(loss("FLOW-history", PRIMARY), loss(name, PRIMARY), days, draws=draws),
                              ev["sesoi"][name], ev["power_min"])
               for name in ("LIN-history", "SCALAR-history")}
    med = lambda arm: [p["test_q"][:, PRIMARY, 6] for p in preds[arm]]
    sq = lambda arm: [(m - y[:, PRIMARY]) ** 2 for m in med(arm)]
    location = {
        "FLOW_vs_SCALAR": paired_skill(sq("FLOW-history"), sq("SCALAR-history"), days, draws=draws),
        "FLOW_vs_LIN": paired_skill(sq("FLOW-history"), [(lin["test_q"][:, PRIMARY, 6] - y[:, PRIMARY]) ** 2] * len(seeds),
                                    days, draws=draws),
        "explained_variance_d15": {arm: float(np.mean([1 - ((m - y[:, PRIMARY]) ** 2).sum()
                                                       / ((y[:, PRIMARY] - builder.tab.rows["train"]["y"][:, PRIMARY].mean()) ** 2).sum()
                                                       for m in med(arm)])) for arm in ("FLOW-history", "SCALAR-history", "PRICE-history")},
    }
    stride30 = (rows["t"] - T_FIRST) % 30 == 0
    secondary = {
        "S1_d5_vs_LIN": paired_skill(loss("FLOW-history", 0), loss("LIN-history", 0), days, draws=draws),
        "S2_d30_vs_LIN": paired_skill([x[stride30] for x in loss("FLOW-history", 2)],
                                      [x[stride30] for x in loss("LIN-history", 2)], days[stride30], draws=draws),
        "S3_d15_vs_PRICE": paired_skill(loss("FLOW-history", PRIMARY), loss("PRICE-history", PRIMARY), days, draws=draws),
        "S4_d15_vs_PROXY": paired_skill(loss("FLOW-history", PRIMARY), loss("PROXY-history", PRIMARY), days, draws=draws),
        "S5_d15_vs_SHUF": paired_skill(loss("FLOW-history", PRIMARY), loss("SHUF-history", PRIMARY), days, draws=draws),
        "S6_m15_vs_LIN": paired_skill(loss("FLOW-history", 4), loss("LIN-history", 4), days, draws=draws),
    }
    dz_true = builder.zw(rows["s"], rows["t"] + 15) - builder.zw(rows["s"], rows["t"])
    dzl = {arm: replicate([((p["test_dz"].astype(np.float32) - dz_true) ** 2).sum(1) for p in preds[arm]], len(seeds))
           for arm in ("FLOW-history", "SCALAR-history", "ORACLE-history")}
    secondary["S7_dz15_vs_SCALAR"] = paired_skill(dzl["FLOW-history"], dzl["SCALAR-history"], days, draws=draws)
    sse = ((dz_true - dz_true.mean(0)) ** 2).sum()
    dz_r2 = {arm: float(np.mean([1 - x.sum() / sse for x in v])) for arm, v in dzl.items()}
    median_m15 = np.mean([p["test_q"][:, 4, 6] for p in preds["FLOW-history"]], 0)
    control = positive_control_c(median_m15, builder, rows, ev["positive_control_spearman"])
    readout = _readout_c(fold_dir, builder, seeds, days, draws)
    collapse = [collapse_check(p["test_zf"], rank_min=ev["collapse"]["effective_rank_min"],
                               std_min=ev["collapse"]["std_min"], std_frac=ev["collapse"]["std_frac"])
                for p in preds["FLOW-history"]]
    import json
    lin_report = json.loads((Path(fold_dir) / "LIN-history_seed0" / "report.json").read_text())
    return {"n_test_rows": int(len(y)), "n_test_days": int(len(np.unique(days))),
            "lin_converged": bool(lin_report.get("converged", False)),
            "effective_n_d30": int(stride30.sum()),
            "primary": primary, "location_only_C3": location, "positive_control": control,
            "readout": readout, "secondary": secondary, "dz_r2": dz_r2, "collapse": collapse,
            "cross_seed_cka": cross_seed_cka([p["test_zf"] for p in preds["FLOW-history"]]),
            "mean_pinball_d15": {arm: float(np.mean([x.mean() for x in loss(arm, PRIMARY)]))
                                 for arm in ("LIN-history",) + arms[:-1]},
            "mean_pinball_m15": {arm: float(np.mean([x.mean() for x in loss(arm, 4)]))
                                 for arm in ("LIN-history",) + arms[:-1]}}


def _readout_c(fold_dir, builder, seeds, days, draws):
    from .evaluate import load_preds
    from .temporal_model import StageCFamily
    rows = builder.tab.rows
    out = {}
    for arm in ("FLOW-history", "SCALAR-history"):
        losses = []
        for p in load_preds(fold_dir, arm, seeds):
            model = ridge_fit_cv(StageCFamily.readout_features(builder, "train", p["fit_index"], p["fit_zf"]),
                              rows["train"]["y"][p["fit_index"], PRIMARY])
            ti = np.arange(len(rows["test"]["s"]))
            pred = ridge_predict(model, StageCFamily.readout_features(builder, "test", ti, p["test_zf"]))
            losses.append((pred - rows["test"]["y"][:, PRIMARY]) ** 2)
        out[arm] = losses
    test = paired_skill(out["FLOW-history"], out["SCALAR-history"], days, draws=draws)
    test["outcome"] = "PASS" if test["lower"] > 0 and test["all_seeds_positive"] else "FAIL"
    return test
