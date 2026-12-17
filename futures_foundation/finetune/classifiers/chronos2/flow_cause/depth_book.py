"""NQ order-book reconstruction from the L1 touch and the L2 depth stream (torch-free).

Source semantics (verified on 2021-03-11, 2022-01-18, 2022-06-07, 2023-11-13 and 2025-09-09;
``reconcile`` is the positive control, ``scripts/chronos/chronos2_flow_cause_depth_check.py`` runs it):

- L2 never carries the touch. Its ``depth`` d is the rank of the price behind the L1 touch
  (depth 1 = the first level behind the best bid/ask), so the full book is the L1 touch plus the
  L2 levels behind it. A literal "best of L2 == L1 quote" check is impossible by construction.
- L2 is keyed by price: ``add`` and ``update`` upsert the size at a price, ``remove`` deletes the
  price. ``depth`` is only the rank at that moment; it is not re-announced when the touch moves.
- When the touch improves, the old touch level moves behind it (seeded here with its last L1 size
  until an L2 upsert arrives). When the touch retreats onto a price, that price migrates from L2 to
  the touch; L2 entries at or through the touch are stale and dropped.
- The view is about ten levels: adds and removes at depth >= 9 of prices entering or leaving it are
  visibility, not liquidity. Beyond the tenth level behind the touch nothing is observed.

Changes are classified for the features: ``SAME`` (size change at a persisting level, the touch
included), ``BIRTH`` (a new level inside the view, a new touch inside the spread included),
``DEATH`` (a level emptied inside the view, the touch included), ``VIS`` (entering or leaving the
view). Migrations between the touch and L2 are not changes.
"""
from __future__ import annotations

import numpy as np

BID, ASK = 0, 1
ADD, UPD, REM = 0, 1, 2
SAME, BIRTH, DEATH, VIS = 0, 1, 2, 3
VIEW_LEVELS = 10          # touch + 9 behind it are reliably visible; 10th kept, beyond dropped
EDGE_DEPTH = 9            # adds/removes of new prices at depth >= 9 are visibility events


def _better(side: int, a: int, b: int) -> bool:
    """Price ``a`` is strictly better than ``b`` on ``side``."""
    return a > b if side == BID else a < b


class Book:
    """Touch from L1 plus price-keyed L2 levels behind it (prices in integer ticks)."""

    def __init__(self):
        self.touch = [None, None]           # (price, size)
        self.l2_ = [{}, {}]                 # price -> size, behind the touch
        self.changes = []                   # (t, side, price, delta, kind)
        self.t = 0
        self.late_l2 = 0                    # L2 messages at or through the touch (ignored)

    # --- inputs -------------------------------------------------------------------------
    def l1(self, side: int, price: int, size: int, t: int | None = None) -> None:
        if t is not None:
            self.t = t
        old = self.touch[side]
        book = self.l2_[side]
        if old is None:
            self.touch[side] = (price, size)
            self._drop_through(side, price)
            return
        op, osz = old
        if price == op:
            if size != osz:
                self.changes.append((self.t, side, price, size - osz, SAME))
        elif _better(side, price, op):
            # a new level inside the spread; the old touch moves behind it
            self.changes.append((self.t, side, price, size, BIRTH))
            book[op] = osz
        else:
            # the touch level emptied; the touch retreats onto ``price`` (migrates from L2)
            self.changes.append((self.t, side, op, -osz, DEATH))
            for p in [p for p in book if not _better(side, price, p)]:
                if p != price and _better(side, p, price):
                    # levels between the old touch and the new one vanished with it
                    self.changes.append((self.t, side, p, -book[p], DEATH))
            self._drop_through(side, price)
        self.touch[side] = (price, size)

    def l2(self, side: int, price: int, size: int, depth: int, act: int, t: int | None = None) -> None:
        if t is not None:
            self.t = t
        touch = self.touch[side]
        if touch is not None and not _better(side, touch[0], price):
            self.late_l2 += 1              # at or through the touch: the touch is L1's
            return
        book = self.l2_[side]
        prev = book.get(price)
        if act == REM:
            if prev is None:
                return
            del book[price]
            self.changes.append((self.t, side, price, -prev, VIS if depth >= EDGE_DEPTH else DEATH))
            return
        if prev is None:
            book[price] = size
            if size:
                self.changes.append((self.t, side, price, size, VIS if depth >= EDGE_DEPTH else BIRTH))
            return
        book[price] = size
        if size != prev:
            self.changes.append((self.t, side, price, size - prev, SAME))

    def _drop_through(self, side: int, price: int) -> None:
        book = self.l2_[side]
        for p in [p for p in book if not _better(side, price, p)]:
            del book[p]

    # --- views --------------------------------------------------------------------------
    def drain(self) -> list:
        out, self.changes = self.changes, []
        return out

    def side_l2(self, side: int) -> dict:
        return self.l2_[side]

    def levels(self, side: int, n: int = VIEW_LEVELS) -> list[tuple[int, int]]:
        """Touch first, then the nearest live L2 levels behind it (at most ``n`` in total)."""
        touch = self.touch[side]
        book = self.l2_[side]
        keys = sorted((p for p, v in book.items() if v > 0), reverse=(side == BID))
        out = [] if touch is None else [touch]
        out += [(p, book[p]) for p in keys[:n - len(out)]]
        return out

    def observed_range(self, side: int) -> tuple[int, int] | None:
        """(touch price, last visible price) of the view, or None without a touch."""
        lv = self.levels(side)
        if not lv:
            return None
        return lv[0][0], lv[-1][0]

    def rank_behind_touch(self, side: int, price: int) -> int | None:
        touch = self.touch[side]
        if touch is None or not _better(side, touch[0], price):
            return None
        return 1 + sum(1 for p, v in self.l2_[side].items()
                       if v > 0 and _better(side, p, price) and _better(side, touch[0], p))


# --- data access ----------------------------------------------------------------------
def l2_row_group_index(handle) -> dict:
    """ET date -> L2 row group, from each row group's min ts (one row group per ET day)."""
    from datetime import timezone
    from zoneinfo import ZoneInfo
    import datetime as dt
    et = ZoneInfo("America/New_York")
    out = {}
    for k in range(handle.metadata.num_row_groups):
        stat = handle.metadata.row_group(k).column(0).statistics
        lo = stat.min
        if isinstance(lo, dt.datetime):
            stamp = lo.replace(tzinfo=timezone.utc)
        else:
            stamp = dt.datetime.fromtimestamp(int(lo) / 1e6, tz=timezone.utc)
        out[stamp.astimezone(et).date().isoformat()] = k
    return out


def read_l2_rows(handle, row_group: int, end_us: int | None = None) -> dict:
    table = handle.read_row_group(int(row_group), columns=["ts", "side", "price", "vol", "depth", "act"])
    ts = table.column("ts").to_numpy().astype("datetime64[us]").astype(np.int64)
    out = {"ts": ts, "side": table.column("side").to_numpy().astype(np.int8),
           "price": np.rint(table.column("price").to_numpy() / 0.25).astype(np.int64),
           "vol": table.column("vol").to_numpy().astype(np.int64),
           "depth": table.column("depth").to_numpy().astype(np.int8),
           "act": table.column("act").to_numpy().astype(np.int8)}
    if (np.diff(ts) < 0).any():
        order = np.argsort(ts, kind="stable")
        out = {k: v[order] for k, v in out.items()}
    if end_us is not None:
        keep = out["ts"] < end_us
        out = {k: v[keep] for k, v in out.items()}
    return out


def read_l1_rows(handle, row_group: int, end_us: int | None = None) -> dict:
    table = handle.read_row_group(int(row_group), columns=["ts", "type", "price", "vol"])
    ts = table.column("ts").to_numpy().astype("datetime64[us]").astype(np.int64)
    out = {"ts": ts, "type": table.column("type").to_numpy().astype(np.int8),
           "price": np.rint(table.column("price").to_numpy() / 0.25).astype(np.int64),
           "vol": table.column("vol").to_numpy().astype(np.int64)}
    keep = out["type"] <= 2
    if end_us is not None:
        keep &= out["ts"] < end_us
    out = {k: v[keep] for k, v in out.items()}
    if (np.diff(out["ts"]) < 0).any():
        order = np.argsort(out["ts"], kind="stable")
        out = {k: v[order] for k, v in out.items()}
    return out


def merged_order(l1: dict, l2: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Event order: by ts, L1 before L2 at equal ts. Returns (ts, source 0=L1/1=L2, row)."""
    ts = np.concatenate([l1["ts"], l2["ts"]])
    src = np.concatenate([np.zeros(len(l1["ts"]), np.int8), np.ones(len(l2["ts"]), np.int8)])
    row = np.concatenate([np.arange(len(l1["ts"])), np.arange(len(l2["ts"]))])
    order = np.lexsort((src, ts))
    return ts[order], src[order], row[order]


# --- positive control ---------------------------------------------------------------------
def reconcile(l1: dict, l2: dict, *, taus_us=(0, 5_000, 20_000, 50_000, 200_000),
              window_us: tuple[int, int] | None = None) -> dict:
    """Rank and handoff checks of the reconstruction against the stream itself and L1.

    rank: each L2 ``update`` behind the touch names a depth; it must equal the price's rank among
    the live levels behind the touch. handoff: when the touch retreats onto a price, the L1 size
    must equal the reconstructed L2 size there just before. Each is stratified by quietness
    (no touch change on that side, resp. no L2 event at that price, within +-tau).
    """
    ts, src, row = merged_order(l1, l2)
    book = Book()
    rank_t, rank_side, rank_ok = [], [], []
    hand_t, hand_key, hand_ok = [], [], []
    for t, s, r in zip(ts.tolist(), src.tolist(), row.tolist()):
        inside = window_us is None or window_us[0] <= t < window_us[1]
        if s == 0:
            kind = int(l1["type"][r])
            if kind > 1:
                continue
            p, v = int(l1["price"][r]), int(l1["vol"][r])
            old = book.touch[kind]
            if inside and old is not None and p != old[0] and not _better(kind, p, old[0]):
                have = book.l2_[kind].get(p)
                hand_t.append(t); hand_key.append(kind * (1 << 40) + p)
                hand_ok.append(have is not None and have == v)
            book.l1(kind, p, v, t)
        else:
            side, p = int(l2["side"][r]), int(l2["price"][r])
            act, depth = int(l2["act"][r]), int(l2["depth"][r])
            if inside and act == UPD:
                rank = book.rank_behind_touch(side, p)
                if rank is not None and p in book.l2_[side]:
                    rank_t.append(t); rank_side.append(side); rank_ok.append(rank == depth)
            book.l2(side, p, int(l2["vol"][r]), depth, act, t)
        book.changes.clear()
    # quietness strata
    touch_changes = [[], []]
    last = [None, None]
    for t, k, p in zip(l1["ts"].tolist(), l1["type"].tolist(), l1["price"].tolist()):
        if k > 1:
            continue
        if last[k] is not None and last[k] != p:
            touch_changes[k].append(t)
        last[k] = p
    touch_changes = [np.asarray(x, np.int64) for x in touch_changes]
    key2 = l2["side"].astype(np.int64) * (1 << 40) + l2["price"]
    order = np.lexsort((l2["ts"], key2))
    k2, t2 = key2[order], l2["ts"][order]

    def near(times: np.ndarray, t: int, tau: int) -> bool:
        j = np.searchsorted(times, t - tau)
        return j < len(times) and times[j] <= t + tau

    def near_l2(key: int, t: int, tau: int) -> bool:
        a, b = np.searchsorted(k2, key), np.searchsorted(k2, key, side="right")
        return a < b and near(t2[a:b], t, tau)

    out = {"rank": {}, "handoff": {}, "late_l2_ignored": book.late_l2}
    for tau in taus_us:
        sel = [ok for t, sd, ok in zip(rank_t, rank_side, rank_ok)
               if tau == 0 or not near(touch_changes[sd], t, tau)]
        out["rank"][str(tau // 1000)] = {"n": len(sel), "match": float(np.mean(sel)) if sel else float("nan")}
        sel = [ok for t, key, ok in zip(hand_t, hand_key, hand_ok) if tau == 0 or not near_l2(key, t, tau)]
        out["handoff"][str(tau // 1000)] = {"n": len(sel), "match": float(np.mean(sel)) if sel else float("nan")}
    return out


def synthetic_streams(rng: np.random.Generator, n_steps: int = 400, levels: int = 30) -> tuple[dict, dict]:
    """L1 and L2 streams generated from one true dense book with the source's conventions."""
    sizes = [dict((100 - k, int(rng.integers(1, 20))) for k in range(levels)),
             dict((101 + k, int(rng.integers(1, 20))) for k in range(levels))]
    l1 = {"ts": [], "type": [], "price": [], "vol": []}
    l2 = {"ts": [], "side": [], "price": [], "vol": [], "depth": [], "act": []}
    t = [0]

    def ordered(side):
        return sorted(sizes[side], reverse=(side == BID))

    def emit1(side):
        t[0] += 10
        p = ordered(side)[0]
        l1["ts"].append(t[0]); l1["type"].append(side); l1["price"].append(p); l1["vol"].append(sizes[side][p])

    def emit2(side, p, act, depth):
        t[0] += 10
        l2["ts"].append(t[0]); l2["side"].append(side); l2["price"].append(p)
        l2["vol"].append(0 if act == REM else sizes[side][p]); l2["depth"].append(depth); l2["act"].append(act)

    for side in (BID, ASK):
        emit1(side)
        for d, p in enumerate(ordered(side)[1:VIEW_LEVELS], start=1):
            emit2(side, p, ADD, d)
    for _ in range(n_steps):
        side = int(rng.integers(0, 2))
        prices = ordered(side)
        u = rng.random()
        if u < 0.6:                                  # size change at a visible level
            d = int(rng.integers(0, VIEW_LEVELS - 1))
            p = prices[d]
            sizes[side][p] = max(1, sizes[side][p] + int(rng.integers(-3, 4)))
            emit1(side) if d == 0 else emit2(side, p, UPD, d)
        elif u < 0.8 and len(prices) > VIEW_LEVELS + 2:   # touch emptied: retreat one level
            p = prices[0]
            del sizes[side][p]
            emit1(side)
            nxt = ordered(side)
            emit2(side, nxt[VIEW_LEVELS - 1], ADD, VIEW_LEVELS - 1)  # a level enters the view
        else:                                        # new level inside the spread
            other = ordered(1 - side)[0]
            p = prices[0] + (1 if side == BID else -1)
            if p == other:
                continue
            sizes[side][p] = int(rng.integers(1, 20))
            emit1(side)
            pushed = ordered(side)[VIEW_LEVELS]
            emit2(side, pushed, REM, VIEW_LEVELS)        # the level pushed out leaves the view
    return ({k: np.asarray(v, np.int64) for k, v in l1.items()},
            {k: np.asarray(v, np.int64) for k, v in l2.items()})
