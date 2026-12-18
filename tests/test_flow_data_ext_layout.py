"""Extended CSV, merged store manifest and cache seeding (synthetic fixtures only)."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from futures_foundation.flow_data_ext import layout as L

BASE_ROWS = ("datetime,open,high,low,close,volume\n"
             "2021-04-25 22:00:00+00:00,17256.0,17256.0,17242.75,17252.75,466.0\n"
             "2021-04-25 22:01:00+00:00,17253.0,17258.25,17251.0,17257.25,316.0\n")


def _base(tmp_path):
    csv = tmp_path / "base.csv"
    csv.write_text(BASE_ROWS)
    manifest = {"output_sha256": L.sha256_file(csv), "rows": 2, "start": "2021-04-25T22:00:00+00:00",
                "roll_adjustments": [{"old_symbol": "NQM1", "new_symbol": "NQU1", "spread": -9.75,
                                      "switch_timestamp": "2021-06-13T22:00:00+00:00"}]}
    return csv, manifest


def test_ext_csv_prepends_and_copies_base_rows_unchanged(tmp_path):
    csv, manifest = _base(tmp_path)
    t = int(L.utc("2021-04-23T20:59:00+00:00").timestamp() * 1000)
    ext = {"t_ms": np.array([t - 60_000, t]), "ohlcv": np.array([[1.0, 2, 0.5, 1.5, 3], [1.5, 1.75, 1.25, 1.5, 2]])}
    out = tmp_path / "ext.csv"
    assert L.write_ext_csv(out, csv, ext)["ext_rows"] == 2
    text = out.read_text()
    assert text.endswith(BASE_ROWS.split("\n", 1)[1])
    assert text.splitlines()[1] == "2021-04-23 20:58:00+00:00,1.0,2.0,0.5,1.5,3.0"
    m = L.ext_manifest(manifest, out_csv=out, base_csv=csv, ext_rolls=[{"old_symbol": "NQH1", "new_symbol": "NQM1",
                       "spread": -10.5, "switch_timestamp": "2021-03-14T22:00:00+00:00"}], extra={"x": 1})
    assert m["rows"] == 4 and m["start"] == "2021-04-23T20:58:00+00:00"
    assert m["output_sha256"] == L.sha256_file(out)
    assert [r["new_symbol"] for r in m["roll_adjustments"]] == ["NQM1", "NQU1"]
    assert m["extension"]["base_csv_sha256"] == manifest["output_sha256"]


def test_ext_csv_refuses_overlap(tmp_path):
    csv, _ = _base(tmp_path)
    t = int(L.utc("2021-04-25T22:00:00+00:00").timestamp() * 1000)
    with pytest.raises(ValueError):
        L.write_ext_csv(tmp_path / "o.csv", csv, {"t_ms": np.array([t]), "ohlcv": np.ones((1, 5))})


def _store(root, days, months, contract):
    for sub in ("days", "flow"):
        (root / sub).mkdir(parents=True)
        for d in days:
            with gzip.open(root / sub / f"{d}.json.gz", "wt") as f:
                json.dump({"date": d, "src": root.name}, f)
    return {"format": 2, "root": "NQ", "months": months,
            "days": {d: {"contract": contract} for d in days},
            "gaps": {"l1": [days[0]], "l2": []}, "contracts": {contract: {"days": days}},
            "flow": {"format": 5, "tick": 0.25, "levels": 5, "l1Grouping": "exchange-timestamp", "days": days},
            "tape": {"format": 2, "days": days}, "rollTable": {"hash": root.name}}


def test_merge_store_keeps_base_days_and_adds_ext_months(tmp_path):
    base_m = _store(tmp_path / "base", ["2021-05-03", "2021-05-04"], ["202105"], "M21")
    ext_m = _store(tmp_path / "ext", ["2021-04-30", "2021-05-03"], ["202104", "202105"], "H21")
    (tmp_path / "base" / "manifest.json").write_text(json.dumps(base_m))
    (tmp_path / "ext" / "manifest.json").write_text(json.dumps(ext_m))
    counts = L.merge_store(tmp_path / "base", tmp_path / "ext", tmp_path / "out", ["202104"], {"n": 1})
    assert counts == {"days": 3, "flow": 3}
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert m["flow"]["days"] == ["2021-04-30", "2021-05-03", "2021-05-04"]
    assert m["days"]["2021-05-03"]["contract"] == "M21" and m["days"]["2021-04-30"]["contract"] == "H21"
    assert m["gaps"]["l1"] == ["2021-04-30", "2021-05-03"] and m["months"] == ["202104", "202105"]
    assert "tape" not in m and m["rollTable"]["hash"] == "ext"
    with gzip.open(tmp_path / "out" / "flow" / "2021-05-03.json.gz", "rt") as f:
        assert json.load(f)["src"] == "base"
    with pytest.raises(ValueError):
        L.merge_store_manifest(base_m, ext_m, ["202105"], {})


def test_seed_cache_clones_only_complete_days(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for d in ("2021-01-04", "2021-01-05"):
        (src / f"{d}.npz").write_bytes(b"x")
    (src / "2021-01-04.meta.json").write_text("{}")
    assert L.seed_cache(src, tmp_path / "dst", ["2021-01-04", "2021-01-05", "2021-01-06"]) == 1
    assert sorted(p.name for p in (tmp_path / "dst").iterdir()) == ["2021-01-04.meta.json", "2021-01-04.npz"]
