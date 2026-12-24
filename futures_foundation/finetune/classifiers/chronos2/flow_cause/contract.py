"""Frozen stage contracts (``configs/flow_cause/*.json``) and their identity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "ffm_chronos2_flow_cause_contract_v1"
REQUIRED = ("name", "stage", "status", "hypothesis", "universe", "observation", "objective",
            "training", "splits", "arms", "evaluation", "decision")
RUNNABLE = "frozen"


def load_contract(path: str | Path) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text())
    if payload.get("schema") != SCHEMA:
        raise RuntimeError(f"{path}: schema is not {SCHEMA}")
    missing = [key for key in REQUIRED if key not in payload]
    if missing:
        raise RuntimeError(f"{path}: contract misses {missing}")
    payload["_path"] = str(path)
    payload["_sha256"] = contract_sha(payload)
    return payload


def contract_sha(contract: dict) -> str:
    clean = {k: v for k, v in contract.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()


def require_frozen(contract: dict) -> None:
    if contract.get("status") != RUNNABLE:
        raise RuntimeError(
            f"contract {contract['name']} has status {contract.get('status')!r}; only a frozen "
            "contract may run (stage B is design pending until a redesigned contract exists)")


def fold_record(contract: dict, fold_id: str) -> dict:
    """The fold's record. Contract v3.2 may state one ``splits.fit_start`` (the first fit day of every fold, a
    parameter so the corpus can start earlier without touching the folds); it must not precede
    ``universe.data_start`` (fail closed). Contracts without it use each fold's own ``fit_start`` (unchanged)."""
    for record in contract["splits"]["folds"]:
        if record["id"] == fold_id:
            start = contract["splits"].get("fit_start")
            if start is None:
                return record
            from datetime import date
            try:
                ok = isinstance(start, str) and date.fromisoformat(start).isoformat() == start
            except ValueError:
                ok = False
            if not ok or start < contract["universe"]["data_start"]:
                raise ValueError(f"splits.fit_start {start!r} must be a date on or after universe.data_start")
            return {**record, "fit_start": start}
    raise KeyError(fold_id)
