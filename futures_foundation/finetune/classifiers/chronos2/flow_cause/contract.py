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
    for record in contract["splits"]["folds"]:
        if record["id"] == fold_id:
            return record
    raise KeyError(fold_id)
