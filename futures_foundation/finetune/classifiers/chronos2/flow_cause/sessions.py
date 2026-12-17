"""Whole-session masks shared by training (orchestrator) and inference (torch-free)."""
from __future__ import annotations


def session_mask_reasons(meta: dict, *, in_l1_gaps: bool, roll_mismatch: bool) -> list[str]:
    """Whole-session masks shared by training (orchestrator) and inference."""
    why = []
    if roll_mismatch:
        why.append("roll mismatch")
    if in_l1_gaps:
        why.append("L1 gap")
    if not meta["parity"]["ok"]:
        why.append("L1 kept-count parity")
    clock = meta["clock"]
    if clock["rth_minutes_both"] < 200 or clock["range_match"] < 0.9 \
            or not 0.9 <= clock["volume_ratio_median"] <= 1.1:
        why.append("RTH clock check")
    return why
