"""FFM checkpoint export for the flow-cause stages, in the Mask checkpoint's format.

Layout (relocatable; mirrors ``checkpoints/chronos2_mask_full`` + ``.report.json``)::

    <name>/                            the checkpoint directory (tree sha256 = report.checkpoint.sha256)
      adapter_config.json              byte copies of the incumbent Mask adapter (de8dc18e): the
      adapter_model.safetensors        price side is frozen, so every existing OHLCV consumer
      README.md                        path loads this directory and gets the Mask REG embedding
      flow/adapter_config.json         the NEW LoRA adapter 'flow' (PEFT format), applied on the
      flow/adapter_model.safetensors   Mask-merged base (base + incumbent adapter, merged)
      flow/modules.safetensors         LadderNet, MinuteEmbed, type embeddings, z_f projection
                                       (stage C: + window projection and temporal module)
      flow/heads.safetensors           temporary SSL heads (inspection only; not the consumer contract)
      flow/normalizer.json             per-fold (or final) fitted normalizer
      flow/tables.npz                  price-embedding whitening (mu, W) and price-input scales
      flow/flow_config.json            the inference contract: inputs, shapes, timing, outputs
    <name>.report.json                 Mask-style stage report (schema, stage, status, checkpoint,
                                       parent, config, data_identity_sha256, history) + a 'flow'
                                       block (contract, code, data window, source hashes, metrics)

The directory is written to a temporary sibling and renamed (atomic), then made read-only.
An existing checkpoint is never overwritten. Nothing is promoted here: promotion into the
repository's ``checkpoints/`` needs the owner.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time

import numpy as np

STAGE_NAME = {"A": "flow_cause_masked", "C": "flow_cause_temporal"}
REPORT_SCHEMAS = {"A": "ffm_chronos2_flow_cause_masked_v1", "C": "ffm_chronos2_flow_cause_temporal_v1"}
SCHEMA_STAGE = {REPORT_SCHEMAS[k]: STAGE_NAME[k] for k in STAGE_NAME}
INCUMBENT_FILES = ("adapter_config.json", "adapter_model.safetensors", "README.md")


def tree_sha256(path: Path) -> str:
    """Same algorithm as ``ssl_stages.tree_sha256`` and ffm-strategies' ``artifact_sha256``."""
    path = Path(path)
    digest = hashlib.sha256()
    for item in sorted(c for c in path.rglob("*") if c.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        with item.open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def git_commit(root: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                                  timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _lora_of(encoder, default: dict) -> dict:
    """The flow LoRA config actually attached to the encoder's backbone (v3.2 may set its rank), else ``default``."""
    try:
        cfg = encoder.backbone.peft_config["flow"]
        return dict(default, r=int(cfg.r), lora_alpha=int(cfg.lora_alpha))
    except (AttributeError, KeyError, TypeError):
        return dict(default)


def flow_config(stage: str, encoder, normalizer) -> dict:
    from .dataset import CONTEXT, HIDDEN, PRICE_DIM, TOKEN_DIM
    from .features import GRID_MINUTES, GRID_START, LADDER_BINS, LADDER_CHANNELS, SIZE_FINE_EDGES
    from .normalize import FLOW_CHANNELS
    from .model import FLOW_LORA
    token_dim = int(getattr(encoder, "token_dim", TOKEN_DIM))     # contract v3.1 linear delta: TOKEN_DIM + 1
    if token_dim not in (TOKEN_DIM, TOKEN_DIM + 1):
        raise ValueError(f"encoder token width {token_dim} is neither the v2 width nor v2 + the delta channel")
    extra_channels = ["linear_delta_over_n_slot"] if token_dim == TOKEN_DIM + 1 else []
    common = {
        "ticker": "NQ", "timeframe": "1min", "clock": "America/New_York minute grid",
        "grid": {"start": GRID_START, "minutes": GRID_MINUTES},
        "flow_source": "replay flow store format 5 (data/derived/NQ) + raw L1 parquet touch sizes",
        "price_source": "back-adjusted NQ_1min.csv (bar-open UTC timestamps)",
        "availability": "a flow minute opening at t_m is usable at t_m + 60 s; price bars close at open + 60 s",
        "token_channels": list(FLOW_CHANNELS) + extra_channels + ["is_hidden", "auction"], "token_dim": token_dim,
        "token_normalization": "log1p, winsorized at the normalizer's train limits, standardized by its train mean/std",
        "ladder": {"bins": LADDER_BINS, "channels": list(LADDER_CHANNELS),
                   "centre": "own vwap rounded to the tick", "scale": "log1p / normalizer.ladder_scale[channel]"},
        "size_fine_edges": list(SIZE_FINE_EDGES),
        "lora": _lora_of(encoder, FLOW_LORA), "z_dim": int(encoder.z_dim),
        "embedding_entry_point": "futures_foundation.finetune.classifiers.chronos2.flow_cause.inference.FlowCauseEncoder",
    }
    if stage == "A":
        common["outputs"] = {
            "z_price": {"shape": [2560], "meaning": "Mask REG concat (5 x 512, OHLCV channel-major) of the 256 bars closing at or before the decision boundary t (training path: _standardize + _reg_embeddings_concat)"},
            "z_flow": {"shape": [int(encoder.z_dim)], "meaning": "F(flow of the 64 minutes ending at t): 59 context minutes + 5 most recent minutes + their order-free aggregate ladder; F reads no price"},
            "z_joint": {"shape": [256], "meaning": "penultimate activation of the cross-modal head f([Z_w(t-5), price inputs, z_flow]) — the fused representation as trained"},
            "z_price_w": {"shape": [128], "meaning": "PCA-whitened Z(t-5) as fed to the head (tables.npz)"},
        }
        common["decision_times"] = "RTH boundaries 09:35..16:00 ET; the price input of z_joint is Z(t-5) as in training"
        common["price_inputs_dim"] = PRICE_DIM
        common["window"] = {"context_minutes": CONTEXT, "recent_minutes": HIDDEN}
    else:
        common["outputs"] = {
            "z_price": {"shape": [2560], "meaning": "Mask REG concat of the 256 bars closing at or before t"},
            "z_hist": {"shape": [128], "meaning": "temporal module over 12 five-minute windows of flow ending at t (each encoded by F)"},
            "z_joint": {"shape": [256], "meaning": "penultimate activation of f([Z_w(t), pressure side and size, price inputs, z_hist])"},
            "orientation": {"shape": [2], "meaning": "pressure side s(t) = sign of the 60-minute summed delta, and its standardized log size"},
        }
        common["decision_times"] = "RTH boundaries 10:30..15:30 ET"
    return common


def _tensors_to_safetensors(path: Path, tensors: dict) -> None:
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))


def export_checkpoint(*, out_dir: Path, name: str, stage: str, best_state: dict, encoder_factory,
                      normalizer, tables: dict, incumbent: Path, report_fields: dict,
                      config_extra: dict | None = None) -> dict:
    """Write ``out_dir/name`` and ``out_dir/name.report.json``; refuse to overwrite."""
    import torch  # noqa: F401  (safetensors.torch)
    out_dir = Path(out_dir)
    target = out_dir / name
    report_path = out_dir / f"{name}.report.json"
    if report_path.is_file():
        return json.loads(report_path.read_text())
    for stale in out_dir.glob(f".{name}.tmp-*"):          # a crashed earlier export
        _force_rmtree(stale)
    if target.is_dir():
        # renamed but the report was never written (crash): authenticate what is there and finish
        return _write_report(out_dir, name, stage, target, tree_sha256(target), report_fields)
    tmp = out_dir / f".{name}.tmp-{os.getpid()}"
    (tmp / "flow").mkdir(parents=True)
    for file in INCUMBENT_FILES:
        if (Path(incumbent) / file).is_file():
            shutil.copy2(Path(incumbent) / file, tmp / file)
    encoder = encoder_factory()
    enc_state = {k[4:]: v for k, v in best_state.items() if k.startswith("enc.")}
    encoder.load_flow_state(enc_state)
    encoder.backbone.save_pretrained(str(tmp / "flow"), selected_adapters=["flow"])
    nested = tmp / "flow" / "flow"
    if nested.is_dir():                         # PEFT writes a named adapter into a subfolder
        for item in nested.iterdir():
            item.replace(tmp / "flow" / item.name)
        nested.rmdir()
    modules = {k: v for k, v in enc_state.items() if not k.startswith("lora.")}
    heads = {k[2:]: v for k, v in best_state.items() if k.startswith("m.")}
    temporal = {k: v for k, v in heads.items() if not (k.startswith("head.") or k.startswith("g.")
                                                       or k.startswith("f.") or k == "alpha")}
    modules.update({f"temporal.{k}": v for k, v in temporal.items()})
    heads = {k: v for k, v in heads.items() if k not in temporal}
    _tensors_to_safetensors(tmp / "flow" / "modules.safetensors", modules)
    _tensors_to_safetensors(tmp / "flow" / "heads.safetensors", heads)
    (tmp / "flow" / "normalizer.json").write_text(normalizer.to_json() + "\n")
    np.savez(tmp / "flow" / "tables.npz", **{k: np.asarray(v) for k, v in tables.items()})
    config = flow_config(stage, encoder, normalizer)
    if config_extra:                            # contract v3: the depth inputs and the encoder class
        config["v3"] = config_extra
    (tmp / "flow" / "flow_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    sha = tree_sha256(tmp)
    for item in tmp.rglob("*"):
        if item.is_file():
            item.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    tmp.replace(target)
    return _write_report(out_dir, name, stage, target, sha, report_fields)


def _write_report(out_dir: Path, name: str, stage: str, target: Path, sha: str, report_fields: dict) -> dict:
    report = {
        "schema": REPORT_SCHEMAS[stage], "stage": STAGE_NAME[stage], "status": "complete",
        "checkpoint": {"path": str(target.name), "sha256": sha},
        **report_fields,
        "price_embedding_checkpoint_sha256": (report_fields.get("parent") or {}).get("sha256"),
        "note": "the top-level adapter is the Mask adapter: the OHLCV embedding path returns the Mask REG "
                "embedding; only FlowCauseEncoder (flow_cause.inference) reads the flow/ side",
        "promotion": "candidate; not promoted (needs the owner)",
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report_path = out_dir / f"{name}.report.json"
    tmp_report = out_dir / f".{name}.report.tmp"
    tmp_report.write_text(json.dumps(report, indent=2, sort_keys=True, default=_default) + "\n")
    tmp_report.replace(report_path)
    report_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return report


def _force_rmtree(path: Path) -> None:
    for item in Path(path).rglob("*"):
        try:
            item.chmod(0o700 if item.is_dir() else 0o600)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def verify_checkpoint(checkpoint: Path, report_path: Path, *, incumbent_tree_sha256: str | None = None) -> dict:
    """Authenticate a flow-cause checkpoint against its report (fail closed)."""
    checkpoint, report_path = Path(checkpoint), Path(report_path)
    report = json.loads(report_path.read_text())
    if SCHEMA_STAGE.get(report.get("schema")) != report.get("stage") or report.get("status") != "complete":
        raise ValueError("not a complete flow-cause checkpoint report")
    if tree_sha256(checkpoint) != report["checkpoint"]["sha256"]:
        raise ValueError("flow-cause checkpoint tree hash drifted")
    for file in ("adapter_config.json", "adapter_model.safetensors", "flow/adapter_model.safetensors",
                 "flow/modules.safetensors", "flow/normalizer.json", "flow/tables.npz", "flow/flow_config.json"):
        if not (checkpoint / file).is_file():
            raise ValueError(f"flow-cause checkpoint lacks {file}")
    if incumbent_tree_sha256 and report["parent"]["sha256"] != incumbent_tree_sha256:
        raise ValueError("flow-cause checkpoint parent is not the expected Mask checkpoint")
    return report
