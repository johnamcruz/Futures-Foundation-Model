"""Contract v3 flow encoder and heads: optional depth module, per-row token types, forward + reverse heads.

The encoder is the v2 design (LadderNet + minute embedding -> Chronos-2 Small encoder with the Mask adapter
merged and frozen + a new LoRA ``flow``), with two changes: token types come per row (the span varies by
row; types: context, hidden, aggregate, masked) and, for FLOWD / DEPTH_SHUF / SHUF only, a depth module whose
per-minute embedding is **added** to the minute token. FLOW and SCALAR have no depth module at all; built
under the same seed, FLOW is exactly FLOWD with the depth module removed (the depth module is constructed
last, so every shared module has the same initial weights).

Heads (temporary): forward ``y = g(Z(t-s), price) + tanh(alpha) f(Z(t-s), price, z_f)`` -> 13 r0 quantiles
and dZ (v2); reverse ``R(Z(t), price, span price path, z_rev)`` -> the span's 9 standardized flow and depth
totals, where ``z_rev`` is the same encoder on the reverse view (hidden minutes masked).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset3 import (
    DEPTH_ARMS, F_ARMS3, N_REV, N_TYPES, PATH_DIM, PRICE_DIM, REL, STEPS, TYPE_AGG, TYPE_CONTEXT,
    TYPE_HIDDEN, WINDOW, BIN_CHANNELS, REL_CHANNELS, TOUCH_CHANNELS,
)
from .features import LADDER_BINS
from .model import ADAPTER_NAME, QUANTILES, LadderNet, assert_only_flow_trainable, mlp, monotone_quantiles, pinball, vicreg
from .normalize import SIZE_SLICE


class BinNet(LadderNet):
    """LadderNet over ``in_ch`` per-bin channels (the depth bins: book, observed mask, flux)."""

    def __init__(self, in_ch: int, channels: int = 32):
        super().__init__(channels)
        self.conv1 = nn.Conv1d(in_ch, channels, 3, padding=1)


class DepthNet(nn.Module):
    """Per-minute depth embedding from the bin block, the distance-from-touch block and the touch series."""

    def __init__(self, d_model: int, rel_dim: int = 64, touch_dim: int = 64, touch_channels: int | None = None,
                 width: float = 1.0):
        super().__init__()
        rel_dim, touch_dim = int(round(rel_dim * width)), int(round(touch_dim * width))
        self.bins = BinNet(len(BIN_CHANNELS), int(round(32 * width)))
        self.rel = nn.Linear(len(REL_CHANNELS) * REL, rel_dim)
        self.touch = nn.Linear((touch_channels or len(TOUCH_CHANNELS)) * STEPS, touch_dim)
        self.out = nn.Sequential(nn.Linear(self.bins.out_dim + rel_dim + touch_dim, d_model), nn.GELU(),
                                 nn.Linear(d_model, d_model))

    def forward(self, dbin, drel, dtouch):            # [B, 64, 8, 67], [B, 64, 6, 16], [B, 64, 10, 12]
        b, m = dbin.shape[:2]
        h = torch.cat([self.bins(dbin.reshape(b * m, len(BIN_CHANNELS), LADDER_BINS)),
                       F.gelu(self.rel(drel.reshape(b * m, -1))), F.gelu(self.touch(dtouch.reshape(b * m, -1)))], -1)
        return self.out(h).reshape(b, m, -1)


class FlowEncoder3(nn.Module):
    """F: flow (+ depth) tokens -> z_f. SCALAR: no ladder, no sizes; FLOW: no depth; FLOWD: everything."""

    BASE_MODULES = ("ladder_net", "minute", "types", "proj")

    def __init__(self, backbone, *, z_dim: int = 128, use_ladder: bool = True, use_sizes: bool = True,
                 use_depth: bool = False, d_model: int = 512, defer_depth: bool = False,
                 token_dim: int | None = None, touch_channels: int | None = None, dropout: float = 0.0,
                 depth_width: float = 1.0):
        super().__init__()
        self.touch_channels = touch_channels
        self.dropout, self.depth_width = float(dropout), float(depth_width)   # v3.2 sweep settings (0, 1: v3.1)
        from .dataset3 import TOKEN_DIM
        token_dim = TOKEN_DIM if token_dim is None else int(token_dim)   # v3.1 linear delta: TOKEN_DIM + 1
        self.token_dim = token_dim
        self.backbone = backbone
        self.use_ladder, self.use_sizes, self.use_depth = use_ladder, use_sizes, use_depth
        self.ladder_net = LadderNet()
        self.minute = nn.Sequential(nn.Linear(self.ladder_net.out_dim + token_dim, d_model), nn.GELU(),
                                    nn.Linear(d_model, d_model))
        self.types = nn.Embedding(N_TYPES, d_model)
        self.proj = nn.Linear(2 * d_model, z_dim)
        self.z_dim, self.d_model = z_dim, d_model
        if use_depth and not defer_depth:              # constructed last: the shared init is unchanged
            self.attach_depth()

    def attach_depth(self) -> None:
        if self.use_depth and not hasattr(self, "depth_net"):
            self.depth_net = DepthNet(self.d_model, touch_channels=self.touch_channels, width=self.depth_width)

    def module_names(self) -> tuple:
        return self.BASE_MODULES + (("depth_net",) if self.use_depth else ())

    def encoder(self):
        return self.backbone.base_model.model.encoder

    @staticmethod
    def default_types(tok):
        """v2-style types from the hidden flag (fixtures without explicit types)."""
        types = torch.full(tok.shape[:2], TYPE_CONTEXT, dtype=torch.long, device=tok.device)
        types[tok[..., -2] > 0.5] = TYPE_HIDDEN
        return torch.cat([types, torch.full((tok.shape[0], 1), TYPE_AGG, dtype=torch.long, device=tok.device)], 1)

    def tokens(self, tok, lad, types=None, dbin=None, drel=None, dtouch=None):
        batch, minutes, _ = tok.shape
        if not self.use_sizes:
            tok = tok.clone()
            tok[..., SIZE_SLICE] = 0.0
        if self.use_ladder:
            lf = self.ladder_net(lad.reshape(-1, 3, LADDER_BINS)).reshape(batch, minutes + 1, -1)
        else:
            lf = tok.new_zeros(batch, minutes + 1, self.ladder_net.out_dim)
        x = torch.cat([lf, torch.cat([tok, tok.new_zeros(batch, 1, tok.shape[-1])], 1)], -1)
        types = self.default_types(tok) if types is None else types
        emb = self.minute(x) + self.types(types)
        if self.use_depth:
            if dbin is None:
                dbin = tok.new_zeros(batch, minutes, len(BIN_CHANNELS), LADDER_BINS)
                drel = tok.new_zeros(batch, minutes, len(REL_CHANNELS), REL)
                dtouch = tok.new_zeros(batch, minutes, self.touch_channels or len(TOUCH_CHANNELS), STEPS)
            dep = self.depth_net(dbin, drel, dtouch)
            emb = emb + torch.cat([dep, dep.new_zeros(batch, 1, dep.shape[-1])], 1)
        if self.dropout > 0:                       # v3.2: on the token embedding (flow + depth), training only
            emb = F.dropout(emb, p=self.dropout, training=self.training)
        return emb

    chunk = 256

    def forward(self, tok, lad, types=None, dbin=None, drel=None, dtouch=None):
        """Each sequence is its own singleton group, so chunking the encoder call is exact."""
        embeds = self.tokens(tok, lad, types, dbin, drel, dtouch)
        outs = []
        for lo in range(0, embeds.shape[0], self.chunk):
            part = embeds[lo:lo + self.chunk]
            out = self.encoder()(inputs_embeds=part, group_ids=torch.arange(part.shape[0], device=part.device))
            outs.append(out.last_hidden_state)
        h = torch.cat(outs, 0)
        return self.proj(torch.cat([h[:, -1], h.mean(1)], -1))

    def flow_state(self) -> dict:
        from peft import get_peft_model_state_dict
        state = {f"lora.{k}": v.detach().cpu().clone()
                 for k, v in get_peft_model_state_dict(self.backbone, adapter_name=ADAPTER_NAME).items()}
        for name in self.module_names():
            for k, v in getattr(self, name).state_dict().items():
                state[f"{name}.{k}"] = v.detach().cpu().clone()
        return state

    def load_flow_state(self, state: dict) -> None:
        from peft import set_peft_model_state_dict
        lora = {k[5:]: v for k, v in state.items() if k.startswith("lora.")}
        result = set_peft_model_state_dict(self.backbone, lora, adapter_name=ADAPTER_NAME)
        if getattr(result, "unexpected_keys", None):
            raise RuntimeError(f"unexpected LoRA keys: {result.unexpected_keys}")
        names = self.module_names()
        extra = {k.split(".")[0] for k in state if not k.startswith("lora.")} - set(names)
        if extra:
            raise RuntimeError(f"flow state has modules this encoder does not: {sorted(extra)}")
        for name in names:
            sub = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + ".")}
            getattr(self, name).load_state_dict(sub)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


class Head3(nn.Module):
    """Forward head (v2 shape) and, for flow-encoder arms, the reverse head."""

    def __init__(self, arm: str, *, z_dim: int = 128, zf_dim: int = 128, n_q: int = len(QUANTILES),
                 alpha_init: float = 0.0):
        super().__init__()
        self.arm, self.n_q = arm, n_q
        self.out = n_q + z_dim
        self.g = mlp(z_dim + (0 if arm == "PRICE" else PRICE_DIM), self.out)
        self.has_flow = arm in F_ARMS3
        if self.has_flow:
            self.f = mlp(z_dim + PRICE_DIM + zf_dim, self.out)
            self.alpha = nn.Parameter(torch.full((), float(alpha_init)))   # v3: 0; v3.1: contract model.options
            self.rev = mlp(z_dim + PRICE_DIM + PATH_DIM + zf_dim, N_REV)

    def forward(self, z0, price, zf=None):
        y = self.g(z0 if self.arm == "PRICE" else torch.cat([z0, price], -1))
        if self.has_flow:
            y = y + torch.tanh(self.alpha) * self.f(torch.cat([z0, price, zf], -1))
        return monotone_quantiles(y[..., :self.n_q]), y[..., self.n_q:]

    def reverse(self, zt, price, path, zr):
        return self.rev(torch.cat([zt, price, path, zr], -1))


def _views(batch: dict, suffix: str = "") -> tuple:
    return tuple(batch.get(f"{k}{suffix}") for k in ("tok", "lad", "types", "dbin", "drel", "dtouch"))


class ArmModel3(nn.Module):
    def __init__(self, arm: str, encoder: FlowEncoder3 | None, *, alpha_init: float = 0.0):
        super().__init__()
        self.arm, self.encoder = arm, encoder
        self.head = Head3(arm, zf_dim=encoder.z_dim if encoder is not None else 128, alpha_init=alpha_init)
        if encoder is not None:
            encoder.attach_depth()         # after the head: FLOW and FLOWD share every other initial weight

    def forward(self, batch):
        """Forward view only: (quantiles, dz, z_f)."""
        zf = self.encoder(*_views(batch)) if self.encoder is not None else None
        q, dz = self.head(batch["z0"], batch["price"], zf)
        return q, dz, zf

    def both(self, batch, return_zr: bool = False):
        """Both views through one encoder call (forward rows then reverse rows): (q, dz, z_f, reverse[, z_rev])."""
        n = batch["tok"].shape[0]
        fwd, rev = _views(batch), _views(batch, "_r")
        z = self.encoder(*[None if a is None else torch.cat([a, b], 0) for a, b in zip(fwd, rev)])
        zf, zr = z[:n], z[n:]
        q, dz = self.head(batch["z0"], batch["price"], zf)
        rev = self.head.reverse(batch["zt"], batch["price"], batch["path"], zr)
        return (q, dz, zf, rev, zr) if return_zr else (q, dz, zf, rev)


def reverse_mse_rows(rev, target):
    return ((rev - target) ** 2).mean(-1)


def loss_terms3(q, dz_pred, zf, rev, batch, weights: dict, *, train: bool) -> dict:
    terms = {"pinball": pinball(q, batch["r0"]).mean(), "dz": F.mse_loss(dz_pred, batch["dz"])}
    total = weights["pinball"] * terms["pinball"] + weights["dz"] * terms["dz"]
    if rev is not None:
        terms["reverse"] = reverse_mse_rows(rev, batch["rev_y"]).mean()
        total = total + weights["reverse"] * terms["reverse"]
    if train and zf is not None:
        var_loss, cov_loss = vicreg(zf, weights.get("vicreg_std_target", 1.0))
        terms["vicreg_var"], terms["vicreg_cov"] = var_loss, cov_loss
        total = total + weights["vicreg_var"] * var_loss + weights["vicreg_cov"] * cov_loss
    terms["total"] = total
    return terms


MODEL_OPTIONS = ("alpha_init", "token_linear_delta")      # contract v3.1 model.options, every key required
# contract v3.2: v3.1's keys plus the depth presentation levers (research applied; 0 / False = v3.1's presentation)
MODEL_OPTIONS_V32 = MODEL_OPTIONS + ("depth_relative_minutes", "depth_levels", "depth_linear_relative_minutes",
                                     "hidden_touch_queue", "lora_rank", "dropout", "depth_width")
LORA_RANKS = (4, 8, 16)               # v3.2 sweep: the flow LoRA rank (alpha = 2 x rank, as v3.1's 8 / 16)
DEPTH_WIDTHS = (0.5, 1.0, 2.0)        # v3.2 sweep: the depth module's widths over v3.1's (small, current, large)


def lora_config(options: dict | None) -> dict:
    """The flow LoRA config of a contract's options: v3.1's FLOW_LORA, or its rank (alpha 2 x rank) under v3.2."""
    from .model import FLOW_LORA
    rank = int((options or {}).get("lora_rank", FLOW_LORA["r"]))
    return dict(FLOW_LORA, r=rank, lora_alpha=2 * rank)


def check_model_options(options: dict) -> dict:
    """Contract v3.1 / v3.2 ``model.options``: exactly one version's known keys, typed (fail closed on anything else).
    ``depth_relative_minutes`` (v3.2): 0 = v3.1's depth scale; W > 0 = each depth size over its own causal trailing
    W-minute mean level (dataset3.relative_denominators)."""
    if set(options) not in (set(MODEL_OPTIONS), set(MODEL_OPTIONS_V32)):
        raise ValueError(f"model options {sorted(options)} must be exactly {sorted(MODEL_OPTIONS)} or "
                         f"{sorted(MODEL_OPTIONS_V32)}")
    if not isinstance(options["token_linear_delta"], bool):
        raise ValueError("model.options.token_linear_delta must be a bool")
    alpha = options["alpha_init"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not np.isfinite(alpha):
        raise ValueError("model.options.alpha_init must be a finite number")
    for key, hi in (("depth_relative_minutes", 240), ("depth_linear_relative_minutes", 240), ("depth_levels", REL)):
        if key in options:
            w = options[key]
            if isinstance(w, bool) or not isinstance(w, int) or not 0 <= w <= hi:
                raise ValueError(f"model.options.{key} must be an int in [0, {hi}]")
    if "lora_rank" in options and (isinstance(options["lora_rank"], bool) or options["lora_rank"] not in LORA_RANKS):
        raise ValueError(f"model.options.lora_rank must be one of {LORA_RANKS}")
    if "dropout" in options:
        p = options["dropout"]
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 0.5:
            raise ValueError("model.options.dropout must be a number in [0, 0.5]")
    if "depth_width" in options and (isinstance(options["depth_width"], bool)
                                     or options["depth_width"] not in DEPTH_WIDTHS):
        raise ValueError(f"model.options.depth_width must be one of {DEPTH_WIDTHS}")
    if "hidden_touch_queue" in options and options["hidden_touch_queue"] is not False:
        # lever Q was measured and adjudicated out (docs, v3.2 "Research applied"): the hidden-minute same-level queue
        # flow is path-conditioned and carries the move's sign; the leak rule keeps every hidden-minute depth zero
        raise ValueError("model.options.hidden_touch_queue must be exactly false (lever Q excluded by the leak rule)")
    return dict(options)


def depth_touch_channels(options: dict | None) -> int:
    """Touch-series channels of the depth module: v3's 10, plus the linear relative best-level bid and ask sizes when
    ``depth_linear_relative_minutes`` > 0 (contract v3.2)."""
    return len(TOUCH_CHANNELS) + (2 if (options or {}).get("depth_linear_relative_minutes", 0) else 0)


def build_model3(arm: str, backbone_factory, device: str, options: dict | None = None) -> ArmModel3:
    """``options`` None: contract v3 exactly (alpha 0, v2 token width). Contract v3.1: ``model.options``."""
    opts = check_model_options(options) if options is not None else {"alpha_init": 0.0, "token_linear_delta": False}
    from .dataset3 import TOKEN_DIM
    token_dim = TOKEN_DIM + (1 if opts["token_linear_delta"] else 0)
    encoder = None
    if arm in F_ARMS3:
        scalar = arm == "SCALAR"
        encoder = FlowEncoder3(backbone_factory(), use_ladder=not scalar, use_sizes=not scalar,
                               use_depth=arm in DEPTH_ARMS, defer_depth=True, token_dim=token_dim,
                               touch_channels=depth_touch_channels(opts), dropout=float(opts.get("dropout", 0.0)),
                               depth_width=float(opts.get("depth_width", 1.0)))
    model = ArmModel3(arm, encoder, alpha_init=float(opts["alpha_init"])).to(device)
    assert_only_flow_trainable(model)
    return model


__all__ = ["ArmModel3", "DepthNet", "FlowEncoder3", "Head3", "MODEL_OPTIONS", "MODEL_OPTIONS_V32", "depth_touch_channels", "lora_config", "LORA_RANKS", "DEPTH_WIDTHS", "build_model3", "check_model_options",
           "loss_terms3", "reverse_mse_rows", "WINDOW"]
