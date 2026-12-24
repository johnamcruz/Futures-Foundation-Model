"""Flow encoder F (new LoRA adapter on the frozen Mask backbone) and heads.

F never reads price: its inputs are the 64 flow-minute tokens (raw channels,
per-minute ladders centred on each minute's own vwap) and the hidden window's
order-free aggregate ladder. The temporal module is the Chronos-2 Small
encoder with the incumbent Mask adapter merged into frozen weights, plus a
**new** LoRA adapter ``flow`` (r8/alpha16 on self_attention q/k/v/o); the
tokens enter through ``inputs_embeds``, bypassing patching and instance norm.
The incumbent adapter file is only read; its tensors never receive a gradient.

Heads are temporary and discarded: ``y = g(Z, price) + tanh(alpha) f(Z, price, z_f)``
with alpha initialised to 0, predicting 13 r0 quantiles and the whitened dZ0.
"""
from __future__ import annotations



import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import ORACLE_DIM, PRICE_DIM, TOKEN_DIM
from .features import LADDER_BINS
from .normalize import SIZE_SLICE

QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
FLOW_LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
             "target_modules": ["self_attention.q", "self_attention.k",
                                "self_attention.v", "self_attention.o"]}
ADAPTER_NAME = "flow"
F_ARMS = ("FLOW", "SCALAR", "PROXY", "SHUF")
HEAD_ARMS = ("PRICE", "GEOM", "ORACLE")


def load_flow_backbone(parent, device, base_revision, base_snapshot, lora=None):
    """Mask-merged frozen Chronos-2 Small with a fresh trainable ``flow`` LoRA."""
    from peft import LoraConfig, get_peft_model
    from futures_foundation.finetune.classifiers.chronos2.ssl_stages import _load_trainable_adapter

    model, _ = _load_trainable_adapter(parent, "cpu", base_revision=base_revision,
                                       base_snapshot=base_snapshot)
    merged = model.merge_and_unload()
    for parameter in merged.parameters():
        parameter.requires_grad_(False)
    config = LoraConfig(**(lora or FLOW_LORA))
    peft_model = get_peft_model(merged, config, adapter_name=ADAPTER_NAME)
    for name, parameter in peft_model.named_parameters():
        parameter.requires_grad_(f"lora_" in name and f".{ADAPTER_NAME}" in name)
    peft_model.to(device)
    return peft_model


class LadderNet(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(3, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=2, dilation=2)
        self.attn = nn.Linear(channels, 1)
        self.out_dim = 3 * channels

    def forward(self, ladder):                     # [N, 3, BINS]
        h = F.gelu(self.conv2(F.gelu(self.conv1(ladder))))    # [N, C, BINS]
        weights = torch.softmax(self.attn(h.transpose(1, 2)).squeeze(-1), -1)
        attn = (h * weights[:, None, :]).sum(-1)
        return torch.cat([h.mean(-1), h.amax(-1), attn], -1)


class FlowEncoder(nn.Module):
    """F: flow tokens -> z_f (128). ``use_ladder``/``use_sizes`` False gives SCALAR."""

    def __init__(self, backbone, *, z_dim: int = 128, use_ladder: bool = True,
                 use_sizes: bool = True, d_model: int = 512):
        super().__init__()
        self.backbone = backbone
        self.use_ladder, self.use_sizes = use_ladder, use_sizes
        self.ladder_net = LadderNet()
        self.minute = nn.Sequential(
            nn.Linear(self.ladder_net.out_dim + TOKEN_DIM, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.types = nn.Embedding(3, d_model)        # context, hidden, aggregate
        self.proj = nn.Linear(2 * d_model, z_dim)
        self.z_dim = z_dim

    def encoder(self):
        return self.backbone.base_model.model.encoder

    def tokens(self, tok, lad):
        batch, minutes, _ = tok.shape
        if not self.use_sizes:
            tok = tok.clone()
            tok[..., SIZE_SLICE] = 0.0
        if self.use_ladder:
            lf = self.ladder_net(lad.reshape(-1, 3, LADDER_BINS)).reshape(batch, minutes + 1, -1)
        else:
            lf = tok.new_zeros(batch, minutes + 1, self.ladder_net.out_dim)
        agg_tok = tok.new_zeros(batch, 1, tok.shape[-1])
        x = torch.cat([lf, torch.cat([tok, agg_tok], 1)], -1)
        types = torch.zeros(minutes + 1, dtype=torch.long, device=tok.device)
        types[(tok[0, :, -2] > 0.5).nonzero().flatten()] = 1
        types[-1] = 2
        return self.minute(x) + self.types(types)[None]

    chunk = 256

    def forward(self, tok, lad):
        """Each sequence is its own singleton group, so chunking the encoder call is exact.

        Chronos-2 group attention scores are ``[T, heads, B, B]``; chunks keep B <= 256.
        """
        embeds = self.tokens(tok, lad)
        outs = []
        for lo in range(0, embeds.shape[0], self.chunk):
            part = embeds[lo:lo + self.chunk]
            out = self.encoder()(inputs_embeds=part,
                                 group_ids=torch.arange(part.shape[0], device=part.device))
            outs.append(out.last_hidden_state)
        h = torch.cat(outs, 0)
        return self.proj(torch.cat([h[:, -1], h.mean(1)], -1))

    def flow_state(self) -> dict:
        """Trainable artifact state: LoRA ``flow`` tensors plus the input modules."""
        from peft import get_peft_model_state_dict
        state = {f"lora.{k}": v.detach().cpu().clone()
                 for k, v in get_peft_model_state_dict(self.backbone, adapter_name=ADAPTER_NAME).items()}
        for name in ("ladder_net", "minute", "types", "proj"):
            for k, v in getattr(self, name).state_dict().items():
                state[f"{name}.{k}"] = v.detach().cpu().clone()
        return state

    def load_flow_state(self, state: dict) -> None:
        from peft import set_peft_model_state_dict
        lora = {k[5:]: v for k, v in state.items() if k.startswith("lora.")}
        result = set_peft_model_state_dict(self.backbone, lora, adapter_name=ADAPTER_NAME)
        if getattr(result, "unexpected_keys", None):
            raise RuntimeError(f"unexpected LoRA keys: {result.unexpected_keys}")
        for name in ("ladder_net", "minute", "types", "proj"):
            sub = {k[len(name) + 1:]: v for k, v in state.items() if k.startswith(name + ".")}
            getattr(self, name).load_state_dict(sub)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def mlp(inp: int, out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Linear(hidden, out))


def monotone_quantiles(raw):
    return torch.cat([raw[..., :1], raw[..., :1] + torch.cumsum(F.softplus(raw[..., 1:]), -1)], -1)


class Head(nn.Module):
    """g(Z, price[, oracle]) + tanh(alpha) f(Z, price, z_f) -> (quantiles, dz)."""

    def __init__(self, arm: str, *, z_dim: int = 128, zf_dim: int = 128, n_q: int = len(QUANTILES)):
        super().__init__()
        self.arm = arm
        g_in = z_dim + (0 if arm == "PRICE" else PRICE_DIM) + (ORACLE_DIM if arm == "ORACLE" else 0)
        self.out = n_q + z_dim
        self.n_q = n_q
        self.g = mlp(g_in, self.out)
        self.has_flow = arm in F_ARMS
        if self.has_flow:
            self.f = mlp(z_dim + PRICE_DIM + zf_dim, self.out)
            self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, z0, price, zf=None, oracle=None):
        parts = [z0] if self.arm == "PRICE" else [z0, price]
        if self.arm == "ORACLE":
            parts.append(oracle)
        y = self.g(torch.cat(parts, -1))
        if self.has_flow:
            y = y + torch.tanh(self.alpha) * self.f(torch.cat([z0, price, zf], -1))
        return monotone_quantiles(y[..., :self.n_q]), y[..., self.n_q:]


def pinball(pred, target, quantiles=QUANTILES):
    q = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    diff = target[..., None] - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean(-1)      # per-row


def vicreg(z, std_target: float = 1.0):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(std_target - std).mean()
    cov = (z.T @ z) / max(len(z) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss, off.pow(2).sum() / z.shape[1]


class ArmModel(nn.Module):
    """One arm: optional F plus its head."""

    def __init__(self, arm: str, encoder: FlowEncoder | None):
        super().__init__()
        self.arm = arm
        self.encoder = encoder
        self.head = Head(arm, zf_dim=encoder.z_dim if encoder is not None else 128)

    def forward(self, batch):
        zf = self.encoder(batch["tok"], batch["lad"]) if self.encoder is not None else None
        q, dz = self.head(batch["z0"], batch["price"], zf, batch.get("oracle"))
        return q, dz, zf


def loss_terms(q, dz_pred, zf, batch, weights: dict) -> dict:
    terms = {"pinball": pinball(q, batch["r0"]).mean(),
             "dz": F.mse_loss(dz_pred, batch["dz"])}
    total = weights["pinball"] * terms["pinball"] + weights["dz"] * terms["dz"]
    if zf is not None:
        var_loss, cov_loss = vicreg(zf, weights.get("vicreg_std_target", 1.0))
        terms["vicreg_var"], terms["vicreg_cov"] = var_loss, cov_loss
        total = total + weights["vicreg_var"] * var_loss + weights["vicreg_cov"] * cov_loss
    terms["total"] = total
    return terms


def count_parameters(module) -> dict:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return {"trainable": trainable, "total": total}


def assert_only_flow_trainable(model: nn.Module) -> None:
    """Retention: nothing of the incumbent backbone may train."""
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "backbone" in name and not ("lora_" in name and f".{ADAPTER_NAME}" in name):
            raise RuntimeError(f"non-flow backbone parameter is trainable: {name}")


