"""Model, LoRA retention and determinism tests (need the pinned Chronos-2 base snapshot).

Torch tests are gated by CHRONOS_TORCH_TESTS=1 and import torch in the body
(see tests/conftest.py).
"""
from __future__ import annotations

import os
from pathlib import Path
import json

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("CHRONOS_TORCH_TESTS") != "1",
    reason="set CHRONOS_TORCH_TESTS=1 to run torch tests")

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "checkpoints/chronos2_mask_full"
REV = "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a"
SNAP = Path(os.environ.get("FFM_FLOW_BASE_SNAPSHOT", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
                           / f"hub/models--autogluon--chronos-2-small/snapshots/{REV}"))
needs_base = pytest.mark.skipif(not (SNAP / "model.safetensors").is_file(), reason="pinned base snapshot not available")


@pytest.fixture(scope="module")
def flow_model():
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import model as M
    torch.manual_seed(0)
    backbone = M.load_flow_backbone(PARENT, "cpu", REV, SNAP)
    return M, M.ArmModel("FLOW", M.FlowEncoder(backbone))


def _batch(B=4, seed=0):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import fixture_tokens
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset import PRICE_DIM
    tok, lad = fixture_tokens(seed)
    g = torch.Generator().manual_seed(seed)
    return {"tok": torch.from_numpy(tok[:B]), "lad": torch.from_numpy(lad[:B]),
            "z0": torch.randn(B, 128, generator=g), "price": torch.randn(B, PRICE_DIM, generator=g),
            "r0": torch.randn(B, generator=g), "dz": torch.randn(B, 128, generator=g)}


@needs_base
def test_only_new_flow_adapter_and_input_modules_train(flow_model):
    M, model = flow_model
    M.assert_only_flow_trainable(model)
    names = [n for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    assert names and all("lora_" in n and ".flow." in n for n in names)


@needs_base
def test_incumbent_weights_unchanged_by_a_step(flow_model):
    import torch
    M, model = flow_model
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model.head.alpha.data.fill_(0.5)
    q, dz, zf = model(_batch())
    loss = M.loss_terms(q, dz, zf, _batch(), {"pinball": 1, "dz": 0.5, "vicreg_var": 0.1, "vicreg_cov": 0.01})["total"]
    loss.backward()
    opt.step()
    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    model.head.alpha.data.fill_(0.0)


@needs_base
def test_alpha_zero_reproduces_price_twin(flow_model):
    import torch
    M, model = flow_model
    model.eval()
    b = _batch()
    with torch.no_grad():
        q, dz, _ = model(b)
        y = model.head.g(torch.cat([b["z0"], b["price"]], -1))
        twin_q = M.monotone_quantiles(y[:, :13])
    assert torch.allclose(q, twin_q) and torch.allclose(dz, y[:, 13:])


@needs_base
def test_flow_artifact_contains_only_new_adapter(flow_model):
    M, model = flow_model
    state = model.encoder.flow_state()
    lora = [k for k in state if k.startswith("lora.")]
    assert lora and all("lora_" in k for k in lora)
    assert not any("output_patch_embedding" in k for k in lora)


@needs_base
def test_zf_fixture_is_deterministic(flow_model):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import zf_fixture_hash
    M, model = flow_model
    assert zf_fixture_hash(model.encoder)["sha256"] == zf_fixture_hash(model.encoder)["sha256"]


@needs_base
def test_retention_adapter_hash_and_cpu_fixture():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import price_cache as pc
    reference = json.loads((ROOT / "configs/flow_cause/retention_reference.json").read_text())
    out = pc.retention_check(PARENT, REV, SNAP, reference, tol=1e-5)
    assert out["adapter_sha256"].startswith("a5d31166")
    assert out["ok"], out


def test_encoder_input_is_flow_only():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import FlowEncoder
    import inspect
    assert list(inspect.signature(FlowEncoder.forward).parameters) == ["self", "tok", "lad"]


def test_lin_is_deterministic():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.lin import fit_lin
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(500, 6)), rng.normal(size=500)
    y = x @ rng.normal(size=6) + rng.normal(0, 0.1, 500)
    a, b = fit_lin(x, y, max_epochs=400, batch=128), fit_lin(x, y, max_epochs=400, batch=128)
    assert np.array_equal(a["weight"], b["weight"])
    assert a["converged"]
    assert a["heldout_pinball"] < 0.1                   # reaches the plateau of a linear target
