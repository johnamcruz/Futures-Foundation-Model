"""Contract v3 model (torch; CHRONOS_TORCH_TESTS=1): depth path, per-row types, the two views.

A small stand-in backbone keeps these fast; the end-to-end test uses the real Chronos encoder.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth

pytestmark = pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1")


def _backbone():
    import torch.nn as nn

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(512, 512)
            for p in self.parameters():
                p.requires_grad_(False)

        def forward(self, inputs_embeds, group_ids):
            return SimpleNamespace(last_hidden_state=self.lin(inputs_embeds).tanh())

    return SimpleNamespace(base_model=SimpleNamespace(model=SimpleNamespace(encoder=Enc())), eval=lambda: None)


@pytest.fixture(scope="module")
def setup():
    corpus = make_corpus()
    builder, _ = make_builder3(corpus, make_depth(corpus))
    builder.tab.zw = np.concatenate([builder.tab.zw, np.zeros(builder.tab.zw.shape[:2] + (120,), np.float32)], -1)
    return builder


def _model(arm, seed=0):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import model3
    torch.manual_seed(seed)
    scalar = arm == "SCALAR"
    enc = model3.FlowEncoder3(_backbone(), use_ladder=not scalar, use_sizes=not scalar,
                              use_depth=arm in ("FLOWD", "DEPTH_SHUF", "SHUF"), defer_depth=True)
    return model3.ArmModel3(arm, enc).eval()


def _tensors(batch):
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in batch.items()}


def test_flow_is_flowd_with_the_depth_module_removed(setup):
    import torch
    flowd, flow = _model("FLOWD"), _model("FLOW")
    shared = {k: v for k, v in flowd.state_dict().items() if "depth_net" not in k}
    assert set(shared) == set(flow.state_dict()) and not any("depth_net" in k for k in flow.state_dict())
    for k, v in flow.state_dict().items():
        assert torch.equal(v, shared[k]), k                       # same seed -> same shared init
    b = _tensors(setup.batch("test", np.arange(6), "FLOWD", spans=np.asarray([1, 2, 3, 5, 1, 1])))
    with torch.no_grad():
        z_flow = flow.encoder(*[b[k] for k in ("tok", "lad", "types")])
        z_flowd = flowd.encoder(*[b[k] for k in ("tok", "lad", "types", "dbin", "drel", "dtouch")])
        assert not torch.allclose(z_flow, z_flowd)
        last = flowd.encoder.depth_net.out[-1]
        last.weight.zero_(), last.bias.zero_()
        z_off = flowd.encoder(*[b[k] for k in ("tok", "lad", "types", "dbin", "drel", "dtouch")])
    assert torch.allclose(z_flow, z_off, atol=1e-6)


def test_depth_reaches_flowd_only_through_the_depth_inputs(setup):
    import torch
    model = _model("FLOWD")
    b = _tensors(setup.batch("test", np.arange(4), "FLOWD"))
    with torch.no_grad():
        z0 = model(b)[2]
        b2 = dict(b, dbin=b["dbin"] + 1.0)
        assert not torch.allclose(model(b2)[2], z0)


def test_types_are_read_per_row(setup):
    import torch
    model = _model("FLOW")
    b = _tensors(setup.batch("test", np.arange(2), "FLOW", spans=np.asarray([1, 5])))
    with torch.no_grad():
        emb = model.encoder.tokens(b["tok"], b["lad"], b["types"])
        swapped = b["types"].clone()
        swapped[:, 59:64] = 0
        emb2 = model.encoder.tokens(b["tok"], b["lad"], swapped)
    # row 0 (span 1) differs only at minute 63, row 1 (span 5) at minutes 59..63
    diff = (emb - emb2).abs().sum(-1) > 0
    assert diff[0].nonzero().flatten().tolist() == [63]
    assert diff[1].nonzero().flatten().tolist() == [59, 60, 61, 62, 63]


def test_forward_outputs_ignore_the_reverse_only_fields(setup):
    import torch
    model = _model("FLOWD")
    b = _tensors(setup.batch("test", np.arange(5), "FLOWD", spans=np.asarray([1, 2, 3, 5, 1])))
    with torch.no_grad():
        q, dz, zf, rev = model.both(b)
        b2 = dict(b, zt=b["zt"] + 3.0, path=b["path"] * 5 + 1, rev_y=b["rev_y"] * 0,
                  **{k: torch.zeros_like(b[k]) if b[k].dtype.is_floating_point else b[k] * 0 for k in
                     ("tok_r", "lad_r", "dbin_r", "drel_r", "dtouch_r", "types_r")})
        q2, dz2, zf2, rev2 = model.both(b2)
        q3, dz3, zf3 = model(b)
    assert torch.equal(q, q2) and torch.equal(dz, dz2) and torch.equal(zf, zf2)
    assert torch.allclose(q, q3, atol=1e-6) and torch.allclose(zf, zf3, atol=1e-6)
    assert not torch.allclose(rev, rev2)


def test_loss_has_both_objectives_and_head_arms_have_no_reverse(setup):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import StageA3Family
    weights = {"pinball": 1.0, "dz": 0.5, "reverse": 1.0, "vicreg_var": 0.1, "vicreg_cov": 0.01}
    b = _tensors(setup.batch("test", np.arange(8), "FLOWD"))
    terms = StageA3Family.terms(_model("FLOWD"), b, weights, train=True)
    assert {"pinball", "dz", "reverse", "vicreg_var", "total"} <= set(terms)
    expected = (terms["pinball"] + 0.5 * terms["dz"] + terms["reverse"] + 0.1 * terms["vicreg_var"]
                + 0.01 * terms["vicreg_cov"])
    assert torch.allclose(terms["total"], expected)
    from futures_foundation.finetune.classifiers.chronos2.flow_cause import model3
    geom = model3.ArmModel3("GEOM", None)
    gb = _tensors(setup.batch("test", np.arange(8), "GEOM"))
    assert "reverse" not in StageA3Family.terms(geom, gb, weights, train=True)
    assert not hasattr(geom.head, "rev")


def test_span_draw_is_seeded_and_follows_the_contract():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.train3 import draw_spans
    w = {"1": 0.55, "2": 0.15, "3": 0.15, "5": 0.15}
    a = draw_spans(20000, seed=1, epoch=2, step=3, weights=w)
    assert np.array_equal(a, draw_spans(20000, seed=1, epoch=2, step=3, weights=w))
    assert not np.array_equal(a, draw_spans(20000, seed=1, epoch=2, step=4, weights=w))
    assert abs((a == 1).mean() - 0.55) < 0.02 and set(np.unique(a)) == {1, 2, 3, 5}
    with pytest.raises(ValueError):
        draw_spans(10, seed=0, epoch=0, step=0, weights={"1": 0.5, "4": 0.5})
