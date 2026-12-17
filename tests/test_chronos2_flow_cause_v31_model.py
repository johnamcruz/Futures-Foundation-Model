"""Contract v3.1 model options (torch; CHRONOS_TORCH_TESTS=1): alpha init and the delta-channel token width."""
from __future__ import annotations

import os

import numpy as np
import pytest

from flow_cause_synthetic import make_builder3, make_corpus, make_depth
from test_chronos2_flow_cause_v3_model import _backbone, _tensors

pytestmark = pytest.mark.skipif(os.environ.get("CHRONOS_TORCH_TESTS") != "1", reason="set CHRONOS_TORCH_TESTS=1")
ON = {"alpha_init": 1.0, "token_linear_delta": True}


@pytest.fixture(scope="module")
def builders():
    corpus = make_corpus()
    depth = make_depth(corpus)
    out = {}
    for name, opts in (("v3", None), ("v31", ON)):
        b, _ = make_builder3(corpus, depth, options=opts)
        b.tab.zw = np.concatenate([b.tab.zw, np.zeros(b.tab.zw.shape[:2] + (120,), np.float32)], -1)
        out[name] = b
    return out


def _build(arm, options):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model3 import build_model3
    torch.manual_seed(0)
    return build_model3(arm, _backbone, "cpu", options).eval()


def test_v3_default_is_alpha_zero_and_the_v2_token_width():
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset3 import TOKEN_DIM
    m = _build("FLOWD", None)
    assert float(m.head.alpha) == 0.0 and m.encoder.token_dim == TOKEN_DIM
    assert m.encoder.minute[0].in_features == m.encoder.ladder_net.out_dim + TOKEN_DIM


@pytest.mark.parametrize("arm", ["FLOWD", "FLOW", "SCALAR", "DEPTH_SHUF", "SHUF"])
def test_v31_options_reach_every_flow_arm(builders, arm):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset3 import TOKEN_DIM
    m = _build(arm, ON)
    assert float(m.head.alpha) == 1.0 and m.encoder.token_dim == TOKEN_DIM + 1
    b = builders["v31"]
    batch = _tensors(b.batch("test", np.arange(4), arm, spans=2))
    with torch.no_grad():
        q, dz, zf, rev = m.both(batch)
    assert torch.isfinite(q).all() and zf.shape == (4, 128) and rev.shape[-1] == 10


def test_the_delta_channel_reaches_z_f_and_alpha_scales_the_flow_path(builders):
    import torch
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.dataset3 import TOKEN_DIM
    m = _build("FLOWD", ON)
    batch = _tensors(builders["v31"].batch("test", np.arange(4), "FLOWD", spans=1))
    with torch.no_grad():
        z0 = m.encoder(batch["tok"], batch["lad"], batch["types"], batch["dbin"], batch["drel"], batch["dtouch"])
        tok = batch["tok"].clone()
        tok[..., TOKEN_DIM - 2] += 3.0
        z1 = m.encoder(tok, batch["lad"], batch["types"], batch["dbin"], batch["drel"], batch["dtouch"])
        assert not torch.allclose(z0, z1)
        g = m.head.g(torch.cat([batch["z0"], batch["price"]], -1))
        f = m.head.f(torch.cat([batch["z0"], batch["price"], z0], -1))
        q, _ = m.head(batch["z0"], batch["price"], z0)
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.model import monotone_quantiles
    want = monotone_quantiles((g + torch.tanh(torch.tensor(1.0)) * f)[..., :13])
    torch.testing.assert_close(q, want)


def test_v31_zf_fixture_hash_runs_at_the_wider_token(builders):
    from futures_foundation.finetune.classifiers.chronos2.flow_cause.checks import zf_fixture_hash
    assert len(zf_fixture_hash(_build("FLOWD", ON).encoder)["sha256"]) == 64
