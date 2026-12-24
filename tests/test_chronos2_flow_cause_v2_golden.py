"""v2 path unchanged by the v3 (depth) branch: batch hashes captured from 3e6ddbd before any edit.

The hashes were computed with the untouched v2 code on the synthetic corpus; a v3 change that
alters any v2 batch (FLOW, SCALAR, SHUF, PROXY, LIN, stage C FLOW-history) fails here.
"""
from __future__ import annotations

import hashlib

import numpy as np

from flow_cause_synthetic import make_builder, make_builder_c, make_corpus

GOLDEN = {
    "A/test/FLOW": "c746939c26fa9757f775e931557858d35b731f4857bec91a1af5cfc80cbb45bb",
    "A/test/GEOM": "dbe0deb6ab88d99dd0534bed8a927425aef8caa5fa09da6a067e67092e1ccdd3",
    "A/test/LIN": "5846fda04d9c89d822e0a7330dddfd2bf44e67bca4c26acb0cb8f8cec05ee201",
    "A/test/ORACLE": "ad42e47c14ece605ba49bbe1a4460e81d310c529e71f4b6e7f469f30c9313167",
    "A/test/PROXY": "407081e46cdff8bacb92a19f18be6577beac9995a859fb84abf8c03f021c150b",
    "A/test/SCALAR": "c746939c26fa9757f775e931557858d35b731f4857bec91a1af5cfc80cbb45bb",
    "A/test/SHUF": "ba73ded335c77dc10dd810e1408835ef3c0062e4454c7ccb8b32a48778ab0a5f",
    "A/train/FLOW": "80b630edf01e74ab8de9bbc791f73b99569be8fe4b7b8c9ba1782cd643a76c2c",
    "A/train/GEOM": "b26315321731a365ddbc07f11b2cbd58f3aebd18f1559ba56e4eb88eec85c708",
    "A/train/LIN": "b522ce4eaafa12f920333f992cb14795293d6a998847b57d0f96c05138181bc0",
    "A/train/ORACLE": "5d00dd8efcb313a83d763f482b031707b8af4b7e2b3f43bcfc27f6f82c3e2cb7",
    "A/train/PROXY": "5a0450e9b1bfbdbdc63b01ecc34fd0d301911a5265f853ec64f540eaa689f9cb",
    "A/train/SCALAR": "80b630edf01e74ab8de9bbc791f73b99569be8fe4b7b8c9ba1782cd643a76c2c",
    "A/train/SHUF": "ca1c7f832528e232037dbfcc562696f4c4197a5cd71924f1fa33f103bc04ad90",
    "C/train/FLOW-history": "56c0877b831a6d1a8ef135d45b8aa365f95b3c831bfeb1aa66c32897b0b99497",
    "C/train/LIN-history": "432f269728958222ed8e751b807c65019dcee147f937ec21e9b87bd0e2f2420f",
    "C/train/SCALAR-history": "56c0877b831a6d1a8ef135d45b8aa365f95b3c831bfeb1aa66c32897b0b99497"
}


def _digest(batch: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(batch):
        arr = np.ascontiguousarray(batch[key])
        h.update(key.encode()); h.update(str(arr.dtype).encode()); h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def v2_digests() -> dict:
    corpus = make_corpus()
    builder, _ = make_builder(corpus)
    out = {}
    for block in ("train", "test"):
        idx = np.arange(min(32, len(builder.tab.rows[block]["s"])))
        for arm in ("FLOW", "SCALAR", "SHUF", "PROXY", "LIN", "ORACLE", "GEOM"):
            out[f"A/{block}/{arm}"] = _digest(builder.batch(block, idx, arm))
    bc = make_builder_c(corpus)[0]
    idx = np.arange(min(16, len(bc.tab.rows["train"]["s"])))
    for arm in ("FLOW-history", "SCALAR-history", "LIN-history"):
        out[f"C/train/{arm}"] = _digest(bc.batch("train", idx, arm))
    return out


def test_v2_batches_unchanged():
    assert GOLDEN, "golden not captured"
    assert v2_digests() == GOLDEN
