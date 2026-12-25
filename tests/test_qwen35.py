import os
from dataclasses import replace

import numpy as np
import pytest

from reference.numpy_qwen35 import Reference
from serving.hybrid_cache import HybridCache
from serving.qwen35_weights import (
    ROOT,
    Qwen35Config,
    pack4,
    shapes,
    unpack4,
    unpack_bf16,
)

C = Qwen35Config(
    n_layer=4, d_model=128, d_mlp=256, vocab=512, n_head=4, n_kv=1, linear_k=1, linear_v=2
)


class FixtureWeights:
    def __init__(self, fmt="q4"):
        self.cfg = C
        self.arrays, self.entries = {}, {}
        r = np.random.default_rng(10714)
        for name, sh in shapes(C).items():
            x = r.standard_normal(sh, dtype="f") * (0.02 if len(sh) == 2 else 0.1)
            if name.endswith("conv1d.weight"):
                x *= 5
            if name.endswith("linear_attn.norm.weight"):
                x += 1
            kind = fmt if len(sh) == 2 and sh[0] > 32 else "f32"
            if kind == "q4":
                x = pack4(x)
            elif kind == "bf16":
                x = (x.view("u4") >> 16).astype("u2")
            self.arrays[name] = x
            self.entries[name] = dict(format=kind, shape=sh, bytes=x.nbytes)

    def raw(self, key):
        return self.arrays[key]

    def array(self, key, rows=slice(None)):
        return {"q4": unpack4, "f32": np.asarray, "bf16": unpack_bf16}[self.entries[key]["format"]](
            self.raw(key)[rows]
        )


def test_manifest_and_formats():
    c = Qwen35Config()
    assert len(shapes(c)) == 426 and c.n_full == 8
    assert c.state_bytes == 52690944 and c.kv_bytes_per_token == 65536
    assert unpack_bf16([0x3F80, 0x4000, 0xBF80]).tolist() == [1, 2, -1]
    x = np.vstack((np.ones(32), np.arange(-16, 16))).astype("f")
    np.testing.assert_allclose(unpack4(pack4(x)), x, atol=1.05)


@pytest.mark.skipif(not (ROOT / "manifest.json").exists(), reason="requires local weights")
def test_bad_manifest(tmp_path):
    import json
    import shutil

    from serving.qwen35_weights import LocalWeights

    shutil.copyfile(ROOT / "config.json", tmp_path / "config.json")
    for error in ("missing", "transpose", "dtype"):
        doc = json.loads((ROOT / "manifest.json").read_text())
        k = "embed_tokens.weight"
        if error == "missing":
            doc["entries"].pop(k)
        elif error == "transpose":
            doc["entries"][k]["shape"].reverse()
        else:
            doc["entries"][k]["format"] = "f32"
        (tmp_path / "manifest.json").write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            LocalWeights(tmp_path)


def test_alloc_and_rollback(monkeypatch):
    c = HybridCache(None, Qwen35Config(), slots=4)
    assert c.pages == 87
    c.reserve(1, 16)
    c.reserve(2, 18)
    c.reserve(1, 1)
    assert c.table(1) == [0, 3]
    before = c.usage()

    def fail(slot):
        raise RuntimeError("injected")

    monkeypatch.setattr(c, "_clear_slot", fail)
    with pytest.raises(RuntimeError):
        c.reserve(3, 10)
    assert before == c.usage()
    c.free(1)
    c.free(2)
    assert c.usage()["free_slots"] == 4 and c.block.num_free() == 87
    c = HybridCache(None, Qwen35Config(), slots=8, budget_mib=1152, limit=8320)
    assert c.pages == 750
    c = HybridCache(None, Qwen35Config(), slots=8, budget_mib=1152, limit=8320, layout="tiered")
    for rid, n in enumerate([192, 2000, 8320]):
        c.reserve(rid, n)
    assert [len(c.table(i)) for i in range(3)] == [12, 136, 520]
    for i in (1, 0, 2):
        c.free(i)
    assert c.free_slabs == [(0, 750)]


@pytest.mark.skipif(not (ROOT / "tokenizer.json").exists(), reason="requires local tokenizer")
def test_chat():
    from serving.qwen35_tokenizer import QwenTokenizer

    t = QwenTokenizer()
    assert (
        t.decode(t.chat("哈囉\nhello"))
        == "<|im_start|>user\n哈囉\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    with pytest.raises(ValueError):
        t.chat([dict(role="user", content=[dict(type="image")])])


@pytest.fixture(scope="module")
def gpu():
    if os.getenv("QWEN_CUDA") != "1":
        pytest.skip("set QWEN_CUDA=1 for native GPU tests")
    from serving.cuda_driver import Device

    return Device()


@pytest.mark.parametrize("fmt", ["q4", "bf16"])
def test_definition_and_batch(gpu, fmt):
    from serving.qwen35 import Qwen35

    w = FixtureWeights(fmt)
    model = Qwen35(w, device=gpu, batch=3, chunk=16)
    ref = Reference(w)
    toks = list(range(33))
    gold = []
    expected = ref.forward(toks, lambda i, x: gold.append(x))
    np.testing.assert_allclose(Reference(w, "gather").forward(toks), expected, atol=1e-4, rtol=1e-4)
    c = HybridCache(gpu, C, limit=64, page=16, slots=3, budget_mib=4)
    for rid, n in enumerate([3, 16, 5]):
        c.reserve(rid, n)
        model.prefill(c, rid, toks[:n], "state")
    c.reserve(0, 30)
    assert c.table(0) == [0, 3, 4]
    model.prefill(c, 0, toks[3:16], "state")
    for rid in (1, 2):
        c.reserve(rid, 2)
    got = model.decode(c, [0, 1, 2], [16, 16, 5], [16, 16, 5])
    np.testing.assert_allclose(got[0], got[1], rtol=1e-4, atol=1e-4)
    c.free(1)
    c.reserve(3, 2)
    np.testing.assert_allclose(model.prefill(c, 3, [33]), ref.forward([33]), atol=1e-4, rtol=1e-4)
    got = model.decode(c, [2, 0], [6, 17], [6, 17])
    np.testing.assert_allclose(got[0], ref.forward(toks[:7]), atol=1e-4, rtol=1e-4)
    layers = []
    out = model.prefill(c, 0, toks[18:], trace=lambda i, x: layers.append(x))
    for a, b in zip(layers, gold, strict=True):
        np.testing.assert_allclose(a, b[18:], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out, expected, atol=1e-4, rtol=1e-4)
    assert model.forward_full(toks, "ids") == int(expected.argmax())
    if fmt == "q4":
        model.ops.tiled = True
        for n in [2, 3, 4, 5, 8, 16, 33]:
            tile = model.forward_full(toks[:n])
            model.ops.tiled = False
            np.testing.assert_array_equal(tile, model.forward_full(toks[:n]))
            model.ops.tiled = True
    assert model.ops.dispatch["replay"] and model.ops.dispatch["gqa1"]
    c.close()
    with pytest.raises(ValueError):
        Qwen35(replace_config(w), device=gpu)


def replace_config(w):
    w.cfg = replace(C, head_dim=64)
    return w


def test_boundaries(gpu):
    from serving.qwen35 import Qwen35

    w = FixtureWeights()
    model = Qwen35(w, device=gpu, batch=1, chunk=129)
    seq = list(range(129))
    gold = Reference(w).forward(seq, all_rows=True)
    for kv in ("fp32", "bf16"):
        c = HybridCache(gpu, C, limit=129, page=16, slots=1, budget_mib=4, kv=kv)
        c.reserve(1, 129)
        for n in range(1, 130):
            val = model.decode(c, [1], [seq[n - 1]], [n - 1])[0]
            if n in (1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 127, 128, 129):
                if kv == "fp32":
                    np.testing.assert_allclose(val, gold[n - 1], atol=1e-4, rtol=1e-4)
                c.free(1)
                c.reserve(1, 129)
                tmp = model.prefill(c, 1, seq[:n])
                np.testing.assert_allclose(tmp, val, atol=1.0e-4, rtol=1.0e-4)
        model.unbind()
        c.close()


def test_native_argmax(gpu):
    x = np.zeros((3, 1024), dtype="f")
    x[0, [13, 256, 811]] = 5
    x[1, 4] = np.nan
    x[2, 0] = np.inf
    data = gpu.upload(x)
    result = gpu.alloc(12)
    gpu.launch("top1", 3, 256, data, 1024, result)
    assert result.read((3,), np.int32).tolist() == [13, -1, -1]


@pytest.mark.parametrize("kv", ["fp32", "bf16"])
def test_split_gqa(gpu, kv):
    from serving.qwen35 import Qwen35

    w = FixtureWeights()
    model = Qwen35(w, device=gpu, chunk=64, batch=3)
    model.ops.tiled = True
    c = HybridCache(gpu, C, limit=64, slots=3, budget_mib=4, kv=kv)

    def trial(parts):
        model.ops.set_split(parts)
        for i, n in enumerate((1, 17, 63)):
            c.reserve(i, n + 1)
            model.prefill(c, i, list(range(n)), "state")
        result = model.decode(c, [2, 0, 1], [2, 0, 1], [63, 1, 17])
        for rid in (2, 0, 1):
            c.free(rid)
        return result

    serial = trial(1)
    for parts in (4, 8, 16, 32, 64):
        np.testing.assert_allclose(trial(parts), serial, atol=1.0e-4, rtol=1.0e-4)
        assert model.ops.dispatch["split" + str(parts)] > 0
    model.unbind()
    c.close()


def test_graph_switch_at_split_limit(gpu, monkeypatch):
    import serving.qwen35 as backend

    monkeypatch.setattr(backend, "SPLIT_LIMIT", 16)
    model = backend.Qwen35(FixtureWeights(), device=gpu, chunk=32, batch=1)
    model.ops.set_split(32)
    c = HybridCache(gpu, C, limit=32, slots=1, budget_mib=4)
    c.reserve(0, 20)
    model.prefill(c, 0, list(range(15)), "state")
    model.decode(c, [0], [15], [15])
    assert model.ops.active_split == 32
    model.decode(c, [0], [16], [16])
    assert model.ops.active_split == 1 and model.ops.dispatch["long_serial_batches"] == 1
    c.free(0)
    c.reserve(1, 1)
    model.decode(c, [1], [0], [0])
    assert model.ops.active_split == 32 and len(model._graphs) == 2
    model.unbind()
    c.close()
