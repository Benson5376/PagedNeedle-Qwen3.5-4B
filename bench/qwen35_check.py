"""E0 differential checks. Run from repo root with python -m bench.qwen35_check."""

import argparse
import hashlib
import math
import time

import numpy as np

from bench.qwen35_common import QwenTokenizer, add_runtime, initialize, write
from reference.numpy_qwen35 import Reference
from serving.hybrid_cache import HybridCache


def diff(a, b):
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise FloatingPointError("invalid numeric result")
    err = np.abs(a - b)
    return dict(
        max_abs=float(err.max()),
        rel_l2=float(np.linalg.norm(err) / max(np.linalg.norm(b), 1.0e-12)),
        atol_rtol_1e4=bool(np.allclose(a, b, atol=1e-4, rtol=1e-4)),
    )


def pair(a, b, target):
    def nll(x):
        return float(np.log(np.exp(x - x.max()).sum(dtype="d")) + x.max() - x[target])

    top = np.partition(b, -2)[-2:]
    return dict(
        **diff(a, b),
        candidate=int(a.argmax()),
        reference=int(b.argmax()),
        gap=float(top.max() - top.min()),
        delta_nll=nll(a) - nll(b),
        target=int(target),
    )


def snapshot(cache, rid):
    """Hash only valid rows in logical order, with no dependence on page IDs."""
    slot = cache.assigned[rid]

    def digest(buf, offset, count):
        return hashlib.sha256(buf.read(count, np.uint8, offset)).hexdigest()

    result = dict(
        state=digest(cache.states, slot * cache.matrix_bytes, cache.matrix_bytes),
        history=digest(cache.history, slot * cache.conv_bytes, cache.conv_bytes),
    )
    row_bytes = cache.kv_bytes // (2 * cache.cfg.n_full)
    for name, buf in (("keys", cache.keys), ("values", cache.values)):
        h = hashlib.sha256()
        for layer in range(cache.cfg.n_full):
            left = cache.length[rid]
            for page in cache.table(rid):
                if left <= 0:
                    break
                offset = layer * cache.layer_bytes + page * cache.page * row_bytes
                n = min(left, cache.page)
                h.update(buf.read(n * row_bytes, np.uint8, offset))
                left -= n
            assert left == 0
        result[name] = h.hexdigest()
    return result


def inspect_layers(model, ref):
    d, c, op = model.device, model.cfg, model.ops
    cache = HybridCache(d, c, slots=1, budget_mib=60, limit=32)
    model.bind(cache)
    rng = np.random.default_rng(714)
    stats = {}
    try:
        for i in (0, 3, 30, 31):
            x = rng.normal(0, 0.08, size=(5, c.d_model)).astype("f")
            cache.reserve(0, len(x))
            model.meta.put(cache.metadata([0], [[1] * len(x)]))
            op.x.put(x)
            op.layer(i, cache, model.meta, 1, len(x))
            gpu = op.x.read(x.shape)
            middle = {}
            cpu = ref.layer(i, x, middle)
            result = {
                "out": diff(gpu, cpu),
                "attention": diff(op.y.read(middle["y"].shape), middle["y"]),
            }
            if not c.full(i):
                j = i - i // c.interval
                state = cache.states.read(
                    (c.linear_v, 128, 128), offset=j * cache.matrix_bytes // cache.layers
                )
                hist = cache.history.read(
                    (3, c.conv_dim), offset=j * cache.conv_bytes // cache.layers
                )
                result["state"] = diff(state.transpose(0, 2, 1), middle["state"])
                result["conv"] = diff(hist, middle["history"])
            else:
                j = i // c.interval
                # One request, with its first block allocated at physical page zero.
                start = j * cache.layer_bytes + cache.table(0)[0] * cache.page * c.n_kv * 256 * 4
                for name, buf in (("k", cache.keys), ("v", cache.values)):
                    result[name] = diff(buf.read(middle[name].shape, offset=start), middle[name])
            stats[str(i)] = result
            cache.free(0)
            print("layer", i, result["out"], flush=True)
    finally:
        model.unbind()
        cache.close()
    return stats


TEXT = [
    "The capital of France is Paris. The capital of Japan is Tokyo.",
    "繁體中文測試。台灣最高的山是玉山，海拔超過三千公尺。",
    "def square(n):\n    return n * n\nprint(square(12))",
    'Return JSON only. {"model":"Qwen","version":3,"valid":true}',
    "2 + 3 equals five. Three times seven equals twenty-one.",
    "A slow brown fox jumped over the sleeping dog and ran into the forest.",
    "請將這段話翻譯成英文。今天的天氣很好，適合出去散步。",
    "An array of length ten has indices zero through nine in Python.",
]


def forced(model, tokenizer, steps, n):
    cache = [
        HybridCache(
            model.device, model.cfg, kv=kv, limit=steps + 16, slots=1, budget_mib=60 + steps // 16
        )
        for kv in ("fp32", "bf16")
    ]
    all_stats = []
    try:
        for i in range(n):
            seq = tokenizer.encode((TEXT[i % len(TEXT)] + "\n") * (steps + 8))[: steps + 8]
            logits = []
            for c in cache:
                c.reserve(0, len(seq))
                cols = [model.prefill(c, 0, seq[:8])]
                for j in range(8, 8 + steps - 1):
                    cols.append(model.decode(c, [0], [seq[j]], [j])[0])
                logits.append(cols)
                c.free(0)
            row = [
                dict(example=i, position=j + 7, **pair(x, y, seq[j + 8]))
                for j, (x, y) in enumerate(zip(logits[1], logits[0], strict=True))
            ]
            all_stats.extend(row)
            print("teacher forcing", i + 1, steps, flush=True)
    finally:
        model.unbind()
        for c in cache:
            c.close()
    match = sum(r["candidate"] == r["reference"] for r in all_stats) / len(all_stats)
    delta = float(np.mean([r["delta_nll"] for r in all_stats]))
    return dict(
        top1=match, mean_delta_nll=delta, passed=match >= 0.99 and delta <= 0.02, rows=all_stats
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime(p)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--examples", type=int, default=8)
    p.add_argument("--skip-numpy", action="store_true")
    p.add_argument("--long", type=int, nargs="*", default=[])
    a = p.parse_args()
    path, model = initialize(a, 4)
    # Prove layout equivalence separately from split softmax reduction order.
    model.ops.set_split(1)
    tok = QwenTokenizer(a.weights)
    w = model.weights
    quant = [v for v in w.entries.values() if v["format"] == "q4"]
    err = (
        math.sqrt(
            sum(v["sample_error_sq"] for v in quant) / sum(v["sample_norm_sq"] for v in quant)
        )
        if quant
        else 0.0
    )
    info = dict(tensors=len(w.entries), quantized=len(quant), sample_weight_rel_l2=err)

    def save():
        return write(path / "correctness.json", info)

    save()
    ids = tok.encode("The capital of France is")
    cache = HybridCache(model.device, model.cfg, slots=3, limit=384)
    cache.reserve(0, 32)
    activations = []
    full = model.prefill(cache, 0, ids, trace=lambda i, x: activations.append(x))
    info["prompt"] = ids
    info["next"] = tok.decode([int(full.argmax())])
    print("prompt", ids, "next", ascii(info["next"]), flush=True)
    cache.free(0)
    seq = tok.encode(TEXT[0] * 4)[:33]
    cache.reserve(0, len(seq))
    a1 = model.prefill(cache, 0, seq)
    expected_state = snapshot(cache, 0)
    cache.free(0)
    cache.reserve(1, 3)
    cache.reserve(2, 3)
    cache.reserve(1, 30)
    table = cache.table(1)
    model.prefill(cache, 1, seq[:3], "state")
    model.prefill(cache, 1, seq[3:16], "state")
    model.prefill(cache, 1, seq[16:17], "state")
    for j in range(17, len(seq)):
        value = model.decode(cache, [1], [seq[j]], [j])[0]
    info["fragmented"] = dict(table=table, **pair(value, a1, seq[-1]))
    info["snapshots"] = [expected_state, snapshot(cache, 1)]
    info["cache_match"] = info["snapshots"][0] == info["snapshots"][1]
    if not info["cache_match"]:
        save()
        raise AssertionError("sequence state differs across chunk boundaries")
    cache.free(1)
    cache.free(2)
    info["released"] = cache.usage()
    model.unbind()
    cache.close()
    for g in (1, 2, 4):
        model.ops.group = g
        info["gqa" + str(g)] = pair(model.forward_full(ids), full, ids[-1])
    model.ops.group = a.group
    model.ops.set_split(a.split)
    save()
    if not a.skip_numpy:
        start = time.perf_counter()
        ref = Reference(w)
        info["layers"] = inspect_layers(model, ref)
        save()
        errors = []
        logits = ref.forward(
            ids, trace=lambda i, x: errors.append(dict(layer=i, **diff(activations[i], x)))
        )
        info["reference"] = dict(
            layers=errors,
            logits=pair(full, logits, ids[-1]),
            seconds=time.perf_counter() - start,
            first_outside_tol=next((x["layer"] for x in errors if not x["atol_rtol_1e4"]), None),
        )
        print("reference", info["reference"]["logits"], flush=True)
        save()
    if a.steps > 0 and a.examples > 0:
        info["bf16_kv"] = forced(model, tok, a.steps, a.examples)
        print("BF16 KV agreement", info["bf16_kv"]["top1"], flush=True)
        save()
    for n in a.long:
        sample = (seq * (n // len(seq) + 1))[:n]
        baseline = model.forward_full(sample)
        pool = HybridCache(model.device, model.cfg, slots=1, limit=n, budget_mib=64 + n // 16)
        pool.reserve(0, n)
        model.prefill(pool, 0, sample[:-1], "state")
        out = model.decode(pool, [0], [sample[-1]], [n - 1])[0]
        info[f"length_{n}"] = pair(out, baseline, seq[0])
        model.unbind()
        pool.close()
        save()
    info["dispatch"] = dict(model.ops.dispatch)
    info["peak_buffer_bytes"] = model.device.peak
    info["gates"] = dict(
        empty_pools=info["released"]["free_slots"] == 3
        and info["released"]["reserved_tokens"] == 0,
        same_logits=all(info[k]["max_abs"] == 0 for k in ("gqa1", "gqa2", "gqa4"))
        and info["fragmented"]["atol_rtol_1e4"],
        same_cache=info["cache_match"],
    )
    if "reference" in info:
        info["gates"]["single_layers"] = all(
            r["atol_rtol_1e4"] for layer in info["layers"].values() for r in layer.values()
        )
        info["gates"]["reference"] = info["reference"]["logits"]["atol_rtol_1e4"]
    if "bf16_kv" in info:
        info["gates"]["bf16_kv"] = info["bf16_kv"]["passed"]
    for n in a.long:
        item = info[f"length_{n}"]
        info["gates"][f"length_{n}"] = (
            item["atol_rtol_1e4"] and item["candidate"] == item["reference"]
        )
    save()
    if not all(info["gates"].values()):
        raise AssertionError(info["gates"])


if __name__ == "__main__":
    main()
