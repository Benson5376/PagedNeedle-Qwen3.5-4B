"""E1: time isolated layers on resident data, excluding graph construction."""

import argparse
import csv
import time
from math import ceil

import numpy as np

from bench.qwen35_common import add_runtime, initialize, write
from serving.cuda_driver import CudaGraph


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime(p)
    p.set_defaults(chunk=256)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 1536, 3072, 8192])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--groups", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--kv", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args()
    bmax, nmax = max(a.batch), max(a.lengths)
    if min(a.batch + a.lengths + [a.page, a.iters, a.reps]) < 1 or set(a.groups) - {1, 2, 4}:
        p.error("invalid kernel geometry")
    path, model = initialize(a, bmax)
    op, d = model.ops, model.device
    rng = np.random.default_rng(714)
    bf = int(a.kv == "bf16")
    pages = ceil(nmax / a.page)
    stride = pages + 3
    # Only one layer for this microbenchmark. Distinct physical pages per sequence.
    size = (bmax * pages * a.page * 1024 * 4) >> bf
    key, val = d.alloc(size), d.alloc(size)
    key.zero(0, size)
    val.zero(0, size)
    state = d.alloc(bmax * 32 * 128 * 128 * 4)
    state.zero(0, state.size)
    meta = d.alloc(bmax * stride * 4)
    for buf in (op.x, op.q, op.z):
        buf.put(rng.normal(0, 0.03, buf.size // 4).astype("f"))
    op.a.put(np.full((bmax, 32), 0.95, dtype="f"))
    op.b.put(np.full((bmax, 32), 0.6, dtype="f"))
    rows = []

    def measure(label, b, n, logical, build):
        graph = CudaGraph(d, build)
        for _ in range(a.warmup):
            graph.launch()
        d.synchronize()
        for i in range(a.reps):
            begin = time.perf_counter()
            with d.timed() as evt:
                for _ in range(a.iters):
                    graph.launch()
            wall = (time.perf_counter() - begin) * 1.0e6 / a.iters
            us = evt["ms"] * 1000 / a.iters
            rows.append(
                dict(
                    run=a.run,
                    op=label,
                    batch=b,
                    context=n,
                    page=a.page,
                    kv=a.kv,
                    repeat=i,
                    launches=a.iters,
                    gpu_us=us,
                    wall_us=wall,
                    logical_GB_s=logical / (us * 1000),
                )
            )

    for b in a.batch:
        md = np.zeros((b, stride), np.int32)
        md[:, 1] = np.arange(b)
        md[:, 3:] = np.arange(b * pages).reshape(b, pages)
        meta.put(md)
        measure(
            "gdn",
            b,
            1,
            b * 32 * 128 * 128 * 8,
            lambda: d.launch(
                "delta_rule",
                (1024, b),
                128,
                op.q,
                op.a,
                op.b,
                state,
                op.y,
                meta,
                stride,
                1,
                0,
                1,
                16,
                32,
            ),
        )
        for n in a.lengths:
            md[:, 2] = n - 1
            meta.put(md)
            for g in a.groups:
                measure(
                    f"gqa{g}",
                    b,
                    n,
                    (b * n * 2 * 4 * 256 * 4) >> bf,
                    lambda: d.launch(
                        f"gqa{g}",
                        b * 4 // g,
                        128,
                        op.q,
                        key,
                        val,
                        meta,
                        stride,
                        a.page,
                        16,
                        4,
                        op.y,
                        bf,
                    ),
                )
        print("attention batch", b, flush=True)
    for m in sorted(set(a.batch + [v for v in (2, 3, 64, 256) if v <= a.chunk])):
        for name in (
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.mlp.gate_proj.weight",
            "embed_tokens.weight",
        ):
            if m > bmax and name == "embed_tokens.weight":
                continue
            out = op.logits if name == "embed_tokens.weight" else op.q
            op.tiled = False

            def build():
                return op.linear(op.x, name, out, m)

            measure(name, m, 0, op.entries[name]["bytes"], build)
            if m > 1 and op.formats[name] == 2:
                shape = (m, op.entries[name]["shape"][0])
                ref = out.read(shape)
                op.tiled = True
                build()
                np.testing.assert_array_equal(ref, out.read(shape))
                measure("tile/" + name, m, 0, op.entries[name]["bytes"], build)
            op.tiled = False
        print("projections", m, flush=True)
    with (path / "kernels.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write(
        path / "summary.json",
        dict(
            records=len(rows),
            peak_buffer_bytes=d.peak,
            note="Logical bytes, no hardware counter measurements.",
        ),
    )


if __name__ == "__main__":
    main()
