"""Compare serial and partitioned GQA at fixed page tables. CUDA only."""

import argparse
import csv

import numpy as np

from bench.qwen35_common import RESULTS, ROOT, sha, write
from serving.cuda_driver import CudaGraph, Device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--page", type=int, default=16)
    a = parser.parse_args()
    path = RESULTS / a.run
    if (
        path.parent.resolve() != RESULTS.resolve()
        or a.run in (".", "..", "")
        or min(a.batch, a.iters, a.reps, a.page) <= 0
    ):
        parser.error("invalid output name or benchmark configuration")
    path.mkdir(parents=True, exist_ok=False)
    d = Device()
    write(
        path / "manifest.json",
        dict(
            args=vars(a),
            gpu=d.name,
            driver=d.driver,
            arch=d.arch,
            source=sha(ROOT / "src" / "qwen35.cu"),
            seed=714,
        ),
    )
    rng = np.random.default_rng(714)
    b = a.batch
    pages = (8192 + a.page - 1) // a.page
    stride = pages + 3
    q = d.upload(rng.standard_normal((b, 16, 512), dtype="f"))
    kv = [d.alloc(b * pages * a.page * 1024 * 4) for _ in range(2)]
    md = np.zeros((b, stride), np.int32)
    md[:, 3:] = rng.permutation(b * pages).reshape(b, pages)
    meta = d.upload(md)
    result = d.alloc(b * 16 * 256 * 4)
    tmp = d.alloc(b * 16 * 64 * 264 * 4)
    rows = []
    for bf in (0, 1):
        for buf in kv:
            for i in range(b):
                arr = rng.standard_normal((pages, a.page, 4, 256), dtype="f")
                if bf:
                    arr = (arr.view("u4") >> 16).astype("u2")
                buf.put(arr, i * arr.nbytes)
        for n in (128, 1536, 3072, 8192):
            md[:, 2] = n - 1
            meta.put(md)
            for parts in (1, 8, 32, 64):

                def build():
                    if parts == 1:
                        d.launch(
                            "gqa1", b * 4, 128, q, *kv, meta, stride, a.page, 16, 4, result, bf
                        )
                    else:
                        d.launch(
                            "gqa_part",
                            (b * 4, parts),
                            128,
                            q,
                            *kv,
                            meta,
                            stride,
                            a.page,
                            16,
                            4,
                            tmp,
                            bf,
                            parts,
                        )
                        d.launch("gqa_merge", b * 4, 128, q, tmp, result, parts)

                graph = CudaGraph(d, build)
                graph.launch()
                val = result.read((b, 16, 256))
                if parts == 1:
                    ref = val
                np.testing.assert_allclose(val, ref, atol=1e-4, rtol=1e-4)
                error = float(np.max(np.abs(val - ref)))
                for _ in range(a.warmup):
                    graph.launch()
                for r in range(a.reps):
                    with d.timed() as tm:
                        for _ in range(a.iters):
                            graph.launch()
                    rows.append(
                        dict(
                            kv="bf16" if bf else "fp32",
                            context=n,
                            batch=b,
                            parts=parts,
                            repeat=r,
                            us=tm["ms"] * 1000 / a.iters,
                            max_abs=error,
                        )
                    )
            print("bf16" if bf else "fp32", n, "verified", flush=True)
    with (path / "split.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
