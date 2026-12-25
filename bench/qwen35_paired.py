"""Alternating, identical-input E2 comparison of Q4 projection kernels."""

import argparse
import json
from statistics import median

from bench.qwen35_bench import run
from bench.qwen35_common import RESULTS, Qwen35, write
from bench.qwen35_suite import cool, temperature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--cap", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", type=int, default=3)
    args = p.parse_args()
    folder = RESULTS / args.name
    if (
        folder.parent.resolve() != RESULTS.resolve()
        or args.name in ("", ".", "..")
        or min(args.pairs, args.count, args.cap) < 1
    ):
        p.error("invalid run parameters")
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "settings.json", vars(args))
    model = Qwen35(batch=4, chunk=128)
    measurements = []
    expected = digest = None
    # One complete development trace per route is excluded as warmup.
    for pair in range(-1, args.pairs):
        order = [False, True] if pair % 2 == 0 else [True, False]
        for tile in order:
            name = f"{args.name}-{'warm' if pair < 0 else pair}-{'tile' if tile else 'base'}"
            before = cool(76, 45)
            argv = [
                "--run",
                name,
                "--systems",
                "E",
                "--graph-warmup",
                "--count",
                str(args.count),
                "--seed",
                str(args.seed),
                "--cap",
                str(args.cap),
            ]
            if tile:
                argv.append("--tiled")
            (row,) = run(argv, shared=model)
            after = temperature()
            data = (RESULTS / name / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            tokens = [json.loads(x)["tokens"] for x in data]
            if expected is None:
                expected, digest = tokens, row["trace"]
            if tokens != expected or row["trace"] != digest:
                raise AssertionError("paired comparison requires identical input and output tokens")
            measurements.append(dict(pair=pair, tiled=tile, before=before, after=after, **row))
            write(folder / "runs.json", measurements)
    output = dict(all_outputs_match=True, trace=digest, pairs=args.pairs)
    for tile, name in ((False, "base"), (True, "tiled")):
        rows = [r for r in measurements if r["pair"] >= 0 and r["tiled"] == tile]
        output[name] = {}
        for k in ("tokens_s", "ttft_p95_ms", "tpot_p95_ms", "elapsed_s"):
            times = [r[k] for r in rows]
            output[name][k] = dict(median=median(times), low=min(times), high=max(times))
    output["median_rate_ratio"] = (
        output["tiled"]["tokens_s"]["median"] / output["base"]["tokens_s"]["median"]
    )
    write(folder / "summary.json", output)
    print("median rate ratio", output["median_rate_ratio"])


if __name__ == "__main__":
    main()
