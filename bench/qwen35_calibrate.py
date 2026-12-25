"""Choose a shared W4 operating point using only the E baseline on a dev trace."""

import argparse
from statistics import median

from bench.qwen35_bench import run
from bench.qwen35_common import RESULTS, Qwen35, write
from bench.qwen35_suite import cool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--workload", choices=["W1", "W3"], default="W1")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--tiled", action="store_true")
    p.add_argument("--split", type=int, choices=(1, 4, 8, 16, 32, 64), default=1)
    a = p.parse_args()
    folder = RESULTS / a.name
    if folder.parent.resolve() != RESULTS.resolve() or a.name in (".", "..", "") or a.count < 2:
        p.error("invalid run name or trace length")
    folder.mkdir(parents=True, exist_ok=False)
    model = Qwen35(chunk=a.chunk, batch=8)

    def replay(suffix, rate=None):
        args = [
            "--run",
            a.name + "-" + suffix,
            "--systems",
            "E",
            "--workload",
            a.workload,
            "--seed",
            str(a.seed),
            "--reps",
            str(a.reps),
            "--chunk",
            str(a.chunk),
            "--split",
            str(a.split),
            "--graph-warmup",
        ]
        if a.workload == "W3":
            args += ["--mib", "1152", "--slots", "8"]
        if a.tiled:
            args += ["--tiled"]
        if rate is not None:
            args += ["--rate", str(rate), "--count", str(a.count), "--warmup-count", "20"]
        cool(76, 45)
        rows = run(args, shared=model)
        if not rows or any("infeasible" in r for r in rows):
            raise RuntimeError("infeasible E baseline")
        return rows

    def mid(rows, name):
        return median(r[name] for r in rows)

    base = mid(replay("offline"), "requests_s")
    result = dict(offline_req_s=base, measurements=[], lambda0=None, slo_ms=None)
    for i, fraction in enumerate((0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)):
        rate = base * fraction
        rows = replay(f"load-{i}", rate)
        slope = median(r["queue_slope"] or 0.0 for r in rows)
        rate_in = a.count / mid(rows, "window_s")
        rate_out = mid(rows, "window_req_s")
        # Ignore a small finite-window boundary deficit. Freeze before the test set.
        overloaded = rate_out < 0.95 * rate_in and slope > 0.02 * rate_in
        result["measurements"].append(
            dict(
                offered=rate,
                realized=rate_in,
                served=rate_out,
                queue_slope=slope,
                overloaded=overloaded,
            )
        )
        write(folder / "calibration.json", result)
        if overloaded:
            break
        result["lambda0"] = rate
    if not result["lambda0"] or not overloaded:
        raise RuntimeError("capacity not bracketed; inspect measured rates")
    low = replay("low", 0.25 * result["lambda0"])
    result["slo_ms"] = [2 * mid(low, name) for name in ("ttft_p95_ms", "tpot_p95_ms")]
    write(folder / "calibration.json", result)
    print("--lambda0", result["lambda0"], "--slo", *result["slo_ms"])


if __name__ == "__main__":
    main()
