"""Local replay suites. All runs use the same model and an explicit run prefix."""

import argparse
import subprocess
import time

from bench.qwen35_bench import run
from bench.qwen35_common import RESULTS, Qwen35, QwenTokenizer, lines, workload, write


def temperature():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
                "--id=0",
            ],
            text=True,
        )
        temp, clk, power = out.strip().split(",")
        return dict(temp_c=int(temp), sm_mhz=int(clk), watts=float(power))
    except (ValueError, OSError, subprocess.CalledProcessError):
        return {}


def cool(target, seconds):
    begin = time.monotonic()
    reading = temperature()
    while reading.get("temp_c", 0) > target and time.monotonic() - begin < seconds:
        time.sleep(3)
        reading = temperature()
    return dict(wait_s=time.monotonic() - begin, **reading)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", help="new local result prefix")
    p.add_argument("--suite", choices=["pilot", "W0", "E2", "E3", "E4", "E5"], default="pilot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--online-base", choices=["W1", "W3"], default="W1")
    p.add_argument("--lambda0", type=float)
    p.add_argument("--slo", nargs=2, type=float)
    p.add_argument("--candidate", choices=list("FGH"), default="H")
    p.add_argument("--target-c", type=int, default=76)
    p.add_argument("--cooldown", type=int, default=45)
    p.add_argument("--tiled", action="store_true")
    p.add_argument("--split", type=int, choices=(1, 4, 8, 16, 32, 64), default=1)
    a = p.parse_args()
    path = RESULTS / a.name
    if path.parent.resolve() != RESULTS.resolve() or a.name in ("", ".", ".."):
        p.error("invalid local run name")
    if a.suite == "E5" and (not a.slo or not a.lambda0 or a.lambda0 <= 0):
        p.error("supply the fixed --lambda0 and --slo TTFT_MS TPOT_MS")
    path.mkdir(parents=True, exist_ok=False)
    write(path / "suite.json", vars(a))
    model = Qwen35(chunk=a.chunk, batch=10)
    experiments = {}

    def trial(name, options, extra=()):
        tag = a.name + "-" + name
        args = (
            [
                "--run",
                tag,
                "--seed",
                str(a.seed),
                "--chunk",
                str(a.chunk),
                "--warmup",
                str(a.warmup),
                "--reps",
                str(a.reps),
                "--split",
                str(a.split),
                "--graph-warmup",
            ]
            + options.split()
            + list(extra)
        )
        if a.tiled:
            args += ["--tiled"]
        start = cool(a.target_c, a.cooldown)
        results = run(args, shared=model)
        experiments[tag] = dict(before=start, after=temperature(), results=results)
        write(path / "index.json", experiments)
        return results

    if a.suite in ("pilot", "W0"):
        for length in (16, 128, 512):
            extra = " --recompute" if length <= 128 and (a.suite == "W0" or length == 16) else ""
            trial("w0-" + str(length), f"--workload W0 --length {length} --systems E" + extra)
    if a.suite == "E2":
        for slots, mib in ((4, 288), (8, 576)):
            trial("e2-" + str(mib), f"--systems ABCDE --slots {slots} --mib {mib}")
    if a.suite == "E3":
        trial("e3", "--sweep")
    if a.suite == "E4":
        for length in (512, 1536, 2048, 3072, 4096, 8192):
            trial(
                "w2-" + str(length),
                "--workload W2 --mib 1152 --slots 8 --systems EFGH "
                f"--length {length} --prefill-budget {a.chunk}",
            )
        trial("w3", "--workload W3 --mib 1152 --slots 8 --systems EFGHT")
        trial("inject", "--workload W3 --mib 1152 --slots 8 --systems GH --inject")
    if a.suite == "E5":
        for frac in (0.25, 0.5, 0.75, 0.9, 1.0, 1.1):
            pool = "--mib 1152 --slots 8" if a.online_base == "W3" else ""
            trial(
                f"online-{frac}",
                f"--workload {a.online_base} --count 200 --systems BE{a.candidate} "
                f"--rate {a.lambda0 * frac} --slo {a.slo[0]} {a.slo[1]} {pool} --warmup 0 --warmup-count 20",
            )
    if a.suite == "pilot":
        # A paired development pass, separate from the full 40-request W1.
        trial("e3", "--sweep --count 10 --cap 16 --cool-sweep")
        trial("pressure", "--systems DE --slots 5 --mib 288 --count 5 --cap 40 --kv both")
        trial("w2", "--workload W2 --length 512 --count 1 --mib 1152 --slots 8 --systems GH")
        tok = QwenTokenizer()
        mix = workload(tok, "W0", a.seed, 128, 2, None, cap=32)
        mix[1] = dict(
            rid=1,
            prompt=workload(tok, "W2", a.seed, 2048, 1, None)[0]["prompt"],
            max_new_tokens=8,
            arrival_time=0.1,
        )
        lines(path / "mixed.jsonl", mix)
        trial(
            "mixed",
            "--workload W3 --mib 1152 --slots 8 --systems GH --prefill-budget 128",
            ["--trace-file", str(path / "mixed.jsonl")],
        )
        for rate in (1.0, 3.0):
            trial(
                "online-" + str(int(rate)),
                f"--rate {rate} --count 6 --cap 8 --systems BEH --slo 2000 200",
            )


if __name__ == "__main__":
    main()
