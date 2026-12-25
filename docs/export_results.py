"""Export aggregate performance data without paths, prompts, or generated text."""

import argparse
import json
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parent
RESULTS = DOCS.parent / "bench" / "results" / "qwen35_4b"


def read(run, name):
    folder = (RESULTS / run).resolve()
    if folder.parent != RESULTS.resolve():
        raise ValueError("Expected a run name")
    return json.loads((folder / name).read_bytes())


def pick(data, keys):
    return {key: data[key] for key in keys.split()}


def export(paired, long_run, policies):
    summary = read(paired, "summary.json")
    runs = [r for r in read(paired, "runs.json") if r["pair"] >= 0]
    if not summary["all_outputs_match"] or len(runs) != 2 * summary["pairs"]:
        raise ValueError("Incomplete or inconsistent pairs")
    manifest = read(runs[0]["run"], "manifest.json")
    hardware = pick(manifest, "gpu cc driver cuda_driver vram_total numpy revision weight_bytes")
    hardware["python"] = manifest["python"].split()[0]
    workload = pick(
        manifest["args"], "systems workload seed count cap limit slots mib page kv chunk"
    )
    workload.update(pick(runs[0], "input output pages"))
    measurements = []
    for row in runs:
        audit = read(row["run"], "audit.json")
        if not (audit["verified"] and audit["trace_sha256"] == summary["trace"] == row["trace"]):
            raise ValueError("Audit or trace mismatch")
        measurements.append(
            pick(row, "pair tiled tokens_s elapsed_s ttft_p95_ms tpot_p95_ms preemptions")
        )
    for tiled, key in [(False, "base"), (True, "tiled")]:
        rows = [r for r in measurements if r["tiled"] == tiled]
        if sorted(r["pair"] for r in rows) != list(range(summary["pairs"])):
            raise ValueError("Missing a pair")
        for metric, stats in summary[key].items():
            values = [r[metric] for r in rows]
            if stats != dict(low=min(values), high=max(values), median=median(values)):
                raise ValueError("Inconsistent summary")
    long = read(long_run, "long.json")
    checks = {
        n: pick(check, "max_abs rel_l2 effective_parts candidate reference passed")
        for n, check in long["checks"].items()
    }
    policy_audit = read(policies, "audit.json")
    if not (policy_audit["verified"] and policy_audit["trace_sha256"] == summary["trace"]):
        raise ValueError("Policy run must use the same trace")
    sweep = [
        pick(row, "system peak_allocated peak_kv_tokens tokens_s preemptions matching_requests")
        for row in read(policies, "summary.json")
    ]
    return dict(
        system=hardware,
        workload=workload,
        measured_runs=measurements,
        summary=summary,
        long_context=dict(kv=long["kv"], chunk=long["chunk"], checks=checks),
        policies=dict(numpy=read(policies, "manifest.json")["numpy"], runs=sweep),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired")
    cli.add_argument("long_run")
    cli.add_argument("policies")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = export(args.paired, args.long_run, args.policies)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
