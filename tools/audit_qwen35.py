"""Offline audit of paired Qwen GPU replays. Does not import CUDA or the model."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "bench" / "results" / "qwen35_4b"


def records(path):
    with path.open(encoding="utf-8") as f:
        for row in f:
            yield json.loads(row)


def key(r):
    return r["system"], r["slots"], r["mib"], r["kv"], r["repeat"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(path):
    trace = path / "trace.jsonl"
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    inputs = {x["rid"]: x for x in records(trace)}
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    requests, steps = defaultdict(dict), defaultdict(list)
    for r in records(path / "requests.jsonl"):
        check(r["trace"] == digest and r["rid"] not in requests[key(r)], "request key")
        req = inputs[r["rid"]]
        check(
            r["length"] == req["max_new_tokens"] == len(r["tokens"]) == len(r["visible"]),
            "truncation",
        )
        check(
            r["prompt_length"] == len(req["prompt"]) and r["arrival"] == req["arrival_time"],
            "input",
        )
        check(
            r["visible"] == sorted(r["visible"]) and r["visible"][-1] == r["finish"], "time order"
        )
        check(r["arrival"] <= r["admitted"] <= r["visible"][0], "arrival order")
        check(math.isclose(r["ttft"], 1000 * (r["visible"][0] - r["arrival"])), "TTFT")
        if r["length"] > 1:
            check(
                math.isclose(r["tpot"], 1000 * (r["finish"] - r["visible"][0]) / (r["length"] - 1)),
                "TPOT",
            )
        requests[key(r)][r["rid"]] = r
    for s in records(path / "steps.jsonl"):
        check(s["trace"] == digest and s["step"] == len(steps[key(s)]), "step order")
        check(0 <= s["used_tokens"] <= s["reserved_tokens"] <= s["capacity_tokens"], "KV capacity")
        check(0 <= s["free_slots"] <= s["slots"] and s["free_pages"] >= 0, "slot capacity")
        check(
            s["tail_tokens"] + s["unwritten_pages"] * meta["args"]["page"]
            == s["reserved_tokens"] - s["used_tokens"],
            "page accounting",
        )
        steps[key(s)].append(s)
    report, baseline = [], {}
    for row in rows:
        if "infeasible" in row:
            continue
        tag = key(row)
        by_id = requests[tag]
        check(by_id.keys() == inputs.keys(), "missing request")
        out = [by_id[i]["tokens"] for i in sorted(inputs)]
        reference = baseline.setdefault(row["kv"], out)
        check(out == reference, "different greedy outputs " + str(tag))
        if (path / "recompute.json").exists():
            full = json.loads((path / "recompute.json").read_text(encoding="utf-8"))
            check(out == [full[row["repeat"]]["generated"]], "full recompute mismatch")
        check(row["output"] == sum(map(len, out)), "output count")
        check(
            math.isclose(row["tokens_s"], row["output"] / max(r["finish"] for r in by_id.values())),
            "rate",
        )
        release = row["released"]
        check(
            release["free_slots"] == row["slots"] and release["free_pages"] == row["pages"],
            "leaked memory",
        )
        check(sum(len(s["evicted"]) for s in steps[tag]) == row["preemptions"], "preemptions")
        check(sum(s["recomputed"] for s in steps[tag]) == row["recomputed"], "recompute count")
        check(
            sum(n for k, n in row["dispatch"].items() if k.startswith(("gqa", "split"))) > 0,
            "no GQA launches",
        )
        check(row["dispatch"].get("delta_rule", 0) > 0, "no GDN launches")
        report.append(
            dict(
                config=list(tag),
                steps=len(steps[tag]),
                outputs=row["output"],
                requests=len(by_id),
                matched=len(out),
                all_released=True,
            )
        )
    check(len(report) == len(requests) == len(steps) > 0, "incomplete config")
    check(len(report) == len(set(key(r) for r in rows if "infeasible" not in r)), "duplicate run")
    obj = dict(verified=True, trace_sha256=digest, groups=report)
    (path / "audit.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    for name in p.parse_args().runs:
        folder = ROOT / name
        check(
            folder.parent.resolve() == ROOT.resolve() and name not in (".", ".."),
            "invalid run name",
        )
        result = audit(folder)
        print(name, len(result["groups"]), "groups verified")
