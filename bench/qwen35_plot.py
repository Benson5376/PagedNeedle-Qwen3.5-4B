"""Static scientific figures from the current project's local JSONL/CSV files."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent / "results" / "qwen35_4b"
BLUE, TEAL, ORANGE = "#185591", "#087561", "#b95316"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "text.color": "#182f42",
        "axes.labelcolor": "#182f42",
        "xtick.color": "#425665",
        "ytick.color": "#425665",
    }
)


def finish(fig, axes, title, path):
    for ax in np.atleast_1d(axes).flat:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#dee6eb", lw=0.8)
    fig.suptitle(title, fontsize=13, weight="bold", x=0.02, ha="left")
    fig.tight_layout(pad=1.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def ladder(rows, folder, meta):
    groups = defaultdict(list)
    for r in rows:
        groups[r["system"]].append(r)
    names = sorted(groups)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title, scale in zip(
        axes,
        ["tokens_s", "ttft_p95_ms"],
        ["Output tokens per second", "p95 time to first token (s)"],
        [1, 1000],
    ):
        values = [np.array([x[key] / scale for x in groups[k]]) for k in names]
        mid = np.array([np.median(v) for v in values])
        err = np.array(
            [[m - v.min() for m, v in zip(mid, values)], [v.max() - m for m, v in zip(mid, values)]]
        )
        bars = ax.bar(
            names,
            mid,
            color=[TEAL if k == "E" else BLUE for k in names],
            width=0.67,
            yerr=err,
            capsize=3 if max(map(len, values)) > 1 else 0,
        )
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_ylim(0, max(v.max() for v in values) * 1.22)
        ax.set_title(title, fontsize=11, pad=12)
    repeats = min(map(len, groups.values()))
    scope = "single pass" if repeats == 1 else f"median and range of {repeats} runs"
    finish(
        fig,
        axes,
        f"{meta['args']['workload']}    /    {rows[0]['requests']} requests    /    {scope}    /    {rows[0]['kv']} KV",
        folder / "ladder.png",
    )


def capacity(rows, folder, cpu=False):
    for mib in sorted(set(r["mib"] for r in rows)):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
        for ax, key, title in zip(
            axes,
            ["mean_decode_batch", "preemptions", "recomputed"],
            ["Mean decode batch", "Preemptions", "Recomputed tokens"],
        ):
            for kv, color, mark in (("fp32", BLUE, "o"), ("bf16", ORANGE, "x")):
                by_slot = defaultdict(list)
                for r in rows:
                    if r["kv"] == kv and r["mib"] == mib:
                        by_slot[r["slots"]].append(r[key])
                if by_slot:
                    xs = sorted(by_slot)
                    ax.plot(
                        xs, [np.median(by_slot[s]) for s in xs], marker=mark, label=kv, color=color
                    )
                    ax.set_xticks(xs)
            ax.set_xlabel("State slots")
            ax.set_title(title, fontsize=11)
            ax.set_ylim(bottom=0)
        axes[0].legend(frameon=False)
        scope = "CPU simulation" if cpu else "GPU replay"
        finish(
            fig,
            axes,
            f"{scope}    /    {mib} MiB    /    {rows[0]['requests']} requests per trace",
            folder / f"capacity-{mib}.png",
        )


def timeline(row, folder):
    with (folder / "steps.jsonl").open(encoding="utf-8") as f:
        data = [
            s
            for s in map(json.loads, f)
            if all(s[k] == row[k] for k in ("system", "trace", "repeat", "kv", "slots", "mib"))
        ]
    ts = [s["time_s"] for s in data]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].step(ts, [row["slots"] - s["free_slots"] for s in data], where="post", color=BLUE)
    axes[0].set_ylim(0, row["slots"] * 1.18)
    axes[0].set_ylabel("Active state slots")
    for key, color, label in (
        ("reserved_tokens", TEAL, "Physically allocated"),
        ("used_tokens", BLUE, "Written"),
    ):
        axes[1].step(ts, [s[key] for s in data], where="post", color=color, label=label)
    axes[1].axhline(data[0]["capacity_tokens"], ls="--", lw=1, color="#667689", label="Capacity")
    axes[1].set_ylabel("KV token slots")
    axes[1].set_xlabel("Elapsed seconds")
    for name, key, marker, color in (
        ("Prefill", "chunks", "|", TEAL),
        ("Eviction", "evicted", "v", ORANGE),
        ("Recompute", "recomputed", "^", BLUE),
    ):
        events = [s["time_s"] for s in data if s[key]]
        if events:
            axes[0].scatter(
                events,
                [row["slots"] * 1.1] * len(events),
                marker=marker,
                color=color,
                s=20,
                label=name,
            )
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    finish(
        fig,
        axes,
        f"Cache occupancy    /    system {row['system']}    /    {row['mib']} MiB    /    {row['kv']} KV",
        folder / f"timeline-{row['system']}.png",
    )


def kernel(folder):
    with (folder / "kernels.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for b, mark, color in ((1, "o", BLUE), (4, "s", TEAL), (8, "^", ORANGE)):
        ops = defaultdict(list)
        for r in rows:
            if int(r["batch"]) == b:
                ops[(r["op"], int(r["context"]))].append(float(r["gpu_us"]))
        if not ops:
            continue
        lengths = sorted(n for k, n in ops if k == "gqa1")
        axes[0].plot(
            list(map(str, lengths)),
            [np.median(ops["gqa1", n]) for n in lengths],
            color=color,
            marker=mark,
            label=f"B = {b}",
        )
        names = [
            "gdn",
            "layers.0.linear_attn.in_proj_qkv.weight",
            "layers.0.mlp.gate_proj.weight",
            "embed_tokens.weight",
        ]
        axes[1].scatter(
            ["GDN", "QKV", "MLP gate", "LM head"],
            [np.median(ops[k, int(k == "gdn")]) for k in names],
            marker=mark,
            color=color,
            label=f"B = {b}",
        )
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylabel("Microseconds (log scale)")
        ax.legend(frameon=False)
    axes[0].set_xlabel("Context tokens")
    axes[0].set_title("Paged GQA, one query head per warp", fontsize=11)
    axes[1].set_title("Single decode operation", fontsize=11)
    finish(fig, axes, "CUDA event timings    /    median per launch", folder / "kernels.png")


def split_timing(folder):
    with (folder / "split.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kv in zip(axes, ("fp32", "bf16")):
        for p, mark, color in (
            (1, "o", BLUE),
            (8, "s", TEAL),
            (32, "^", ORANGE),
            (64, "x", "#704cb1"),
        ):
            data = defaultdict(list)
            for r in rows:
                if r["kv"] == kv and int(r["parts"]) == p:
                    data[int(r["context"])].append(float(r["us"]) / 1000)
            xs = sorted(data)
            ax.plot(
                list(map(str, xs)),
                [np.median(data[x]) for x in xs],
                marker=mark,
                color=color,
                label="Serial" if p == 1 else str(p) + " parts",
            )
        ax.set_yscale("log")
        ax.set_xlabel("Context tokens")
        ax.set_ylabel("Milliseconds (log scale)")
        ax.set_title(kv.upper() + " KV", fontsize=11)
        ax.legend(frameon=False, ncol=2, fontsize=8)
    finish(
        fig,
        axes,
        f"Paged GQA    /    batch {rows[0]['batch']}    /    kernel time including merge",
        folder / "split.png",
    )


def online(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(
        axes,
        ["ttft_p95_ms", "itl_p95_ms", "goodput"],
        ["p95 TTFT (ms)", "p95 ITL (ms)", "Goodput (requests/s)"],
    ):
        for sys in sorted(set(r["system"] for r in rows)):
            by_rate = defaultdict(list)
            for r in rows:
                if r["system"] == sys and r.get(key) is not None:
                    by_rate[r["offered"]].append(r[key])
            xs = sorted(by_rate)
            if xs:
                ax.plot(xs, [np.median(by_rate[x]) for x in xs], marker="o", label=sys)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Offered requests/s")
        if ax.lines:
            ax.legend(frameon=False)
        else:
            ax.text(0.5, 0.5, "No SLO specified", ha="center")
    finish(
        fig,
        axes,
        "Arrival-rate replay    /    median by policy and offered load",
        path / "online.png",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+")
    a = p.parse_args()
    rates = []
    for name in a.runs:
        folder = BASE / name
        if folder.parent.resolve() != BASE.resolve() or name in (".", ".."):
            p.error("use a local run name")
        if (folder / "kernels.csv").exists():
            kernel(folder)
            continue
        if (folder / "split.csv").exists():
            split_timing(folder)
            continue
        if (folder / "capacity-only.json").exists():
            rows = json.loads((folder / "capacity-only.json").read_text(encoding="utf-8"))
            capacity(
                [r for r in rows if r["workload"] == "W1" and r["system"] == "E"], folder, True
            )
            continue
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows = [r for r in rows if "tokens_s" in r]
        if not rows:
            continue
        if rows[0].get("offered"):
            rates.extend(rows)
        elif len({(r["kv"], r["slots"], r["mib"]) for r in rows}) > 1:
            capacity(rows, folder)
        else:
            ladder(rows, folder, meta)
        for system in set(r["system"] for r in rows):
            timeline(next(r for r in rows if r["system"] == system), folder)
    if rates:
        online(rates, BASE / a.runs[0])


if __name__ == "__main__":
    main()
