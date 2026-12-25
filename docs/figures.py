"""Rebuild the README figures, offline, from the checked-in measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
INK = "#102038"
PALE = "#b3c6dc"
FOAM = "#eaf3ff"
MINT = "#60e1bf"
BLUE = "#8db8ff"
WIDTH = 1100


def canvas(height, color):
    figure = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100, facecolor=color)
    ax = figure.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def label(ax, x, y, content, size, color, *, bold=False, align="left", mono=False):
    ax.text(
        x,
        y,
        content,
        fontsize=size,
        color=color,
        va="center",
        ha=align,
        fontweight="bold" if bold else "normal",
        fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
    )


def box(ax, x, y, w, h, color, radius=8):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color,
            linewidth=0,
        )
    )


def arrow(ax, a, b, color):
    ax.add_patch(
        FancyArrowPatch(
            a, b, arrowstyle="-|>", shrinkA=0, shrinkB=0, color=color, mutation_scale=14, lw=1.6
        )
    )


def save(ax, name):
    ax.figure.savefig(HERE / name, dpi=175, metadata={"Software": "Matplotlib"})
    plt.close(ax.figure)


def architecture():
    ax = canvas(402, INK)
    label(ax, 36, 40, "Qwen3.5-4B", 20, FOAM, bold=True)
    label(ax, 1064, 40, "32 layers   /   8 repeats of the block below", 15, PALE, align="right")
    ax.plot([36, 1064], [72, 72], color="#354c68", lw=1)
    label(ax, 36, 122, "Scheduler", 16, FOAM, bold=True)
    label(ax, 36, 154, "Active requests", 13, PALE)
    arrow(ax, (197, 138), (254, 138), PALE)
    for x in (270, 398, 526, 654):
        is_gqa = x == 654
        box(ax, x, 106, 114, 64, BLUE if is_gqa else MINT)
        label(ax, x + 57, 138, "GQA" if is_gqa else "GDN", 16, INK, bold=True, align="center")
    arrow(ax, (784, 138), (851, 138), PALE)
    label(ax, 880, 122, "Next token", 16, FOAM, bold=True)
    label(ax, 880, 154, "Logits + sampling", 13, PALE)
    for x, color in [(327, MINT), (455, MINT), (583, MINT), (711, BLUE)]:
        ax.plot([x, x], [170, 195], lw=1.45, color=color)
    ax.plot([327, 583], [195, 195], lw=1.45, color=MINT)
    arrow(ax, (455, 195), (455, 222), MINT)
    arrow(ax, (711, 195), (711, 222), BLUE)
    for x, color, title, subtitle in [
        (36, MINT, "24 × Gated DeltaNet", "Fixed state per request"),
        (562, BLUE, "8 × Grouped-query attention", "KV pages grow with the sequence"),
    ]:
        box(ax, x, 230, 502, 141, "#1c304a", 12)
        label(ax, x + 22, 262, title, 16, color, bold=True)
        label(ax, x + 22, 296, subtitle, 14, FOAM)
    for i in range(4):
        box(ax, 58 + i * 32, 325, 26, 19, MINT, 3)
    label(ax, 207, 335, "50.25 MiB per slot", 14, FOAM, mono=True)
    for i in range(10):
        box(ax, 584 + i * 17, 325, 12, 19, BLUE if i < 7 else "#425877", 2)
    label(ax, 771, 335, "16 tokens per page", 14, FOAM, mono=True)
    save(ax, "architecture.png")


def comparison():
    data = json.loads((HERE / "rtx3060.json").read_bytes())
    stats = data["summary"]
    ax = canvas(406, "#f5f8fc")
    base, tiled, quiet = "#7087ac", "#098574", "#485f7d"
    label(ax, 36, 42, "Q4 projection kernels", 20, INK, bold=True)
    label(ax, 1064, 42, "RTX 3060 Laptop   /   3 measured pairs", 15, quiet, align="right")
    ax.plot([36, 1064], [76, 76], color="#cbd6e3", lw=1)
    for left, key, title, unit, ticks in [
        (36, "tokens_s", "Output throughput", "tokens/s   ↑ higher is better", [0, 15, 30, 45]),
        (
            579,
            "tpot_p95_ms",
            "p95 time per output token",
            "ms   ↓ lower is better",
            [0, 50, 100, 150],
        ),
    ]:
        label(ax, left, 114, title, 16, INK, bold=True)
        label(ax, left, 148, unit, 13, quiet)
        start, width = left + 92, 319
        for tick in ticks:
            x = start + tick / ticks[-1] * width
            ax.plot([x, x], [183, 302], color="#d6e0ea", lw=1, zorder=0)
            label(ax, x, 325, str(tick), 12, quiet, align="center")
        for y, name, caption, color in [
            (211, "base", "Base", base),
            (274, "tiled", "Tiled", tiled),
        ]:
            value = stats[name][key]["median"]
            length = value / ticks[-1] * width
            label(ax, left, y, caption, 14, INK, bold=True)
            ax.add_patch(Rectangle((start, y - 18), length, 36, facecolor=color, linewidth=0))
            label(ax, start + length + 12, y, f"{value:.2f}", 14, INK, bold=True)
    count = data["workload"]["count"]
    output = data["workload"]["output"]
    label(
        ax,
        36,
        374,
        f"Medians across runs   /   {count} requests   /   {output} output tokens per run",
        13,
        quiet,
    )
    label(
        ax,
        1064,
        374,
        f"{stats['median_rate_ratio']:.2f}× throughput",
        15,
        tiled,
        bold=True,
        align="right",
    )
    save(ax, "benchmark.png")


if __name__ == "__main__":
    architecture()
    comparison()
