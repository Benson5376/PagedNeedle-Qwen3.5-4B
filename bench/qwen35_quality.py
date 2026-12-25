"""Local regression set for text-only generation. Never executes model-produced code."""

import argparse
import json
import re
import time

import numpy as np

from bench.qwen35_common import QwenTokenizer, add_runtime, initialize, lines, write
from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine
from serving.qwen35_tokenizer import EOS
from serving.runtime import Request


def examples():
    # Five templates per category, five distinct inputs per template.
    rows = []
    for i in range(25):
        a, b = 11 + i, 2 + (i * 7) % 9
        idx = i // 5
        zh = [
            (f"書架有 {a} 本書，借走 {b} 本，剩幾本？", a - b),
            (f"每箱 {a} 個杯子，{b} 箱共幾個？", a * b),
            (f"小文跑了 {a} 公尺，又跑了 {b} 公尺，共幾公尺？", a + b),
            (f"長方形長 {a}、寬 {b}，周長是多少？", 2 * (a + b)),
            (f"{a * b} 張票平均分給 {b} 人，每人拿幾張？", a),
        ]
        en = [
            (f"How many minutes are in {b} hours and {a} minutes?", b * 60 + a),
            (f"What is the largest of {a}, {b}, and {a - 2}?", a),
            (f"Double {a} and subtract {b}.", a * 2 - b),
            (f"How many groups of {b} fit in {a * b} objects?", a),
            (f"There are {a} pairs of shoes. How many shoes are there?", 2 * a),
        ]
        code = [
            (f"print({a} % {b})", a % b),
            (f"print(len(range({b}, {a})))", a - b),
            (f"print({a} // {b})", a // b),
            (f"print(sum([{a}, {b}, -1]))", a + b - 1),
            (f"print([{a}, {b}, 0][1])", b),
        ]
        fields = ["count", "value", "number", "total", "id"]
        key = fields[idx]
        for category, prompt, answer in [
            ("zh", zh[idx][0] + "只回答阿拉伯數字。", zh[idx][1]),
            ("en", en[idx][0] + " Reply only with the integer.", en[idx][1]),
            (
                "code",
                "Give only the integer printed by this Python program:\n" + code[idx][0],
                code[idx][1],
            ),
            (
                "json",
                f'Return only a JSON object with one integer field "{key}" equal to {a}.',
                {key: a},
            ),
        ]:
            rows.append(dict(category=category, prompt=prompt, answer=answer))
    return rows


def score(text, answer):
    if isinstance(answer, dict):
        try:
            obj = json.loads(text)
        except ValueError:
            return False, False
        return True, obj == answer and all(type(v) is int for v in obj.values())
    return bool(re.fullmatch(r"-?\d+", text)), text == str(answer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime(p)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--kv", choices=["fp32", "bf16", "both"], default="both")
    a = p.parse_args()
    if not 1 <= a.count <= 100 or a.max_new < 1:
        p.error("invalid count or length")
    path, model = initialize(a, 4)
    tok = QwenTokenizer(a.weights)
    data = examples()[: a.count]
    lines(path / "tasks.jsonl", data)
    summary = {}
    for kv in ["fp32", "bf16"] if a.kv == "both" else [a.kv]:
        limit = max(384, 128 + a.max_new)
        pool = HybridCache(
            model.device, model.cfg, limit=limit, budget_mib=max(288, 220 + limit // 16), kv=kv
        )
        start = time.perf_counter()
        engine = HybridEngine(model, pool, system="E", clock=lambda: time.perf_counter() - start)
        reqs = [
            Request(i, tok.chat(row["prompt"], a.thinking), a.max_new, 0)
            for i, row in enumerate(data)
        ]
        for r in reqs:
            engine.submit(r)
        while engine.pending:
            engine.step()
        rows = []
        for row, r in zip(data, reqs, strict=True):
            eos = r.output[-1] in EOS
            raw = tok.decode(r.output[:-1] if eos else r.output)
            answer = raw.split("</think>")[-1].strip()
            parsed, correct = score(answer, row["answer"])
            rows.append(
                dict(
                    **row,
                    rid=r.rid,
                    kv=kv,
                    thinking=a.thinking,
                    prompt_ids=r.prompt,
                    output=r.output,
                    text=raw,
                    stop="eos" if eos else "length",
                    length=len(r.output),
                    parsed=parsed,
                    correct=correct,
                )
            )
        lines(path / "generations.jsonl", rows, "a")
        summary[kv] = {}
        for category in ["all", "zh", "en", "code", "json"]:
            subset = [row for row in rows if row["category"] == category or category == "all"]
            if subset:

                def avg(key):
                    return float(np.mean([x[key] for x in subset]))

                summary[kv][category] = dict(
                    n=len(subset),
                    mean_length=avg("length"),
                    exact=avg("correct"),
                    parseable=avg("parsed"),
                    truncated=sum(x["stop"] == "length" for x in subset) / len(subset),
                )
        print(kv, summary[kv]["all"], flush=True)
        write(path / "summary.json", summary)
        model.unbind()
        pool.close()


if __name__ == "__main__":
    main()
