"""Paired E2-E5 replay. No network access and no implicit model downloads."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.qwen35_common import (
    QwenTokenizer,
    add_runtime,
    initialize,
    lines,
    sha,
    workload,
    write,
)
from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine, layout_for
from serving.runtime import Request, RequestState


def pct(x, p=95):
    return float(np.percentile(x, p)) if x else None


def summarize(rows, steps, duration, args):
    times = [v for r in rows for v in r["itl_ms"]]
    items = {"itl": times}
    for k in ("ttft", "queue", "tpot", "latency", "norm_latency_s_per_token"):
        items[k] = [r[k] for r in rows if r[k] is not None]
    out = sum(r["length"] for r in rows)
    prefill = sum(r["prompt_length"] for r in rows)
    results = dict(
        requests=len(rows),
        output=out,
        input=prefill,
        elapsed_s=duration,
        tokens_s=out / duration,
        requests_s=len(rows) / duration,
        preemptions=sum(r["preemptions"] for r in rows),
        recomputed=sum(r["recomputed"] for r in rows),
    )
    for name, data in items.items():
        suffix = "" if name.endswith("token") else "_ms"
        for p in (50, 95, 99):
            results[f"{name}_p{p}{suffix}"] = pct(data, p)
    for name, chosen in (
        ("short", [r for r in rows if r["prompt_length"] <= 128]),
        ("long", [r for r in rows if r["prompt_length"] > 128]),
    ):
        if chosen:
            results[name] = dict(
                n=len(chosen),
                ttft_p95_ms=pct([r["ttft"] for r in chosen]),
                itl_p95_ms=pct([i for r in chosen for i in r["itl_ms"]]),
                max_wait_ms=max(r["queue"] for r in chosen),
            )
    pre = sum(s["prefill_s"] for s in steps)
    dec = sum(s["decode_s"] for s in steps)
    batches = [s["batch"] for s in steps if s["batch"]]
    results.update(
        prefill_s=pre,
        decode_s=dec,
        prefill_tokens_s=prefill / pre if pre else None,
        decode_tokens_s=sum(batches) / dec if dec else None,
        mean_decode_batch=float(np.mean(batches)) if batches else 0,
        peak_kv_tokens=max(s["used_tokens"] for s in steps),
        peak_allocated=max(s["reserved_tokens"] for s in steps),
        mean_tail=float(np.mean([s["tail_tokens"] for s in steps])),
    )
    if args.rate:
        end = rows[-1]["arrival"]
        finished = [r for r in rows if r["finish"] <= end]
        events = [s for s in steps if s["time_s"] <= end]
        slope = None
        if len(events) > 1:
            slope = float(
                np.polyfit([s["time_s"] for s in events], [s["queued"] for s in events], 1)[0]
            )
        results.update(
            offered=args.rate,
            window_s=end,
            window_req_s=len(finished) / end,
            drain_s=duration - end,
            unfinished=len(rows) - len(finished),
            queue_slope=slope,
        )
        if args.slo:

            def met(r):
                return r["ttft"] <= args.slo[0] and (r["tpot"] or 0) <= args.slo[1]

            results["goodput"] = sum(map(met, finished)) / end
            results["violation_rate"] = 1 - sum(map(met, rows)) / len(rows)
    return results


def replay(model, cache, trace, system, a, tag):
    reqs = [Request(**x) for x in trace]
    engine = HybridEngine(
        model,
        cache,
        system=system,
        horizon=a.horizon,
        eos=(),
        prefill_budget=a.prefill_budget,
        clock=lambda: time.perf_counter() - start,
        gpu_greedy=not a.cpu_greedy,
    )
    for r in reqs:
        engine.submit(r)
    model.device.synchronize()
    start = time.perf_counter()
    while engine.pending:
        ready = engine.next_step_time()
        if ready is not None:
            remaining = ready - engine.clock()
            if remaining > 0:
                time.sleep(remaining)
        engine.step()
    duration = max(r.finish_time for r in reqs)
    usage = cache.usage()
    if usage["free_pages"] != cache.pages or usage["free_slots"] != cache.slots:
        raise AssertionError("unreleased cache")
    rows = []
    for r in reqs:
        n = len(r.output)
        if n != r.max_new_tokens or r.state is not RequestState.FINISHED:
            raise AssertionError(f"short output {r.rid}")
        times = (1000 * np.diff(r.visible)).tolist()
        latency = r.finish_time - r.arrival_time
        rows.append(
            dict(
                **tag,
                rid=r.rid,
                prompt_length=len(r.prompt),
                length=n,
                tokens=r.output,
                arrival=r.arrival_time,
                admitted=r.admitted_at,
                visible=r.visible,
                finish=r.finish_time,
                queue=1000 * (r.admitted_at - r.arrival_time),
                ttft=1000 * (r.first_token_time - r.arrival_time),
                latency=1000 * latency,
                tpot=sum(times) / len(times) if times else None,
                norm_latency_s_per_token=latency / n,
                itl_ms=times,
                max_itl_ms=max(times, default=None),
                preemptions=r.num_preemptions,
                recomputed=r.recomputed,
            )
        )
    steps = [dict(**tag, **s) for s in engine.timeline]
    result = summarize(rows, steps, duration, a)
    result.update(
        **tag,
        pages=cache.pages,
        pool_bytes=cache.pool_bytes,
        gpu_buffer_bytes=model.device.live,
        driver_free_after=model.device.memory()[0],
        released=usage,
        dispatch=dict(model.ops.dispatch),
    )
    return rows, steps, result


def compare(model, trace, system, args, tag, path):
    cache = HybridCache(
        model.device,
        model.cfg,
        limit=args.limit,
        slots=tag["slots"],
        budget_mib=tag["mib"],
        kv=tag["kv"],
        layout=layout_for(system),
        watermark=args.watermark,
        page=args.page,
        pages=args.pages,
    )
    try:
        model.bind(cache)
        if args.graph_warmup:
            # Only launch actually admissible shapes. Graph construction is excluded.
            for n in range(1, min(cache.slots, cache.pages, model.batch) + 1):
                ids = list(range(n))
                if any(not cache.can_reserve(i, 1) for i in ids):
                    break
                try:
                    for i in ids:
                        cache.reserve(i, 1)
                except MemoryError:
                    for i in ids:
                        cache.free(i)
                    break
                model.decode(cache, ids, [42] * n, [0] * n, "logits" if args.cpu_greedy else "ids")
                for i in ids:
                    cache.free(i)
        for i in range(args.warmup):
            replay(model, cache, trace, system, args, tag)
        if args.warmup_count:
            replay(model, cache, trace[: args.warmup_count], system, args, tag)
        for i in range(args.reps):
            model.ops.dispatch.clear()
            cache.rejections = dict.fromkeys(cache.rejections, 0)
            cache.watermark_relaxations = 0
            rows, steps, result = replay(model, cache, trace, system, args, dict(**tag, repeat=i))
            lines(path / "requests.jsonl", rows, "a")
            lines(path / "steps.jsonl", steps, "a")
            print(
                system,
                tag["kv"],
                tag["slots"],
                i,
                round(result["tokens_s"], 2),
                "tok/s",
                result["output"],
                "generated",
                result["preemptions"],
                "preemptions",
                flush=True,
            )
            yield result, [r["tokens"] for r in rows]
    finally:
        model.unbind()
        cache.close()


def no_cache(model, trace, path, args):
    """Recompute the full prompt and generated prefix for every prediction."""
    if len(trace) != 1 or len(trace[0]["prompt"]) > 128:
        raise ValueError("full recompute is limited to W0 short cases")
    case = trace[0]
    records = []
    for rep in range(-args.warmup, args.reps):
        tokens = list(case["prompt"])
        times = []
        start = time.perf_counter()
        for i in range(case["max_new_tokens"]):
            tokens.append(model.forward_full(tokens, "ids"))
            times.append(time.perf_counter() - start)
        if rep >= 0:
            records.append(
                dict(
                    repeat=rep,
                    elapsed_s=times[-1],
                    ttft_ms=1000 * times[0],
                    generated=tokens[len(case["prompt"]) :],
                    visible=times,
                    tokens_s=len(times) / times[-1],
                )
            )
    write(path / "recompute.json", records)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime(p)
    p.add_argument("--systems", default="ABCDE")
    p.add_argument("--workload", choices=["W0", "W1", "W2", "W3"], default="W1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--count", type=int)
    p.add_argument("--trace-file", help="replay a previous local trace.jsonl")
    p.add_argument("--recompute", action="store_true", help="also evaluate W0 without prefix reuse")
    p.add_argument("--cap", type=int, help="optional short development run")
    p.add_argument("--limit", type=int)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--mib", type=int, default=288)
    p.add_argument("--page", type=int, default=16)
    p.add_argument("--pages", type=int)
    p.add_argument("--kv", choices=["fp32", "bf16", "both"], default="fp32")
    p.add_argument("--sweep", action="store_true", help="E3 preset budgets and slot counts")
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--prefill-budget", type=int, default=256)
    p.add_argument("--watermark", type=float, default=0.0)
    p.add_argument("--rate", type=float, help="W4: Poisson requests/s over W1 or W3")
    p.add_argument("--slo", type=float, nargs=2, metavar=("TTFT_MS", "TPOT_MS"))
    p.add_argument("--inject", action="store_true")
    p.add_argument("--graph-warmup", action="store_true")
    p.add_argument("--cpu-greedy", action="store_true")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--warmup-count", type=int, default=0)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument(
        "--cool-sweep", action="store_true", help="check GPU temperature before each E3 pool"
    )
    return p


def run(argv=None, shared=None):
    p = parser()
    a = p.parse_args(argv)
    if (
        not a.systems
        or set(a.systems) - set("ABCDEFGHT")
        or min(a.seed, a.warmup) < 0
        or a.reps < 1
    ):
        p.error("invalid policy or repetitions")
    if min(a.count or 1, a.length, a.cap or 1, a.rate or 1) <= 0:
        p.error("invalid trace")
    a.limit = a.limit or dict(W0=a.length + 32, W1=384, W2=a.length + 128, W3=8320)[a.workload]
    configs = [(a.slots, a.mib)]
    if a.sweep:
        configs = [(s, 288 if s <= 5 else 576) for s in (3, 4, 5, 8, 9, 10)]
        a.systems, a.kv = "E", "both"
    path, model = initialize(a, batch=max(x[0] for x in configs), shared=shared)
    if a.trace_file:
        trace = [
            json.loads(line) for line in Path(a.trace_file).read_text(encoding="utf-8").splitlines()
        ]
        if not trace or any(
            set(row) != {"rid", "prompt", "max_new_tokens", "arrival_time"} for row in trace
        ):
            raise ValueError("expected nonempty request trace")
    else:
        trace = workload(
            QwenTokenizer(a.weights), a.workload, a.seed, a.length, a.count, a.rate, a.cap, a.inject
        )
    lines(path / "trace.jsonl", trace)
    digest = sha(path / "trace.jsonl")
    write(
        path / "trace_meta.json",
        dict(
            trace=digest,
            total_input=sum(len(x["prompt"]) for x in trace),
            total_output=sum(x["max_new_tokens"] for x in trace),
        ),
    )
    if a.recompute:
        no_cache(model, trace, path, a)
    results, gold = [], {}
    for slots, mib in configs:
        for kv in ["fp32", "bf16"] if a.kv == "both" else [a.kv]:
            for system in a.systems:
                if a.cool_sweep:
                    from bench.qwen35_suite import cool

                    state = cool(79, 25)
                    lines(
                        path / "thermal.jsonl",
                        [dict(slots=slots, kv=kv, system=system, **state)],
                        "a",
                    )
                tag = dict(
                    run=a.run, system=system, slots=slots, mib=mib, kv=kv, seed=a.seed, trace=digest
                )
                try:
                    for result, out in compare(model, trace, system, a, tag, path):
                        prev = gold.setdefault(kv, out)
                        result["matching_requests"] = sum(
                            x == y for x, y in zip(prev, out, strict=True)
                        )
                        results.append(result)
                        write(path / "summary.json", results)
                except MemoryError as exc:
                    results.append(dict(**tag, infeasible=str(exc)))
                    print(tag, "infeasible", exc, flush=True)
                    write(path / "summary.json", results)
    return results


if __name__ == "__main__":
    run()
