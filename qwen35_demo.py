"""Run the local model without network access. Use --help for generation options."""

import argparse
import sys
import time
from pathlib import Path

from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine
from serving.qwen35 import Qwen35
from serving.qwen35_tokenizer import EOS, QwenTokenizer
from serving.qwen35_weights import ROOT as WEIGHTS
from serving.qwen35_weights import LocalWeights
from serving.runtime import Request, Sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="+", help="one or more independent user messages")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--system", choices=list("ABCDEFGHT"), default="H")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--raw", action="store_true", help="skip official chat template")
    parser.add_argument("--kv", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument(
        "--tiled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="reuse input activations across Q4 output columns (default on)",
    )
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    from serving.hybrid_engine import layout_for

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    weights = LocalWeights(args.weights, verify=args.verify)
    tokenizer = QwenTokenizer(args.weights)
    prompts = [
        tokenizer.encode(p) if args.raw else tokenizer.chat(p, args.thinking) for p in args.prompt
    ]
    max_len = max(map(len, prompts)) + args.max_new
    slots = min(len(prompts), 4)
    page = 16
    budget = max(288, 52 * slots + (max_len + 15) // page + 16)
    model = Qwen35(weights, batch=slots, chunk=args.chunk, graphs=not args.no_graphs)
    model.ops.tiled = args.tiled
    model.ops.set_split(args.split)
    cache = HybridCache(
        model.device,
        model.cfg,
        slots=slots,
        page=page,
        limit=max_len,
        kv=args.kv,
        budget_mib=budget,
        layout=layout_for(args.system),
    )
    sampler = Sampler(temperature=args.temperature, seed=args.seed) if args.temperature else None
    print(model.device.name, weights.manifest["mode"], args.kv, flush=True)
    begin = time.perf_counter()
    engine = HybridEngine(
        model,
        cache,
        system=args.system,
        prefill_budget=args.chunk,
        sampler=sampler,
        clock=lambda: time.perf_counter() - begin,
    )
    requests = [Request(i, p, args.max_new, 0.0) for i, p in enumerate(prompts)]
    for r in requests:
        engine.submit(r)
    try:
        while engine.pending:
            engine.step()
        duration = time.perf_counter() - begin
        for r in requests:
            stopped = r.output[-1] in EOS
            print(f"[{r.rid}] {tokenizer.decode(r.output[:-1] if stopped else r.output)}")
            print(
                f"  prompt={len(r.prompt)} output={len(r.output)} stop={'eos' if stopped else 'length'} "
                f"TTFT={r.first_token_time:.3f}s elapsed={r.finish_time:.3f}s"
            )
        print(
            f"{sum(len(r.output) for r in requests) / duration:.2f} output tokens/s "
            f"tracked GPU buffers {model.device.peak / 2**20:.1f} MiB"
        )
    finally:
        model.unbind()
        cache.close()


if __name__ == "__main__":
    main()
