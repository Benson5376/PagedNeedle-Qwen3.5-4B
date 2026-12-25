"""Check long contexts once, branching from identical state at the last chunk.

Run at fixed boundaries. Compare the chunk result to the same chunk minus
one token plus one independent decode step. No timing claims are made.
"""

import argparse
import math

import numpy as np

from bench.qwen35_check import TEXT, pair
from bench.qwen35_common import QwenTokenizer, add_runtime, initialize, write
from bench.qwen35_suite import cool
from serving.hybrid_cache import HybridCache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_runtime(p)
    p.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    a = p.parse_args()
    if a.chunk < 3 or any(n < a.chunk or n % a.chunk for n in a.lengths):
        p.error("use positive multiples of chunk, with chunk >= 3")
    path, model = initialize(a, batch=1)
    n = max(a.lengths)
    tok = QwenTokenizer(a.weights)
    text = tok.encode("\n".join(TEXT) + "\n")
    tokens = (text * (n // len(text) + 2))[: n + 1]
    c = HybridCache(model.device, model.cfg, limit=n, slots=1, budget_mib=64 + math.ceil(n / 16))
    info = dict(checks={}, cooldown=[], tokens=tokens, kv="fp32", chunk=a.chunk)
    try:
        c.reserve(0, n)
        for start in range(0, n, a.chunk):
            if start % 1024 == 0:
                info["cooldown"].append(dict(position=start, **cool(78, 30)))
            end = start + a.chunk
            if end not in a.lengths:
                model.prefill(c, 0, tokens[start:end], "state")
                continue
            # At slot 0, history and recurrent matrices are the only in-place
            # prefix state. KV writes are append-only. No prefix page is moved.
            before = c.states.read(c.matrix_bytes, np.uint8)
            hist = c.history.read(c.conv_bytes, np.uint8)
            ref = model.prefill(c, 0, tokens[start:end])
            c.states.put(before)
            c.history.put(hist)
            c.length[0] = start
            # The rerun overwrites the suffix K/V before any causal read.
            model.prefill(c, 0, tokens[start : end - 1], "state")
            last = model.decode(c, [0], [tokens[end - 1]], [end - 1])[0]
            check = pair(last, ref, tokens[end])
            check["effective_parts"] = model.ops.active_split
            check["passed"] = check["atol_rtol_1e4"] and check["candidate"] == check["reference"]
            info["checks"][end] = check
            print("context", end, check, flush=True)
            write(path / "long.json", info)
            if not check["passed"]:
                raise AssertionError(check)
            # Do not propagate differences of the candidate branch to a later checkpoint.
            if end < n:
                c.states.put(before)
                c.history.put(hist)
                c.length[0] = start
                model.prefill(c, 0, tokens[start:end], "state")
        c.free(0)
        info.update(
            released=c.usage(),
            peak_buffer_bytes=model.device.peak,
            dispatch=dict(model.ops.dispatch),
        )
        write(path / "long.json", info)
    finally:
        model.unbind()
        c.close()


if __name__ == "__main__":
    main()
