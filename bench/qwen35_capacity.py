"""Deterministic capacity checks with the actual scheduler and no GPU operations.

Only memory accounting is simulated. There are deliberately no latency/speed fields.
"""

import argparse

import numpy as np

from bench.qwen35_common import LENGTHS, RESULTS, distribution, write
from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine, layout_for
from serving.qwen35_weights import Qwen35Config
from serving.runtime import Request


class CounterModel:
    cfg = Qwen35Config()
    batch = 10

    def prefill_chunk(self, cache, rid, tokens, start, is_last, mode):
        assert start == cache.length[rid] and start + len(tokens) <= cache.reserved[rid]
        cache.length[rid] += len(tokens)
        return tokens[-1] + 1 if is_last else None

    def decode(self, cache, rids, tokens, positions, mode):
        assert len(set(rids)) == len(rids)
        for rid, pos in zip(rids, positions, strict=True):
            assert cache.length[rid] == pos < cache.reserved[rid]
            cache.length[rid] += 1
        return [x + 1 for x in tokens]


def check(kind, seed, system, slots, mib, kv, length=0):
    pairs = distribution(kind, seed, length)
    requests = [Request(i, [i] * p, n, 0) for i, (p, n) in enumerate(pairs)]
    limit = dict(W1=384, W2=length + 128, W3=8320)[kind]
    c = HybridCache(
        None,
        CounterModel.cfg,
        budget_mib=mib,
        slots=slots,
        limit=limit,
        kv=kv,
        layout=layout_for(system),
    )
    eng = HybridEngine(CounterModel(), c, system=system, clock=lambda: 1.0, eos=())
    for r in requests:
        eng.submit(r)
    while eng.pending:
        eng.step()
        if len(eng.timeline) > 100000:
            raise AssertionError("no progress")
        ids = set(c.assigned)
        assert ids == set(c.length) == set(c.reserved) == {r.rid for r in eng.scheduler.running}
        assert len(set(c.assigned.values())) == len(ids)
        pages = [p for rid in ids for p in c.table(rid)]
        assert len(pages) == len(set(pages)) and all(0 <= p < c.pages for p in pages)
        assert c.usage()["free_slots"] + len(ids) == slots
    assert c.usage()["free_pages"] == c.pages and len(c.available) == slots
    for r in requests:
        assert r.output == list(range(r.rid + 1, r.rid + 1 + r.max_new_tokens))
    batches = [s["batch"] for s in eng.timeline if s["batch"]]
    return dict(
        workload=kind,
        length=length,
        seed=seed,
        system=system,
        slots=slots,
        mib=mib,
        kv=kv,
        pages=c.pages,
        requests=len(requests),
        generated=sum(len(r.output) for r in requests),
        mean_decode_batch=float(np.mean(batches)),
        steps=len(eng.timeline),
        preemptions=sum(r.num_preemptions for r in requests),
        recomputed=sum(r.recomputed for r in requests),
        rejections=c.rejections,
        deferred=eng.deferred,
        peak_pages=max(c.pages - s["free_pages"] for s in eng.timeline),
        released=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 11, 12, 13])
    a = p.parse_args()
    path = RESULTS / a.run
    if path.parent.resolve() != RESULTS.resolve() or a.run in ("", "..", "."):
        p.error("invalid run name")
    path.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in a.seeds:
        for slots in (3, 4, 5, 8, 9, 10):
            for kv in ("fp32", "bf16"):
                for system in "ABCDEFGH" if slots in (4, 8) and kv == "fp32" else "E":
                    rows.append(check("W1", seed, system, slots, 288 if slots < 8 else 576, kv))
        for n in LENGTHS:
            for system in "EFGH":
                rows.append(check("W2", seed, system, 8, 1152, "fp32", n))
        for system in "EFGHT":
            rows.append(check("W3", seed, system, 8, 1152, "fp32"))
        write(path / "capacity-only.json", rows)
        print(seed, len(rows), "successful traces", flush=True)


if __name__ == "__main__":
    main()
