"""No GPU required for the policy, trace and summary tests."""

from types import SimpleNamespace

import numpy as np

from bench.qwen35_bench import summarize
from bench.qwen35_common import distribution, workload
from bench.qwen35_quality import examples, score
from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine
from serving.runtime import Request
from tests.test_hybrid_engine import Fake


def test_trace_replay():
    class Tok:
        @staticmethod
        def encode(x):
            return [10, 11, 12, 13]

    seed = distribution("W1")
    assert len(seed) == 40 and tuple(map(sum, zip(*seed))) == (2998, 5794)
    assert len(distribution("W2", length=8192)) == 8
    assert distribution("W3").count((8192, 128)) == 2
    one = workload(Tok(), "W1", 11, 128, 40, 1)
    two = workload(Tok(), "W1", 11, 128, 40, 2)
    for x, y in zip(one, two):
        assert x["prompt"] == y["prompt"]
        assert x["arrival_time"] == y["arrival_time"] * 2


def test_quality_grading():
    rows = examples()
    assert len(rows) == 100
    for category in ("zh", "en", "code", "json"):
        assert len({r["prompt"] for r in rows if r["category"] == category}) == 25
    assert score("4", 4) == (True, True)
    assert score('{"x":true}', {"x": 1}) == (True, False)
    assert score("{} invalid", {}) == (False, False)


def test_stats():
    rows = [
        dict(
            length=2,
            prompt_length=3,
            itl_ms=[100],
            ttft=100,
            queue=20,
            tpot=100,
            latency=200,
            norm_latency_s_per_token=0.1,
            preemptions=0,
            recomputed=0,
            arrival=i,
            finish=i + 0.2,
        )
        for i in range(2)
    ]
    step = dict(
        prefill_s=0.01,
        decode_s=0.1,
        batch=1,
        used_tokens=4,
        reserved_tokens=16,
        tail_tokens=12,
        time_s=0.2,
        queued=0,
    )
    result = summarize(rows, [step], 1.2, SimpleNamespace(rate=1, slo=[150, 150]))
    assert result["goodput"] == 1 and result["unfinished"] == 1
    assert result["ttft_p95_ms"] == 100 and result["tpot_p95_ms"] == 100
    assert np.isclose(result["tokens_s"], 4 / 1.2)


def test_reservation_watermark():
    c = HybridCache(None, Fake.cfg, limit=48, page=8, pages=6, watermark=0.5)
    e = HybridEngine(Fake(), c, system="G")
    r = Request(0, [1] * 40, 8, 0)
    e.submit(r)
    while e.pending:
        e.step()
    assert len(r.output) == 8 and c.watermark_relaxations == 1
    assert c.usage()["free_pages"] == 6
