import pytest

from serving.hybrid_cache import HybridCache
from serving.hybrid_engine import HybridEngine, layout_for
from serving.qwen35_tokenizer import EOS
from serving.qwen35_weights import Qwen35Config
from serving.runtime import Request, RequestState


class Fake:
    cfg = Qwen35Config()
    batch = 4

    def prefill_chunk(self, c, rid, tokens, start, is_last, mode):
        assert start == c.length[rid]
        assert c.reserved[rid] >= start + len(tokens)
        c.length[rid] += len(tokens)
        return tokens[-1] + 1 if is_last else None

    def decode(self, c, ids, tokens, positions, mode):
        for rid, pos in zip(ids, positions):
            assert pos == c.length[rid] < c.reserved[rid]
            c.length[rid] += 1
        return [v + 1 for v in tokens]


def setup(system, pages=6):
    c = HybridCache(None, Fake.cfg, limit=48, page=8, pages=pages, layout=layout_for(system))
    return HybridEngine(Fake(), c, system=system, prefill_budget=3)


@pytest.mark.parametrize("system", list("ABCDEFGHT"))
def test_all_policies(system):
    e = setup(system, 12 if system in "ABCT" else 6)
    requests = [Request(i, [i] * n, 16, 0) for i, n in enumerate([16, 15, 9, 5, 8])]
    for r in requests:
        e.submit(r)
    while e.pending:
        e.step()
        assert len(e.timeline) < 250
    for r in requests:
        assert r.state is RequestState.FINISHED
        assert r.output == list(range(r.rid + 1, r.rid + 17))
        assert r.visible[0] == r.first_token_time and len(r.visible) == 16
    if system == "E":
        assert sum(r.num_preemptions for r in requests) > 0
        assert sum(r.recomputed for r in requests) > 0
    assert e.cache.usage()["free_slots"] == 4
    assert e.cache.usage()["free_pages"] == e.cache.pages


def test_cancel_error_and_eos(monkeypatch):
    for k in EOS:
        e = setup("H")
        r = Request(0, [k - 1], 10, 0)
        e.submit(r)
        e.step()
        assert r.output == [k] and not e.pending
    e = setup("H")
    for i in range(2):
        e.submit(Request(i, [1] * 20, 2, 0))
    e.step()
    assert e.scheduler.running[0].state == RequestState.PREFILLING
    assert e.cancel(0) and e.cancel(1) and not e.pending
    assert not e.cache.assigned
    e = setup("E")
    e.submit(Request(0, [1], 3, 0))

    def broken(*a, **k):
        raise RuntimeError("failure after state mutation")

    monkeypatch.setattr(e.model, "decode", broken)
    with pytest.raises(RuntimeError):
        e.step()
    assert not e.cache.assigned and e.cache.block.num_free() == 6
