"""Local Qwen3.5 text runner. Cache ownership remains with the scheduler."""

import numpy as np

from serving.cuda_driver import CudaGraph, Device
from serving.cuda_ops import QwenOps

from .hybrid_cache import MIB, HybridCache
from .qwen35_weights import LocalWeights

# The 8192-token end-to-end comparison exceeded the fixed logit tolerance
# with partitioned softmax. Above 4096 use the native sequential reduction.
SPLIT_LIMIT = 4096


class Qwen35:
    def __init__(self, weights=None, *, device=None, chunk=128, batch=8, graphs=True, group=1):
        self.weights = weights if weights is not None else LocalWeights()
        self.cfg = self.weights.cfg
        self.device = device or Device()
        self.chunk, self.batch = chunk, batch
        if chunk < 1:
            raise ValueError("invalid chunk")
        size = sum(e["bytes"] for e in self.weights.entries.values())
        if self.device.memory()[0] < size + 128 * MIB:
            raise MemoryError("weights exceed available VRAM")
        self.ops = QwenOps(self.device, self.weights, max(chunk, batch), batch, group)
        self.graphs = graphs
        self._active = self.meta = None
        self._graphs = {}

    def bind(self, cache):
        if self._active is not cache:
            self.unbind()
            if cache.dev is not self.device or cache.cfg != self.cfg:
                raise ValueError("incompatible pool")
            self.meta = self.device.alloc(4 * cache.stride * max(self.batch, self.chunk))
            self._active = cache

    def unbind(self):
        if self._active is not None:
            self.device.synchronize()
            self._graphs.clear()
            self.meta.close()
            self._active = self.meta = None

    def _run(self, cache, rids, tokens, mode, trace=None):
        b, t = len(rids), len(tokens[0])
        if (
            b > self.batch
            or t > self.chunk
            or (b > 1 and t > 1)
            or mode not in ("logits", "ids", "state")
        ):
            raise ValueError("invalid inference shape or output")
        self.bind(cache)
        self.meta.put(cache.metadata(rids, tokens))
        op = self.ops
        use_split = t == 1 and op.split > 1
        guarded = use_split and any(cache.length[rid] + 1 > SPLIT_LIMIT for rid in rids)
        op.active_split = op.split if use_split and not guarded else 1
        if guarded:
            op.dispatch["long_serial_batches"] += 1

        def build():
            op.forward(cache, self.meta, b, t, mode, trace)

        if self.graphs and trace is None and (t == 1 or t == self.chunk):
            key = b, t, mode, op.group, op.tiled, op.active_split
            if key not in self._graphs:
                self._graphs[key] = CudaGraph(self.device, build)
            self._graphs[key].launch()
            op.dispatch["replay"] += 1
        else:
            build()
            op.dispatch["direct"] += 1
        if mode == "ids":
            result = op.ids.read((b,), np.int32).tolist()
            if min(result) < 0:
                raise FloatingPointError("non-finite logits")
        elif mode == "logits":
            result = op.logits.read((b, self.cfg.vocab))
            if not np.isfinite(result).all():
                raise FloatingPointError("non-finite logits")
        else:
            self.device.synchronize()
            result = None
        for rid in rids:
            cache.length[rid] += t
        route = "split" + str(op.active_split) if op.active_split > 1 else "gqa" + str(op.group)
        op.dispatch[route] += self.cfg.n_full
        op.dispatch["delta_rule"] += self.cfg.n_layer - self.cfg.n_full
        return result

    def prefill(self, cache, rid, tokens, mode="logits", trace=None):
        if not tokens or cache.length[rid] + len(tokens) > cache.reserved[rid]:
            raise ValueError("invalid prefill")
        for i in range(0, len(tokens), self.chunk):
            part = tokens[i : i + self.chunk]
            kind = mode if i + len(part) == len(tokens) else "state"
            result = self._run(cache, [rid], [part], kind, trace)
        return result[0] if mode != "state" else None

    def prefill_chunk(self, cache, rid, tokens, start, is_last, mode="logits"):
        if start != cache.length[rid]:
            raise ValueError("invalid prefill cursor")
        return self.prefill(cache, rid, tokens, mode if is_last else "state")

    def decode(self, cache, seq_ids, tokens, positions, mode="logits"):
        if [cache.length[i] for i in seq_ids] != list(positions):
            raise ValueError("position mismatch")
        return self._run(cache, seq_ids, [[k] for k in tokens], mode)

    def forward_full(self, tokens, mode="logits"):
        n = len(tokens)
        c = self.cfg
        mib = (c.state_bytes + (n + 16) * c.kv_bytes_per_token) // MIB + 1
        cache = HybridCache(self.device, c, limit=n, slots=1, budget_mib=mib, layout="contiguous")
        try:
            cache.reserve(0, n)
            return self.prefill(cache, 0, tokens, mode)
        finally:
            self.unbind()
            cache.close()
