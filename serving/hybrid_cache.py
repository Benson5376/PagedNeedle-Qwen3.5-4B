"""Persistent Gated DeltaNet state slots plus a separately budgeted, paged KV pool."""

from math import ceil

import numpy as np

from .runtime import PagePool

MIB = 1 << 20


class HybridCache:
    def __init__(
        self,
        dev,
        cfg,
        *,
        limit=384,
        slots=4,
        budget_mib=288,
        page=16,
        kv="fp32",
        layout="paged",
        watermark=0,
        pages=None,
    ):
        if kv not in ("fp32", "bf16") or layout not in ("paged", "contiguous", "tiered"):
            raise ValueError("unknown cache format or layout")
        if not 0 < limit <= cfg.n_ctx or min(slots, page) < 1:
            raise ValueError("invalid pool geometry")
        self.cfg, self.dev, self.limit, self.page = cfg, dev, limit, page
        self.layout, self.slots, self.bf = layout, slots, int(kv == "bf16")
        self.stride = 3 + ceil(limit / page)
        self.kv_bytes = cfg.kv_bytes_per_token >> self.bf
        self.state_bytes = cfg.state_bytes
        budget = int(budget_mib * MIB)
        possible = (budget - slots * self.state_bytes) // (page * self.kv_bytes)
        self.pages = possible if pages is None else pages
        if not 1 <= self.pages <= possible:
            raise MemoryError("no room for the requested pages and state slots")
        self.block = PagePool(self.pages, page, watermark)
        self.free_slabs = [(0, self.pages)]
        self.slab = {}
        self.available = list(range(slots - 1, -1, -1))
        self.assigned, self.reserved, self.length = {}, {}, {}
        self.rejections = {"state": 0, "kv": 0, "limit": 0}
        self.watermark_relaxations = 0
        self.layers = cfg.n_layer - cfg.n_full
        self.conv_bytes = self.layers * 3 * cfg.conv_dim * 4
        self.matrix_bytes = cfg.state_bytes - self.conv_bytes
        self.layer_bytes = self.pages * page * self.kv_bytes // (2 * cfg.n_full)
        self.pool_bytes = slots * self.state_bytes + self.layer_bytes * 2 * cfg.n_full
        if dev is not None:
            if dev.memory()[0] < self.pool_bytes + 64 * MIB:
                raise MemoryError("hybrid cache exceeds available VRAM")
            self.history = dev.alloc(slots * self.conv_bytes)
            self.states = dev.alloc(slots * self.matrix_bytes)
            self.keys = dev.alloc(self.layer_bytes * cfg.n_full)
            self.values = dev.alloc(self.layer_bytes * cfg.n_full)

    def table(self, rid):
        if self.layout == "paged":
            return self.block.block_table(rid)
        start, n = self.slab[rid]
        return list(range(start, start + n))

    def _slab_pages(self, count):
        bound = self.limit
        if self.layout == "tiered":
            bound = min(bound, next((v for v in (192, 2176, 8320) if v >= count), bound))
        return ceil(bound / self.page)

    def reason(self, rid, count):
        if count < 0 or count + self.reserved.get(rid, 0) > self.limit:
            return "limit"
        if rid not in self.assigned and not self.available:
            return "state"
        if self.layout == "paged":
            if not self.assigned and count > 0 and ceil(count / self.page) <= self.block.num_free():
                return None
            if not self.block.can_grow(rid, count):
                return "kv"
        elif rid not in self.assigned:
            if not any(n >= self._slab_pages(count) for _, n in self.free_slabs):
                return "kv"
        elif self.reserved[rid] + count > self.slab[rid][1] * self.page:
            return "kv"
        return None

    def can_reserve(self, rid, count):
        why = self.reason(rid, count)
        if why:
            self.rejections[why] += 1
        return why is None

    def _clear_slot(self, slot):
        if self.dev is not None:
            self.history.zero(slot * self.conv_bytes, self.conv_bytes)
            self.states.zero(slot * self.matrix_bytes, self.matrix_bytes)

    def reserve(self, rid, count):
        if count <= 0:
            raise ValueError("empty reservation")
        reason = self.reason(rid, count)
        if reason:
            raise MemoryError(f"request {rid}: {reason}")
        fresh = rid not in self.assigned
        try:
            if self.layout == "paged":
                if fresh and not self.assigned and not self.block.can_grow(rid, count):
                    self.block.grow(rid, count, allow_watermark=True)
                    self.watermark_relaxations += 1
                else:
                    self.block.grow(rid, count)
            elif fresh:
                n = self._slab_pages(count)
                j = next(i for i, (_, k) in enumerate(self.free_slabs) if k >= n)
                start, size = self.free_slabs.pop(j)
                self.slab[rid] = (start, n)
                if size > n:
                    self.free_slabs.insert(j, (start + n, size - n))
            if fresh:
                self._clear_slot(self.available[-1])
                self.assigned[rid] = self.available.pop()
                self.length[rid] = 0
            self.reserved[rid] = self.reserved.get(rid, 0) + count
        except Exception:
            if fresh:
                self.free(rid)
            raise

    def free(self, rid):
        self.block.free(rid)
        if rid in self.slab:
            parts = sorted(self.free_slabs + [self.slab.pop(rid)])
            self.free_slabs = []
            for start, n in parts:
                if self.free_slabs and sum(self.free_slabs[-1]) == start:
                    prev, k = self.free_slabs.pop()
                    self.free_slabs.append((prev, k + n))
                else:
                    self.free_slabs.append((start, n))
        if rid in self.assigned:
            self.available.append(self.assigned.pop(rid))
        self.reserved.pop(rid, None)
        self.length.pop(rid, None)

    def metadata(self, rids, token_rows):
        if not rids or len(set(rids)) != len(rids):
            raise ValueError("empty or duplicate sequence ID")
        b, t = len(rids), len(token_rows[0])
        rows = np.zeros((b, t, self.stride), np.int32)
        for i, (rid, toks) in enumerate(zip(rids, token_rows, strict=True)):
            begin = self.length[rid]
            if not t or len(toks) != t or begin + t > self.reserved[rid]:
                raise ValueError("unreserved or unequal token ranges")
            if any(x < 0 or x >= self.cfg.vocab for x in toks):
                raise ValueError("out-of-range token")
            table = self.table(rid)
            rows[i, :, 0] = toks
            rows[i, :, 1] = self.assigned[rid]
            rows[i, :, 2] = np.arange(begin, begin + t)
            rows[i, :, 3 : 3 + len(table)] = table
        return rows

    def usage(self):
        used = sum(self.length.values())
        allocated = sum(len(self.table(i)) for i in self.length) * self.page
        touched = sum(ceil(n / self.page) for n in self.length.values()) * self.page
        return dict(
            used_tokens=used,
            reserved_tokens=allocated,
            capacity_tokens=self.page * self.pages,
            tail_tokens=touched - used,
            unwritten_pages=(allocated - touched) // self.page,
            free_pages=self.pages - allocated // self.page,
            free_slots=len(self.available),
            active_state_bytes=self.state_bytes * len(self.length),
            pool_bytes=self.pool_bytes,
            used_kv_bytes=used * self.kv_bytes,
            watermark_relaxations=self.watermark_relaxations,
        )

    def close(self):
        if self.dev is not None:
            self.dev.synchronize()
            for buf in (self.history, self.states, self.keys, self.values):
                buf.close()
