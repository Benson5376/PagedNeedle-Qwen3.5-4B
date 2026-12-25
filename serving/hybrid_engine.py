"""Serving policies for a paged attention + recurrent model."""

from math import ceil
from time import perf_counter

from .qwen35_tokenizer import EOS
from .runtime import RequestState, Runtime, StepMetrics


def layout_for(system):
    return "contiguous" if system in ("A", "B") else "tiered" if system == "T" else "paged"


class HybridEngine(Runtime):
    def __init__(
        self,
        model,
        cache,
        *,
        system="E",
        horizon=16,
        prefill_budget=256,
        eos=EOS,
        clock=perf_counter,
        gpu_greedy=True,
        sampler=None,
    ):
        if system not in tuple("ABCDEFGHT") or layout_for(system) != cache.layout:
            raise ValueError("cache layout must match policy")
        if horizon < 0 or prefill_budget <= 0:
            raise ValueError("invalid scheduling parameters")
        super().__init__(
            model,
            cache,
            max_batch=min(model.batch, cache.slots),
            policy="static" if system == "A" else "continuous",
            clock=clock,
            sampler=sampler,
        )
        self._context_limit = cache.limit
        self.system = system
        self.horizon = horizon if system in ("G", "H") else 0
        self.budget = prefill_budget
        self.eos = frozenset(eos)
        self.mode = "ids" if gpu_greedy and sampler is None else "logits"
        self.timeline = []
        self.deferred = 0

    def submit(self, request):
        upper = len(request.prompt) + request.max_new_tokens
        p = self.cache.page
        if (
            self.cache.layout == "paged"
            and ceil(upper / p) > self.cache.pages
            or self.cache.layout != "paged"
            and self.cache._slab_pages(upper) > self.cache.pages
        ):
            raise MemoryError("request cannot complete even in isolation")
        super().submit(request)

    def cancel(self, rid):
        for queue in (self.scheduler.waiting, self.scheduler.running):
            for r in queue:
                if r.rid == rid:
                    queue.remove(r)
                    self.cache.free(rid)
                    r.state = RequestState.CANCELLED
                    return True
        return False

    def _record_token(self, r, token, now):
        r.visible.append(now)
        r.output.append(int(token))
        if r.first_token_time is None:
            r.first_token_time = now
        if token in self.eos or len(r.output) >= r.max_new_tokens:
            r.finish_time = now

    def _evict(self):
        r = self.scheduler.running[-1]
        self.cache.free(r.rid)
        r.cursor = 0
        self.scheduler.requeue_newest()
        self.info["evicted"].append(r.rid)

    def _reserve_decode(self):
        c, running = self.cache, self.scheduler.running
        index = 0
        while index < len(running):
            r = running[index]
            if r.state is RequestState.PREFILLING or c.length[r.rid] < c.reserved[r.rid]:
                index += 1
            elif c.can_reserve(r.rid, 1):
                c.reserve(r.rid, 1)
                index += 1
            elif len(running) > 1:
                self._evict()
            else:
                raise MemoryError("single request cannot make progress")

    def _decode(self):
        rows = [r for r in self.scheduler.running if r.state is RequestState.RUNNING]
        if not rows:
            return 0
        start = self.clock()
        result = self.model.decode(
            self.cache,
            [r.rid for r in rows],
            [r.output[-1] for r in rows],
            [len(r.prompt) + len(r.output) - 1 for r in rows],
            mode=self.mode,
        )
        ids = result if self.mode == "ids" else self.sampler.sample(result)
        now = self.clock()
        self.info["decode_s"] += now - start
        for r, k in zip(rows, ids, strict=True):
            self._record_token(r, k, now)
        return len(rows)

    def _guard(self, count):
        if not self.horizon or not self.scheduler.running:
            return True
        c = self.cache
        protected = 0
        for r in self.scheduler.running:
            if r.state is RequestState.RUNNING:
                extra = min(self.horizon, r.max_new_tokens - len(r.output))
                protected += max(0, ceil((c.length[r.rid] + extra) / c.page) - len(c.table(r.rid)))
        fits = ceil(count / c.page) + protected + c.block._watermark <= c.block.num_free()
        if not fits:
            self.deferred += 1
        return fits

    def _continue(self, r, budget):
        prefix = r.prompt + r.output
        end = min(r.cursor + budget, len(prefix))
        last = end == len(prefix)
        piece = prefix[r.cursor : end]
        begin = self.clock()
        val = self.model.prefill_chunk(self.cache, r.rid, piece, r.cursor, last, mode=self.mode)
        self.info["chunks"].append((r.rid, r.cursor, len(piece)))
        if r.num_preemptions:
            r.recomputed += len(piece)
            self.info["recomputed"] += len(piece)
        r.cursor = end
        if last:
            r.state = RequestState.RUNNING
            token = val if self.mode == "ids" else self.sampler.sample(val)[0]
            self._record_token(r, token, self.clock())
        self.info["prefill_s"] += self.clock() - begin
        return budget - len(piece)

    def _admit(self, now):
        s, c = self.scheduler, self.cache
        if self.system == "A" and (s.running or (s.next_step_time() or 0) > now):
            return
        budget = self.budget if self.system == "H" else float("inf")
        for r in s.running:
            if r.state is RequestState.PREFILLING:
                budget = self._continue(r, budget)
                if not budget:
                    return
        while s.waiting and len(s.running) < s.max_batch and budget > 0:
            r = s.waiting[0]
            if r.arrival_time > now:
                return
            count = (
                c.limit
                if self.system in "ABC"
                else len(r.prompt) + r.max_new_tokens
                if self.system in "DT"
                else len(r.prompt) + len(r.output)
            )
            if not c.can_reserve(r.rid, count) or not self._guard(count):
                if not s.running:
                    raise MemoryError("admission failed on empty pool")
                return
            c.reserve(r.rid, count)
            s.admit()
            if r.admitted_at is None:
                r.admitted_at = self.clock()
            r.state = RequestState.PREFILLING
            budget = self._continue(r, budget)

    def step(self):
        start = self.clock()
        self.info = dict(chunks=[], evicted=[], prefill_s=0.0, decode_s=0.0, recomputed=0)
        try:
            if self.system in "FGH":
                self._reserve_decode()
                batch = self._decode()
                self._retire_finished()
                self._admit(start)
            else:
                self._admit(start)
                self._retire_finished()
                self._reserve_decode()
                batch = self._decode()
            usage = self.cache.usage()
            self._retire_finished()
        except Exception:
            # A failed kernel may have already overwritten the recurrence.
            for r in list(self.scheduler.running):
                self.cancel(r.rid)
            raise
        now = self.clock()
        event = StepMetrics(
            now,
            now - start,
            batch,
            usage["used_tokens"],
            usage["reserved_tokens"],
            usage["capacity_tokens"],
            len(self.info["evicted"]),
        )
        self.metrics.steps.append(event)
        queued = sum(r.arrival_time <= now for r in self.scheduler.waiting)
        self.timeline.append(
            dict(
                step=len(self.timeline),
                time_s=now,
                duration_s=now - start,
                batch=batch,
                queued=queued,
                active=len(self.scheduler.running),
                blocked=dict(self.cache.rejections),
                deferred=self.deferred,
                **usage,
                **self.info,
            )
        )
        return event
