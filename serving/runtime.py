"""Standalone request lifecycle, sampling and physical page ownership."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from math import ceil, isfinite
from numbers import Integral

import numpy as np


class PagePool:
    """Reserve page IDs only. The GPU storage is owned by HybridCache."""

    def __init__(self, capacity, width, watermark):
        if not 0 <= watermark < 1:
            raise ValueError("watermark must be a fraction in [0, 1)")
        self._watermark = int(capacity * watermark)
        self.width = width
        self.spare = deque(range(capacity))
        self.pages = {}
        self.tokens = {}

    def num_free(self):
        return len(self.spare)

    def block_table(self, rid):
        return list(self.pages.get(rid, ()))

    def _extra(self, rid, count):
        if count < 0:
            raise ValueError("negative reservation")
        total = self.tokens.get(rid, 0) + count
        return ceil(total / self.width) - len(self.pages.get(rid, ()))

    def can_grow(self, rid, count):
        margin = self._watermark if rid not in self.pages and count else 0
        return self._extra(rid, count) + margin <= len(self.spare)

    def grow(self, rid, count, *, allow_watermark=False):
        required = self._extra(rid, count)
        if required > len(self.spare) or (not allow_watermark and not self.can_grow(rid, count)):
            raise MemoryError("insufficient physical pages")
        if count:
            table = self.pages.setdefault(rid, [])
            table.extend(self.spare.popleft() for _ in range(required))
            self.tokens[rid] = self.tokens.get(rid, 0) + count

    def free(self, rid):
        self.spare.extendleft(self.pages.pop(rid, ()))
        self.tokens.pop(rid, None)


class RequestState(Enum):
    WAITING = auto()
    PREFILLING = auto()
    RUNNING = auto()
    FINISHED = auto()
    CANCELLED = auto()


@dataclass(slots=True)
class Request:
    rid: int
    prompt: list[int]
    max_new_tokens: int
    arrival_time: float
    state: RequestState = field(default=RequestState.WAITING, init=False)
    cursor: int = 0
    admitted_at: float | None = None
    output: list[int] = field(default_factory=list)
    visible: list[float] = field(default_factory=list)
    first_token_time: float | None = None
    finish_time: float | None = None
    num_preemptions: int = 0
    recomputed: int = 0


@dataclass(frozen=True, slots=True)
class StepMetrics:
    end: float
    elapsed: float
    decode_count: int
    written: int
    allocated: int
    capacity: int
    evictions: int


@dataclass
class History:
    steps: list[StepMetrics] = field(default_factory=list)


class Sampler:
    def __init__(self, temperature=0.0, seed=0):
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def sample(self, logits):
        scores = np.atleast_2d(logits)
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite sampling scores")
        if self.temperature == 0:
            return np.argmax(scores, axis=1).tolist()
        shifted = scores.astype(np.float64) - scores.max(axis=1, keepdims=True)
        probs = np.exp(shifted / self.temperature)
        probs /= probs.sum(axis=1, keepdims=True)
        return [int(self.rng.choice(row.size, p=row)) for row in probs]


class AdmissionQueue:
    """Stable time ordering, with evicted work resumed before fresh arrivals."""

    def __init__(self, max_batch, policy):
        self.max_batch = max_batch
        self.static = policy == "static"
        self.waiting = deque()
        self.running = []

    def insert(self, request):
        idx = len(self.waiting)
        while idx:
            prev = self.waiting[idx - 1]
            if prev.num_preemptions or prev.arrival_time <= request.arrival_time:
                break
            idx -= 1
        self.waiting.insert(idx, request)

    def next_step_time(self):
        if self.running or not self.waiting:
            return None
        first = self.waiting[0].arrival_time
        if not self.static:
            return first
        # Static batches wait up to 50 ms for a full cohort.
        if len(self.waiting) < self.max_batch:
            return first + 0.05
        return min(first + 0.05, self.waiting[self.max_batch - 1].arrival_time)

    def admit(self):
        self.running.append(self.waiting.popleft())

    def requeue_newest(self):
        victim = self.running.pop()
        victim.num_preemptions += 1
        victim.state = RequestState.WAITING
        self.waiting.appendleft(victim)


class Runtime:
    def __init__(self, model, cache, *, max_batch, policy, clock, sampler):
        self.model, self.cache, self.clock = model, cache, clock
        self.sampler = Sampler() if sampler is None else sampler
        self.metrics = History()
        self.scheduler = AdmissionQueue(max_batch, policy)
        self.seen = set()

    @property
    def pending(self):
        queues = self.scheduler
        return bool(queues.running or queues.waiting)

    def next_step_time(self):
        return self.scheduler.next_step_time()

    def submit(self, request):
        if request.rid in self.seen or request.state != RequestState.WAITING or request.output:
            raise ValueError("a new request needs a unique ID and an empty output")
        if not isfinite(request.arrival_time) or not request.prompt or request.max_new_tokens < 1:
            raise ValueError("invalid request")
        if len(request.prompt) + request.max_new_tokens > self.cache.limit:
            raise ValueError("request exceeds the configured context limit")
        for token in request.prompt:
            if (
                isinstance(token, bool)
                or not isinstance(token, Integral)
                or not 0 <= token < self.model.cfg.vocab
            ):
                raise ValueError("invalid input token")
        self.seen.add(request.rid)
        self.scheduler.insert(request)

    def _retire_finished(self):
        active = self.scheduler.running
        for idx in range(len(active) - 1, -1, -1):
            if active[idx].finish_time is not None:
                done = active.pop(idx)
                self.cache.free(done.rid)
                done.state = RequestState.FINISHED
