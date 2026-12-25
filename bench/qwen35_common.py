"""Shared manifest and paired trace generation for local Qwen runs."""

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from serving.qwen35 import LocalWeights, Qwen35
from serving.qwen35_tokenizer import QwenTokenizer as QwenTokenizer
from serving.qwen35_weights import ROOT as WEIGHTS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results" / "qwen35_4b"
LENGTHS = (512, 1536, 2048, 3072, 4096, 8192)


def write(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def lines(path, items, mode="w"):
    with path.open(mode, encoding="utf-8") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(model, settings):
    dev = model.device
    files = [
        p
        for sub in ("serving", "bench", "src", "reference", "tests", "tools")
        for p in (ROOT / sub).rglob("*")
        if p.suffix in (".py", ".cu", ".cc")
    ]
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in files + [ROOT / "qwen35_demo.py"]}
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    return dict(
        start=datetime.datetime.now().astimezone().isoformat(),
        args=vars(settings),
        revision=model.weights.manifest["revision"],
        weights=model.weights.manifest["mode"],
        weight_hashes=model.weights.manifest["sha256"],
        software=sources,
        gpu=dev.name,
        cc=dev.arch,
        cuda_driver=dev.driver,
        driver=driver,
        flags=[f"--gpu-architecture=compute_{dev.target}", "--std=c++14"],
        os=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        activation="fp32",
        state="fp32",
        accumulator="fp32",
        weight_bytes=model.ops.weight_bytes,
        workspace_bytes=model.ops.workspace_bytes,
        vram_total=dev.memory()[1],
        vram_free_after_load=dev.memory()[0],
    )


def add_runtime(parser):
    parser.add_argument("--run", default=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--weights", default=str(WEIGHTS))
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--group", type=int, choices=[1, 2, 4], default=1)
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--tiled", action="store_true", help="reuse activations across output columns"
    )
    parser.add_argument("--split", type=int, choices=(1, 4, 8, 16, 32, 64), default=1)


def initialize(a, batch=10, shared=None):
    path = RESULTS / a.run
    if path.parent.resolve() != RESULTS.resolve() or a.run in ("", ".", ".."):
        raise ValueError("supply a fresh local run name")
    path.mkdir(parents=True, exist_ok=False)
    if shared is None:
        w = LocalWeights(a.weights, verify=a.verify)
        model = Qwen35(w, chunk=a.chunk, batch=batch, graphs=not a.no_graphs, group=a.group)
    else:
        model = shared
        if (
            model.batch < batch
            or model.chunk != a.chunk
            or model.ops.group != a.group
            or model.weights.root.resolve() != Path(a.weights).resolve()
            or model.graphs == a.no_graphs
        ):
            raise ValueError("incompatible shared model")
        model.device.peak = model.device.live
        model.ops.dispatch.clear()
    model.ops.tiled = a.tiled
    model.ops.set_split(a.split)
    write(path / "manifest.json", manifest(model, a))
    print(path, model.device.name, flush=True)
    return path, model


def distribution(workload, seed=0, length=512, n=None):
    if workload == "W0":
        return [(length, 32)] * (n or 1)
    if workload == "W2":
        return [(length, 128)] * (n or 8)
    rng = np.random.default_rng(seed)
    if workload == "W3":
        pairs = []
        while len(pairs) < (n or 20):
            block = [(128, 64)] * 14 + [(2048, 128)] * 4 + [(8192, 128)] * 2
            rng.shuffle(block)
            pairs.extend(block)
        return pairs[: n or 20]
    if workload != "W1":
        raise ValueError(workload)
    # Replay GPT-2's exact RNG consumption before replacing token content.
    samples = []
    for _ in range(max(n or 40, 40)):
        samples.append(len(rng.integers(0, 50257, rng.integers(16, 129))))
    pairs = list(zip(samples, rng.integers(16, 257, len(samples)).tolist()))
    if seed == 0 and len(pairs) == 40:
        assert tuple(map(sum, zip(*pairs))) == (2998, 5794)
        assert max(map(sum, pairs)) == 339
    return pairs[: n or 40]


def workload(tokenizer, kind, seed, length, count, rate, cap=None, inject=False):
    pairs = distribution(kind, seed, length, count)
    if inject:
        pairs.insert(0, (128, 64))
        pairs.insert(1, (8192, 128))
    # Use whole text segments tokenized once. Avoid sampling special or unused IDs.
    base = tokenizer.encode(
        "Vary the batch size and measure token latency. 記錄每筆請求的到達時間。 "
        "The river runs through the old city. What is 17 times 8?\n"
        "def add(a, b):\n    return a + b\n"
    )
    text_rng = np.random.default_rng(seed + 1000)
    arrival_rng = np.random.default_rng(seed + 2000)
    arrival = 0.0
    result = []
    for i, (prompt, out) in enumerate(pairs):
        if rate:
            arrival += float(arrival_rng.exponential(1 / rate))
        elif inject and i == 1:
            arrival = 1.0
        off = int(text_rng.integers(len(base)))
        ids = (base * ((prompt + off) // len(base) + 1))[off : off + prompt]
        result.append(
            dict(rid=i, prompt=ids, max_new_tokens=min(cap or out, out), arrival_time=arrival)
        )
    return result
