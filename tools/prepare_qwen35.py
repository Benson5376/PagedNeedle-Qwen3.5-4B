"""GET a pinned public checkpoint. Convert one small slab at a time without caching shards."""

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serving.qwen35_weights import (
    PREFIX,
    REV,
    ROOT,
    Qwen35Config,
    pack4,
    shapes,
    unpack4,
    unpack_bf16,
)

BASE = "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/" + REV + "/"
SOURCES = [
    (5329398688, "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61"),
    (3990429408, "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188"),
]
CHUNK = 16 * 1024**2


def fetch(name, start=None, end=None):
    for i in range(8):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
            with requests.get(BASE + name, headers=headers, stream=True, timeout=(15, 75)) as r:
                if start is not None and (
                    r.status_code != 206
                    or not r.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-{end - 1}/"
                    )
                ):
                    raise ValueError(f"bad range status {r.status_code}")
                r.raise_for_status()
                data = r.content
                if start is not None and len(data) != end - start:
                    raise ValueError("short chunk")
                return data
        except (requests.RequestException, ValueError) as exc:
            print("Retry", name, start, type(exc).__name__, flush=True)
            if i == 7:
                raise RuntimeError(f"download failed at {name} {start}") from None
            time.sleep(min(30, 2**i))


def ranges(name, size, workers):
    with ThreadPoolExecutor(workers) as pool:
        pending = []
        for pos in range(0, size, CHUNK):
            pending.append(pool.submit(fetch, name, pos, min(pos + CHUNK, size)))
            if len(pending) >= workers + 1:
                yield pending.pop(0).result()
        for future in pending:
            yield future.result()


class Stream:
    def __init__(self, name, size, workers):
        self.it = ranges(name, size, workers)
        self.chunk = b""
        self.sha = hashlib.sha256()
        self.pos = 0
        self.report = 0
        self.start = time.monotonic()

    def take(self, n):
        parts = []
        while n:
            if not self.chunk:
                self.chunk = next(self.it)
                self.sha.update(self.chunk)
            d = self.chunk[:n]
            self.chunk = self.chunk[len(d) :]
            self.pos += len(d)
            parts.append(d)
            n -= len(d)
        if self.pos - self.report > 128 * 1024**2:
            print(
                round(self.pos / 1e6),
                "MB",
                round(self.pos / 1e6 / (time.monotonic() - self.start), 2),
                "MB/s",
                flush=True,
            )
            self.report = self.pos
        return b"".join(parts)


def convert(root, part, mode, index, spec, workers):
    name = f"model.safetensors-{part:05d}-of-00002.safetensors"
    path = root / f"text-{part}.bin"
    manifest = path.with_suffix(".json")
    size, expected = SOURCES[part - 1]
    if manifest.exists() and path.exists():
        memo = json.loads(manifest.read_text())
        if memo["mode"] == mode and memo["source"] == expected:
            with path.open("rb") as check:
                if hashlib.file_digest(check, "sha256").hexdigest() == memo["sha256"]:
                    return memo
        raise ValueError("use a separate directory per weight format")
    print("Reading", name, flush=True)
    r = Stream(name, size, workers)
    (n,) = struct.unpack("<Q", r.take(8))
    if n > 2**22:
        raise ValueError("oversize header")
    h = json.loads(r.take(n))
    h.pop("__metadata__", None)
    if set(h) != {k for k, v in index.items() if v == name}:
        raise ValueError("index mismatch")
    entries = {}
    digest = hashlib.sha256()
    temp = path.with_suffix(".partial")
    with temp.open("wb") as output:
        for key, item in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = item["data_offsets"]
            if start != r.pos - 8 - n or not start < end <= size - 8 - n:
                raise ValueError("invalid tensor offsets")
            if not key.startswith(PREFIX):
                if not key.startswith(("mtp.", "model.visual.")):
                    raise ValueError(key)
                while r.pos < end + 8 + n:
                    r.take(min(4 * 1024**2, end + 8 + n - r.pos))
                continue
            k = key[len(PREFIX) :]
            sh = tuple(item["shape"])
            element = {"F32": 4, "BF16": 2}[item["dtype"]]
            if spec[k] != sh or end - start != math.prod(sh) * element:
                raise ValueError(k)
            fmt = mode if len(sh) == 2 and sh[0] > 32 else "f32"
            offset = output.tell()
            err = mag = 0.0
            while r.pos < end + 8 + n:
                count = min(end + 8 + n - r.pos, element * sh[-1] * 256)
                data = r.take(count)
                x = (
                    unpack_bf16(np.frombuffer(data, "<u2"))
                    if element == 2
                    else np.frombuffer(data, "<f4")
                ).reshape(-1, sh[-1])
                if not np.isfinite(x).all():
                    raise ValueError("bad data " + k)
                if fmt == "q4":
                    packed = pack4(x)
                    sample = x[::32]
                    err += float(np.square(unpack4(packed[::32]) - sample).sum(dtype=np.float64))
                    mag += float(np.square(sample).sum(dtype=np.float64))
                elif fmt == "bf16":
                    if element != 2:
                        raise ValueError("expected BF16 matrix")
                    packed = np.frombuffer(data, "<u2")
                else:
                    packed = x
                b = packed.tobytes()
                digest.update(b)
                output.write(b)
            entries[k] = dict(
                part=part,
                shape=sh,
                format=fmt,
                offset=offset,
                bytes=output.tell() - offset,
                sample_error_sq=err,
                sample_norm_sq=mag,
            )
    if r.pos != size or r.sha.hexdigest() != expected:
        raise ValueError("source SHA-256 mismatch")
    temp.replace(path)
    obj = dict(mode=mode, source=expected, entries=entries, sha256=digest.hexdigest())
    manifest.write_text(json.dumps(obj, indent=2))
    print("Verified", part, len(entries), flush=True)
    return obj


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=["q4", "bf16"], default="q4")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "text-1.bin").exists() and shutil.disk_usage(root).free < (
        3.4e9 if a.format == "q4" else 9.4e9
    ):
        raise RuntimeError("insufficient local disk space")
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
    ):
        data = fetch(name)
        if (
            name == "tokenizer.json"
            and hashlib.sha256(data).hexdigest()
            != "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
        ):
            raise ValueError(name)
        (root / name).write_bytes(data)
    spec = shapes(Qwen35Config.from_file(root / "config.json"))
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(spec) == 426 and {k[len(PREFIX) :] for k in index if k.startswith(PREFIX)} == set(
        spec
    )
    result = dict(revision=REV, mode=a.format, entries={}, sha256={})
    for i in (1, 2):
        m = convert(root, i, a.format, index, spec, a.workers)
        result["entries"].update(m["entries"])
        result["sha256"][f"text-{i}.bin"] = m["sha256"]
    for f in root.iterdir():
        if f.name in (
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ):
            result["sha256"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(result, indent=2))
    print("Local checkpoint ready", root, flush=True)


if __name__ == "__main__":
    main()
