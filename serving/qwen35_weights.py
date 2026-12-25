"""Qwen3.5-4B text weights. The inference loader only reads local files."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PREFIX = "model.language_model."
ROOT = Path(
    os.environ.get(
        "PAGEDNEEDLE_WEIGHTS", Path(__file__).resolve().parents[1] / "weights" / "qwen35-4b"
    )
)


@dataclass(frozen=True)
class Qwen35Config:
    n_layer: int = 32
    d_model: int = 2560
    d_mlp: int = 9216
    vocab: int = 248320
    n_ctx: int = 262144
    n_head: int = 16
    n_kv: int = 4
    head_dim: int = 256
    linear_k: int = 16
    linear_v: int = 32
    linear_dim: int = 128
    rotary: int = 64
    theta: float = 10000000.0
    eps: float = 1e-6
    interval: int = 4

    def full(self, layer):
        return (layer + 1) % self.interval == 0

    @property
    def n_full(self):
        return self.n_layer // self.interval

    @property
    def conv_dim(self):
        return (2 * self.linear_k + self.linear_v) * self.linear_dim

    @property
    def state_bytes(self):
        return (
            (self.n_layer - self.n_full)
            * 4
            * (self.linear_v * self.linear_dim**2 + 3 * self.conv_dim)
        )

    @property
    def kv_bytes_per_token(self):
        return 2 * self.n_full * self.n_kv * self.head_dim * 4

    @classmethod
    def from_file(cls, path):
        t = json.loads(Path(path).read_text(encoding="utf-8"))["text_config"]
        c = cls()
        required = dict(
            num_hidden_layers=c.n_layer,
            hidden_size=c.d_model,
            intermediate_size=c.d_mlp,
            vocab_size=c.vocab,
            num_attention_heads=c.n_head,
            num_key_value_heads=c.n_kv,
            head_dim=c.head_dim,
            linear_num_key_heads=c.linear_k,
            linear_num_value_heads=c.linear_v,
            linear_key_head_dim=c.linear_dim,
            linear_value_head_dim=c.linear_dim,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=True,
            attn_output_gate=True,
            rms_norm_eps=c.eps,
            max_position_embeddings=c.n_ctx,
            hidden_act="silu",
            attention_bias=False,
            layer_types=[
                "full_attention" if c.full(i) else "linear_attention" for i in range(c.n_layer)
            ],
        )
        for name, value in required.items():
            if t.get(name) != value:
                raise ValueError(f"unsupported Qwen3.5 text_config.{name}")
        rope = t["rope_parameters"]
        if rope["rope_theta"] != c.theta or rope["partial_rotary_factor"] * c.head_dim != c.rotary:
            raise ValueError("incompatible RoPE")
        return c


def shapes(c):
    d, f, a = c.d_model, c.d_mlp, c.head_dim
    result = {"embed_tokens.weight": (c.vocab, d), "norm.weight": (d,)}
    for i in range(c.n_layer):
        layer = {
            "input_layernorm.weight": (d,),
            "post_attention_layernorm.weight": (d,),
            "mlp.gate_proj.weight": (f, d),
            "mlp.up_proj.weight": (f, d),
            "mlp.down_proj.weight": (d, f),
        }
        if c.full(i):
            layer.update(
                {
                    "self_attn." + k + ".weight": shape
                    for k, shape in {
                        "q_proj": (c.n_head * a * 2, d),
                        "k_proj": (c.n_kv * a, d),
                        "v_proj": (c.n_kv * a, d),
                        "o_proj": (d, c.n_head * a),
                        "q_norm": (a,),
                        "k_norm": (a,),
                    }.items()
                }
            )
        else:
            v, k = c.linear_v * c.linear_dim, c.conv_dim
            layer.update(
                {
                    "linear_attn." + name: shape
                    for name, shape in {
                        "in_proj_qkv.weight": (k, d),
                        "in_proj_z.weight": (v, d),
                        "in_proj_a.weight": (c.linear_v, d),
                        "in_proj_b.weight": (c.linear_v, d),
                        "conv1d.weight": (k, 1, 4),
                        "A_log": (c.linear_v,),
                        "dt_bias": (c.linear_v,),
                        "norm.weight": (c.linear_dim,),
                        "out_proj.weight": (d, v),
                    }.items()
                }
            )
        result.update({f"layers.{i}." + key: shape for key, shape in layer.items()})
    return result


def unpack_bf16(raw):
    return (np.asarray(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def pack4(x):
    """Asymmetric group-32. Per row, four uint32 nibble words + one half2 for each group."""
    m, k = x.shape
    z = x.reshape(-1, 32)
    lo = z.min(1)
    scale = (z.max(1) - lo) / 15
    q = np.rint((z - lo[:, None]) / np.where(scale == 0, 1, scale)[:, None])
    q = np.clip(q, 0, 15).astype(np.uint8)
    data = (q[:, 0::2] | (q[:, 1::2] << 4)).copy().view("<u4")
    params = np.column_stack([scale, lo]).astype("<f2")
    if not np.isfinite(params).all():
        raise ValueError("unrepresentable group")
    return np.column_stack([data, params.view("<u4")]).reshape(m, k // 32 * 5)


def unpack4(x):
    raw = np.ascontiguousarray(x).reshape(-1, 5)
    params = raw[:, 4:].copy().view("<f2").astype(np.float32)
    vals = raw[:, :4, None] >> (4 * np.arange(8, dtype=np.uint32))
    vals = (vals & 15).reshape(-1, 32).astype(np.float32)
    return (vals * params[:, :1] + params[:, 1:]).reshape(len(x), -1)


class LocalWeights:
    def __init__(self, root=ROOT, verify=False):
        self.root = Path(root)
        self.cfg = Qwen35Config.from_file(self.root / "config.json")
        m = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.manifest = m
        self.entries = m["entries"]
        spec = shapes(self.cfg)
        if (
            m["revision"] != REV
            or self.entries.keys() != spec.keys()
            or m["mode"] not in ("q4", "bf16")
        ):
            raise ValueError("checkpoint manifest mismatch")
        ends = {}
        for k, item in self.entries.items():
            expected = m["mode"] if len(spec[k]) == 2 and spec[k][0] > 32 else "f32"
            if (
                tuple(item["shape"]) != spec[k]
                or item["part"] not in (1, 2)
                or item["format"] != expected
            ):
                raise ValueError(k)
            file = self.part(item)
            n = int(np.prod(spec[k]))
            length = {"q4": n * 5 // 8, "bf16": n * 2, "f32": n * 4}[item["format"]]
            if item["offset"] != ends.get(file, 0) or length != item["bytes"]:
                raise ValueError("invalid tensor span " + k)
            ends[file] = item["offset"] + length
        if len(ends) != 2:
            raise ValueError("both shards required")
        if verify:
            for name in (
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "chat_template.jinja",
                "model.safetensors.index.json",
            ):
                if hashlib.sha256((self.root / name).read_bytes()).hexdigest() != m["sha256"][name]:
                    raise ValueError("checksum mismatch " + name)
        for path, size in ends.items():
            if path.stat().st_size != size:
                raise ValueError("truncated weights")
            if verify:
                with path.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != m["sha256"][path.name]:
                        raise ValueError("checksum mismatch")

    def part(self, info):
        return self.root / ("text-%d.bin" % info["part"])

    def raw(self, name):
        info = self.entries[name]
        shape = list(info["shape"])
        fmt = info["format"]
        if fmt == "q4":
            shape[-1] = shape[-1] // 32 * 5
        return np.memmap(
            self.part(info),
            mode="r",
            offset=info["offset"],
            dtype={"q4": "<u4", "bf16": "<u2", "f32": "<f4"}[fmt],
            shape=tuple(shape),
        )

    def array(self, name, rows=slice(None)):
        data = self.raw(name)[rows]
        fmt = self.entries[name]["format"]
        if fmt == "q4" and data.ndim == 1:
            return unpack4(data[None, :])[0]
        return {"q4": unpack4, "bf16": unpack_bf16, "f32": np.asarray}[fmt](data)
