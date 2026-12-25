"""In-place, forward-only CUDA operations for Qwen3.5 text inference."""

from collections import Counter


class QwenOps:
    def __init__(self, d, weights, rows, batch, group=1):
        c = weights.cfg
        if (c.head_dim, c.rotary, c.theta, c.linear_dim) != (256, 64, 1e7, 128):
            raise ValueError("native kernels require 256/64/1e7/128")
        if group not in (1, 2, 4) or c.n_head % (4 * group) or c.n_head % (group * c.n_kv):
            raise ValueError("unsupported GQA geometry")
        if c.linear_v % c.linear_k or batch > rows or batch < 1:
            raise ValueError("invalid recurrence or batch")
        self.d, self.c, self.group = d, c, group
        self.tiled = False
        self.split = self.active_split = 1
        self.partial = None
        self.batch = batch
        self.dispatch = Counter()
        self.entries = weights.entries
        self.formats = {
            key: {"q4": 2, "bf16": 1, "f32": 0}[val["format"]] for key, val in self.entries.items()
        }
        start = d.live
        self.w = {key: d.upload(weights.raw(key)) for key in self.entries}
        self.weight_bytes = d.live - start
        before = d.live

        def buf(n):
            return d.alloc(4 * rows * n)

        self.x, self.tmp = buf(c.d_model), buf(c.d_model)
        self.q = buf(max(c.n_head * 512, c.conv_dim, c.d_mlp))
        self.z = buf(max(c.d_mlp, c.linear_v * 128))
        self.k, self.v = buf(c.n_kv * 256), buf(c.n_kv * 256)
        self.a, self.b = buf(c.linear_v), buf(c.linear_v)
        self.y = buf(max(c.n_head * 256, c.linear_v * 128))
        self.logits = d.alloc(4 * batch * c.vocab)
        self.ids = d.alloc(4 * batch)
        self.workspace_bytes = d.live - before

    def linear(self, x, name, y, m, residual=False):
        n, k = self.entries[name]["shape"]
        if self.tiled and self.formats[name] == 2 and m > 1 and n % 16 == 0:
            r = m if m <= 4 else 8
            cols = 2 if r == 8 else 4
            self.d.launch(
                "tile" + str(r),
                (n // (cols * 4), (m + r - 1) // r),
                128,
                x,
                self.w[name],
                y,
                m,
                n,
                k,
                int(residual),
            )
            return
        r = 1 if m == 1 else 2 if m == 2 else 4 if m <= 4 else 8
        self.d.launch(
            "linear" + str(r),
            ((n + 3) // 4, (m + r - 1) // r),
            128,
            x,
            self.w[name],
            self.formats[name],
            y,
            m,
            n,
            k,
            int(residual),
        )

    def gdn(self, pre, layer, cache, meta, b, t):
        c, run, m = self.c, self.d.launch, b * t
        hk, hv, channels = c.linear_k, c.linear_v, c.conv_dim
        for name, out in (("qkv", self.q), ("z", self.z), ("a", self.a), ("b", self.b)):
            self.linear(self.tmp, pre + "in_proj_" + name + ".weight", out, m)
        run(
            "conv",
            ((channels + 255) // 256, b),
            256,
            self.q,
            self.w[pre + "conv1d.weight"],
            cache.history,
            meta,
            cache.stride,
            t,
            layer,
            cache.layers,
            channels,
        )
        run("l2_qk", m * hk * 2, 128, self.q, channels, hk)
        run(
            "decay_beta",
            (m * hv + 255) // 256,
            256,
            self.a,
            self.b,
            self.w[pre + "A_log"],
            self.w[pre + "dt_bias"],
            hv,
            m * hv,
        )
        run(
            "delta_rule",
            (hv * 32, b),
            128,
            self.q,
            self.a,
            self.b,
            cache.states,
            self.y,
            meta,
            cache.stride,
            t,
            layer,
            cache.layers,
            hk,
            hv,
        )
        run("gated_norm", m * hv, 128, self.y, self.z, self.w[pre + "norm.weight"], c.eps)
        self.linear(self.y, pre + "out_proj.weight", self.x, m, True)

    def set_split(self, parts):
        if parts not in (1, 4, 8, 16, 32, 64):
            raise ValueError("supported partition counts: 1,4,8,16,32,64")
        if parts > 1 and self.group != 1:
            raise ValueError("split-KV requires --group 1")
        if parts > 1 and self.partial is None:
            # Address must remain stable during CUDA graph replay.
            self.partial = self.d.alloc(self.batch * self.c.n_head * 64 * 264 * 4)
            self.workspace_bytes += self.partial.size
        self.split = self.active_split = parts

    def attend(self, keys, values, meta, stride, page, bf, m, decode):
        hq, hk = self.c.n_head, self.c.n_kv
        if decode and self.active_split > 1:
            if m > self.batch or self.partial is None or self.group != 1:
                raise ValueError("unsupported split decode")
            self.d.launch(
                "gqa_part",
                (m * hq // 4, self.active_split),
                128,
                self.q,
                keys,
                values,
                meta,
                stride,
                page,
                hq,
                hk,
                self.partial,
                bf,
                self.active_split,
            )
            self.d.launch(
                "gqa_merge", m * hq // 4, 128, self.q, self.partial, self.y, self.active_split
            )
        else:
            self.d.launch(
                "gqa" + str(self.group),
                m * hq // (4 * self.group),
                128,
                self.q,
                keys,
                values,
                meta,
                stride,
                page,
                hq,
                hk,
                self.y,
                bf,
            )

    def gqa(self, pre, layer, cache, meta, m, decode):
        c, run = self.c, self.d.launch
        hq, hk = c.n_head, c.n_kv
        for name, out in (("q", self.q), ("k", self.k), ("v", self.v)):
            self.linear(self.tmp, pre + name + "_proj.weight", out, m)
        keys = cache.keys.at(layer * cache.layer_bytes)
        values = cache.values.at(layer * cache.layer_bytes)
        run(
            "rope_write",
            m * (hq + hk),
            256,
            self.q,
            self.k,
            self.v,
            self.w[pre + "q_norm.weight"],
            self.w[pre + "k_norm.weight"],
            keys,
            values,
            meta,
            cache.stride,
            cache.page,
            hq,
            hk,
            c.eps,
            cache.bf,
        )
        self.attend(keys, values, meta, cache.stride, cache.page, cache.bf, m, decode)
        self.linear(self.y, pre + "o_proj.weight", self.x, m, True)

    def layer(self, i, cache, meta, b, t):
        c, run, m = self.c, self.d.launch, b * t
        prefix = f"layers.{i}."
        run(
            "rms_norm",
            m,
            256,
            self.x,
            self.w[prefix + "input_layernorm.weight"],
            self.tmp,
            c.d_model,
            c.eps,
        )
        if c.full(i):
            self.gqa(prefix + "self_attn.", i // c.interval, cache, meta, m, t == 1)
        else:
            self.gdn(prefix + "linear_attn.", i - i // c.interval, cache, meta, b, t)
        run(
            "rms_norm",
            m,
            256,
            self.x,
            self.w[prefix + "post_attention_layernorm.weight"],
            self.tmp,
            c.d_model,
            c.eps,
        )
        self.linear(self.tmp, prefix + "mlp.gate_proj.weight", self.q, m)
        self.linear(self.tmp, prefix + "mlp.up_proj.weight", self.z, m)
        run("swiglu", (m * c.d_mlp + 255) // 256, 256, self.q, self.z, m * c.d_mlp)
        self.linear(self.q, prefix + "mlp.down_proj.weight", self.x, m, True)

    def forward(self, cache, meta, b, t, mode, trace=None):
        c, run = self.c, self.d.launch
        emb = "embed_tokens.weight"
        run(
            "embed",
            b * t,
            256,
            meta,
            cache.stride,
            self.w[emb],
            self.formats[emb],
            self.x,
            c.d_model,
        )
        for i in range(c.n_layer):
            self.layer(i, cache, meta, b, t)
            if trace is not None:
                trace(i, self.x.read((b * t, c.d_model)))
        if mode == "state":
            return
        # Only project the final prompt row, or every row of a decode batch.
        last = self.x.at((t - 1) * c.d_model * 4)
        run("rms_norm", b, 256, last, self.w["norm.weight"], self.tmp, c.d_model, c.eps)
        self.linear(self.tmp, emb, self.logits, b)
        if mode == "ids":
            run("top1", b, 256, self.logits, c.vocab, self.ids)
