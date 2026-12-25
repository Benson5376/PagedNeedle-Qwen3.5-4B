"""FP32 definition of the Qwen3.5 text path. No device tensors or page tables.

Evaluate complete prefixes for differential testing. Decompress large projections
in row tiles so this also runs on a machine with little spare host memory.
"""

import numpy as np


def rms(x, w, eps, offset=1):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (offset + w)


def sigmoid(x):
    return np.exp(-np.logaddexp(np.float32(0), -x))


def rotary(x, c):
    half = c.rotary // 2
    freq = np.power(np.float32(c.theta), -np.arange(half, dtype="f") / half)
    angles = np.arange(len(x), dtype="f")[:, None, None] * freq[None, None, :]
    a, b = x[..., :half], x[..., half : 2 * half]
    cs, sn = np.cos(angles), np.sin(angles)
    return np.concatenate((a * cs - b * sn, a * sn + b * cs, x[..., 2 * half :]), axis=-1)


def attention(q, k, v, mode="composed"):
    groups = q.shape[1] // k.shape[1]
    if mode == "gather":
        # Deliberately slow, head-by-head definition.
        out = np.empty_like(q)
        for t in range(len(q)):
            for h in range(q.shape[1]):
                scores = k[: t + 1, h // groups] @ q[t, h] / np.sqrt(q.shape[-1])
                probs = np.exp(scores - scores.max())
                out[t, h] = (probs / probs.sum()) @ v[: t + 1, h // groups]
        return out
    if mode != "composed":
        raise ValueError("unsupported reference mode")
    scores = np.einsum("thd,shd->hts", q, k.repeat(groups, axis=1)) / np.sqrt(q.shape[-1])
    scores[:, np.triu_indices(len(q), 1)[0], np.triu_indices(len(q), 1)[1]] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("hts,shd->thd", probs, v.repeat(groups, axis=1))


class Reference:
    def __init__(self, weights, mode="composed"):
        self.w, self.c, self.mode = weights, weights.cfg, mode

    def linear(self, x, key):
        n, _ = self.w.entries[key]["shape"]
        y = np.empty((len(x), n), dtype="f")
        for i in range(0, n, 1024):
            a = self.w.array(key, slice(i, i + 1024))
            y[:, i : i + len(a)] = x @ a.T
        return y

    def layer(self, i, x, inspect=None):
        c = self.c
        p = f"layers.{i}."
        get = self.w.array
        norm = rms(x, get(p + "input_layernorm.weight"), c.eps)
        a = p + ("self_attn." if c.full(i) else "linear_attn.")

        def proj(name):
            return self.linear(norm, a + name + ".weight")

        if c.full(i):
            q, gate = np.split(proj("q_proj").reshape(len(x), c.n_head, c.head_dim * 2), 2, axis=-1)
            k = proj("k_proj").reshape(len(x), c.n_kv, c.head_dim)
            v = proj("v_proj").reshape(k.shape)
            q = rotary(rms(q, get(a + "q_norm.weight"), c.eps), c)
            k = rotary(rms(k, get(a + "k_norm.weight"), c.eps), c)
            y = attention(q, k, v, self.mode) * sigmoid(gate)
            if inspect is not None:
                inspect.update(q=q, gate=gate, k=k, v=v, y=y)
            output = "o_proj"
        else:
            d, heads = c.linear_dim, c.linear_v
            before = proj("in_proj_qkv")
            hist = np.pad(before, ((3, 0), (0, 0)))
            kernel = get(a + "conv1d.weight").reshape(c.conv_dim, 4)
            conv = sum(hist[j : j + len(x)] * kernel[:, j] for j in range(4))
            u = (conv * sigmoid(conv)).reshape(len(x), -1, d)
            q, k, v = np.split(u, [c.linear_k, 2 * c.linear_k], axis=1)

            def unit(z):
                z = z / np.sqrt((z * z).sum(axis=-1, keepdims=True) + 1.0e-6)
                return z.repeat(heads // c.linear_k, axis=1)

            q, k = unit(q) / np.float32(np.sqrt(d)), unit(k)
            beta = sigmoid(proj("in_proj_b"))
            alpha = np.logaddexp(0, proj("in_proj_a") + get(a + "dt_bias"))
            decay = np.exp(-np.exp(get(a + "A_log")) * alpha)
            # Mathematical [K,V] orientation, independent of CUDA's physical layout.
            state = np.zeros((heads, d, d), np.float32)
            y = np.zeros_like(v)
            for t in range(len(x)):
                state *= decay[t, :, None, None]
                old = np.einsum("hi,hij->hj", k[t], state)
                update = (v[t] - old) * beta[t, :, None]
                state += k[t, :, :, None] * update[:, None, :]
                y[t] = np.einsum("hi,hij->hj", q[t], state)
            z = proj("in_proj_z").reshape(y.shape)
            y = rms(y, get(a + "norm.weight"), c.eps, 0) * (z * sigmoid(z))
            if inspect is not None:
                inspect.update(history=hist[-3:], state=state, y=y)
            output = "out_proj"
        x = x + self.linear(y.reshape(len(x), -1), a + output + ".weight")
        if inspect is not None:
            inspect.update(norm=norm, residual=x)
        mid = rms(x, get(p + "post_attention_layernorm.weight"), c.eps)
        gate, up = [self.linear(mid, p + "mlp." + name + "_proj.weight") for name in ("gate", "up")]
        return x + self.linear(gate * sigmoid(gate) * up, p + "mlp.down_proj.weight")

    def forward(self, tokens, trace=None, all_rows=False):
        x = self.w.array("embed_tokens.weight", np.array(tokens, dtype=np.int32))
        for i in range(self.c.n_layer):
            x = self.layer(i, x)
            if trace is not None:
                trace(i, x)
        x = rms(x if all_rows else x[-1:], self.w.array("norm.weight"), self.c.eps)
        logits = self.linear(x, "embed_tokens.weight")
        return logits if all_rows else logits[0]
