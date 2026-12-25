"""Offline text-only tokenizer using the checkpoint's own Jinja template."""

from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .qwen35_weights import ROOT

EOS = frozenset((248044, 248046))


def _error(message):
    raise ValueError(message)


class QwenTokenizer:
    def __init__(self, root=ROOT):
        root = Path(root)
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _error
        self.template = env.from_string((root / "chat_template.jinja").read_text(encoding="utf-8"))
        if {self.tok.token_to_id(s) for s in ("<|endoftext|>", "<|im_end|>")} != EOS:
            raise ValueError("unexpected EOS IDs")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def chat(self, messages, thinking=False):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if not messages or any(
            m.get("role") not in ("system", "assistant", "user")
            or not isinstance(m.get("content"), str)
            or m.get("tool_calls")
            for m in messages
        ):
            raise ValueError("only system/assistant/user text messages supported")
        text = self.template.render(
            messages=messages, add_generation_prompt=True, enable_thinking=thinking
        )
        return self.encode(text)

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)
