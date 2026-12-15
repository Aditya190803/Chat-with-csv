"""OpenCode Zen LLM adapter for PandasAI.

Talks to the OpenCode Zen OpenAI-compatible endpoint
(``POST {base_url}/chat/completions``) using the official ``openai`` client,
so no provider-specific SDK is involved.

Notes on the ``big-pickle`` model:
  * It is a *reasoning* model. It returns an extra ``reasoning_content`` field
    and the reasoning tokens are billed against ``max_tokens``. A small
    ``max_tokens`` therefore yields an empty or truncated ``content``, so the
    default here is deliberately generous (4096) — well above the ~1024 floor
    below which replies come back empty.
  * It is text-only: no vision, embeddings or audio.
"""

from __future__ import annotations

import os

from openai import OpenAI
from pandasai.llm.base import LLM

DEFAULT_BASE_URL = "https://opencode.ai/zen/v1"
DEFAULT_MODEL = "big-pickle"

# big-pickle spends part of its token budget on reasoning tokens before it emits
# any content, so never go below ~2048. PandasAI asks for Python code blocks,
# which need headroom on top of that.
DEFAULT_MAX_TOKENS = 4096


class OpenCodeZenLLM(LLM):
    """PandasAI LLM backed by OpenCode Zen (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        **client_kwargs,
    ) -> None:
        api_key = api_key or os.environ.get("OPENCODE_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENCODE_API_KEY is not set. Add it to your .env file "
                "(see .env.example) or export it in your environment."
            )

        base_url = base_url or os.environ.get("OPENCODE_BASE_URL") or DEFAULT_BASE_URL

        self.model = model
        self.max_tokens = max(max_tokens, 2048)
        self.temperature = temperature
        self.client = OpenAI(api_key=api_key, base_url=base_url, **client_kwargs)

    @property
    def type(self) -> str:
        return "opencode-zen"

    def call(self, instruction, context=None) -> str:
        prompt = instruction.to_string()

        memory = getattr(context, "memory", None) if context is not None else None
        messages = list(memory.to_openai_messages()) if memory else []
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # `reasoning_content` is intentionally ignored — only `content` carries
        # the answer/code PandasAI needs to execute.
        return response.choices[0].message.content or ""
