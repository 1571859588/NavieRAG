"""
generator.py – LLM generation via any OpenAI-compatible API.
"""

from __future__ import annotations

import os
from typing import List

from openai import OpenAI


class LLMGenerator:
    """Wraps an OpenAI-compatible chat endpoint for answer generation."""

    def __init__(self, api_base: str, api_key: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 1024):
        self.client = OpenAI(
            base_url=api_base,
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str) -> str:
        """Call the LLM and return the text response."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()
