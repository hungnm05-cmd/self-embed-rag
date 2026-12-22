"""Pluggable single-LLM backend (OpenAI-compatible HTTP + deterministic offline PoC backend)."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LLMBackend(Protocol):
    """Minimal interface for a single generative LLM used for both embedding and Q&A."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        ...


class OpenAICompatibleLLM:
    """Calls any single chat-completion LLM endpoint (OpenAI, Ollama, vLLM, etc.)."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload, headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class OfflinePoCLLM:
    """Deterministic local LLM simulator for running the PoC and tests with zero API cost."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "SELF_EMBED_BASIS" in system_prompt:
            # Parse basis dimensions from the prompt and score keyword alignment deterministically.
            marker = "BASIS_JSON:"
            idx = user_prompt.find(marker)
            end_idx = user_prompt.find("\nTEXT:", idx)
            basis = json.loads(user_prompt[idx + len(marker) : end_idx].strip())
            text = user_prompt[end_idx + len("\nTEXT:") :].lower()
            scores = []
            for concept in basis:
                terms = [t.strip().lower() for t in concept.replace("/", " ").replace("-", " ").split() if t.strip()]
                hits = sum(1.0 for t in terms if t in text)
                scores.append(round(min(1.0, hits / max(1, len(terms)) + (0.05 if hits > 0 else 0.0)), 4))
            return json.dumps({"vector": scores})

        # Q&A mode: return grounded answer referencing the provided context lines.
        lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip().startswith("[doc:")]
        summary = " | ".join(lines[:2]) if lines else "No context found."
        return f"[Single-LLM Answer grounded in self-embedded context] {summary}"
