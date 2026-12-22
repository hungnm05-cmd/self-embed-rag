"""LLM-generated semantic basis embeddings (no separate embedding model)."""

from __future__ import annotations

import json
import math
import re
from typing import Sequence

from .llm import LLMBackend

DEFAULT_BASIS: tuple[str, ...] = (
    "authentication security token",
    "database sql storage migration",
    "api http proxy gateway",
    "deployment ci docker kubernetes",
    "pricing billing payment usdc",
    "performance latency cache memory",
    "testing unit regression bug",
    "documentation guide onboarding",
    "ai agent prompt llm",
    "error logging monitoring alert",
)


def l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [round(x / norm, 6) for x in vec]


def _parse_vector_json(raw: str, expected_dim: int) -> list[float]:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    payload = json.loads(match.group(0) if match else raw)
    vec = [float(x) for x in payload["vector"]]
    if len(vec) != expected_dim:
        raise ValueError(f"Expected {expected_dim} dimensions, got {len(vec)}")
    return l2_normalize(vec)


class SelfEmbedder:
    """Uses the generative LLM itself to project text into a normalized semantic vector."""

    SYSTEM_PROMPT = (
        "SELF_EMBED_BASIS: You are a deterministic semantic encoder. "
        "Score how strongly TEXT relates to each concept in BASIS_JSON on [0.0, 1.0]. "
        'Return ONLY valid JSON: {"vector": [float, ...]}.'
    )

    def __init__(self, llm: LLMBackend, basis: Sequence[str] = DEFAULT_BASIS) -> None:
        self.llm = llm
        self.basis = tuple(basis)

    def embed(self, text: str) -> list[float]:
        user_prompt = (
            f"BASIS_JSON: {json.dumps(list(self.basis))}\n"
            f"TEXT: {text.strip()[:2000]}"
        )
        raw = self.llm.complete(self.SYSTEM_PROMPT, user_prompt)
        return _parse_vector_json(raw, expected_dim=len(self.basis))
