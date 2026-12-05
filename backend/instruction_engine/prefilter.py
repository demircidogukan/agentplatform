"""Embedding-based selection:

- SemanticPrefilter: one L2-regularized logistic regression per instruction, trained on
  the centered unit embeddings of the instruction's text + trigger examples (positives)
  against its non-trigger examples (or other instructions' texts). An instruction is
  found when the best decision over the conversation queries clears a flat margin, or
  an "[always]" example is within cosine 0.9 of a user message.
- score_tools: centered cosine between tool texts and the conversation queries.
- GlossarySelector: lexical name/synonym hits + per-message embedding top-k, into a
  sticky per-session set.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .config import Settings
from .llm_client import LLMClient
from .definitions import ALWAYS_PREFIX, GlossaryTerm, Instruction



def _units(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    out = np.zeros_like(rows)
    out[valid] = rows[valid] / norms[valid]
    return out, valid


@dataclass
class _Logistic:
    w: np.ndarray
    b: float

    @staticmethod
    def fit(x: np.ndarray, y: np.ndarray, C: float, iterations: int = 1000, lr: float = 1.0) -> "_Logistic":
        n, d = x.shape
        pos = max(1.0, float(y.sum()))
        neg = max(1.0, n - pos)
        sw = np.where(y == 1.0, n / (2 * pos), n / (2 * neg))  # class_weight="balanced"
        mass = float(sw.sum()) or 1.0
        w = np.zeros(d)
        b = 0.0
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
            err = sw * (p - y)
            w -= lr * (C * (x.T @ err) / mass + w)
            b -= lr * (C * float(err.sum()) / mass)
        return _Logistic(w, b)

    def decision(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.b


@dataclass
class _Policy:
    model: _Logistic
    threshold: float
    always_examples: list[np.ndarray]


class SemanticPrefilter:
    def __init__(self, llm: LLMClient, settings: Settings) -> None:
        self._llm = llm
        self._s = settings
        self._centroid: np.ndarray | None = None
        self._policies: dict[str, _Policy] = {}

    @staticmethod
    def _items(instruction: Instruction) -> list[tuple[str, bool]]:
        items = [(instruction.render(), False)]
        for s in instruction.trigger_examples:
            items.append((s[len(ALWAYS_PREFIX):].strip(), True) if s.startswith(ALWAYS_PREFIX) else (s, False))
        return items

    async def train(self, instructions: Sequence[Instruction]) -> None:
        """At startup, route embedding.instructions."""
        ordered = sorted(instructions, key=lambda r: r.id)
        pos_text, pos_owner, pos_is_content, pos_always = [], [], [], []
        anti_text, anti_owner = [], []
        for i, instruction in enumerate(ordered):
            for j, (text, always_hit) in enumerate(self._items(instruction)):
                pos_text.append(text)
                pos_owner.append(i)
                pos_is_content.append(j == 0)
                pos_always.append(always_hit)
            for a in instruction.non_trigger_examples:
                if a.strip():
                    anti_text.append(a.strip())
                    anti_owner.append(i)
        if not ordered:
            return
        vectors = np.asarray(await self._llm.embed(pos_text + anti_text, "embedding.instructions"), dtype=np.float64)
        await asyncio.to_thread(
            self._fit, vectors, ordered, np.array(pos_owner), np.array(pos_is_content, dtype=bool),
            np.array(pos_always, dtype=bool), np.array(anti_owner, dtype=int), len(pos_text),
        )

    def _fit(self, vectors, ordered, pos_owner, pos_is_content, pos_always, anti_owner, n_pos) -> None:
        centroid = vectors.mean(axis=0)
        centered, c_valid = _units(vectors - centroid)
        raw, r_valid = _units(vectors)
        pos_u, pos_v = centered[:n_pos], c_valid[:n_pos]
        anti_u, anti_v = centered[n_pos:], c_valid[n_pos:]
        policies: dict[str, _Policy] = {}
        for i, instruction in enumerate(ordered):
            own = pos_owner == i
            own_anti = anti_u[(anti_owner == i) & anti_v] if len(anti_owner) else np.zeros((0, centered.shape[1]))
            example_pos = pos_u[own & ~pos_is_content & pos_v]
            all_pos = pos_u[own & pos_v]
            positives = example_pos if own_anti.shape[0] and example_pos.shape[0] else all_pos
            negatives = own_anti if own_anti.shape[0] else pos_u[~own & pos_v][:2000]
            if positives.shape[0] == 0 or negatives.shape[0] == 0:
                model, thr = _Logistic(np.zeros(centered.shape[1]), 0.0), float("inf")
            else:
                x = np.vstack([positives, negatives])
                y = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))])
                model, thr = _Logistic.fit(x, y, C=self._s.logistic_c), -self._s.prefilter_margin
            always_examples = [raw[k] for k in np.where(own & pos_always & r_valid[:n_pos])[0]]
            policies[instruction.id] = _Policy(model, thr, always_examples)
        self._centroid = centroid
        self._policies = policies

    async def recall(
        self,
        instructions: Sequence[Instruction],
        queries: list[tuple[str, int | None]],
        readmission_floor: dict[str, int],
    ) -> list[tuple[Instruction, bool, float]]:
        """queries: (text, user-message offset or None for the cumulative query)."""
        if not instructions or not queries or self._centroid is None:
            return [(r, False, 0.0) for r in instructions]
        texts = [q for q, _ in queries]
        offsets = np.array([-1 if o is None else o for _, o in queries])
        q = np.asarray(await self._llm.embed(texts, "embedding.instructions"), dtype=np.float64)
        directions, d_valid = _units(q - self._centroid)
        raw, r_valid = _units(q)
        out = []
        for instruction in instructions:
            policy = self._policies.get(instruction.id)
            if policy is None:
                out.append((instruction, False, 0.0))
                continue
            floor = readmission_floor.get(instruction.id)
            mask_d, mask_r = d_valid.copy(), r_valid.copy()
            if floor is not None:  # anti-flapping: only messages after eviction may readmit
                fresh = (offsets >= 0) & (offsets > floor)
                mask_d &= fresh
                mask_r &= fresh
            margin = float("-inf")
            if mask_d.any():
                margin = float(policy.model.decision(directions[mask_d]).max()) - policy.threshold
            always_hit = max((float((raw[mask_r] @ p).max()) for p in policy.always_examples), default=None) if mask_r.any() and policy.always_examples else None
            relevant = margin > 0 or (always_hit is not None and always_hit > self._s.always_example_similarity)
            score = 1 / (1 + np.exp(-margin)) if np.isfinite(margin) else 0.0
            out.append((instruction, relevant, float(score)))
        return out


def tool_text(tool: Any) -> str:
    sections = [f"# {tool.name}"]
    if getattr(tool, "description", None):
        sections.append(tool.description)
    try:
        props = (tool.args_schema.model_json_schema() if hasattr(tool.args_schema, "model_json_schema") else tool.args_schema or {}).get("properties", {})
    except Exception:
        props = {}
    if props:
        sections.append("Parameters:\n" + "\n".join(f"- {k}: {v.get('description', '')}".rstrip(": ") for k, v in sorted(props.items())))
    return "\n\n".join(sections)


async def score_tools(llm: LLMClient, tools: Sequence[Any], queries: list[str]) -> dict[str, float]:
    """Route embedding.tools."""
    if not tools or not queries:
        return {t.name: 0.0 for t in tools}
    tool_vecs, query_vecs = await asyncio.gather(
        llm.embed([tool_text(t) for t in tools], "embedding.tools"),
        llm.embed(queries, "embedding.tools"),
    )
    tv = np.asarray(tool_vecs, dtype=np.float64)
    qv = np.asarray(query_vecs, dtype=np.float64)
    centroid = tv.mean(axis=0)
    tu, t_valid = _units(tv - centroid)
    qu, q_valid = _units(qv - centroid)
    qu = qu[q_valid]
    if qu.shape[0] == 0:
        return {t.name: 0.0 for t in tools}
    return {t.name: (float((qu @ tu[i]).max()) if t_valid[i] else 0.0) for i, t in enumerate(tools)}


class GlossarySelector:
    """Sticky per-session working set {term_id: offset of last hit}."""

    def __init__(self, llm: LLMClient, settings: Settings, terms: Sequence[GlossaryTerm]) -> None:
        self._llm = llm
        self._s = settings
        self.terms = {t.id: t for t in terms}
        self._patterns = {
            t.id: re.compile(r"\b(" + "|".join(re.escape(n) for n in [t.name, *t.synonyms] if n) + r")\b", re.IGNORECASE)
            for t in terms
        }

    @property
    def small(self) -> bool:
        return len(self.terms) <= self._s.glossary_max_terms

    def lexical(self, text: str) -> set[str]:
        return {tid for tid, p in self._patterns.items() if p.search(text)}

    async def recall(self, session_terms: dict[str, int], new_messages: list[tuple[str, int]], instruction_texts: list[str]) -> dict[str, int]:
        if self.small:
            return {tid: 0 for tid in self.terms}
        terms = dict(session_terms)
        for text, offset in new_messages:
            for tid in self.lexical(text):
                terms[tid] = offset
        for text in instruction_texts:  # instruction content names terms the user never typed
            for tid in self.lexical(text):
                terms.setdefault(tid, 0)
        if new_messages:
            ids = list(self.terms)
            corpus = [f"{self.terms[i].name}: {self.terms[i].description}" for i in ids]
            tv, qv = await asyncio.gather(
                self._llm.embed(corpus, "embedding.glossary"),
                self._llm.embed([t for t, _ in new_messages], "embedding.glossary"),
            )
            tu, _ = _units(np.asarray(tv))
            qu, _ = _units(np.asarray(qv))
            sims = qu @ tu.T
            for row, (_, offset) in zip(sims, new_messages):
                for j in np.argsort(-row)[: self._s.glossary_k_per_message]:
                    if row[j] >= self._s.glossary_min_similarity:
                        terms[ids[j]] = max(offset, terms.get(ids[j], 0))
        if len(terms) > self._s.glossary_high_water:  # LRU prune down to the cap
            keep = sorted(terms.items(), key=lambda kv: -kv[1])[: self._s.glossary_max_terms]
            terms = dict(keep)
        return terms
