"""Embedding recall, as in Parlant 4's compass/matching:

- RuleRecaller: one L2-regularized logistic regression per rule, trained on the
  centered unit embeddings of the rule's own text + signals (positives) against
  its anti-signals (or other rules' texts). Recall = max decision over the
  conversation queries above a flat margin, or a [__pin__] exemplar within
  cosine 0.9.
- score_tools: centered cosine between tool texts and the conversation queries.
- GlossaryRecaller: lexical name/synonym hits + per-message embedding top-k,
  into a sticky per-session set.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .config import Settings
from .openrouter import OpenRouter
from .types import Rule, Term

PIN_PREFIX = "[__pin__]"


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
    pins: list[np.ndarray]


class RuleRecaller:
    def __init__(self, llm: OpenRouter, settings: Settings) -> None:
        self._llm = llm
        self._s = settings
        self._centroid: np.ndarray | None = None
        self._policies: dict[str, _Policy] = {}

    @staticmethod
    def _items(rule: Rule) -> list[tuple[str, bool]]:
        items = [(rule.render(), False)]
        for s in rule.signals:
            items.append((s[len(PIN_PREFIX):].strip(), True) if s.startswith(PIN_PREFIX) else (s, False))
        return items

    async def train(self, rules: Sequence[Rule]) -> None:
        """Offline (Parlant: `retrain` at startup), route embedding.rules."""
        ordered = sorted(rules, key=lambda r: r.id)
        pos_text, pos_owner, pos_is_content, pos_pin = [], [], [], []
        anti_text, anti_owner = [], []
        for i, rule in enumerate(ordered):
            for j, (text, pin) in enumerate(self._items(rule)):
                pos_text.append(text)
                pos_owner.append(i)
                pos_is_content.append(j == 0)
                pos_pin.append(pin)
            for a in rule.anti_signals:
                if a.strip():
                    anti_text.append(a.strip())
                    anti_owner.append(i)
        if not ordered:
            return
        vectors = np.asarray(await self._llm.embed(pos_text + anti_text, "embedding.rules"), dtype=np.float64)
        await asyncio.to_thread(
            self._fit, vectors, ordered, np.array(pos_owner), np.array(pos_is_content, dtype=bool),
            np.array(pos_pin, dtype=bool), np.array(anti_owner, dtype=int), len(pos_text),
        )

    def _fit(self, vectors, ordered, pos_owner, pos_is_content, pos_pin, anti_owner, n_pos) -> None:
        centroid = vectors.mean(axis=0)
        centered, c_valid = _units(vectors - centroid)
        raw, r_valid = _units(vectors)
        pos_u, pos_v = centered[:n_pos], c_valid[:n_pos]
        anti_u, anti_v = centered[n_pos:], c_valid[n_pos:]
        policies: dict[str, _Policy] = {}
        for i, rule in enumerate(ordered):
            own = pos_owner == i
            own_anti = anti_u[(anti_owner == i) & anti_v] if len(anti_owner) else np.zeros((0, centered.shape[1]))
            signal_pos = pos_u[own & ~pos_is_content & pos_v]
            all_pos = pos_u[own & pos_v]
            positives = signal_pos if own_anti.shape[0] and signal_pos.shape[0] else all_pos
            negatives = own_anti if own_anti.shape[0] else pos_u[~own & pos_v][:2000]
            if positives.shape[0] == 0 or negatives.shape[0] == 0:
                model, thr = _Logistic(np.zeros(centered.shape[1]), 0.0), float("inf")
            else:
                x = np.vstack([positives, negatives])
                y = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))])
                model, thr = _Logistic.fit(x, y, C=self._s.logistic_c), -self._s.recall_margin
            pins = [raw[k] for k in np.where(own & pos_pin & r_valid[:n_pos])[0]]
            policies[rule.id] = _Policy(model, thr, pins)
        self._centroid = centroid
        self._policies = policies

    async def recall(
        self,
        rules: Sequence[Rule],
        queries: list[tuple[str, int | None]],
        readmission_floor: dict[str, int],
    ) -> list[tuple[Rule, bool, float]]:
        """queries: (text, customer-message offset or None for the cumulative query)."""
        if not rules or not queries or self._centroid is None:
            return [(r, False, 0.0) for r in rules]
        texts = [q for q, _ in queries]
        offsets = np.array([-1 if o is None else o for _, o in queries])
        q = np.asarray(await self._llm.embed(texts, "embedding.rules"), dtype=np.float64)
        directions, d_valid = _units(q - self._centroid)
        raw, r_valid = _units(q)
        out = []
        for rule in rules:
            policy = self._policies.get(rule.id)
            if policy is None:
                out.append((rule, False, 0.0))
                continue
            floor = readmission_floor.get(rule.id)
            mask_d, mask_r = d_valid.copy(), r_valid.copy()
            if floor is not None:  # anti-flapping: only messages after eviction may readmit
                fresh = (offsets >= 0) & (offsets > floor)
                mask_d &= fresh
                mask_r &= fresh
            margin = float("-inf")
            if mask_d.any():
                margin = float(policy.model.decision(directions[mask_d]).max()) - policy.threshold
            pin = max((float((raw[mask_r] @ p).max()) for p in policy.pins), default=None) if mask_r.any() and policy.pins else None
            relevant = margin > 0 or (pin is not None and pin > self._s.pin_epsilon)
            score = 1 / (1 + np.exp(-margin)) if np.isfinite(margin) else 0.0
            out.append((rule, relevant, float(score)))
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


async def score_tools(llm: OpenRouter, tools: Sequence[Any], queries: list[str]) -> dict[str, float]:
    """Parlant ToolRecaller.prepare (route embedding.tools)."""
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


class GlossaryRecaller:
    """Sticky per-session working set {term_id: offset of last hit}."""

    def __init__(self, llm: OpenRouter, settings: Settings, terms: Sequence[Term]) -> None:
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

    async def recall(self, session_terms: dict[str, int], new_messages: list[tuple[str, int]], rule_texts: list[str]) -> dict[str, int]:
        if self.small:
            return {tid: 0 for tid in self.terms}
        terms = dict(session_terms)
        for text, offset in new_messages:
            for tid in self.lexical(text):
                terms[tid] = offset
        for text in rule_texts:  # rule content names terms the customer never typed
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
