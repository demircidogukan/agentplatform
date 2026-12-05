"""Turn preparation (Parlant: compass/matcher.py + matching/* + relational_resolver.py).

fill():   strategy per rule → [code | recall (embedding) | rank (LLM fan-out or Jev batch)]
          in parallel with tool scoring and glossary recall → relationship resolution
          → tool catalog selection.
update(): after tools ran → re-rank rules gated on those tools, fold in rules the
          tools returned, lexical glossary hits from tool output, reselect tools.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage

from . import events
from .config import Effort, Settings, Weight
from .openrouter import OpenRouter
from .prompts import decision_question, decision_state, rank_prompt, render_conversation, render_line, text_of
from .recall import GlossaryRecaller, RuleRecaller, score_tools
from .types import ContextVariable, Evaluation, Relationship, Rule, Term

from pydantic import BaseModel


class RankSchema(BaseModel):
    tldr: str
    s: int


class Strategy(IntEnum):
    NONE = 1  # admitted to the discovered set without any relevance work
    RECALL = 2  # embedding recall only → discovered set ("use your judgment")
    RANK = 3  # a real per-turn verdict (LLM or Jev)


@dataclass
class TurnContext:
    """Everything one turn computes. Lives in memory for the duration of a run."""

    messages: list[BaseMessage]
    session: dict[str, Any]  # persisted: discovered, evicted, terms, summary, ...
    runtime_context: Any = None
    effort: Effort = Effort.MEDIUM
    context_variables: list[tuple[ContextVariable, Any]] = field(default_factory=list)
    matched: list[Evaluation] = field(default_factory=list)  # turn matches
    discovered: set[str] = field(default_factory=set)  # sticky session set (ids)
    deprioritized: list[Rule] = field(default_factory=list)
    excluded: set[str] = field(default_factory=set)
    terms: dict[str, int] = field(default_factory=dict)
    rendered_term_ids: set[str] = field(default_factory=set)
    tool_scores: dict[str, float] = field(default_factory=dict)
    available_tools: list[str] = field(default_factory=list)
    executed_tools: list[str] = field(default_factory=list)
    reevaluated_after: set[str] = field(default_factory=set)
    tool_returned_rules: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    message_review: bool = False
    tool_review: bool = False
    step_notes: str | None = None
    directives: list[str] = field(default_factory=list)
    steps: int = 0
    last_visible_at: float | None = None
    giving_up: bool = False
    all_tools: list[Any] = field(default_factory=list)

    @property
    def summary(self) -> str | None:
        return self.session.get("summary")

    def customer_messages(self) -> list[tuple[str, int]]:
        out, n = [], 0
        for m in self.messages:
            if isinstance(m, HumanMessage):
                out.append((f"customer: {text_of(m)}", n))
                n += 1
        return out


class Matcher:
    def __init__(
        self,
        llm: OpenRouter,
        settings: Settings,
        rules: Sequence[Rule],
        relationships: Sequence[Relationship],
        recaller: RuleRecaller,
        glossary: GlossaryRecaller,
        agent_description: str,
    ) -> None:
        self._llm = llm
        self._s = settings
        self.rules = {r.id: r for r in rules if r.enabled}
        self._rels = list(relationships)
        self._recaller = recaller
        self._glossary = glossary
        self._agent_description = agent_description

    # ── relationship helpers ───────────────────────────────────────────────
    def _rels_of(self, kind: str, *, source: str | None = None, target: str | None = None) -> list[Relationship]:
        return [r for r in self._rels if r.kind == kind and (source is None or r.source == source) and (target is None or r.target == target)]

    def _has_dependents(self, rule: Rule) -> bool:
        return bool(self._rels_of("dependency", target=rule.id))

    def _has_priority(self, rule: Rule) -> bool:
        return bool(self._rels_of("priority", source=rule.id) or self._rels_of("priority", target=rule.id))

    def _excludes(self, rule: Rule) -> bool:
        return bool(self._rels_of("exclusion", source=rule.id))

    def _raises_effort(self, rule: Rule, ctx: TurnContext) -> bool:
        return rule.effort is not None and rule.effort > ctx.effort

    def statically_included(self, rule: Rule) -> bool:
        """Bare cross-referential rules: always rendered, never matched."""
        return bool(rule.references_other_policies) and not (
            rule.tools or rule.labels or rule.message_review or rule.tool_review or rule.effort
            or self._has_dependents(rule) or self._has_priority(rule) or self._excludes(rule) or rule.matcher
        )

    # ── strategy (Parlant matcher._get_strategy) ───────────────────────────
    def strategy(self, rule: Rule, ctx: TurnContext) -> Strategy:
        batched = self._llm.routes.decision is not None
        e, w = ctx.effort, rule.weight
        if e == Effort.MIN:
            s = Strategy.RECALL
        elif e == Effort.LOW:
            s = Strategy.RANK if (w == Weight.HIGH and batched) else Strategy.RECALL
        elif e == Effort.MEDIUM:
            s = Strategy.RANK if w == Weight.HIGH or (w == Weight.MEDIUM and batched) else Strategy.RECALL
        else:  # HIGH, MAX
            s = Strategy.RECALL if w == Weight.LOW else Strategy.RANK

        if s < Strategy.RANK:
            if (
                rule.labels
                or self._has_dependents(rule)
                or self._has_priority(rule)
                or self._excludes(rule)
                or (e >= Effort.MEDIUM and rule.tools)
                or self._raises_effort(rule, ctx)
                or rule.message_review
                or rule.tool_review
                or rule.references_other_policies
            ):
                return Strategy.RANK
            if len(self.rules) <= self._s.small_inventory_threshold:
                return Strategy.NONE
        return s

    # ── evaluators ─────────────────────────────────────────────────────────
    def _queries(self, ctx: TurnContext) -> list[tuple[str, int | None]]:
        cumulative = render_conversation([m for m in ctx.messages if render_line(m)], ctx.summary)
        seen: dict[str, int | None] = {}
        for text, offset in [(cumulative, None), *ctx.customer_messages()]:
            if text and (text not in seen or (offset is not None and (seen[text] is None or offset > seen[text]))):
                seen[text] = offset
        return list(seen.items())

    def _context_for(self, rule: Rule, ctx: TurnContext) -> str:
        """Policy / dependency / entailment context a verdict needs (Parlant's add_*_context)."""
        parts = []
        if rule.references_other_policies:
            others = [r for r in self.rules.values() if r.id != rule.id and (r.id in ctx.discovered or r.weight == Weight.LOW)]
            if others:
                parts.append("Other policies of this agent:\n" + "\n".join(f"- {o.one_line()}" for o in others[:20]))
        deps = [self.rules[d.target] for d in self._rels_of("dependency", source=rule.id) if d.target in self.rules]
        if deps:
            parts.append("This rule only applies together with:\n" + "\n".join(f"- {d.one_line()}" for d in deps))
        return ("\n\n" + "\n\n".join(parts)) if parts else ""

    async def _rank(self, rules: list[Rule], ctx: TurnContext) -> list[Evaluation]:
        if not rules:
            return []
        conversation = render_conversation(ctx.messages, ctx.summary)
        # Jev: one request for the whole batch when no per-rule prose is wanted (effort ≤ MEDIUM),
        # and at HIGH for everything but HIGH-weight rules.
        use_decision = self._llm.routes.decision is not None and ctx.effort <= Effort.HIGH
        decided: list[Rule] = []
        fanned: list[Rule] = []
        for r in rules:
            if use_decision and (ctx.effort <= Effort.MEDIUM or r.weight != Weight.HIGH):
                decided.append(r)
            else:
                fanned.append(r)

        async def by_decision() -> list[Evaluation]:
            if not decided:
                return []
            answers = await self._llm.decide(
                decision_state(conversation, self._agent_description),
                {r.id: decision_question(r, self._context_for(r, ctx).strip()) for r in decided},
            )
            out = []
            for r in decided:
                p = float(answers.get(r.id, {}).get("noul", 0.0))
                out.append(Evaluation(r, p >= self._s.decision_probability_threshold, p,
                                      f"Judged {p:.0%} likely to be relevant to your next response.", "decision"))
            return out

        async def one(r: Rule) -> Evaluation:
            res = await self._llm.schematic(
                "matching.rank", self._llm.routes.rank, RankSchema,
                rank_prompt(conversation, r, with_tldr=ctx.effort >= Effort.HIGH, extra=self._context_for(r, ctx)),
            )
            return Evaluation(r, res.s >= self._s.rank_score_threshold, res.s / 5,
                              res.tldr or f"Ranked {res.s * 2}/10 in relevance.", "rank")

        results = await asyncio.gather(by_decision(), *(one(r) for r in fanned))
        return [*results[0], *results[1:]]

    def _code(self, rules: list[Rule], ctx: TurnContext) -> list[Evaluation]:
        out = []
        for r in rules:
            try:
                ok = bool(r.matcher(ctx))  # type: ignore[misc]
            except Exception as exc:
                ok = False
                events.emit("warning", where="code_matcher", rule=r.id, error=str(exc))
            out.append(Evaluation(r, ok, 1.0 if ok else 0.0, "Matched by code." if ok else "", "code"))
        return out

    async def _recall(self, rules: list[Rule], ctx: TurnContext) -> list[Evaluation]:
        floors = {rid: int(off) for rid, off in ctx.session.get("evicted", {}).items()}
        recalled = await self._recaller.recall(rules, self._queries(ctx), floors)
        return [Evaluation(r, ok, score, "This may or may not be relevant right now - use your judgment.", "recall")
                for r, ok, score in recalled]

    # ── fill: initial preparation ──────────────────────────────────────────
    async def fill(self, ctx: TurnContext) -> None:
        """Rule matching and glossary recall, in parallel. Tool scoring needs the
        agent's tool list, which a middleware only sees at the first model call,
        so it runs there (`prepare_tools`); its query embeddings are already
        cached by rule recall, so it costs only the (cached) tool texts."""
        ctx.discovered = {rid for rid in ctx.session.get("discovered", {}) if rid in self.rules}
        evaluations = await self._run(list(self.rules.values()), ctx, with_glossary=True)
        self._record(ctx, evaluations, append=False)

    async def prepare_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        await self._score_tools(ctx, tools)
        self._select_tools(ctx, tools)

    async def _run(self, rules: list[Rule], ctx: TurnContext, *, with_glossary: bool = False) -> list[Evaluation]:
        candidates = [
            r for r in rules
            if (r.weight != Weight.LOW or self._raises_effort(r, ctx) or self._has_dependents(r)
                or self._has_priority(r) or self._excludes(r) or r.matcher)
            and not self.statically_included(r)
        ]
        code, recall, rank, admit = [], [], [], []
        for r in candidates:
            if r.matcher is not None:
                code.append(r)
                continue
            s = self.strategy(r, ctx)
            if s == Strategy.NONE:
                if r.id not in ctx.discovered:
                    admit.append(r)
                continue
            if r.id not in ctx.discovered:
                recall.append(r)
            if s == Strategy.RANK:
                rank.append(r)

        events.stage(
            "matching.plan",
            effort=ctx.effort.name,
            code=[r.id for r in code], recall=[r.id for r in recall],
            rank=[r.id for r in rank], admit=[r.id for r in admit],
            always_rendered=[r.id for r in self.rules.values() if r.weight == Weight.LOW or self.statically_included(r)],
        )

        jobs: list[Any] = [self._recall(recall, ctx), self._rank(rank, ctx)]
        if with_glossary:
            jobs.append(self._load_glossary(ctx))
        results = await asyncio.gather(*jobs)
        recalled, ranked = results[0], results[1]
        coded = self._code(code, ctx)

        events.stage("matching.recall", results=[{"rule": e.rule.id, "relevant": e.relevant, "score": round(e.score, 3)} for e in recalled])
        events.stage("matching.rank", results=[{"rule": e.rule.id, "relevant": e.relevant, "score": round(e.score, 3), "by": e.source, "why": e.reasoning} for e in ranked + coded])

        turn = [e for e in ranked + coded if e.relevant]
        turn_ids = {e.rule.id for e in turn}
        admitted = [e for e in recalled if e.relevant and e.rule.id not in turn_ids]
        admitted += [Evaluation(r, True, 0.0, "Small inventory: always considered.", "admit") for r in admit if r.id not in turn_ids]
        # recall evidence for a RANK rule is only admission to the discovered set;
        # the turn verdict comes from rank/code.
        return turn + [Evaluation(e.rule, e.relevant, e.score, e.reasoning, "discover:" + e.source) for e in admitted]

    async def _score_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        cumulative = render_conversation(ctx.messages, ctx.summary)
        last = ctx.customer_messages()[-1][0] if ctx.customer_messages() else ""
        ctx.tool_scores = await score_tools(self._llm, tools, [q for q in dict.fromkeys([cumulative, last]) if q])

    async def _load_glossary(self, ctx: TurnContext) -> None:
        session_terms = dict(ctx.session.get("terms", {}))
        last_seen = int(ctx.session.get("glossary_offset", -1))
        new = [(t, o) for t, o in ctx.customer_messages() if o > last_seen]
        rule_texts = [r.render() for r in self.rules.values()]
        ctx.terms = await self._glossary.recall(session_terms, new, rule_texts)
        if new:
            ctx.session["glossary_offset"] = new[-1][1]
        ctx.session["terms"] = ctx.terms
        events.stage("glossary", terms=sorted(ctx.terms))

    # ── relationships (Parlant relational_resolver.resolve_turn_relationships) ──
    def _record(self, ctx: TurnContext, evaluations: list[Evaluation], *, append: bool) -> None:
        turn = {e.rule.id: e for e in (ctx.matched if append else [])}
        for e in evaluations:
            if not e.source.startswith("discover:"):
                turn[e.rule.id] = e
        discovered = set(ctx.discovered) | {e.rule.id for e in evaluations if e.source.startswith("discover:")}

        # exclusion ⇄ entailment ⇄ dependency until stable
        excluded: set[str] = set()
        while True:
            # entailment
            changed = True
            while changed:
                changed = False
                for rel in self._rels:
                    if rel.kind == "entailment" and rel.source in turn and rel.target not in turn and rel.target in self.rules and rel.target not in excluded:
                        turn[rel.target] = Evaluation(self.rules[rel.target], True, 1.0, f"Entailed by {rel.source}.", "entailed")
                        changed = True
            # dependency: drop rules whose targets are not active
            changed = True
            while changed:
                changed = False
                active = set(turn) | discovered
                for rid in list(turn):
                    deps = self._rels_of("dependency", source=rid)
                    if deps and not all(d.target in active and d.target not in excluded for d in deps):
                        turn.pop(rid)
                        changed = True
            new_excluded = {rel.target for rel in self._rels if rel.kind == "exclusion" and rel.source in turn}
            if new_excluded <= excluded:
                break
            excluded |= new_excluded
            for rid in excluded:
                turn.pop(rid, None)
                discovered.discard(rid)

        # priority: relational, then numeric
        deprioritized: set[str] = set()
        for rel in self._rels:
            if rel.kind == "priority" and rel.source in turn and rel.target in turn:
                deprioritized.add(rel.target)
        survivors = {rid: e for rid, e in turn.items() if rid not in deprioritized}
        non_entailed = [e for e in survivors.values() if e.source != "entailed"]
        if non_entailed:
            top = max(e.rule.priority for e in non_entailed)
            for rid, e in list(survivors.items()):
                if e.source != "entailed" and e.rule.priority < top:
                    deprioritized.add(rid)
                    survivors.pop(rid)

        ctx.matched = sorted(survivors.values(), key=lambda e: (-e.rule.priority, e.rule.id))
        ctx.deprioritized = [self.rules[rid] for rid in sorted(deprioritized) if rid in self.rules]
        ctx.excluded = excluded
        ctx.discovered = discovered | set(survivors)  # matched rules join the working set

        # effort / review / label side effects of turn matches
        for e in ctx.matched:
            if e.rule.effort and e.rule.effort > ctx.effort:
                ctx.effort = e.rule.effort
            ctx.message_review |= e.rule.message_review
            ctx.tool_review |= e.rule.tool_review
            if e.rule.labels:
                ctx.session.setdefault("labels", [])
                ctx.session["labels"] = sorted(set(ctx.session["labels"]) | e.rule.labels)

        now = len(ctx.customer_messages())
        disc = dict(ctx.session.get("discovered", {}))
        for rid in ctx.discovered:
            disc[rid] = now
        for rid in excluded:
            disc.pop(rid, None)
        ctx.session["discovered"] = disc

        events.stage(
            "matching.resolved",
            matched=[{"rule": e.rule.id, "by": e.source, "why": e.reasoning} for e in ctx.matched],
            discovered=sorted(ctx.discovered),
            deprioritized=[r.id for r in ctx.deprioritized],
            excluded=sorted(excluded),
            effort=ctx.effort.name,
        )

    # ── tools ───────────────────────────────────────────────────────────────
    def _select_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        names = {t.name for t in tools}
        granted_by_excluded = {n for rid in ctx.excluded for n in self.rules[rid].tools} if ctx.excluded else set()
        granted_elsewhere = {n for r in self.rules.values() if r.id not in ctx.excluded for n in r.tools}
        names -= granted_by_excluded - granted_elsewhere

        def ranked(ids):
            return sorted(dict.fromkeys(i for i in ids if i in names), key=lambda n: (-ctx.tool_scores.get(n, 0.0), n))

        turn = ranked(n for e in ctx.matched for n in e.rule.tools)
        session = ranked(n for rid in sorted(ctx.discovered) if rid in self.rules for n in self.rules[rid].tools)
        rest = ranked(names)
        selected: list[str] = []
        for bucket in (turn, session, rest):
            for n in bucket:
                if len(selected) < self._s.max_tools and n not in selected:
                    selected.append(n)
        ctx.available_tools = selected
        events.stage("tools.selected", turn_tools=turn, available=selected,
                     scores={k: round(v, 3) for k, v in sorted(ctx.tool_scores.items(), key=lambda kv: -kv[1])})

    # ── update: after a tool step ───────────────────────────────────────────
    async def update(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        executed = set(ctx.executed_tools) - ctx.reevaluated_after
        ctx.reevaluated_after |= executed
        matched_ids = {e.rule.id for e in ctx.matched}
        gated = [r for r in self.rules.values() if set(r.reevaluate_after_tools) & executed and r.id not in matched_ids]
        evaluations: list[Evaluation] = []
        if gated:
            events.stage("matching.reevaluate", after_tools=sorted(executed), rules=[r.id for r in gated])
            evaluations = [e for e in await self._rank(gated, ctx) if e.relevant]
        # rules returned by tools (Parlant ToolResult(rules=[...])): transient, this turn only
        for i, payload in enumerate(ctx.tool_returned_rules, start=1):
            rid = f"<tool-rule-{i}>"
            if rid in matched_ids:
                continue
            rule = Rule(id=rid, condition=payload.get("condition"), content=payload["content"],
                        priority=payload.get("priority", 0))
            self.rules.setdefault(rid, rule)
            evaluations.append(Evaluation(rule, True, 1.0, f"Returned by tool {payload.get('_tool', '')}.", "tool"))
        if evaluations:
            self._record(ctx, evaluations, append=True)
        # glossary: lexical only on tool output
        for out in ctx.tool_outputs:
            for tid in self._glossary.lexical(out):
                ctx.terms.setdefault(tid, len(ctx.customer_messages()))
        ctx.tool_outputs.clear()
        self._select_tools(ctx, tools)

    # ── post-turn: prune the discovered working set ──────────────────────────
    def prune(self, ctx: TurnContext) -> None:
        disc: dict[str, int] = dict(ctx.session.get("discovered", {}))
        n = len(ctx.customer_messages())
        last = int(ctx.session.get("last_prune", -10**9))
        if len(disc) <= self._s.discovered_high_water or n - last < self._s.min_customer_messages_between_prunings:
            return
        keep = dict(sorted(disc.items(), key=lambda kv: -kv[1])[: self._s.discovered_target])
        evicted = dict(ctx.session.get("evicted", {}))
        for rid in disc.keys() - keep.keys():
            evicted[rid] = n - 1  # may only come back through a later customer message
        ctx.session.update(discovered=keep, evicted=evicted, last_prune=n)
        events.stage("discovered.pruned", evicted=sorted(disc.keys() - keep.keys()))
