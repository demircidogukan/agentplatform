"""Per-turn instruction selection.

fill():   strategy per instruction → [predicate | semantic prefilter | LLM relevance check
          (per-instruction fan-out or one batch request)] in parallel with glossary
          selection → link resolution (triggers / requires / blocks / overrides).
prepare_tools(): score tools against the conversation and pick the tool catalog.
update(): after tools ran → re-check instructions gated on those tools, fold in
          instructions the tools returned, lexical glossary hits from tool output,
          reselect tools.
prune():  after the turn, keep the active set bounded.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from . import events
from .config import Importance, ReasoningLevel, Settings
from .llm_client import LLMClient
from .prefilter import GlossarySelector, SemanticPrefilter, score_tools
from .prompts import decision_question, decision_state, relevance_prompt, render_conversation, render_line, text_of
from .definitions import ContextValue, Evaluation, Instruction, Link


class RelevanceSchema(BaseModel):
    tldr: str
    s: int


class Strategy(IntEnum):
    ALWAYS = 1  # in play without any relevance work (small inventory)
    SEMANTIC = 2  # embedding prefilter only → active set ("use your judgment")
    LLM_CHECK = 3  # a real per-turn verdict (per-instruction LLM or batch model)


@dataclass
class TurnContext:
    """Everything one turn computes. Lives in memory for the duration of a run."""

    messages: list[BaseMessage]
    session: dict[str, Any]  # persisted: active_set, evicted, terms, summary, ...
    state: dict[str, Any] = field(default_factory=dict)  # the agent's graph state (vars, ...)
    runtime_context: Any = None
    reasoning_level: ReasoningLevel = ReasoningLevel.MEDIUM
    context_values: list[tuple[ContextValue, Any]] = field(default_factory=list)
    matched: list[Evaluation] = field(default_factory=list)  # selected for this turn
    active_set: set[str] = field(default_factory=set)  # sticky session set (ids)
    overridden: list[Instruction] = field(default_factory=list)
    blocked: set[str] = field(default_factory=set)
    terms: dict[str, int] = field(default_factory=dict)
    rendered_term_ids: set[str] = field(default_factory=set)
    tool_scores: dict[str, float] = field(default_factory=dict)
    available_tools: list[str] = field(default_factory=list)
    executed_tools: list[str] = field(default_factory=list)
    rechecked_after: set[str] = field(default_factory=set)
    tool_returned_instructions: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    check_reply: bool = False
    check_tool_calls: bool = False
    step_notes: str | None = None
    directives: list[str] = field(default_factory=list)
    steps: int = 0
    last_visible_at: float | None = None
    giving_up: bool = False
    all_tools: list[Any] = field(default_factory=list)
    tools_prepared: bool = False  # tool scoring runs once, at the first model call
    started_at: float = field(default_factory=time.monotonic)

    @property
    def summary(self) -> str | None:
        return self.session.get("summary")

    @property
    def vars(self) -> dict[str, Any]:
        return self.state.get("vars") or {}

    def user_messages(self) -> list[tuple[str, int]]:
        out, n = [], 0
        for m in self.messages:
            if isinstance(m, HumanMessage):
                out.append((f"user: {text_of(m)}", n))
                n += 1
        return out


class InstructionSelector:
    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        instructions: Sequence[Instruction],
        links: Sequence[Link],
        prefilter: SemanticPrefilter,
        glossary: GlossarySelector,
        agent_description: str,
    ) -> None:
        self._llm = llm
        self._s = settings
        self.instructions = {i.id: i for i in instructions if i.enabled}
        self._links = list(links)
        self._prefilter = prefilter
        self._glossary = glossary
        self._agent_description = agent_description

    # ── link helpers ───────────────────────────────────────────────────────
    def _links_of(self, kind: str, *, source: str | None = None, target: str | None = None) -> list[Link]:
        return [l for l in self._links if l.kind == kind and (source is None or l.source == source) and (target is None or l.target == target)]

    def _is_required(self, ins: Instruction) -> bool:
        return bool(self._links_of("requires", target=ins.id))

    def _has_overrides(self, ins: Instruction) -> bool:
        return bool(self._links_of("overrides", source=ins.id) or self._links_of("overrides", target=ins.id))

    def _blocks_others(self, ins: Instruction) -> bool:
        return bool(self._links_of("blocks", source=ins.id))

    def _raises_level(self, ins: Instruction, ctx: TurnContext) -> bool:
        return ins.reasoning_level is not None and ins.reasoning_level > ctx.reasoning_level

    def always_in_prompt(self, ins: Instruction) -> bool:
        """Bare cross-referential instructions ("for anything else..."): always in the
        prompt, never selected."""
        return bool(ins.refers_to_other_instructions) and not (
            ins.tools or ins.tags or ins.check_reply or ins.check_tool_calls or ins.reasoning_level
            or self._is_required(ins) or self._has_overrides(ins) or self._blocks_others(ins) or ins.exact
        )

    # ── strategy: reasoning level × importance ──────────────────────────────
    def strategy(self, ins: Instruction, ctx: TurnContext) -> Strategy:
        batched = self._llm.routes.batch_relevance is not None
        level, imp = ctx.reasoning_level, ins.importance
        if level == ReasoningLevel.MIN:
            s = Strategy.SEMANTIC
        elif level == ReasoningLevel.LOW:
            s = Strategy.LLM_CHECK if (imp == Importance.HIGH and batched) else Strategy.SEMANTIC
        elif level == ReasoningLevel.MEDIUM:
            s = Strategy.LLM_CHECK if imp == Importance.HIGH or (imp == Importance.NORMAL and batched) else Strategy.SEMANTIC
        else:  # HIGH, MAX
            s = Strategy.SEMANTIC if imp == Importance.LOW else Strategy.LLM_CHECK

        if s < Strategy.LLM_CHECK:
            if (
                ins.tags
                or self._is_required(ins)
                or self._has_overrides(ins)
                or self._blocks_others(ins)
                or (level >= ReasoningLevel.MEDIUM and ins.tools)
                or self._raises_level(ins, ctx)
                or ins.check_reply
                or ins.check_tool_calls
                or ins.refers_to_other_instructions
            ):
                return Strategy.LLM_CHECK
            if len(self.instructions) <= self._s.small_inventory_threshold:
                return Strategy.ALWAYS
        return s

    # ── evaluators ─────────────────────────────────────────────────────────
    def _queries(self, ctx: TurnContext) -> list[tuple[str, int | None]]:
        cumulative = render_conversation([m for m in ctx.messages if render_line(m)], ctx.summary)
        seen: dict[str, int | None] = {}
        for text, offset in [(cumulative, None), *ctx.user_messages()]:
            if text and (text not in seen or (offset is not None and (seen[text] is None or offset > seen[text]))):
                seen[text] = offset
        return list(seen.items())

    def _context_for(self, ins: Instruction, ctx: TurnContext) -> str:
        """Other-instruction / requirement context a verdict needs."""
        parts = []
        if ins.refers_to_other_instructions:
            others = [o for o in self.instructions.values()
                      if o.id != ins.id and (o.id in ctx.active_set or o.importance == Importance.LOW)]
            if others:
                parts.append("Other instructions of this agent:\n" + "\n".join(f"- {o.one_line()}" for o in others[:20]))
        reqs = [self.instructions[l.target] for l in self._links_of("requires", source=ins.id) if l.target in self.instructions]
        if reqs:
            parts.append("This instruction only applies together with:\n" + "\n".join(f"- {r.one_line()}" for r in reqs))
        return ("\n\n" + "\n\n".join(parts)) if parts else ""

    async def _relevance_check(self, instructions: list[Instruction], ctx: TurnContext) -> list[Evaluation]:
        if not instructions:
            return []
        conversation = render_conversation(ctx.messages, ctx.summary)
        # Batch model: one request for the whole set when no per-instruction reasoning is
        # wanted (level ≤ MEDIUM), and at HIGH for everything but HIGH-importance ones.
        use_batch = self._llm.routes.batch_relevance is not None and ctx.reasoning_level <= ReasoningLevel.HIGH
        batched: list[Instruction] = []
        fanned: list[Instruction] = []
        for ins in instructions:
            if use_batch and (ctx.reasoning_level <= ReasoningLevel.MEDIUM or ins.importance != Importance.HIGH):
                batched.append(ins)
            else:
                fanned.append(ins)

        async def by_batch() -> list[Evaluation]:
            if not batched:
                return []
            answers = await self._llm.decide(
                decision_state(conversation, self._agent_description),
                {i.id: decision_question(i, self._context_for(i, ctx).strip()) for i in batched},
            )
            out = []
            for i in batched:
                p = float(answers.get(i.id, {}).get("noul", 0.0))
                out.append(Evaluation(i, p >= self._s.batch_probability_threshold, p,
                                      f"Judged {p:.0%} likely to be relevant to your next response.", "batch"))
            return out

        async def one(ins: Instruction) -> Evaluation:
            res = await self._llm.schematic(
                "relevance_check", self._llm.routes.relevance, RelevanceSchema,
                relevance_prompt(conversation, ins, with_tldr=ctx.reasoning_level >= ReasoningLevel.HIGH,
                                 extra=self._context_for(ins, ctx)),
            )
            return Evaluation(ins, res.s >= self._s.relevance_score_threshold, res.s / 5,
                              res.tldr or f"Rated {res.s * 2}/10 in relevance.", "llm")

        results = await asyncio.gather(by_batch(), *(one(i) for i in fanned))
        return [*results[0], *results[1:]]

    async def _predicates(self, instructions: list[Instruction], ctx: TurnContext) -> list[Evaluation]:
        """The instructions that decide for themselves: predicates and similarity."""
        out = []
        # Notes the host adds for one run ("continue-…") are not something the user said.
        said = next((text_of(m) for m in reversed(ctx.messages)
                     if isinstance(m, HumanMessage) and not str(m.id or "").startswith("continue-")), "")
        for ins in instructions:
            if ins.similar is not None:
                try:
                    score = await self._llm.similarity(said, ins.similar.examples)
                except Exception as exc:
                    score = 0.0
                    events.emit("warning", where="similarity", instruction=ins.id, error=str(exc))
                ok = score >= ins.similar.threshold
                out.append(Evaluation(ins, ok, score,
                                      f"Similarity {score:.2f} (threshold {ins.similar.threshold:.2f})." if ok else "",
                                      "similarity"))
                continue
            try:
                ok = bool(ins.predicate(ctx))  # type: ignore[misc]
            except Exception as exc:
                ok = False
                events.emit("warning", where="predicate", instruction=ins.id, error=str(exc))
            out.append(Evaluation(ins, ok, 1.0 if ok else 0.0, "Its condition holds." if ok else "", "predicate"))
        return out

    async def _semantic(self, instructions: list[Instruction], ctx: TurnContext) -> list[Evaluation]:
        floors = {iid: int(off) for iid, off in ctx.session.get("evicted", {}).items()}
        found = await self._prefilter.recall(instructions, self._queries(ctx), floors)
        return [Evaluation(i, ok, score, "This may or may not be relevant right now - use your judgment.", "semantic")
                for i, ok, score in found]

    # ── fill: initial preparation ──────────────────────────────────────────
    async def fill(self, ctx: TurnContext) -> None:
        """Instruction selection and glossary selection, in parallel. Tool scoring
        needs the agent's tool list, which a middleware only sees at the first model
        call, so it runs there (`prepare_tools`)."""
        ctx.active_set = {iid for iid in ctx.session.get("active_set", {}) if iid in self.instructions}
        evaluations = await self._run(list(self.instructions.values()), ctx, with_glossary=True)
        self._record(ctx, evaluations, append=False)

    async def prepare_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        await self._score_tools(ctx, tools)
        self._select_tools(ctx, tools)

    async def _run(self, instructions: list[Instruction], ctx: TurnContext, *, with_glossary: bool = False) -> list[Evaluation]:
        candidates = [
            i for i in instructions
            if (i.importance != Importance.LOW or self._raises_level(i, ctx) or self._is_required(i)
                or self._has_overrides(i) or self._blocks_others(i) or i.exact)
            and not self.always_in_prompt(i)
        ]
        predicate, semantic, llm, always = [], [], [], []
        for ins in candidates:
            if ins.exact:
                predicate.append(ins)
                continue
            s = self.strategy(ins, ctx)
            if s == Strategy.ALWAYS:
                if ins.id not in ctx.active_set:
                    always.append(ins)
                continue
            if ins.id not in ctx.active_set:
                semantic.append(ins)
            if s == Strategy.LLM_CHECK:
                llm.append(ins)

        events.stage(
            "selection.plan",
            reasoning_level=ctx.reasoning_level.name,
            predicate=[i.id for i in predicate], semantic=[i.id for i in semantic],
            llm_check=[i.id for i in llm], always=[i.id for i in always],
            always_in_prompt=[i.id for i in self.instructions.values()
                              if i.importance == Importance.LOW or self.always_in_prompt(i)],
        )

        jobs: list[Any] = [self._semantic(semantic, ctx), self._relevance_check(llm, ctx)]
        if with_glossary:
            jobs.append(self._load_glossary(ctx))
        results = await asyncio.gather(*jobs)
        found, checked = results[0], results[1]
        by_predicate = await self._predicates(predicate, ctx)

        events.stage("selection.semantic", results=[
            {"instruction": e.instruction.id, "relevant": e.relevant, "score": round(e.score, 3)} for e in found])
        events.stage("selection.checked", results=[
            {"instruction": e.instruction.id, "relevant": e.relevant, "score": round(e.score, 3), "by": e.source, "why": e.reasoning}
            for e in checked + by_predicate])

        turn = [e for e in checked + by_predicate if e.relevant]
        turn_ids = {e.instruction.id for e in turn}
        admitted = [e for e in found if e.relevant and e.instruction.id not in turn_ids]
        admitted += [Evaluation(i, True, 0.0, "Few instructions: always considered.", "always")
                     for i in always if i.id not in turn_ids]
        # Semantic evidence only admits to the active set; the turn verdict comes from
        # the LLM check / predicate.
        return turn + [Evaluation(e.instruction, e.relevant, e.score, e.reasoning, "active:" + e.source) for e in admitted]

    async def _score_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        cumulative = render_conversation(ctx.messages, ctx.summary)
        last = ctx.user_messages()[-1][0] if ctx.user_messages() else ""
        ctx.tool_scores = await score_tools(self._llm, tools, [q for q in dict.fromkeys([cumulative, last]) if q])

    async def _load_glossary(self, ctx: TurnContext) -> None:
        session_terms = dict(ctx.session.get("terms", {}))
        last_seen = int(ctx.session.get("glossary_offset", -1))
        new = [(t, o) for t, o in ctx.user_messages() if o > last_seen]
        instruction_texts = [i.render() for i in self.instructions.values()]
        ctx.terms = await self._glossary.recall(session_terms, new, instruction_texts)
        if new:
            ctx.session["glossary_offset"] = new[-1][1]
        ctx.session["terms"] = ctx.terms
        events.stage("glossary", terms=sorted(ctx.terms))

    # ── link resolution ────────────────────────────────────────────────────
    def _record(self, ctx: TurnContext, evaluations: list[Evaluation], *, append: bool) -> None:
        turn = {e.instruction.id: e for e in (ctx.matched if append else [])}
        for e in evaluations:
            if not e.source.startswith("active:"):
                turn[e.instruction.id] = e
        active = set(ctx.active_set) | {e.instruction.id for e in evaluations if e.source.startswith("active:")}

        # blocks ⇄ triggers ⇄ requires until stable
        blocked: set[str] = set()
        while True:
            changed = True
            while changed:  # triggers
                changed = False
                for link in self._links:
                    if (link.kind == "triggers" and link.source in turn and link.target not in turn
                            and link.target in self.instructions and link.target not in blocked):
                        turn[link.target] = Evaluation(self.instructions[link.target], True, 1.0,
                                                       f"Triggered by {link.source}.", "triggered")
                        changed = True
            changed = True
            while changed:  # requires: drop instructions whose requirements are not in play
                changed = False
                in_play = set(turn) | active
                for iid in list(turn):
                    reqs = self._links_of("requires", source=iid)
                    if reqs and not all(r.target in in_play and r.target not in blocked for r in reqs):
                        turn.pop(iid)
                        changed = True
            new_blocked = {l.target for l in self._links if l.kind == "blocks" and l.source in turn}
            if new_blocked <= blocked:
                break
            blocked |= new_blocked
            for iid in blocked:
                turn.pop(iid, None)
                active.discard(iid)

        # overrides: by link, then by numeric priority
        overridden: set[str] = set()
        for link in self._links:
            if link.kind == "overrides" and link.source in turn and link.target in turn:
                overridden.add(link.target)
        survivors = {iid: e for iid, e in turn.items() if iid not in overridden}
        direct = [e for e in survivors.values() if e.source != "triggered"]
        if direct:
            top = max(e.instruction.priority for e in direct)
            for iid, e in list(survivors.items()):
                if e.source != "triggered" and e.instruction.priority < top:
                    overridden.add(iid)
                    survivors.pop(iid)

        ctx.matched = sorted(survivors.values(), key=lambda e: (-e.instruction.priority, e.instruction.id))
        ctx.overridden = [turn[iid].instruction for iid in sorted(overridden) if iid in turn]
        ctx.blocked = blocked
        ctx.active_set = active | set(survivors)  # selected instructions join the active set

        # side effects of selected instructions: level, checks, tags
        for e in ctx.matched:
            if e.instruction.reasoning_level and e.instruction.reasoning_level > ctx.reasoning_level:
                ctx.reasoning_level = e.instruction.reasoning_level
            ctx.check_reply |= e.instruction.check_reply
            ctx.check_tool_calls |= e.instruction.check_tool_calls
            if e.instruction.tags:
                ctx.session["tags"] = sorted(set(ctx.session.get("tags", [])) | e.instruction.tags)

        now = len(ctx.user_messages())
        stored = dict(ctx.session.get("active_set", {}))
        for iid in ctx.active_set:
            if not iid.startswith("<tool-instruction"):
                stored[iid] = now
        for iid in blocked:
            stored.pop(iid, None)
        ctx.session["active_set"] = stored

        events.stage(
            "selection.resolved",
            selected=[{"instruction": e.instruction.id, "by": e.source, "why": e.reasoning} for e in ctx.matched],
            active_set=sorted(ctx.active_set),
            overridden=[i.id for i in ctx.overridden],
            blocked=sorted(blocked),
            reasoning_level=ctx.reasoning_level.name,
        )

    # ── tools ───────────────────────────────────────────────────────────────
    def _select_tools(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        names = {t.name for t in tools}
        granted_by_blocked = {n for iid in ctx.blocked for n in self.instructions[iid].tools} if ctx.blocked else set()
        granted_elsewhere = {n for i in self.instructions.values() if i.id not in ctx.blocked for n in i.tools}
        names -= granted_by_blocked - granted_elsewhere

        def ranked(ids):
            return sorted(dict.fromkeys(i for i in ids if i in names), key=lambda n: (-ctx.tool_scores.get(n, 0.0), n))

        turn = ranked(n for e in ctx.matched for n in e.instruction.tools)
        session = ranked(n for iid in sorted(ctx.active_set) if iid in self.instructions for n in self.instructions[iid].tools)
        rest = ranked(names)
        limit = self._s.max_tools or len(names)
        selected: list[str] = []
        for bucket in (turn, session, rest):
            for n in bucket:
                if len(selected) < limit and n not in selected:
                    selected.append(n)
        ctx.available_tools = selected
        events.stage("tools.selected", turn_tools=turn, available=selected,
                     scores={k: round(v, 3) for k, v in sorted(ctx.tool_scores.items(), key=lambda kv: -kv[1])})

    # ── update: after a tool step ───────────────────────────────────────────
    async def update(self, ctx: TurnContext, tools: Sequence[Any]) -> None:
        executed = set(ctx.executed_tools) - ctx.rechecked_after
        ctx.rechecked_after |= executed
        matched_ids = {e.instruction.id for e in ctx.matched}
        gated = [i for i in self.instructions.values() if set(i.recheck_after_tools) & executed and i.id not in matched_ids]
        evaluations: list[Evaluation] = []
        if gated:
            # Instructions that require a re-checked one get another look too.
            ids = {i.id for i in gated}
            for link in self._links:
                if (link.kind == "requires" and link.target in ids and link.source in self.instructions
                        and link.source not in ids and link.source not in matched_ids):
                    gated.append(self.instructions[link.source])
                    ids.add(link.source)
            events.stage("selection.recheck", after_tools=sorted(executed), instructions=sorted(ids))
            by_predicate = await self._predicates([i for i in gated if i.exact], ctx)
            checked = await self._relevance_check([i for i in gated if not i.exact], ctx)
            evaluations = [e for e in by_predicate + checked if e.relevant]
        # Instructions a tool returned: this turn only. They live on the turn (ctx.matched),
        # never in self.instructions, which every conversation of the agent shares.
        for n, payload in enumerate(ctx.tool_returned_instructions, start=1):
            iid = f"<tool-instruction-{n}>"
            if iid in matched_ids:
                continue
            ins = Instruction(id=iid, when=payload.get("when"), then=payload.get("then") or payload.get("content", ""),
                              priority=payload.get("priority", 0))
            evaluations.append(Evaluation(ins, True, 1.0, f"Returned by tool {payload.get('_tool', '')}.", "tool"))
        if evaluations:
            self._record(ctx, evaluations, append=True)
        for out in ctx.tool_outputs:  # glossary: lexical only on tool output
            for tid in self._glossary.lexical(out):
                ctx.terms.setdefault(tid, len(ctx.user_messages()))
        ctx.tool_outputs.clear()
        self._select_tools(ctx, tools)

    # ── post-turn: prune the active set ──────────────────────────────────────
    def prune(self, ctx: TurnContext) -> None:
        stored: dict[str, int] = dict(ctx.session.get("active_set", {}))
        n = len(ctx.user_messages())
        last = int(ctx.session.get("last_prune", -10**9))
        if len(stored) <= self._s.active_set_high_water or n - last < self._s.min_user_messages_between_prunings:
            return
        keep = dict(sorted(stored.items(), key=lambda kv: -kv[1])[: self._s.active_set_target])
        evicted = dict(ctx.session.get("evicted", {}))
        for iid in stored.keys() - keep.keys():
            evicted[iid] = n - 1  # may only come back through a later user message
        ctx.session.update(active_set=keep, evicted=evicted, last_prune=n)
        events.stage("active_set.pruned", evicted=sorted(stored.keys() - keep.keys()))
