"""Per-turn instruction selection. Only what an instruction declares is checked.

fill():   1. exact checks (predicate / similarity), in code
          2. AI check of every instruction with a `when`, unless a code check it
             requires already failed or it stays open for the rest of the conversation
          3. resolve: what is in the prompt, and what applies to this turn
select_tools(): the tools of this step: a tool connected to instructions (sections)
          is offered only while one of them is in play; the others always.
update(): after tools ran → check again what depends on them, fold in
          instructions the tools returned.

An instruction is in play when (a) everything it `requires` is in play, and (b) it has
no triggers, or one of them holds now (its own `when`, or an `any_of` instruction), or
one held recently enough (`keep_open`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel

from . import events
from .config import Settings
from .llm_client import LLMClient
from .prompts import decision_question, decision_state, is_summary, relevance_prompt, render_conversation, text_of
from .definitions import Evaluation, Instruction, Link


class RelevanceAnswer(BaseModel):
    id: str
    s: int


class RelevanceAnswers(BaseModel):
    answers: list[RelevanceAnswer]


async def score_relevance(llm: LLMClient, route_name: str, conversation: str, items: dict[str, str]) -> dict[str, int]:
    """Score 1-5 for every item (id → text) with ONE request to the `relevance` model.
    An item the model left out scores 0 (not relevant) and a warning is emitted."""
    res = await llm.schematic(route_name, llm.routes.relevance, RelevanceAnswers, relevance_prompt(conversation, list(items.items())))
    given = {a.id: a.s for a in res.answers}
    left_out = [i for i in items if i not in given]
    if left_out:
        events.emit("warning", where=route_name, error=f"The model gave no score for: {', '.join(left_out)}")
    return {i: given.get(i, 0) for i in items}


@dataclass
class TurnContext:
    """Everything one turn computes. Lives in memory for the duration of a run."""

    messages: list[BaseMessage]
    session: dict[str, Any]  # persisted: open, tags
    state: dict[str, Any] = field(default_factory=dict)  # the agent's graph state (vars, ...)
    runtime_context: Any = None
    assumed: dict[str, bool] = field(default_factory=dict)  # preview: verdicts the caller sets
    matched: list[Evaluation] = field(default_factory=list)  # selected for this turn
    playing: set[str] = field(default_factory=set)  # in the prompt (ids)
    verdicts: dict[str, Evaluation] = field(default_factory=dict)  # this turn's own checks
    from_tools: list[Evaluation] = field(default_factory=list)  # instructions tools returned
    overridden: list[Instruction] = field(default_factory=list)
    blocked: set[str] = field(default_factory=set)
    available_tools: list[str] = field(default_factory=list)
    executed_tools: list[str] = field(default_factory=list)
    rechecked_after: set[str] = field(default_factory=set)
    tool_returned_instructions: list[dict[str, Any]] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    directives: list[str] = field(default_factory=list)
    steps: int = 0
    giving_up: bool = False
    counted: set[str] = field(default_factory=set)  # sections already counted this turn
    started_at: float = field(default_factory=time.monotonic)

    @property
    def vars(self) -> dict[str, Any]:
        return self.state.get("vars") or {}

    def _said_by_user(self) -> list[BaseMessage]:
        """What the user wrote. Notes the host adds for one run ("continue-…") and the history
        summary are user messages too, but not the user's."""
        return [m for m in self.messages if isinstance(m, HumanMessage) and not is_summary(m)
                and not str(m.id or "").startswith("continue-")]

    def said(self) -> str:
        """The last thing the user said."""
        said = self._said_by_user()
        return text_of(said[-1]) if said else ""

    def mark(self) -> str:
        """Where the conversation is now, kept in the session: the id of the user's last message
        ("" before the user has said anything). Ids survive the history summary; positions don't."""
        said = self._said_by_user()
        return str(said[-1].id) if said else ""

    def messages_since(self, mark: str | int) -> int | None:
        """How many messages the user has written since `mark`; None when that message was
        summarized away (it is older than every message still in the history)."""
        ids = [str(m.id) for m in self._said_by_user()]
        if isinstance(mark, int):  # sessions saved before marks were ids: a count of user messages
            return max(len(ids) - mark, 0)
        if mark == "":
            return len(ids)
        return len(ids) - 1 - ids.index(mark) if mark in ids else None


class InstructionSelector:
    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        instructions: Sequence[Instruction],
        links: Sequence[Link],
        agent_description: str,
    ) -> None:
        self._llm = llm
        self._s = settings
        self.instructions = {i.id: i for i in instructions if i.enabled}
        self._links = list(links)
        self._agent_description = agent_description

    # ── link helpers ───────────────────────────────────────────────────────
    def _links_of(self, kind: str, *, source: str | None = None, target: str | None = None) -> list[Link]:
        return [l for l in self._links if l.kind == kind and (source is None or l.source == source) and (target is None or l.target == target)]

    def _requirements(self, iid: str) -> list[str]:
        return [l.target for l in self._links_of("requires", source=iid)]

    def _has_triggers(self, ins: Instruction) -> bool:
        """Something has to happen before it opens."""
        return not ins.exact and bool(ins.when or ins.any_of)

    def _kept(self, ins: Instruction, ctx: TurnContext) -> bool:
        """A trigger held earlier and `keep_open` still covers this message."""
        since = ctx.session.get("open", {}).get(ins.id)
        if since is None or ins.keep_open == 0:
            return False
        if ins.keep_open is None:
            return True
        passed = ctx.messages_since(since)
        return passed is not None and passed <= ins.keep_open

    # ── evaluators ─────────────────────────────────────────────────────────
    def _context_for(self, ins: Instruction) -> str:
        """The requirement context a verdict needs."""
        reqs = [self.instructions[r] for r in self._requirements(ins.id) if r in self.instructions]
        if not reqs:
            return ""
        return "\n\nThis instruction only applies together with:\n" + "\n".join(f"- {r.one_line()}" for r in reqs)

    async def _relevance_check(self, instructions: list[Instruction], ctx: TurnContext) -> list[Evaluation]:
        if not instructions:
            return []
        conversation = render_conversation(ctx.messages)
        # Either way the whole set is asked in one request: a Decisions model answers
        # yes/no with a probability, a chat model gives each a score from 1 to 5.
        if self._llm.routes.batch_relevance is not None:
            answers = await self._llm.decide(
                decision_state(conversation, self._agent_description),
                {i.id: decision_question(i, self._context_for(i).strip()) for i in instructions},
            )
            out = []
            for i in instructions:
                p = float(answers.get(i.id, {}).get("noul", 0.0))
                out.append(Evaluation(i, p >= self._s.batch_probability_threshold, p,
                                      f"Judged {p:.0%} likely to be relevant to your next response.", "batch"))
            return out
        scores = await score_relevance(self._llm, "relevance_check", conversation,
                                       {i.id: i.render() + self._context_for(i) for i in instructions})
        return [Evaluation(i, scores[i.id] >= self._s.relevance_score_threshold, scores[i.id] / 5,
                           f"Rated {scores[i.id] * 2}/10 in relevance.", "llm") for i in instructions]

    async def _predicates(self, instructions: list[Instruction], ctx: TurnContext) -> list[Evaluation]:
        """The instructions that decide for themselves: predicates and similarity."""
        out = []
        said = ctx.said()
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

    # ── which instructions need a check ────────────────────────────────────
    def _locked(self, iid: str, ctx: TurnContext, seen: frozenset[str] = frozenset()) -> bool:
        """A code check it requires (directly or further up) failed: no point asking the AI."""
        for r in self._requirements(iid):
            other = self.instructions.get(r)
            if other is None:
                return True
            if other.exact and r in ctx.verdicts and not ctx.verdicts[r].relevant:
                return True
            if r not in seen and self._locked(r, ctx, seen | {iid}):
                return True
        return False

    def _stays_open_anyway(self, ins: Instruction, ctx: TurnContext) -> bool:
        return ins.keep_open is None and self._kept(ins, ctx)

    def _needs_ai(self, ins: Instruction, ctx: TurnContext) -> bool:
        if ins.exact or not ins.when or self._locked(ins.id, ctx):
            return False
        if self._stays_open_anyway(ins, ctx):
            return False
        # A bare condition that only opens instructions which are open for good anyway.
        users = [o for o in self.instructions.values() if ins.id in o.any_of]
        linked = any(ins.id in (l.source, l.target) for l in self._links)
        if users and not linked and not (ins.then or ins.tools):
            return not all(self._stays_open_anyway(o, ctx) or self._locked(o.id, ctx) for o in users)
        return True

    # ── fill: initial preparation ──────────────────────────────────────────
    async def fill(self, ctx: TurnContext) -> None:
        try:
            await self._check(ctx, [i for i in self.instructions.values() if i.exact])
            await self._check(ctx, [i for i in self.instructions.values() if self._needs_ai(i, ctx)])
        finally:  # a failed check counts as "does not hold"; the rest still applies
            self._resolve(ctx)

    async def _check(self, ctx: TurnContext, instructions: list[Instruction]) -> None:
        if not instructions:
            return
        for i in instructions:
            if i.id in ctx.assumed:
                ok = ctx.assumed[i.id]
                ctx.verdicts[i.id] = Evaluation(i, ok, 1.0 if ok else 0.0, "Set by you." if ok else "", "assumed")
        instructions = [i for i in instructions if i.id not in ctx.assumed]
        exact = [i for i in instructions if i.exact]
        ai = [i for i in instructions if not i.exact]
        events.stage("selection.plan",
                     predicate=[i.id for i in exact], llm_check=[i.id for i in ai])
        by_predicate = await self._predicates(exact, ctx)
        checked = await self._relevance_check(ai, ctx)
        for e in by_predicate + checked:
            ctx.verdicts[e.instruction.id] = e
        events.stage("selection.checked", results=[
            {"instruction": e.instruction.id, "relevant": e.relevant, "score": round(e.score, 3), "by": e.source, "why": e.reasoning}
            for e in checked + by_predicate])

    # ── resolve: verdicts + links + memory → what is in play ───────────────
    def _live(self, ins: Instruction, ctx: TurnContext, playing: set[str]) -> str | None:
        """Why a trigger holds right now; None when none does."""
        own = ctx.verdicts.get(ins.id)
        if own is not None and own.relevant:
            return own.reasoning or "It matches the conversation."
        hit = next((c for c in ins.any_of if c in playing), None)
        if not hit:
            return None
        other = self.instructions[hit]
        return f"Triggered by: {other.title or other.when or hit}."

    def _playing(self, ctx: TurnContext, blocked: set[str], forced: set[str]) -> set[str]:
        """Start from everything and drop what is not met, until stable."""
        playing = set(self.instructions) - blocked
        while True:
            out = set()
            for iid in playing:
                ins = self.instructions[iid]
                if not all(r in playing for r in self._requirements(iid)):
                    continue
                if iid not in forced:
                    if ins.exact:
                        if not (iid in ctx.verdicts and ctx.verdicts[iid].relevant):
                            continue
                    elif self._has_triggers(ins) and not (self._live(ins, ctx, playing) or self._kept(ins, ctx)):
                        continue
                out.add(iid)
            if out == playing:
                return out
            playing = out

    def _resolve(self, ctx: TurnContext) -> None:
        blocked: set[str] = set()
        forced: set[str] = set()  # opened by a "triggers" link
        while True:
            playing = self._playing(ctx, blocked, forced)
            more_forced = forced | {l.target for l in self._links
                                    if l.kind == "triggers" and l.source in playing and l.target in self.instructions}
            more_blocked = blocked | {l.target for l in self._links if l.kind == "blocks" and l.source in playing}
            if more_forced == forced and more_blocked == blocked:
                break
            forced, blocked = more_forced, more_blocked

        # What applies to this turn: in play because something was checked just now.
        # Always-on instructions, and those only kept open, are in the prompt without that.
        turn: dict[str, Evaluation] = {}
        for iid in playing:
            ins = self.instructions[iid]
            requirements = self._requirements(iid)
            live = self._live(ins, ctx, playing) if self._has_triggers(ins) else None
            if ins.exact:
                if iid in ctx.verdicts and ctx.verdicts[iid].relevant:
                    turn[iid] = ctx.verdicts[iid]
            elif live:
                own = ctx.verdicts.get(iid)
                turn[iid] = own if own is not None and own.relevant else Evaluation(ins, True, 1.0, live, "condition")
            elif iid in forced:
                turn[iid] = Evaluation(ins, True, 1.0, "Triggered by another instruction.", "triggered")
            elif requirements and not self._has_triggers(ins):
                turn[iid] = Evaluation(ins, True, 1.0, "Its conditions hold.", "condition")

        # Memory of triggers: forgotten as soon as a requirement fails.
        now = ctx.mark()
        memory = dict(ctx.session.get("open", {}))
        for iid, ins in self.instructions.items():
            if ins.keep_open == 0 or not self._has_triggers(ins):
                memory.pop(iid, None)
            elif iid in blocked or not all(r in playing for r in self._requirements(iid)):
                memory.pop(iid, None)
            elif self._live(ins, ctx, playing):
                memory[iid] = now
            elif not self._kept(ins, ctx):
                memory.pop(iid, None)
        ctx.session["open"] = memory

        for e in ctx.from_tools:
            turn[e.instruction.id] = e

        # "overrides" links set their target aside for this turn
        overridden = {l.target for l in self._links if l.kind == "overrides" and l.source in turn and l.target in turn}
        survivors = {iid: e for iid, e in turn.items() if iid not in overridden}

        ctx.matched = sorted(survivors.values(), key=lambda e: e.instruction.id)
        ctx.overridden = [turn[iid].instruction for iid in sorted(overridden) if iid in turn]
        ctx.blocked = blocked
        ctx.playing = playing

        # side effects of selected instructions: tags
        for e in ctx.matched:
            if e.instruction.tags:
                ctx.session["tags"] = sorted(set(ctx.session.get("tags", [])) | e.instruction.tags)

        events.stage(
            "selection.resolved",
            selected=[{"instruction": e.instruction.id, "by": e.source, "why": e.reasoning} for e in ctx.matched],
            active_set=sorted(ctx.playing),  # everything in the prompt
            overridden=[i.id for i in ctx.overridden],
            blocked=sorted(blocked),
        )

    # ── tools ───────────────────────────────────────────────────────────────
    def in_play(self, ctx: TurnContext) -> set[str]:
        """Instructions in the prompt this step."""
        return (ctx.playing | {e.instruction.id for e in ctx.matched}) - ctx.blocked

    def select_tools(self, ctx: TurnContext, names: Sequence[str]) -> None:
        """`names`: the tools this step may offer, in the agent's order (a ToolGateMiddleware
        may already have closed some). One connected to instructions stays only while one
        of them is in play ("Only in: <section>"); the others are always kept."""
        playing = self.in_play(ctx)
        owners: dict[str, list[str]] = {}
        for i in self.instructions.values():
            for n in i.tools:
                owners.setdefault(n, []).append(i.id)
        ctx.available_tools = [n for n in names if n not in owners or playing.intersection(owners[n])]
        closed = {n: owners[n] for n in names if n not in ctx.available_tools}
        events.stage("tools.selected", available=ctx.available_tools, closed_by_section=closed)

    # ── update: after a tool step ───────────────────────────────────────────
    async def update(self, ctx: TurnContext) -> None:
        executed = set(ctx.executed_tools) - ctx.rechecked_after
        ctx.rechecked_after |= executed
        again = [i for i in self.instructions.values() if set(i.recheck_after_tools) & executed]
        before = len(ctx.from_tools)
        # Instructions a tool returned: this turn only. They live on the turn,
        # never in self.instructions, which every conversation of the agent shares.
        for n, payload in enumerate(ctx.tool_returned_instructions, start=1):
            iid = f"<tool-instruction-{n}>"
            if any(e.instruction.id == iid for e in ctx.from_tools):
                continue
            ins = Instruction(id=iid, when=payload.get("when"), then=payload.get("then") or payload.get("content", ""))
            ctx.from_tools.append(Evaluation(ins, True, 1.0, f"Returned by tool {payload.get('_tool', '')}.", "tool"))
        if again:
            events.stage("selection.recheck", after_tools=sorted(executed), instructions=sorted(i.id for i in again))
            await self._check(ctx, [i for i in again if i.exact])
            # What the new values unlocked was not asked yet; non-exact ones listed are asked again.
            await self._check(ctx, [i for i in self.instructions.values()
                                    if (i.id not in ctx.verdicts or i in again) and self._needs_ai(i, ctx)])
        if again or len(ctx.from_tools) > before:
            self._resolve(ctx)
        ctx.tool_outputs.clear()
