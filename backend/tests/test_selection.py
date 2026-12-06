"""What is in play: required conditions, triggers, and how long a trigger keeps a section open."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage

from app.nodes.canvas.condition.node import mentions
from app.nodes.flow.agent.canvas import build_behavior
from app.schema import Canvas
from instruction_engine import ModelRoutes
from instruction_engine.selection import InstructionSelector, TurnContext
from instruction_engine.config import Settings
from tests.conftest import FakeLLMClient, edge, node


class Judge(FakeLLMClient):
    """Says yes to the instructions whose `when` is in `yes`; records what it was asked."""

    yes: set[str] = set()

    def __init__(self) -> None:
        super().__init__(ModelRoutes())
        self.yes, self.asked = set(), []

    async def decide(self, state, questions, route_name=""):
        self.asked.append(sorted(questions))
        return {q: {"noul": 1.0 if any(w in str(v) for w in self.yes) else 0.0} for q, v in questions.items()}


def selector(boxes: list[dict], edges: list[dict]):
    behavior = build_behavior(Canvas.model_validate({"nodes": boxes, "edges": edges}), {})
    llm, settings = Judge(), Settings()
    return InstructionSelector(llm, settings, behavior.instructions, behavior.links, "test"), llm


class Talk:
    def __init__(self, s: InstructionSelector) -> None:
        self.s, self.messages, self.session = s, [], {}

    async def say(self, text: str = "hm", **variables) -> TurnContext:
        self.messages.append(HumanMessage(text))
        self.ctx = TurnContext(messages=list(self.messages), session=self.session, state={"vars": variables})
        await self.s.fill(self.ctx)
        self.session = self.ctx.session
        return self.ctx

    def has(self, iid: str) -> bool:
        return iid in self.s.in_play(self.ctx)


def lock(iid: str = "verified") -> dict:
    return node(iid, "condition", mode="expression", expression="state.kyc == 'verified'")


def section(iid: str = "debt", **data) -> dict:
    return node(iid, "instruction", then="Talk about it.", **{"keep_open": "turn", **data})


def trigger(iid: str, words: str) -> dict:
    return node(iid, "condition", mode="ai", condition=words)


async def test_a_failed_requirement_closes_the_section_and_asks_nothing():
    s, llm = selector([lock(), section(when="disputes")], [edge("verified", "debt")])
    llm.yes = {"disputes"}
    talk = Talk(s)

    await talk.say(kyc="in_progress")
    assert not talk.has("debt") and llm.asked == []

    await talk.say(kyc="verified")
    assert talk.has("debt") and [e.instruction.id for e in talk.ctx.matched if e.instruction.then] == ["debt"]


async def test_one_trigger_is_enough_and_all_requirements_are_needed():
    s, llm = selector(
        [lock(), section(), trigger("t1", "not my debt"), trigger("t2", "wrong amount")],
        [edge("verified", "debt"), edge("t1", "debt", role="trigger"), edge("t2", "debt", role="trigger")])
    talk = Talk(s)

    await talk.say(kyc="verified")
    assert not talk.has("debt")  # no trigger holds

    llm.yes = {"wrong amount"}
    await talk.say(kyc="verified")
    assert talk.has("debt")

    llm.yes = {"not my debt", "wrong amount"}
    await talk.say(kyc="failed")
    assert not talk.has("debt")


async def test_a_section_with_only_requirements_or_nothing_is_not_judged():
    s, llm = selector([lock(), section("locked"), section("plain")], [edge("verified", "locked")])
    talk = Talk(s)
    await talk.say(kyc="verified")
    assert talk.has("locked") and talk.has("plain") and llm.asked == []
    assert "locked" in {e.instruction.id for e in talk.ctx.matched}
    assert "plain" not in {e.instruction.id for e in talk.ctx.matched}


async def test_sub_sections_follow_their_parent_even_an_empty_one():
    s, _ = selector([lock(), node("parent", "instruction", title="Debt"), section("child")],
                    [edge("verified", "parent"), edge("parent", "child", kind="requires")])
    talk = Talk(s)
    await talk.say(kyc="in_progress")
    assert not talk.has("child")
    await talk.say(kyc="verified")
    assert talk.has("child")


async def test_keep_open_for_one_message_some_messages_or_the_conversation():
    boxes = [section("once", when="disputes"), section("two", when="disputes", keep_open="turns", keep_turns=2),
             section("ever", when="disputes", keep_open="conversation")]
    s, llm = selector(boxes, [])
    talk = Talk(s)

    llm.yes = {"disputes"}
    await talk.say()
    assert talk.has("once") and talk.has("two") and talk.has("ever")

    llm.yes, llm.asked = set(), []
    await talk.say()
    assert not talk.has("once") and talk.has("two") and talk.has("ever")
    assert llm.asked == [["once", "two"]]  # "ever" is open for good: not asked again
    assert talk.ctx.matched == []  # kept open: in the prompt, not "this turn"

    await talk.say()
    assert talk.has("two")
    await talk.say()
    assert not talk.has("two") and talk.has("ever")


async def test_a_failed_requirement_forgets_the_trigger():
    s, llm = selector([lock(), section(when="disputes", keep_open="conversation")], [edge("verified", "debt")])
    talk = Talk(s)
    llm.yes = {"disputes"}
    await talk.say(kyc="verified")
    llm.yes = set()
    await talk.say(kyc="failed")
    assert not talk.has("debt")
    await talk.say(kyc="verified")
    assert not talk.has("debt")


async def test_a_tool_that_changes_a_variable_opens_and_closes_within_the_turn():
    tool = node("t", "tool", name="verify", kind="mock",
                cases=[{"output": "{}", "set_state": [{"variable": "kyc", "action": "set", "input": "verified"}]}])
    s, llm = selector(
        [lock(), node("pending", "condition", mode="expression", expression="state.kyc != 'verified'"),
         section("debt", when="disputes"), section("ask"), tool],
        [edge("verified", "debt"), edge("pending", "ask")])
    llm.yes = {"disputes"}
    talk = Talk(s)
    ctx = await talk.say(kyc="in_progress")
    assert talk.has("ask") and not talk.has("debt")

    ctx.state = {"vars": {"kyc": "verified"}}
    ctx.executed_tools.append("verify")
    await s.update(ctx)
    assert talk.has("debt") and not talk.has("ask")


def test_mentions_whole_words_and_suffixes_only():
    assert mentions("FAST'tan para gelmedi", ["fast"]) == "fast"
    assert mentions("Kartımı kaybettim", ["kart"]) == "kart"
    assert mentions("anında transferle gönderdim", ["Anında transfer"]) == "Anında transfer"
    assert mentions("IBAN İŞLEMİ", ["işlem"]) == "işlem"
    assert mentions("this is breakfast", ["fast"]) is None  # only the start of a word
    assert mentions("kendi hesabım", ["kredi"]) is None  # no fuzzy matching
    assert mentions("abone olmak istiyorum", ["ab"]) is None  # too short to take a suffix


async def test_a_mention_trigger_is_checked_in_code():
    s, llm = selector(
        [node("i", "instruction", then="FAST: instant transfer", keep_open="conversation"),
         node("c", "condition", mode="mention", words=["FAST"])],
        [edge("c", "i", role="trigger")])
    talk = Talk(s)
    await talk.say("hesabıma para gelmedi")
    assert "i" not in talk.ctx.playing
    await talk.say("FAST attım")
    assert "i" in talk.ctx.playing
    await talk.say("tamam")
    assert "i" in talk.ctx.playing and not llm.asked  # stays open, and no model was asked



class Chat(FakeLLMClient):
    """A chat model as the relevance model: it scores, and records every request."""

    def __init__(self, scores: dict[str, int]) -> None:
        super().__init__(ModelRoutes(batch_relevance=None))  # no Decisions model
        self.scores, self.prompts = scores, []

    async def schematic(self, route_name, route, schema, prompt, system=None):
        self.prompts.append(prompt)
        listed = [i for i in re.findall(r"^\[\[(.+)\]\]$", prompt, re.M) if i in self.scores]
        return schema(answers=[{"id": i, "s": self.scores[i]} for i in listed])


async def test_a_chat_model_scores_all_conditions_in_one_request():
    boxes = [section("a", when="the user is angry"), section("b", when="the user wants a refund"), section("c", when="a card is lost")]
    behavior = build_behavior(Canvas.model_validate({"nodes": boxes, "edges": []}), {})
    llm = Chat({"a": 5, "b": 2})  # "c" is left out by the model: it counts as no
    s = InstructionSelector(llm, Settings(), behavior.instructions, behavior.links, "test")
    ctx = TurnContext(messages=[HumanMessage("I am furious")], session={}, state={"vars": {}})
    await s.fill(ctx)
    assert len(llm.prompts) == 1
    assert all(f"[[{i}]]" in llm.prompts[0] for i in "abc")
    assert s.in_play(ctx) == {"a"}


def test_kept_open_counts_by_message_id_so_a_summary_does_not_shift_it():
    from langchain_core.messages import AIMessage

    from app.nodes.flow.agent.summary import summary_message

    msgs = [HumanMessage("a", id="u1"), AIMessage("x", id="a1"), HumanMessage("b", id="u2")]
    ctx = TurnContext(messages=msgs, session={})
    assert ctx.mark() == "u2" and ctx.messages_since("u1") == 1 and ctx.messages_since("") == 2
    # Summarized: u1 is gone, the summary is not something the user said.
    ctx.messages = [summary_message("earlier"), HumanMessage("b", id="u2"), HumanMessage("c", id="u3")]
    assert ctx.said() == "c" and ctx.messages_since("u2") == 1
    assert ctx.messages_since("u1") is None  # older than everything left: only "keep open for good" holds
    assert ctx.messages_since(1) == 1  # a count saved by an older session
