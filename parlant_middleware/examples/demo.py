"""Bank support agent with ParlantMiddleware, streaming every pipeline event.

    .venv/Scripts/python examples/demo.py
    .venv/Scripts/python examples/demo.py "kartım çalındı, hemen kapatın"

Reads OPENROUTER_API_KEY from the environment or ../backend/.env.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from parlant_mw import ContextVariable, ParlantMiddleware, Relationship, Rule, Settings, Term, Weight

load_dotenv()
load_dotenv(Path(__file__).resolve().parents[2] / "backend" / ".env")


@tool
def get_balance(account_id: str) -> str:
    """Look up the current balance of a customer's account."""
    return json.dumps({"account_id": account_id, "balance": 12_450.75, "currency": "TRY"})


@tool
def list_cards(customer_id: str) -> str:
    """List the customer's payment cards with their last 4 digits and status."""
    return json.dumps([{"card_id": "c-1", "last4": "4417", "status": "active"},
                       {"card_id": "c-2", "last4": "9031", "status": "active"}])


@tool(response_format="content_and_artifact")
def block_card(card_id: str) -> tuple[str, dict]:
    """Permanently block a payment card. CONSEQUENTIAL: cannot be undone."""
    # A tool can return rules for the rest of this turn (Parlant: ToolResult(rules=[...]))
    return (
        json.dumps({"card_id": card_id, "status": "blocked"}),
        {"rules": [{"content": "Tell the customer a replacement card arrives in 3 business days."}]},
    )


block_card.metadata = {"consequential": True}

RULES = [
    Rule(id="greet", condition="the customer greets", content="Greet them back by first name.", weight=Weight.LOW),
    Rule(id="balance", condition="the customer asks about their balance",
         content="Look up the balance with get_balance and tell them the amount.",
         tools=["get_balance"], weight=Weight.MEDIUM),
    Rule(id="lost_card", condition="the customer says a card was lost or stolen",
         content="Ask which card (show the last 4 digits from list_cards), confirm, then block it.",
         tools=["list_cards", "block_card"], weight=Weight.HIGH, tool_review=True),
    Rule(id="calm", condition="the customer is upset or anxious",
         content="Reassure them briefly before anything else.", weight=Weight.MEDIUM),
    Rule(id="no_investment", condition="the customer asks for investment advice",
         content="Say we can't give investment advice and offer to connect them with an advisor.",
         weight=Weight.HIGH, priority=1),
    Rule(id="crypto", condition="the customer asks about crypto",
         content="Explain we don't offer crypto products.", weight=Weight.MEDIUM),
]

RELATIONSHIPS = [
    Relationship("priority", source="no_investment", target="crypto"),
]

TERMS = [
    Term(id="eft", name="EFT", description="Electronic funds transfer between Turkish banks, weekdays 08:30-17:00.",
         synonyms=["havale"]),
    Term(id="fast", name="FAST", description="Instant 24/7 transfer system, up to 100,000 TRY per transaction."),
]

VARIABLES = [
    ContextVariable("customer_name", lambda ctx: (ctx or {}).get("name", "Deniz")),
    ContextVariable("customer_id", lambda ctx: (ctx or {}).get("customer_id", "cust-42")),
    ContextVariable("account_id", "acc-7781", "the customer's main account"),
]


def show(chunk: dict) -> None:
    kind = chunk.get("parlant")
    data = {k: v for k, v in chunk.items() if k != "parlant"}
    if kind == "status":
        print(f"  · status  {data['status']}{' - ' + data['message'] if data.get('message') else ''}")
    elif kind == "model_call":
        extra = f" tools={data['tool_calls']}" if data.get("tool_calls") else ""
        print(f"  ⚙ model   {data['route']:<24} {data['model']:<40} {data['ms']:>5} ms{extra}")
    elif kind == "stage":
        name = data.pop("stage")
        print(f"  ▸ {name:<20} {json.dumps(data, ensure_ascii=False)[:400]}")
    elif kind == "preamble":
        print(f"\n  💬 PREAMBLE (before {data['before_tools']}): {data['text']}\n")
    elif kind == "tool_call":
        print(f"  🔧 tool    {data['name']}({json.dumps(data['args'], ensure_ascii=False)})")
    elif kind == "tool_result":
        print(f"  ↩ result  {data['name']}: {data['content'][:160]}")
    elif kind == "review":
        print(f"  ✔ review  {data['kind']} passed={data['passed']} {data.get('notes') or ''}")
    elif kind == "message":
        print(f"\n  🤖 AGENT: {data['text']}\n")
    else:
        print(f"  ? {kind} {data}")


async def main() -> None:
    mw = ParlantMiddleware(
        rules=RULES,
        relationships=RELATIONSHIPS,
        terms=TERMS,
        context_variables=VARIABLES,
        agent_name="Mavi",
        agent_description="Mavi Bank's customer support assistant.",
        settings=Settings(),
        index_cache_path=str(Path(__file__).with_name(".index_cache.json")),
    )
    agent = create_agent(
        model=mw.react_model,
        tools=[get_balance, list_cards, block_card],
        middleware=[mw],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "demo-1"}}
    turns = sys.argv[1:] or [
        "Merhaba",
        "Hesabımda ne kadar para var?",
        "Kartımı kaybettim galiba, çok endişeliyim",
        "9031 ile biten, evet kapatın",
    ]
    for text in turns:
        print(f"\n👤 CUSTOMER: {text}")
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": text}]},
            config=config,
            context={"name": "Deniz", "customer_id": "cust-42"},
            stream_mode="custom",
        ):
            if isinstance(chunk, dict) and "parlant" in chunk:
                show(chunk)
    await mw.llm.aclose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
