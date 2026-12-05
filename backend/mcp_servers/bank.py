"""Mavi Bank MCP server (demo data), used by examples/bank_support.json.

    .venv/Scripts/python -m mcp_servers.bank        # http://127.0.0.1:8100/mcp

Read-only: card limits and recent transactions. BANK_MCP_PORT changes the port.
"""

from __future__ import annotations

import os
from datetime import date, timedelta

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("mavi-bank")

# card_id → what the bank knows about it (c-1 is the card list_cards returns)
_CARDS = {
    "c-1": {
        "limits": {"currency": "TRY", "credit_limit": 60000.0, "available": 41250.5, "daily_atm_limit": 10000.0},
        # (days ago, merchant, amount)
        "transactions": [
            (0, "Migros", 842.35),
            (1, "Shell", 1500.0),
            (2, "Trendyol", 2199.9),
            (4, "Netflix", 229.99),
            (6, "ATM withdrawal", 3000.0),
            (9, "Türk Hava Yolları", 4875.0),
        ],
    },
}


def _card(card_id: str) -> dict:
    if card_id not in _CARDS:
        raise ValueError(f"Unknown card id '{card_id}'")
    return _CARDS[card_id]


@mcp.tool()
def get_card_limits(card_id: str) -> dict:
    """A card's credit limit, available amount and daily ATM limit."""
    return {"card_id": card_id, **_card(card_id)["limits"]}


@mcp.tool()
def get_recent_transactions(card_id: str, count: int = 5) -> dict:
    """A card's latest transactions, newest first."""
    rows = _card(card_id)["transactions"][: max(1, min(count, 20))]
    return {
        "card_id": card_id,
        "currency": "TRY",
        "transactions": [
            {"date": (date.today() - timedelta(days=ago)).isoformat(), "merchant": merchant, "amount": amount}
            for ago, merchant, amount in rows
        ],
    }


if __name__ == "__main__":
    mcp.run("streamable-http", port=int(os.environ.get("BANK_MCP_PORT") or 8100))
