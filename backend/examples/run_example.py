"""Runs examples/bank_support.json through the real runtime and prints the event stream.

    .venv/Scripts/python examples/run_example.py "kartımı kaybettim" "evet, 4417'li olanı kapatın" "kartım ne durumda?"

Uses a temporary data folder; needs OPENROUTER_API_KEY (env, backend/.env or ../env).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AGENT_STUDIO_DATA", tempfile.mkdtemp(prefix="agent-studio-"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / "env")

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app import storage  # noqa: E402
from app.runtime.runner import Runtime  # noqa: E402
from app.schema import Project  # noqa: E402

QUIET = {"model_call", "status"}


async def main(messages: list[str]) -> None:
    project = storage.save_project(Project.model_validate_json((ROOT / "examples" / "bank_support.json").read_text(encoding="utf-8")))
    rt = Runtime(InMemorySaver())
    conversation = None
    for text in [None, *messages]:
        print(f"\n══ user: {text}" if text else "\n══ (open conversation)")
        async for ev in rt.turn(project, conversation_id=conversation, message=text):
            kind = ev["type"]
            if kind == "token":
                continue
            if kind == "trace" and ev.get("event") in QUIET:
                continue
            if kind == "done":
                conversation = ev["conversation_id"]
                print(f"  done in {ev['ms']} ms · vars changed: {ev['var_changes']}")
                for m in ev["messages"]:
                    print(f"  » {m['role']} ({m.get('kind', '')}): {m['text']}")
                continue
            body = {k: v for k, v in ev.items() if k != "type"}
            print(f"  [{kind}] {json.dumps(body, ensure_ascii=False, default=str)[:300]}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["Kartımı kaybettim", "Evet, 4417 ile biten kartı kapatın", "Kartım şu an ne durumda?", "FAST nedir?"]))
