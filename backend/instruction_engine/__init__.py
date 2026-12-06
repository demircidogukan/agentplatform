"""Instruction engine: a LangChain agent middleware that decides, each turn, which
business instructions apply, which tools to offer. See README.md in this folder for the pipeline."""

from .config import OPENROUTER_URL, ModelRoutes, Route, Settings
from .definitions import Instruction, Link, Similarity, TextRenderer
from .llm_client import LLMClient, build_chat_model
from .middleware import InstructionMiddleware, InstructionState, merge_dicts
from .prompts import is_summary, text_of
from .tool_gate import ToolGate, ToolGateMiddleware

__all__ = [
    "InstructionMiddleware",
    "InstructionState",
    "ToolGate",
    "ToolGateMiddleware",
    "Instruction",
    "Link",
    "Similarity",
    "TextRenderer",
    "LLMClient",
    "build_chat_model",
    "OPENROUTER_URL",
    "merge_dicts",
    "text_of",
    "is_summary",
    "ModelRoutes",
    "Route",
    "Settings",
]
