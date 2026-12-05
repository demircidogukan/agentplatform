"""Instruction engine: a LangChain agent middleware that decides, each turn, which
business instructions apply, which tools to offer, and checks tool calls and replies
against them. See README.md in this folder for the pipeline."""

from .config import OPENROUTER_URL, Importance, ModelRoutes, ReasoningLevel, Route, Settings
from .definitions import ContextValue, GlossaryTerm, Instruction, Link, Similarity
from .llm_client import LLMClient, build_chat_model
from .middleware import InstructionMiddleware, InstructionState, merge_dicts
from .prompts import text_of
from .tool_gate import ToolGate, ToolGateMiddleware

__all__ = [
    "InstructionMiddleware",
    "InstructionState",
    "ToolGate",
    "ToolGateMiddleware",
    "Instruction",
    "GlossaryTerm",
    "ContextValue",
    "Link",
    "Similarity",
    "LLMClient",
    "build_chat_model",
    "OPENROUTER_URL",
    "merge_dicts",
    "text_of",
    "ModelRoutes",
    "Route",
    "Settings",
    "ReasoningLevel",
    "Importance",
]
