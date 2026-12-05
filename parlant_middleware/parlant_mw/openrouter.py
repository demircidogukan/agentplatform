"""OpenRouter access for every route: chat (react), JSON-schema generations
(rank / review / compaction / indexing / preamble), embeddings, and the
Decisions API (Jev) used for batched rule ranking.

Each request emits a `model_call` event with route, model, latency and the
cost OpenRouter reports, so the caller can see exactly which model did what.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from . import events
from .config import ModelRoutes, Route

API = "https://openrouter.ai/api/v1"
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

T = TypeVar("T", bound=BaseModel)


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a Pydantic JSON schema acceptable to strict structured output."""
    schema = json.loads(json.dumps(schema))

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema


def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


class OpenRouter:
    def __init__(self, routes: ModelRoutes, api_key: str | None = None, timeout: float = 120.0) -> None:
        self.routes = routes
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self._http = httpx.AsyncClient(timeout=timeout)
        self._embedding_cache: dict[str, list[float]] = {}
        self._embedding_locks: dict[str, asyncio.Future[list[float]]] = {}
        # Which structured-output mode worked per (model, schema) — Parlant caches this too.
        self._mode_cache: dict[tuple[str, str], str] = {}

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    # ── react: a LangChain chat model ──────────────────────────────────────
    def chat_model(self, route: Route | None = None):
        from langchain_openai import ChatOpenAI

        route = route or self.routes.react
        extra: dict[str, Any] = {"usage": {"include": True}}
        if route.reasoning:
            extra["reasoning"] = {"effort": route.reasoning}
        if route.provider:
            extra["provider"] = route.provider
        kwargs: dict[str, Any] = {}
        if route.temperature is not None:
            kwargs["temperature"] = route.temperature
        return ChatOpenAI(
            model=route.model,
            base_url=API,
            api_key=self.api_key,
            extra_body=extra,
            **kwargs,
        )

    # ── schematic: one JSON object matching a Pydantic schema ──────────────
    async def schematic(
        self,
        route_name: str,
        route: Route,
        schema: type[T],
        prompt: str,
        system: str | None = None,
    ) -> T:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        cache_key = (route.model, schema.__name__)
        modes = ["json_schema", "json_object", "plain"]
        if cache_key in self._mode_cache:
            modes = [self._mode_cache[cache_key]] + [m for m in modes if m != self._mode_cache[cache_key]]

        last_error: Exception | None = None
        for mode in modes:
            body: dict[str, Any] = {"model": route.model, "messages": list(messages), "usage": {"include": True}}
            if route.reasoning:
                body["reasoning"] = {"effort": route.reasoning}
            if route.provider:
                body["provider"] = route.provider
            if route.temperature is not None:
                body["temperature"] = route.temperature
            if mode == "json_schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "strict": True, "schema": _strict(schema.model_json_schema())},
                }
            elif mode == "json_object":
                body["response_format"] = {"type": "json_object"}
                body["messages"][-1] = {
                    "role": "user",
                    "content": prompt + "\n\nRespond with a JSON object matching this schema:\n"
                    + json.dumps(schema.model_json_schema()),
                }
            else:
                body["messages"][-1] = {
                    "role": "user",
                    "content": prompt + "\n\nRespond ONLY with a JSON object (no prose) matching this schema:\n"
                    + json.dumps(schema.model_json_schema()),
                }

            started = time.perf_counter()
            try:
                r = await self._post_with_retry(f"{API}/chat/completions", body)
                if r.status_code >= 400:
                    raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
                data = r.json()
                if "error" in data:
                    raise RuntimeError(str(data["error"])[:300])
                content = data["choices"][0]["message"].get("content") or ""
                result = schema.model_validate(_extract_json(content))
            except (RuntimeError, ValidationError, ValueError, KeyError, IndexError) as exc:
                last_error = exc
                continue

            self._mode_cache[cache_key] = mode
            usage = data.get("usage") or {}
            events.emit(
                "model_call",
                route=route_name,
                model=data.get("model", route.model),
                ms=round((time.perf_counter() - started) * 1000),
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                cost=usage.get("cost"),
                mode=mode,
            )
            return result

        raise RuntimeError(f"[{route_name}] {route.model} failed for {schema.__name__}: {last_error}")

    async def _post_with_retry(self, url: str, body: dict[str, Any], attempts: int = 4) -> httpx.Response:
        """Retry rate limits and transient provider errors with backoff."""
        for attempt in range(attempts):
            r = await self._http.post(url, json=body, headers=self._headers)
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                return r
            wait = float(r.headers.get("retry-after") or 0) or min(2 ** attempt * 2, 20)
            events.emit("warning", where="openrouter", status=r.status_code, retry_in=wait, model=body.get("model"))
            await asyncio.sleep(wait)
        return r

    # ── embeddings ─────────────────────────────────────────────────────────
    async def embed(self, texts: list[str], route_name: str = "embedding") -> list[list[float]]:
        """Embed with an in-memory cache and single-flight per text, so the
        rule, tool and glossary recallers share one request for the same query."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._embedding_cache and t not in self._embedding_locks]
        waiting = [self._embedding_locks[t] for t in dict.fromkeys(texts) if t in self._embedding_locks]

        if missing:
            loop = asyncio.get_running_loop()
            futures = {t: loop.create_future() for t in missing}
            self._embedding_locks.update(futures)
            started = time.perf_counter()
            try:
                vectors: list[list[float]] = []
                for i in range(0, len(missing), 256):
                    batch = missing[i : i + 256]
                    r = await self._post_with_retry(f"{API}/embeddings", {"model": self.routes.embedding, "input": batch})
                    r.raise_for_status()
                    data = r.json()
                    if not data.get("data"):
                        raise RuntimeError(f"No embedding data: {str(data)[:300]}")
                    vectors.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
                    usage = data.get("usage") or {}
                    events.emit(
                        "model_call",
                        route=route_name,
                        model=self.routes.embedding,
                        ms=round((time.perf_counter() - started) * 1000),
                        texts=len(batch),
                        input_tokens=usage.get("prompt_tokens"),
                        cost=usage.get("cost"),
                    )
                for t, v in zip(missing, vectors):
                    self._embedding_cache[t] = v
                    futures[t].set_result(v)
            except BaseException as exc:
                for f in futures.values():
                    if not f.done():
                        f.set_exception(exc)
                raise
            finally:
                for t in missing:
                    self._embedding_locks.pop(t, None)

        if waiting:
            await asyncio.gather(*waiting)

        return [self._embedding_cache[t] for t in texts]

    # ── Decisions API (Jev) ────────────────────────────────────────────────
    async def decide(self, state: Any, questions: dict[str, dict[str, Any]], route_name: str = "matching.rank[decision]") -> dict[str, Any]:
        """One request, many typed answers. A question is
        {"type": "noul", "instructions": ..., "criteria": {"true": ..., "false": ...}}
        and its answer {"type": "noul", "noul": <probability of true>}."""
        assert self.routes.decision
        started = time.perf_counter()
        r = await self._post_with_retry(DECISIONS_URL, {"model": self.routes.decision, "state": state, "questions": questions})
        if r.status_code != 200:
            raise RuntimeError(f"Decisions API {r.status_code}: {r.text[:300]}")
        body = r.json()
        usage = body.get("usage") or {}
        events.emit(
            "model_call",
            route=route_name,
            model=body.get("model", self.routes.decision),
            ms=round((time.perf_counter() - started) * 1000),
            questions=len(questions),
            input_tokens=usage.get("input_tokens"),
            cost=usage.get("cost"),
        )
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise RuntimeError("Decisions API returned no answers")
        return answers

    async def aclose(self) -> None:
        await self._http.aclose()
