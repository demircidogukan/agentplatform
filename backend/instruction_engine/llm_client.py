"""Model access for every route: the reply chat model, JSON-schema generations
(relevance / checks), embeddings, and the
OpenRouter Decisions API used for batched relevance checks.

Every route talks to an OpenAI-compatible endpoint: its own `base_url` / `api_key`,
or the client's defaults (OpenRouter). Each request emits a `model_call` event with
route, model, latency and reported cost.
"""

from __future__ import annotations

import asyncio
import math
import json
import os
import time
import weakref
from typing import Any, TypeVar, Sequence

import httpx
from pydantic import BaseModel, ValidationError

from . import events
from .config import OPENROUTER_URL, ModelRoutes, Route

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

T = TypeVar("T", bound=BaseModel)

# One connection pool per event loop, shared by every LLMClient. Clients are created per
# compiled flow (every save recompiles), so a pool per client would leak sockets.
_SHARED_HTTP: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()


def _shared_http() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _SHARED_HTTP.get(loop)
    if client is None or client.is_closed:
        client = _SHARED_HTTP[loop] = httpx.AsyncClient(timeout=None)
    return client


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


def _is_openrouter(url: str) -> bool:
    return "openrouter.ai" in url


def _reasoning(effort: str) -> dict[str, Any]:
    """The `reasoning` body field: "none" turns thinking off (Claude: thinking disabled), anything
    else is an effort level. Effort "minimal" still thinks on Claude, at least 1024 tokens."""
    return {"enabled": False} if effort == "none" else {"effort": effort}


def build_chat_model(route: Route, *, base_url: str | None = None, api_key: str | None = None,
                     stream_usage: bool = False):
    """The one place a Route becomes a LangChain ChatOpenAI. base_url / api_key
    default to the route's own."""
    from langchain_openai import ChatOpenAI

    url = base_url if base_url is not None else route.base_url
    key = api_key if api_key is not None else route.api_key
    extra: dict[str, Any] = {}
    if _is_openrouter(url or ""):
        extra["usage"] = {"include": True}
        if route.provider:
            extra["provider"] = route.provider
    if route.reasoning:
        extra["reasoning"] = _reasoning(route.reasoning)
    kwargs: dict[str, Any] = {}
    if route.temperature is not None:
        kwargs["temperature"] = route.temperature
    if stream_usage:
        kwargs["stream_usage"] = True
    return ChatOpenAI(model=route.model, base_url=url, api_key=key or "none", extra_body=extra or None, **kwargs)


class LLMClient:
    def __init__(
        self,
        routes: ModelRoutes,
        api_key: str | None = None,
        base_url: str = OPENROUTER_URL,
        timeout: float = 120.0,
    ) -> None:
        self.routes = routes
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.timeout = timeout
        self._embedding_cache: dict[str, list[float]] = {}
        self._embedding_locks: dict[str, asyncio.Future[list[float]]] = {}
        # Which structured-output mode worked per (model, schema).
        self._mode_cache: dict[tuple[str, str], str] = {}

    def _endpoint(self, route: Route) -> tuple[str, str | None]:
        """A route that names its own server uses only its own key: the client's key
        belongs to the client's server and must not be sent anywhere else."""
        if route.base_url:
            return route.base_url.rstrip("/"), route.api_key
        return self.base_url, route.api_key or self.api_key

    @staticmethod
    def _headers(key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    # ── reply: a LangChain chat model ──────────────────────────────────────
    def chat_model(self, route: Route | None = None):
        route = route or self.routes.reply
        url, key = self._endpoint(route)
        return build_chat_model(route, base_url=url, api_key=key)

    # ── schematic: one JSON object matching a Pydantic schema ──────────────
    async def schematic(
        self,
        route_name: str,
        route: Route,
        schema: type[T],
        prompt: str,
        system: str | None = None,
    ) -> T:
        url, key = self._endpoint(route)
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
            body: dict[str, Any] = {"model": route.model, "messages": list(messages)}
            if _is_openrouter(url):
                body["usage"] = {"include": True}
                if route.provider:
                    body["provider"] = route.provider
            if route.reasoning:
                body["reasoning"] = _reasoning(route.reasoning)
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
                r = await self._post_with_retry(f"{url}/chat/completions", body, key)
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

    async def _post_with_retry(self, url: str, body: dict[str, Any], key: str | None, attempts: int = 4) -> httpx.Response:
        """Retry rate limits and transient provider errors with backoff."""
        for attempt in range(attempts):
            r = await _shared_http().post(url, json=body, headers=self._headers(key), timeout=self.timeout)
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                return r
            wait = float(r.headers.get("retry-after") or 0) or min(2 ** attempt * 2, 20)
            events.emit("warning", where="llm_client", status=r.status_code, retry_in=wait, model=body.get("model"))
            await asyncio.sleep(wait)
        return r

    # ── embeddings ─────────────────────────────────────────────────────────
    async def embed(self, texts: list[str], route_name: str = "embedding") -> list[list[float]]:
        """Embed with an in-memory cache and single-flight per text, so the
        instruction and tool selectors share one request for the same query."""
        route = self.routes.embedding
        url, key = self._endpoint(route)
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
                    r = await self._post_with_retry(f"{url}/embeddings", {"model": route.model, "input": batch}, key)
                    r.raise_for_status()
                    data = r.json()
                    if not data.get("data"):
                        raise RuntimeError(f"No embedding data: {str(data)[:300]}")
                    vectors.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
                    usage = data.get("usage") or {}
                    events.emit(
                        "model_call",
                        route=route_name,
                        model=route.model,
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
                        f.exception()  # mark retrieved: nobody may be waiting on it
                raise
            finally:
                for t in missing:
                    self._embedding_locks.pop(t, None)

        if waiting:
            await asyncio.gather(*waiting)

        return [self._embedding_cache[t] for t in texts]

    async def similarity(self, text: str, examples: Sequence[str]) -> float:
        """Highest cosine similarity between the text and any of the examples."""
        if not text.strip() or not examples:
            return 0.0
        vectors = await self.embed([text, *examples])

        def unit(v: list[float]) -> list[float]:
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            return [x / n for x in v]

        query = unit(vectors[0])
        return max(sum(a * b for a, b in zip(query, unit(v))) for v in vectors[1:])

    # ── Decisions API (batched yes/no relevance) ──────────────────────────
    async def decide(self, state: Any, questions: dict[str, dict[str, Any]],
                     route_name: str = "relevance_check.batch") -> dict[str, Any]:
        """One request, many typed answers. A question is
        {"type": "noul", "instructions": ..., "criteria": {"true": ..., "false": ...}}
        and its answer {"type": "noul", "noul": <probability of true>}."""
        assert self.routes.batch_relevance
        started = time.perf_counter()
        r = await self._post_with_retry(
            DECISIONS_URL, {"model": self.routes.batch_relevance, "state": state, "questions": questions},
            self.routes.batch_relevance_key or self.api_key
        )
        if r.status_code != 200:
            raise RuntimeError(f"Decisions API {r.status_code}: {r.text[:300]}")
        body = r.json()
        usage = body.get("usage") or {}
        events.emit(
            "model_call",
            route=route_name,
            model=body.get("model", self.routes.batch_relevance),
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
        """Nothing to release: the connection pool is shared per event loop."""
