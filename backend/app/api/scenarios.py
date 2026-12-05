"""Scenario tests: the suite, starting a run, and run results."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .. import testing
from ..compiler.validate import has_errors, validate
from .deps import project_or_404, test_runner

router = APIRouter()


@router.get("/api/projects/{project_id}/tests")
def get_tests(project_id: str) -> dict:
    project = project_or_404(project_id)
    entry = next((n for n in project.flow.nodes if n.type == "state"), None)
    return {**testing.load_suite(project_id), "ops": testing.OPS,
            "variables": (entry.data.get("variables") if entry else []) or []}


class SuiteUpdate(BaseModel):
    settings: dict[str, Any] = {}
    scenarios: list[dict[str, Any]] = []


@router.put("/api/projects/{project_id}/tests")
def put_tests(project_id: str, body: SuiteUpdate) -> dict:
    project_or_404(project_id)
    testing.save_suite(project_id, {"settings": body.settings, "scenarios": body.scenarios})
    return get_tests(project_id)


class RunRequest(BaseModel):
    scenario_ids: list[str] = []


@router.post("/api/projects/{project_id}/tests/run")
async def run_tests(project_id: str, body: RunRequest, request: Request) -> dict:
    project = project_or_404(project_id)
    suite = testing.load_suite(project_id)
    s = suite["settings"]
    picked = [sc for sc in suite["scenarios"] if not body.scenario_ids or sc["id"] in body.scenario_ids]
    needs_llm = any(sc.get("mode") != "scripted" or sc.get("criteria") for sc in picked)
    if needs_llm and not (s["tester_model"] or s["judge_model"] or any(sc.get("tester_model") for sc in picked)):
        raise HTTPException(400, "Pick a tester model first (⚙ Tester model): LLM customers and expectations need one.")
    issues = validate(project)
    if has_errors(issues):
        raise HTTPException(422, "The flow has problems: " + "; ".join(i.message for i in issues if i.level == "error")[:400])
    try:
        return test_runner(request).start(project_id, body.scenario_ids or None, str(project.updated_at))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/api/projects/{project_id}/tests/runs")
def list_runs(project_id: str, request: Request) -> list[dict]:
    project_or_404(project_id)
    return [{k: r.get(k) for k in ("id", "started", "finished", "status", "summary", "flow_version")}
            | {"count": len(r["results"]), "names": [x["name"] for x in r["results"]]}
            for r in test_runner(request).runs(project_id)]


@router.get("/api/projects/{project_id}/tests/runs/{run_id}")
def get_run(project_id: str, run_id: str, request: Request) -> dict:
    run = test_runner(request).get(project_id, run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    return run
