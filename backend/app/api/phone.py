"""Phone calls to a flow (see app/phone/): status, and start/stop after editing data/secrets/phone.json."""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/api/phone")
def phone_status(request: Request) -> dict:
    return request.app.state.phone.status()


@router.post("/api/phone/start")
async def phone_start(request: Request) -> dict:
    """(Re)reads the settings file and registers the account."""
    return await request.app.state.phone.start()


@router.post("/api/phone/stop")
async def phone_stop(request: Request) -> dict:
    return await request.app.state.phone.stop()
