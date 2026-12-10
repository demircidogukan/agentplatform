"""Phone calls to a flow: a SIP account (a number at a provider such as Verimor) answered by the backend.

Settings live in `data/secrets/phone.json` (the password never leaves the backend; the API shows the rest):

    {"enabled": true, "server": "sip.verimor.com.tr", "username": "90850…", "password": "…",
     "project": "bank-support", "stt_model": "stt"}

`"mode": "direct"` needs no provider (only "project"): a free SIP app (Linphone…) on a phone on the
same Wi-Fi calls `sip:agent@<this PC's address>`; see SipPhone's direct mode.

At start-up the backend registers the account when `enabled` is true; `POST /api/phone/start` and
`/stop` do it by hand (after editing the file). One call at a time: a second caller hears busy.
The dialled name picks the project when it is a project id (in direct mode call `bank-support` instead
of `agent`); anything else (`agent`, the number itself) gets "project".
How a call listens and speaks is set per agent in the studio (the agent's Reply part); "stt_model" here
serves agents that name none.
See sip.py for the SIP side, call.py for the conversation and isolate.py for voice isolation.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from .. import storage, voice
from ..schema import Project, VoiceSettings
from .call import PhoneCall
from .sip import Call, SipPhone, user_of

log = logging.getLogger("phone")
if not log.handlers:  # uvicorn shows only its own loggers by default
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False

CONFIG = storage.SECRETS / "phone.json"
TEMPLATE = {"enabled": False, "mode": "register", "server": "sip.verimor.com.tr", "username": "", "password": "",
            "project": "", "stt_model": "stt"}


def load_config() -> dict[str, Any]:
    if not CONFIG.exists():
        return dict(TEMPLATE)
    return {**TEMPLATE, **json.loads(CONFIG.read_text(encoding="utf-8-sig"))}


def agent_voices(project: Project) -> tuple[dict[str, VoiceSettings], str | None]:
    """Each agent's voice settings by box id, and the agent a call starts with: the nearest one to the
    State box along the connections."""
    voices = {n.id: VoiceSettings.model_validate(n.data.get("voice") or {})
              for n in project.flow.nodes if n.type == "agent"}
    todo, seen = [n.id for n in project.flow.nodes if n.type == "state"], set()
    for node in todo:  # breadth first: `todo` grows while it is read
        if node in voices:
            return voices, node
        for e in project.flow.edges:
            if e.source == node and e.target not in seen:
                seen.add(e.target)
                todo.append(e.target)
    return voices, next(iter(voices), None)


def load_models(voices: dict[str, VoiceSettings], stt_model: str) -> None:
    """Starts loading what calls to these agents use, so it is ready before it is needed."""
    parts = {stt_model, "tts", "turn", *(v.stt_model for v in voices.values() if v.stt_model)}
    if any(v.isolate for v in voices.values()):
        parts.add("isolate")
    for part in parts:
        if part in voice.PARTS:
            voice.PARTS[part].start()


class PhoneService:
    def __init__(self, convs: Any):
        self.convs = convs
        self.phone: SipPhone | None = None
        self.config: dict[str, Any] = {}
        self.error = ""
        self.recent: list[dict[str, Any]] = []   # the last calls, newest first
        self.active: dict[str, PhoneCall] = {}

    async def start(self) -> dict[str, Any]:
        await self.stop()
        cfg = self.config = load_config()
        direct = cfg.get("mode") == "direct"
        needed = ("project",) if direct else ("server", "username", "password", "project")
        missing = [k for k in needed if not cfg.get(k)]
        if missing:
            self.error = f"{CONFIG} needs: {', '.join(missing)}"
            return self.status()
        try:
            project = storage.load_project(cfg["project"])
        except storage.NotFound:
            self.error = f"No project '{cfg['project']}'"
            return self.status()
        self.error = ""
        load_models(agent_voices(project)[0], cfg.get("stt_model") or "stt")  # ready before the first call rings
        if direct:
            self.phone = SipPhone("", "agent", "", on_call=self._on_call, port=int(cfg.get("port") or 5060), direct=True)
        else:
            self.phone = SipPhone(cfg["server"], cfg["username"], cfg["password"], on_call=self._on_call,
                                  port=int(cfg.get("port") or 5060), domain=cfg.get("domain") or None)
        try:
            await self.phone.start()
        except OSError as exc:
            self.error = f"Could not open the phone: {exc}" if direct else f"Could not reach {cfg['server']}: {exc}"
            self.phone = None
        return self.status()

    async def start_if_enabled(self) -> None:
        if load_config().get("enabled"):
            try:
                await self.start()
            except Exception as exc:  # noqa: BLE001 - the studio starts anyway; the status says why
                self.error = f"{type(exc).__name__}: {exc}"
                log.warning("phone: %s", self.error)

    async def stop(self) -> dict[str, Any]:
        if self.phone:
            await self.phone.stop()
            self.phone = None
        return self.status()

    async def _on_call(self, call: Call) -> None:
        project = self._project_for(call)  # the saved flow as it is now
        label = f"phone {call.caller}"

        def turn(**kw: Any):
            return self.convs.turn(project, source="phone", label=label, **kw)

        stt_model = self.config.get("stt_model") or "stt"
        voices, first = agent_voices(project)
        load_models(voices, stt_model)  # nothing to do unless this project differs from the one at start-up
        pc = PhoneCall(call, turn, stt_model=stt_model, note=self.phone.note, voices=voices, first=first)
        self.active[call.id] = pc
        entry = {"caller": call.caller, "started": call.started, "project": project.id}
        self.recent = [entry, *self.recent][:10]
        try:
            await pc.run()
        finally:
            self.active.pop(call.id, None)
            entry.update(ended=time.time(), reason=call.end_reason, conversation_id=pc.cid, lines=pc.lines[-40:])

    def _project_for(self, call: Call):
        dialled = user_of(call.invite.uri)
        try:
            return storage.load_project(dialled)
        except storage.NotFound:
            return storage.load_project(self.config["project"])

    def status(self) -> dict[str, Any]:
        """Everything but the password."""
        p = self.phone
        cfg = load_config()
        return {
            "state": p.state if p else "off",
            "error": self.error or (p.error if p else ""),
            "config_file": str(CONFIG), "mode": cfg.get("mode") or "register",
            "server": cfg["server"], "username": cfg["username"], "project": cfg["project"],
            "enabled": bool(cfg.get("enabled")), "password_set": bool(cfg.get("password")),
            "local": f"{p.local[0]}:{p.local[1]}" if p and p.local[0] else None,
            "registered_at": p.registered_at if p else None,
            "calls": [{**c.info(), "lines": self.active[c.id].lines[-20:] if c.id in self.active else []}
                      for c in (p.calls.values() if p else [])],
            "recent": self.recent,
            "log": list(p.log) if p else [],
            "models": voice.status()["parts"],
        }
