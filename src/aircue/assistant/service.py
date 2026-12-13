"""Request dispatcher shared by every client link (Bluetooth today, anything else later).

A request is {"id": 7, "op": "command", "args": {...}}; the reply is {"id": 7, "ok": true, "data": {...}}
or {"id": 7, "ok": false, "error": "..."}. The phone app and the device speak only this protocol.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aircue.assistant.agent import AUDIT_PATH, PERSONA_PATH, VoiceAgent
from aircue.assistant.persona import persona_from_dict, save_persona

PROTOCOL_VERSION = 1
OPEN_OPS = {"hello", "auth"}


class AssistantService:
    def __init__(
        self,
        agent: VoiceAgent,
        persona_path: str | Path = PERSONA_PATH,
        verify_pin: Callable[[str], bool] | None = None,
    ) -> None:
        self.agent = agent
        self.persona_path = Path(persona_path)
        self.verify_pin = verify_pin

    def new_session(self) -> dict[str, Any]:
        return {"authed": self.verify_pin is None}

    def handle(self, request: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        rid = request.get("id")
        try:
            op = request["op"]
            args = request.get("args") or {}
            if op not in OPEN_OPS and not session.get("authed"):
                return self._err(rid, "auth_required")
            handler = getattr(self, f"_op_{op}", None)
            if handler is None:
                return self._err(rid, f"unknown_op:{op}")
            return {"id": rid, "ok": True, "data": handler(args, session)}
        except KeyError as exc:
            return self._err(rid, f"missing:{exc.args[0]}")
        except (ValueError, TypeError) as exc:
            return self._err(rid, f"invalid:{exc}")
        except Exception as exc:  # e.g. PIN lock-out from the setup store
            return self._err(rid, f"{type(exc).__name__}:{exc}")

    @staticmethod
    def _err(rid: Any, message: str) -> dict[str, Any]:
        return {"id": rid, "ok": False, "error": message}

    # ---- operations ---------------------------------------------------------------------------
    def _op_hello(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_VERSION,
            "name": self.agent.persona.name,
            "auth_required": self.verify_pin is not None,
        }

    def _op_auth(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        if self.verify_pin is None:
            session["authed"] = True
        else:
            session["authed"] = bool(self.verify_pin(str(args["pin"])))
        if not session["authed"]:
            raise ValueError("wrong pin")
        return {"authed": True}

    def _op_status(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        return {
            "devices": self.agent.registry.snapshot(),
            "outdoor": self.agent.outdoor,
            "persona": asdict(self.agent.persona),
        }

    def _op_command(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        return self.agent.handle_text(str(args["text"]), source="app").to_dict()

    def _op_get_persona(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        return asdict(self.agent.persona)

    def _op_set_persona(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        persona = persona_from_dict(args["persona"])  # raises ValueError on bad input, nothing saved
        save_persona(persona, self.persona_path)
        self.agent.persona = persona
        return asdict(persona)

    def _op_set_outdoor(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        self.agent.update_outdoor(int(args["aqi_level"]), int(args.get("heat_level", 0)))
        return self.agent.outdoor

    def _store(self):  # noqa: ANN202
        if self.agent.comfort is None:
            raise ValueError("sensors are not enabled")
        return self.agent.comfort.store

    def _op_sensors(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        ctl = self.agent.comfort
        out = self._store().summary()
        out["comfort_goal"] = ctl.goal.name if ctl.goal else None
        return out

    def _op_history(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        metric = str(args.get("metric", "temp_c"))
        if metric not in {"temp_c", "humidity", "gas_raw"}:
            raise ValueError("metric must be temp_c, humidity or gas_raw")
        hours = max(0.1, min(float(args.get("hours", 24)), 24 * 30))
        pts = self._store().series(metric, hours)
        step = max(1, len(pts) // 200)  # at most ~200 points over the link
        return {"metric": metric, "points": [[t.isoformat(), v] for t, v in pts[::step]]}

    def _op_set_comfort(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        goal = str(args["goal"])
        if goal == "off":
            return self.agent._comfort("stop", "en").to_dict()
        from aircue.assistant.comfort import GOALS

        if goal not in GOALS:
            raise ValueError(f"goal must be one of {sorted(GOALS)} or 'off'")
        return self.agent._comfort(goal, "en").to_dict()

    def _op_audit(self, args: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 20)), 100))
        path = self.agent.audit_path or Path(AUDIT_PATH)
        if not path.exists():
            return {"entries": []}
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        return {"entries": [json.loads(line) for line in lines]}
