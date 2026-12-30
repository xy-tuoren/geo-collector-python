"""Pure-stdlib stdio JSON-RPC 2.0 MCP Server exposing the 7-tool Agent Takeover interface.

Run via:
    geo-collect mcp --run <run_directory> [--serial <serial>] [--adb <path>] [--rule-dir <dir>]

Zero external MCP dependencies; compatible with Claude Code, Codex, Cursor, Antigravity,
and any MCP stdio client supporting JSON-RPC 2.0 `initialize`, `tools/list`, and `tools/call`.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from .agent_session import AgentTakeoverSession
from .recovery import NeedsRepair
from .rules import RuleStore
from .setup import package_version
from .storage import file_lock, read_json
from .tasks import bind_tasks, claim_request


MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "phone_observe",
        "description": "Observe the live Android screen and return compact state, numbered Set-of-Mark controls (ref: e1../o1../ic1..) with physical points, OCR, triage, prior_lessons, send_lock status, seam diagnostics, and goal_reached.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ocr": {"type": "boolean", "default": True, "description": "Run local RapidOCR when needed."},
                "include_image": {"type": "boolean", "default": False, "description": "Attach base64 PNG image content block."},
                "annotated": {"type": "boolean", "default": True, "description": "When include_image=True, attach the Set-of-Mark numbered screenshot (screen-som.png) instead of raw screen.png."},
            },
        },
    },
    {
        "name": "phone_tap",
        "description": "Guarded tap by short handle ref (e.g. 'e3', 'ic1' from phone_observe), physical point [x, y], node selector (attr=value), or OCR regex. Auto-compiles to a reusable semantic selector or SHA256 template (never raw coords) and records a Fast-Path Playbook hop.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "Short handle from latest observe (e.g. 'e1', 'o1', 'ic1')."},
                "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "node": {"type": "string", "description": "attr=value (text|description|resource_id|class_name)"},
                "ocr": {"type": "string", "description": "OCR regex pattern"},
                "region": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "offset": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "intent": {"type": "string", "description": "Short human-readable intent of this tap."},
                "transient": {"type": "boolean", "default": False, "description": "One-off troubleshooting tap; do not save into Playbook."},
            },
        },
    },
    {
        "name": "phone_type",
        "description": "Type the exact task question into the editor with live readback verification. Locked to unattempted sends.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Optional; defaults to exact task question (must match task text)."},
                "clear": {"type": "boolean", "default": True},
                "ref": {"type": "string", "description": "Optional short handle of editor to focus before typing."},
                "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "node": {"type": "string"},
            },
        },
    },
    {
        "name": "phone_swipe",
        "description": "Guarded vertical swipe by semantic direction ('up'|'down') + distance (0.05..0.8), or physical start_point -> end_point.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["up", "down"]},
                "distance": {"type": "number", "minimum": 0.05, "maximum": 0.8},
                "start_point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "end_point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "ref": {"type": "string", "description": "Optional short handle for swipe anchor."},
                "node": {"type": "string"},
                "ocr": {"type": "string"},
                "intent": {"type": "string"},
                "transient": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "phone_press",
        "description": "Press system 'back' (guarded & recorded) or 'launch' (return target app to foreground).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "enum": ["back", "launch"], "default": "back"},
                "intent": {"type": "string"},
                "transient": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "phone_dispatch_send",
        "description": "THE ONLY irreversible send tool. Enforces hardware send_lock (unattempted -> uncertain -> confirmed) and exact EditText readback before tapping.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "Short handle of send/search button from latest observe."},
                "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "node": {"type": "string"},
                "ocr": {"type": "string"},
                "region": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "offset": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            },
        },
    },
    {
        "name": "kernel_capture_scroll",
        "description": "Validate dynamic media masks (e.g. auto-play video cards) against the deterministic static-column 3-band kernel and stage for answer capture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["answer", "citations", "products"], "default": "answer"},
                "media_boxes": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    "description": "Up to 2 physical [x1, y1, x2, y2] dynamic video/media boxes (<=65% width, <=48% total area).",
                },
            },
        },
    },
    {
        "name": "batch_status",
        "description": "Return compact offline batch progress, pending request, and Playbook readiness.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "batch_resume",
        "description": "Resume the deterministic collector on the paused batch, verifying all goals and promoting Fast-Path Playbooks on acceptance.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class CollectorMCPServer:
    """Handles MCP JSON-RPC 2.0 requests against a single run directory and device."""

    def __init__(self, device, store: RuleStore, run_dir: Path):
        self.device = device
        self.store = store
        self.run_dir = Path(run_dir).resolve()

    def _load_state(self) -> dict:
        state = read_json(self.run_dir / "调试产物" / "run.json")
        if state.get("serial") and state["serial"] != self.device.serial:
            raise ValueError("MCP 设备序列号与批次绑定设备不一致")
        bind_tasks(state, self.device.serial)
        return state

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        args = dict(arguments or {})
        if name == "batch_status":
            from .cli import status_run
            payload = status_run(self.run_dir)
            return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": False}

        with file_lock(self.run_dir / "调试产物" / "batch.lock"):
            state = self._load_state()
            if name == "batch_resume":
                from .cli import verify_run
                from .workflow import run_questions
                try:
                    run_questions(self.device, self.store, self.run_dir, state, wait=0, teach=state.get("teach", []))
                    payload = verify_run(self.run_dir)
                except NeedsRepair as pause:
                    from .handoff import handoff_summary
                    payload = {
                        "status": "needs_repair",
                        "request": str(pause.request),
                        **handoff_summary(self.run_dir, limit=16),
                    }
                return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": False}

            session = AgentTakeoverSession(self.device, self.store, self.run_dir, state, source="agent_session")
            if name == "phone_observe":
                include_image = bool(args.pop("include_image", False))
                annotated = bool(args.pop("annotated", True))
                payload = session.observe(ocr=bool(args.get("ocr", True)))
                content: list[dict] = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
                image_path = (payload.get("annotated_screenshot") if annotated else None) or payload.get("screenshot")
                if include_image and image_path and Path(image_path).is_file():
                    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
                    content.append({"type": "image", "data": b64, "mimeType": "image/png"})
                return {"content": content, "isError": False}
            with claim_request(state):
                if name == "phone_tap":
                    payload = session.tap(
                        ref=args.get("ref"),
                        point=args.get("point"),
                        node=args.get("node"),
                        ocr=args.get("ocr"),
                        region=args.get("region"),
                        offset=args.get("offset"),
                        intent=str(args.get("intent") or ""),
                        transient=bool(args.get("transient", False)),
                    )
                elif name == "phone_type":
                    payload = session.type_text(
                        text=args.get("text"),
                        clear=bool(args.get("clear", True)),
                        ref=args.get("ref"),
                        point=args.get("point"),
                        node=args.get("node"),
                    )
                elif name == "phone_swipe":
                    payload = session.swipe(
                        direction=args.get("direction"),
                        distance=args.get("distance"),
                        start_point=args.get("start_point"),
                        end_point=args.get("end_point"),
                        ref=args.get("ref"),
                        node=args.get("node"),
                        ocr=args.get("ocr"),
                        intent=str(args.get("intent") or ""),
                        transient=bool(args.get("transient", False)),
                    )
                elif name == "phone_press":
                    payload = session.press(
                        key=str(args.get("key") or "back"),
                        intent=str(args.get("intent") or ""),
                        transient=bool(args.get("transient", False)),
                    )
                elif name == "phone_dispatch_send":
                    payload = session.dispatch_send(
                        ref=args.get("ref"),
                        point=args.get("point"),
                        node=args.get("node"),
                        ocr=args.get("ocr"),
                        region=args.get("region"),
                        offset=args.get("offset"),
                    )
                elif name == "kernel_capture_scroll":
                    payload = session.capture_scroll(
                        kind=str(args.get("kind") or "answer"),
                        media_boxes=args.get("media_boxes"),
                    )
                else:
                    raise ValueError(f"未知 MCP 工具：{name}")
            return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], "isError": False}

    def handle_message(self, message: dict) -> dict | None:
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        msg_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        if method == "notifications/initialized" or (msg_id is None and str(method or "").startswith("notifications/")):
            return None
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "geo-collector-mcp", "version": package_version()},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = params.get("arguments") or {}
                try:
                    result = self.call_tool(tool_name, tool_args)
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        inp = stdin if stdin is not None else sys.stdin
        out = stdout if stdout is not None else sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            else:
                resp = self.handle_message(message)
            if resp is not None:
                out.write(json.dumps(resp, ensure_ascii=False, separators=(",", ":")) + "\n")
                out.flush()
