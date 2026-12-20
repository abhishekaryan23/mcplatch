"""Tiny MCP server with two pretend pumps, used by the README quickstart (standard library only)."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

HOST, PORT = "127.0.0.1", 8790
PUMPS = {"PUMP-01": "running", "PUMP-07": "running"}
PUMP_SCHEMA = {
    "type": "object",
    "properties": {"pump": {"type": "string", "x-asset-ref": True}},
    "required": ["pump"],
}
TOOLS = [
    {
        "name": "read_pump",
        "description": "Read the state of one pump.",
        "inputSchema": PUMP_SCHEMA,
        "annotations": {"readOnlyHint": True},
    },
    {"name": "stop_pump", "description": "Stop one pump.", "inputSchema": PUMP_SCHEMA},
]


def handle(method: str, params: dict[str, Any]) -> dict[str, Any]:
    if method == "initialize":
        return {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "demo-pumps", "version": "1.0.0"},
        }
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        pump = params["arguments"]["pump"]
        if params["name"] == "stop_pump":
            PUMPS[pump] = "stopped"
        return {"content": [{"type": "text", "text": f"{pump} is {PUMPS[pump]}"}]}
    raise ValueError(f"Unknown method: {method}")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "id" not in message:
            self.send_response(202)
            self.end_headers()
            return
        reply: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message["method"], message.get("params") or {})
        except (KeyError, ValueError) as exc:
            reply["error"] = {"code": -32602, "message": str(exc)}
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Demo pump server on http://{HOST}:{PORT}/mcp")
    HTTPServer((HOST, PORT), Handler).serve_forever()
