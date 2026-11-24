"""Restricted MCP stdio adapter for a trusted per-round CONTROL binding."""

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

NAMES = frozenset(("round_summary", "diagnostics", "propose_action", "operation_result"))
MAX_MESSAGE = 1024 * 1024
VERSIONS = frozenset(("2024-11-05", "2025-03-26", "2025-06-18"))


class BridgeError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BridgeError("CONTROL redirect rejected")


class Bridge:
    def __init__(self, url, api_key):
        try:
            parts = urllib.parse.urlsplit(url)
            port = parts.port
        except ValueError as exc:
            raise BridgeError("invalid CONTROL binding") from exc
        if (parts.scheme != "http" or parts.hostname != "127.0.0.1" or not port
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment
                or not re.fullmatch(r"/contexts/[A-Za-z0-9._~-]+/tools", parts.path)
                or not api_key or "\r" in api_key or "\n" in api_key):
            raise BridgeError("invalid CONTROL binding")
        self.url = url
        self.api_key = api_key
        self.roster_verified = False
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, endpoint, body=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Authorization": "Bearer " + self.api_key, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + endpoint, data=data, headers=headers)
        try:
            with self.opener.open(req, timeout=10) as response:
                raw = response.read(MAX_MESSAGE + 1)
            if len(raw) > MAX_MESSAGE:
                raise BridgeError("CONTROL response too large")
            return json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
        except (OSError, ValueError, UnicodeError, urllib.error.URLError) as exc:
            raise BridgeError("CONTROL request failed") from exc

    def list_tools(self):
        self.roster_verified = False
        result = self.request("/list")
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            raise BridgeError("invalid CONTROL roster")
        tools = result["tools"]
        if (len(tools) != len(NAMES) or any(not isinstance(t, dict) for t in tools)
                or any(not isinstance(t.get("name"), str) or not isinstance(t.get("inputSchema"), dict) for t in tools)
                or {t["name"] for t in tools} != NAMES):
            raise BridgeError("unexpected CONTROL roster")
        self.roster_verified = True
        return {"tools": tools}

    def call_tool(self, params):
        if not self.roster_verified:
            raise BridgeError("CONTROL roster not verified")
        if not isinstance(params, dict) or not isinstance(params.get("name"), str) or params["name"] not in NAMES:
            raise ValueError("unknown tool")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        result = self.request("/call", {"name": params["name"], "arguments": arguments})
        if (not isinstance(result, dict) or not isinstance(result.get("content"), list)
                or ("structuredContent" in result and not isinstance(result["structuredContent"], dict))
                or ("isError" in result and not isinstance(result["isError"], bool))):
            raise BridgeError("invalid CONTROL tool result")
        return result


def reject_constant(value):
    raise ValueError("invalid JSON constant")


def handle(bridge, message):
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method, ident = message["method"], message.get("id")
    if "id" not in message:
        return None
    try:
        params = message.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        if method == "initialize":
            requested = params.get("protocolVersion")
            result = {"protocolVersion": requested if isinstance(requested, str) and requested in VERSIONS else "2024-11-05",
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "industrial", "version": "1.0.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = bridge.list_tools()
        elif method == "tools/call":
            result = bridge.call_tool(params)
        else:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "Method not found"}}
        return {"jsonrpc": "2.0", "id": ident, "result": result}
    except ValueError:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32602, "message": "Invalid params"}}
    except BridgeError:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32603, "message": "CONTROL bridge failure"}}


def main():
    try:
        bridge = Bridge(os.environ.get("DSH_CONTROL_TOOL_BASE_URL", ""),
                        os.environ.get("DSH_CONTROL_API_KEY", ""))
    except BridgeError:
        print("Invalid trusted CONTROL binding", file=sys.stderr)
        return 2
    for line in sys.stdin.buffer:
        try:
            if len(line) > MAX_MESSAGE:
                raise ValueError("message too large")
            message = json.loads(line, parse_constant=reject_constant)
            response = handle(bridge, message)
        except (ValueError, UnicodeError, RecursionError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if response is not None:
            sys.stdout.buffer.write((json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
