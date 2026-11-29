"""MCP client (BACKLOG tool-mcp-client, tooling-parity-2026-11): stdio servers first.

Config (all default off / empty):

    "mcp_client": true,
    "mcp_timeout_s": 30,
    "mcp_max_tools": 8,
    "mcp_servers": {
      "sqlite": {"command": ["uvx", "mcp-server-sqlite", "--db-path", "/x.db"],
                 "allow": ["list_tables", "read_query"],
                 "read_only": ["list_tables", "read_query"],
                 "env": {}, "timeout": 20}
    }

- A server is started only when the switch is on AND its `allow` list is non-empty, and
  only tools matching `allow` (exact names or fnmatch patterns) enter the tool schema,
  so the schema budget grows by what the owner named, capped at `mcp_max_tools`.
- Tools are named `mcp__<server>__<tool>`. Their results are untrusted
  (wilbur.safety UNTRUSTED_TOOL_PREFIXES covers `mcp_`), so the injection guard wraps
  them and remembers their tokens as taint.
- Approval: the spec says tool annotations are hints and untrusted, so they can only
  make a call MORE guarded, never less, unless the owner lists the tool in `read_only`.
  readOnlyHint true and openWorldHint false: no prompt. Destructive or open-world
  (the spec's defaults when unannotated): a SAFETY CHECK that always asks and that an
  auto approver (headless -y, loop) refuses. Anything else: the normal approval rules.
"""
from __future__ import annotations

import atexit
import fnmatch
import json
import re
import threading
from typing import Any

from .. import safety
from ..tools.base import Approval, ToolContext, ToolResult, clamp, denial_message
from .client import McpError, StdioServer

PREFIX = "mcp__"
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
MAX_NAME = 64


def tool_name(server: str, tool: str) -> str:
    name = f"{PREFIX}{_UNSAFE.sub('_', server)}__{_UNSAFE.sub('_', tool)}"
    return name[:MAX_NAME]


def allowed(tool: str, allow: list[str]) -> bool:
    return any(tool == pattern or fnmatch.fnmatchcase(tool, pattern) for pattern in allow or [])


def classify(annotations: dict[str, Any] | None, owner_read_only: bool) -> str:
    """'read' (no prompt), 'outward' (always asks) or 'write' (normal approval)."""
    if owner_read_only:
        return "read"
    hints = annotations if isinstance(annotations, dict) else {}
    read_only = hints.get("readOnlyHint") is True
    open_world = hints.get("openWorldHint") is not False          # spec default: true
    destructive = not read_only and hints.get("destructiveHint") is not False  # default: true
    if read_only and not open_world:
        return "read"
    if destructive or (open_world and not read_only):
        return "outward"
    return "write"


class McpManager:
    """Started servers by name; closes them all at session end."""

    def __init__(self) -> None:
        self.servers: dict[str, StdioServer] = {}
        self.notes: list[str] = []  # why a server or tool was skipped
        self._lock = threading.Lock()

    def server(self, name: str, spec: dict[str, Any], default_timeout: float) -> StdioServer | None:
        with self._lock:
            existing = self.servers.get(name)
            if existing is not None and existing.alive:
                return existing
            server = StdioServer(name, list(spec.get("command") or []), env=spec.get("env"),
                                 cwd=spec.get("cwd"), timeout=float(spec.get("timeout") or default_timeout))
            try:
                server.start()
            except McpError as exc:
                server.close(grace=0.5)
                self.notes.append(str(exc))
                return None
            self.servers[name] = server
            return server

    def close(self) -> None:
        with self._lock:
            servers, self.servers = list(self.servers.values()), {}
        for server in servers:
            server.close()


_default: McpManager | None = None


def default_manager() -> McpManager:
    global _default
    if _default is None:
        _default = McpManager()
        atexit.register(_default.close)
    return _default


class McpTool:
    def __init__(self, manager: McpManager, server: str, spec: dict[str, Any],
                 remote: dict[str, Any], default_timeout: float) -> None:
        self.manager = manager
        self.server = server
        self.spec = spec
        self.default_timeout = default_timeout
        self.remote_name = str(remote["name"])
        self.name = tool_name(server, self.remote_name)
        desc = str(remote.get("description") or remote.get("title") or self.remote_name)
        self.description = f"[MCP {server}] {desc}"[:1024]
        schema = remote.get("inputSchema")
        self.schema = schema if isinstance(schema, dict) and schema.get("type") == "object" else {
            "type": "object", "properties": {}}
        self.kind = classify(remote.get("annotations"),
                             allowed(self.remote_name, list(spec.get("read_only") or [])))
        self.read_only = self.kind == "read"

    def _approve(self, args: dict[str, Any], ctx: ToolContext) -> Approval:
        if self.kind == "read":
            return Approval.GRANTED
        detail = f"MCP {self.server}.{self.remote_name} {json.dumps(args, sort_keys=True)[:300]}"
        if self.kind == "outward":
            approve = ctx.approve
            if not getattr(approve, "honours_safety_ask", False):
                return Approval.DENIED  # no human to ask: an outward MCP call never auto-runs
            detail = f"{safety.ASK_MARK}MCP tool may write or act outside the project\n    {detail}"
        return ctx.approve(self.name, detail)

    def run(self, args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult:
        args = args if isinstance(args, dict) else {}
        # Defence in depth: the registry already holds allow-listed tools only.
        if not allowed(self.remote_name, list(self.spec.get("allow") or [])):
            return ToolResult(f"{self.name}: not in the allow list for MCP server {self.server!r}.",
                              is_error=True)
        outcome = self._approve(args, ctx)
        if outcome is not Approval.GRANTED:
            return ToolResult(denial_message(f"MCP call {self.name}", outcome), is_error=True)
        server = self.manager.server(self.server, self.spec, self.default_timeout)
        if server is None:
            return ToolResult(f"{self.name}: MCP server {self.server!r} is unavailable "
                              f"({'; '.join(self.manager.notes[-1:])}).", is_error=True)
        try:
            result = server.call_tool(self.remote_name, args)
        except McpError as exc:
            return ToolResult(f"{self.name}: {exc}", is_error=True)
        text = render_result(result)
        return ToolResult(clamp(text, ctx.config.max_tool_output_chars, ctx.config.max_tool_output_lines),
                          is_error=bool(result.get("isError")))


def render_result(result: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind == "resource":
            res = item.get("resource") or {}
            parts.append(str(res.get("text") or f"[resource {res.get('uri', '')}]"))
        elif kind == "resource_link":
            parts.append(f"[resource link {item.get('uri', '')}]")
        else:
            parts.append(f"[{kind} content omitted]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], sort_keys=True))
    return "\n".join(parts) if parts else "(no content)"


def mcp_tools(config: Any, manager: McpManager | None = None) -> list[McpTool]:
    """Tools for every allow-listed server; [] when the switch is off (the default)."""
    if not getattr(config, "mcp_client", False):
        return []
    servers = getattr(config, "mcp_servers", None) or {}
    if not isinstance(servers, dict):
        return []
    manager = manager or default_manager()
    timeout = float(getattr(config, "mcp_timeout_s", 30) or 30)
    budget = max(0, int(getattr(config, "mcp_max_tools", 8)))
    tools: list[McpTool] = []
    for name, spec in servers.items():
        if not isinstance(spec, dict) or not spec.get("allow"):
            continue  # no allow list = never started, never in the schema
        server = manager.server(str(name), spec, timeout)
        if server is None:
            continue
        try:
            listed = server.list_tools()
        except McpError as exc:
            manager.notes.append(str(exc))
            continue
        for remote in listed:
            if not allowed(str(remote["name"]), list(spec["allow"])):
                continue
            if len(tools) >= budget:
                manager.notes.append(f"mcp_max_tools={budget} reached; skipped {name}.{remote['name']}")
                continue
            tools.append(McpTool(manager, str(name), spec, remote, timeout))
    return tools


__all__ = ["McpError", "McpManager", "McpTool", "StdioServer", "classify", "mcp_tools",
           "render_result", "tool_name", "default_manager"]
