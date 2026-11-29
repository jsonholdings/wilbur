"""JSON-RPC 2.0 over stdio for one MCP server (BACKLOG tool-mcp-client).

Clean-room, written from the public Model Context Protocol specification
(modelcontextprotocol.io, revision 2025-06-18): the stdio transport frames each
JSON-RPC message as one line of UTF-8 JSON with no embedded newline; the
client sends `initialize`, then the `notifications/initialized` notification,
then `tools/list` (paged by `nextCursor`) and `tools/call`. The server may log
to stderr, which is kept in a bounded temp file so a crash can say why.

Shutdown follows the spec's stdio order: close the server's stdin, wait, then
terminate, then kill -- only this client's own child process, by its handle.
"""
from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import tempfile
import threading
from typing import Any

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "wilbur", "version": "mcp-client"}
_EOF = object()


class McpError(RuntimeError):
    """A failed request: timeout, server exit, protocol or server error."""


class StdioServer:
    """One MCP server child process and its request/response pump."""

    def __init__(self, name: str, command: list[str], *, env: dict[str, str] | None = None,
                 cwd: str | None = None, timeout: float = 30.0) -> None:
        if not command or not all(isinstance(part, str) for part in command):
            raise McpError(f"mcp server {name!r}: command must be a non-empty list of strings")
        self.name = name
        self.command = list(command)
        self.env = dict(env or {})
        self.cwd = cwd
        self.timeout = float(timeout)
        self.proc: subprocess.Popen | None = None
        self.server_info: dict[str, Any] = {}
        self._ids = itertools.count(1)
        self._responses: "queue.Queue[Any]" = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr = None
        self._lock = threading.Lock()  # one request in flight per server
        self._dead = ""

    # --- lifecycle ---
    def start(self) -> None:
        self._stderr = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._stderr, cwd=self.cwd, env={**os.environ, **self.env},
                bufsize=0)
        except OSError as exc:
            self._dead = f"could not start: {exc}"
            raise McpError(f"mcp server {self.name!r} {self._dead}") from exc
        self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                        name=f"wilbur-mcp-{self.name}")
        self._reader.start()
        result = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO})
        self.server_info = (result.get("serverInfo") or {}) if isinstance(result, dict) else {}
        self.notify("notifications/initialized")

    def close(self, grace: float = 2.0) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=grace)
        if self._reader is not None:
            self._reader.join(timeout=grace)
        if proc.stdout:
            proc.stdout.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._dead = self._dead or "closed"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and not self._dead

    # --- framing ---
    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for raw in iter(self.proc.stdout.readline, b""):
            line = raw.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                continue  # not a JSON-RPC line; the spec forbids it, ignore it
            if not isinstance(message, dict):
                continue
            if "method" in message:
                self._on_server_message(message)
            else:
                self._responses.put(message)
        self._responses.put(_EOF)

    def _on_server_message(self, message: dict[str, Any]) -> None:
        """Answer a server-to-client request (ping, else method-not-found); drop notifications."""
        if "id" not in message:
            return
        if message.get("method") == "ping":
            self._send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
        else:
            self._send({"jsonrpc": "2.0", "id": message["id"],
                        "error": {"code": -32601, "message": "method not supported by client"}})

    def _send(self, message: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise McpError(f"mcp server {self.name!r} is not running")
        data = json.dumps(message, separators=(",", ":"), ensure_ascii=False) + "\n"
        try:
            self.proc.stdin.write(data.encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise McpError(self._exit_text("stdin closed")) from exc

    def _exit_text(self, why: str) -> str:
        code = self.proc.poll() if self.proc is not None else None
        tail = ""
        if self._stderr is not None:
            try:
                self._stderr.seek(0, os.SEEK_END)
                size = self._stderr.tell()
                self._stderr.seek(max(0, size - 400))
                tail = self._stderr.read().decode("utf-8", "replace").strip()
            except (OSError, ValueError):
                tail = ""
        text = f"mcp server {self.name!r} exited ({why}; exit code {code})"
        return f"{text}: {tail.splitlines()[-1][:200]}" if tail else text

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def request(self, method: str, params: dict[str, Any] | None = None,
                timeout: float | None = None) -> Any:
        if self._dead:
            raise McpError(f"mcp server {self.name!r} is unavailable ({self._dead})")
        wait = self.timeout if timeout is None else float(timeout)
        with self._lock:
            request_id = next(self._ids)
            message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
            if params is not None:
                message["params"] = params
            self._send(message)
            while True:
                try:
                    reply = self._responses.get(timeout=wait)
                except queue.Empty:
                    # Tell the server to stop (spec: notifications/cancelled); a late
                    # reply to this id is then discarded by the id check below.
                    try:
                        self.notify("notifications/cancelled",
                                    {"requestId": request_id, "reason": "timeout"})
                    except McpError:
                        pass
                    raise McpError(f"mcp server {self.name!r}: {method} timed out after {wait:g}s")
                if reply is _EOF:
                    try:
                        self.proc.wait(timeout=1.0)  # type: ignore[union-attr]
                    except subprocess.TimeoutExpired:
                        pass
                    self._dead = self._exit_text("crashed")
                    self._responses.put(_EOF)  # later requests see it too
                    raise McpError(self._dead)
                if reply.get("id") != request_id:
                    continue  # a late reply to a timed-out request
                if "error" in reply:
                    err = reply.get("error") or {}
                    raise McpError(f"mcp server {self.name!r}: {method} failed: "
                                   f"{err.get('message', 'error')} (code {err.get('code')})")
                return reply.get("result")

    # --- MCP methods ---
    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(50):  # a server that pages forever is cut off
            result = self.request("tools/list", {"cursor": cursor} if cursor else {})
            if not isinstance(result, dict):
                break
            tools.extend(t for t in result.get("tools") or [] if isinstance(t, dict) and t.get("name"))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return result if isinstance(result, dict) else {"content": [], "isError": True}
