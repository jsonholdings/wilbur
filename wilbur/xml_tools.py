"""Wilbur-side tool calling for models that write Qwen3-Coder XML tool calls.

Qwen3-Coder-Next writes a tool call as text:

    <tool_call>
    <function=run_tests>
    <parameter=path>
    tests/test_x.py
    </parameter>
    </function>
    </tool_call>

Served from a GGUF with no Ollama PARSER, the server converts that text to a
JSON tool call itself, and in the 2026-11-27 bake-off it handed back empty or
truncated arguments (HTTP 500 "invalid tool call arguments for \"run_tests\":
unexpected end of JSON input") and runaway generations (one turn 6,241 ->
39,012 tokens). With tool_call_format = "qwen3_xml" the client sends no
`tools` field, so the server never parses a call: this module renders the
tool list and the history into the prompt the model was trained on, reads the
calls back out of the plain reply text, and coerces each value against the
tool's JSON schema. Written from the format the model's chat template shows;
no third-party parser code is used.
"""
from __future__ import annotations

import json
import re
from typing import Any

QWEN3_XML = "qwen3_xml"
NATIVE = "native"
FORMATS = (NATIVE, QWEN3_XML)

OPEN_CALL = "<tool_call>"
CLOSE_CALL = "</tool_call>"
_FUNCTION_OPEN = re.compile(r"<function=([^>\n]*)>")
_PARAMETER_OPEN = re.compile(r"<parameter=([^>\n]*)>")
# A value ends at a </parameter> that is followed only by the next parameter or
# the end of the function, so a file body that itself contains "<parameter=",
# "</parameter>" or "</tool_call>" stays one value. A model that forgets
# </parameter> is read up to the next parameter on a new line.
_PARAMETER_CLOSE = re.compile(r"</parameter>(?=\s*(?:<parameter=|\Z))")
_PARAMETER_FALLBACK = re.compile(r"\n<parameter=|\Z")
# A call ends at </function> followed by </tool_call>; without the wrapper's
# close (end of sequence), at </function> followed by the next call or the end.
_CALL_END = re.compile(r"</function>\s*</tool_call>")
_FUNCTION_END = re.compile(r"</function>(?=\s*(?:<tool_call>|<function=|</tool_call>|\Z))")


class XmlToolCallError(ValueError):
    """The reply holds a tool-call block this parser cannot read."""


def _tool_spec(tool: dict[str, Any]) -> dict[str, Any]:
    return tool.get("function") or tool


def render_tools_prompt(tools: list[dict[str, Any]]) -> str:
    """The `# Tools` block the Qwen3-Coder chat template puts in the system turn."""
    lines = ["# Tools", "", "You have access to the following functions:", "", "<tools>"]
    for tool in tools:
        spec = _tool_spec(tool)
        lines += ["<function>", f"<name>{spec.get('name', '')}</name>"]
        if spec.get("description"):
            lines.append(f"<description>{spec['description'].strip()}</description>")
        params = spec.get("parameters") or {}
        lines.append("<parameters>")
        for pname, pschema in (params.get("properties") or {}).items():
            lines += ["<parameter>", f"<name>{pname}</name>"]
            if isinstance(pschema, dict):
                if pschema.get("type"):
                    lines.append(f"<type>{json.dumps(pschema['type']).strip(chr(34))}</type>")
                if pschema.get("description"):
                    lines.append(f"<description>{pschema['description'].strip()}</description>")
                if pschema.get("enum"):
                    lines.append(f"<enum>{json.dumps(pschema['enum'])}</enum>")
            lines.append("</parameter>")
        if params.get("required"):
            lines.append(f"<required>{json.dumps(params['required'])}</required>")
        lines += ["</parameters>", "</function>"]
    lines += [
        "</tools>", "",
        "If you choose to call a function ONLY reply in the following format with NO suffix:", "",
        "<tool_call>", "<function=example_function_name>", "<parameter=example_parameter_1>",
        "value_1", "</parameter>", "<parameter=example_parameter_2>",
        "This is the value for the second parameter", "that can span", "multiple lines",
        "</parameter>", "</function>", "</tool_call>", "",
        "<IMPORTANT>", "Reminder:",
        "- Function calls MUST follow the specified format: an inner <function=...></function> "
        "block must be nested within <tool_call></tool_call> XML tags",
        "- Required parameters MUST be specified",
        "- You may provide optional reasoning for your function call in natural language "
        "BEFORE the function call, but NOT after",
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls",
        "</IMPORTANT>",
    ]
    return "\n".join(lines)


def render_call(name: str, arguments: Any) -> str:
    """One call in the model's own format (for replaying history)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}
    parts = [OPEN_CALL, f"<function={name}>"]
    for key, value in (arguments or {}).items() if isinstance(arguments, dict) else ():
        text = value if isinstance(value, str) else json.dumps(value)
        parts += [f"<parameter={key}>", text, "</parameter>"]
    parts += ["</function>", CLOSE_CALL]
    return "\n".join(parts)


def prepare_messages(messages: list[dict[str, Any]],
                     tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages for a server that is sent no `tools`: the tool list joins the
    system turn, assistant tool calls become their XML text, and tool results
    become the user turn of <tool_response> blocks the template would write.
    The caller's list is not changed."""
    out: list[dict[str, Any]] = []
    tools_prompt = render_tools_prompt(tools) if tools else ""
    placed = not tools_prompt
    for message in messages:
        role = message.get("role")
        if role == "system" and not placed:
            body = (message.get("content") or "").rstrip()
            out.append({**message, "content": f"{body}\n\n{tools_prompt}" if body else tools_prompt})
            placed = True
        elif role == "assistant" and message.get("tool_calls"):
            # As the template writes it: text, a blank line, then the calls.
            calls = "\n".join(render_call((raw.get("function", raw)).get("name", ""),
                                           (raw.get("function", raw)).get("arguments", {}))
                               for raw in message["tool_calls"])
            text = (message.get("content") or "").strip()
            clean = {k: v for k, v in message.items() if k != "tool_calls"}
            out.append({**clean, "content": f"{text}\n\n{calls}" if text else calls})
        elif role == "tool":
            block = f"<tool_response>\n{message.get('content') or ''}\n</tool_response>"
            if out and out[-1].get("_wilbur_tool_responses"):
                out[-1]["content"] += "\n" + block
            else:
                out.append({"role": "user", "content": block, "_wilbur_tool_responses": True})
        else:
            out.append(message)
    if not placed:
        out.insert(0, {"role": "system", "content": tools_prompt})
    for message in out:
        message.pop("_wilbur_tool_responses", None)
    return out


def _schema_type(schema: Any) -> str:
    kind = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    return kind or ""


def coerce(value: str, schema: Any) -> Any:
    """A parameter's text as the type its schema names. A value that does not
    fit stays the string the model wrote; the tool's own validation reports it."""
    kind = _schema_type(schema)
    stripped = value.strip()
    if kind == "string":
        return value
    if kind == "integer":
        try:
            return int(stripped)
        except ValueError:
            try:
                number = float(stripped)
            except ValueError:
                return value
            return int(number) if number.is_integer() else number
    if kind == "number":
        try:
            number = float(stripped)
        except ValueError:
            return value
        return int(number) if number.is_integer() and "." not in stripped else number
    if kind == "boolean":
        lowered = stripped.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        return value
    if kind in ("object", "array") or not kind:
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return value
        if kind == "object" and not isinstance(parsed, dict):
            return value
        if kind == "array" and not isinstance(parsed, list):
            return value
        if not kind and not isinstance(parsed, (dict, list)):
            return value  # an untyped "42" stays text, as written
        return parsed
    if kind == "null" and stripped.lower() in ("null", "none", ""):
        return None
    return value


def _strip_value(text: str) -> str:
    """The template puts the value on its own lines: drop that one newline each side."""
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def _parse_function(block: str, schemas: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """(name, arguments) from `<function=NAME>...` (the closing </function>
    already cut off)."""
    match = _FUNCTION_OPEN.search(block)
    if not match:
        raise XmlToolCallError("tool_call block has no <function=NAME>")
    name = match.group(1).strip()
    if not name:
        raise XmlToolCallError("tool_call block has an empty function name")
    inner = block[match.end():]
    props = ((schemas.get(name) or {}).get("properties") or {})
    arguments: dict[str, Any] = {}
    pos = 0
    while True:
        popen = _PARAMETER_OPEN.search(inner, pos)
        if not popen:
            break
        pname = popen.group(1).strip()
        close = _PARAMETER_CLOSE.search(inner, popen.end())
        fallback = _PARAMETER_FALLBACK.search(inner, popen.end())
        if close is not None:
            stop, pos = close.start(), close.end()
        else:
            stop = pos = fallback.start() if fallback else len(inner)
        arguments[pname] = coerce(_strip_value(inner[popen.end():stop]), props.get(pname))
    return name, arguments


def parse_tool_calls(text: str, tools: list[dict[str, Any]] | None = None
                     ) -> tuple[list[tuple[str, dict[str, Any]]], str]:
    """(calls, remaining content) from a reply. Raises XmlToolCallError on a
    block it cannot read (an unclosed call, a call with no function), so the
    turn goes to the R1 retry instead of running half a call."""
    schemas = {(_tool_spec(t)).get("name", ""): (_tool_spec(t).get("parameters") or {})
               for t in tools or []}
    calls: list[tuple[str, dict[str, Any]]] = []
    kept: list[str] = []
    pos = 0
    while True:
        start = text.find(OPEN_CALL, pos)
        bare = _FUNCTION_OPEN.search(text, pos)
        if start < 0 and bare is None:
            kept.append(text[pos:])
            break
        wrapped = start >= 0 and (bare is None or start < bare.start())
        begin = start if wrapped else bare.start()
        kept.append(text[pos:begin])
        body_start = begin + len(OPEN_CALL) if wrapped else begin
        end = _CALL_END.search(text, body_start) if wrapped else None
        if end is not None:
            body_end, pos = end.start(), end.end()
        else:
            fend = _FUNCTION_END.search(text, body_start)
            if fend is None:
                raise XmlToolCallError("<tool_call> is not closed (reply cut off mid-call)")
            body_end, pos = fend.start(), fend.end()
            trailing = re.match(r"\s*</tool_call>", text[pos:])
            if trailing:
                pos += trailing.end()
        calls.append(_parse_function(text[body_start:body_end], schemas))
    content = "".join(kept).strip()
    return calls, content


class RunawayGuard:
    """Counts streamed content pieces (~1 token each) written inside an
    unclosed <tool_call>; feed() turns True once the count passes `limit`,
    so the stream can be cut instead of running for minutes."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.inside = 0
        self._open = False
        self._carry = ""

    def feed(self, piece: str) -> bool:
        text = self._carry + piece
        pos = 0
        while True:
            tag = CLOSE_CALL if self._open else OPEN_CALL
            found = text.find(tag, pos)
            if found < 0:
                break
            self._open = not self._open
            self.inside = 0
            pos = found + len(tag)
        self._carry = text[max(pos, len(text) - len(CLOSE_CALL) + 1):]
        if self._open:
            self.inside += 1
        return self.limit > 0 and self.inside > self.limit
