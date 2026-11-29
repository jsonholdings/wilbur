"""tool_call_format = "qwen3_xml": Wilbur renders and parses Qwen3-Coder XML
tool calls itself (bake-off 2026-11-27: the server's conversion returned
`invalid tool call arguments for "run_tests": unexpected end of JSON input`).

Fixtures follow the format the Qwen3-Coder-Next GGUF chat template writes
(read from the bake-off server's /api/show): the container log records the
500s but not the model's raw text, so the replies below are in that format."""
import io
import json

import pytest

import wilbur.llm as llm
from wilbur import xml_tools
from wilbur.backend_openai import OpenAIClient
from wilbur.catalog import tool_call_format_for
from wilbur.config import Config
from wilbur.fake_backend import make_client

TOOLS = [
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run pytest.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "test path"},
            "timeout": {"type": "integer"},
            "verbose": {"type": "boolean"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"},
            "mode": {"type": ["string", "null"]}}}}},
    {"type": "function", "function": {
        "name": "edit", "parameters": {"type": "object", "properties": {
            "edits": {"type": "array"}, "opts": {"type": "object"}, "ratio": {"type": "number"}}}}},
]
KNOWN = {"run_tests", "write_file", "edit"}

SINGLE = """I'll run the failing test first.

<tool_call>
<function=run_tests>
<parameter=path>
tests/test_cart.py
</parameter>
<parameter=timeout>
120
</parameter>
<parameter=verbose>
true
</parameter>
</function>
</tool_call>"""

MULTI = """<tool_call>
<function=run_tests>
<parameter=path>
tests/a.py
</parameter>
</function>
</tool_call>
<tool_call>
<function=write_file>
<parameter=path>
b.py
</parameter>
<parameter=content>
x = 1
</parameter>
</function>
</tool_call>"""

NESTED = """<tool_call>
<function=write_file>
<parameter=path>
src/render.py
</parameter>
<parameter=content>
def tag(name: str) -> str:
    return f"<parameter={name}>" if name else '<b>"quoted" & \\'x\\'</b>'


html = "</tool_call> inside a string is fine"
</parameter>
</function>
</tool_call>"""

TYPED = """<tool_call>
<function=edit>
<parameter=edits>
[{"old": "a", "new": "b"}]
</parameter>
<parameter=opts>
{"dry_run": false}
</parameter>
<parameter=ratio>
0.5
</parameter>
</function>
</tool_call>"""

MALFORMED_UNCLOSED = """Let me run it.

<tool_call>
<function=run_tests>
<parameter=path>
tests/test_cart.py"""

MALFORMED_NO_FUNCTION = "<tool_call>\nrun_tests tests/a.py\n</tool_call>"


def test_single_call_typed_and_text_kept():
    calls, content = xml_tools.parse_tool_calls(SINGLE, TOOLS)
    assert calls == [("run_tests", {"path": "tests/test_cart.py", "timeout": 120, "verbose": True})]
    assert content == "I'll run the failing test first."


def test_multiple_calls_in_order():
    calls, content = xml_tools.parse_tool_calls(MULTI, TOOLS)
    assert [c[0] for c in calls] == ["run_tests", "write_file"]
    assert calls[1][1] == {"path": "b.py", "content": "x = 1"}
    assert content == ""


def test_nested_tags_and_quotes_inside_a_string_value():
    """The value runs to its own </parameter>: a <parameter=...> or a
    </tool_call> written inside the file's text does not end it."""
    calls, _ = xml_tools.parse_tool_calls(NESTED, TOOLS)
    assert len(calls) == 1 and calls[0][0] == "write_file"
    body = NESTED.split("<parameter=content>\n", 1)[1].rsplit("\n</parameter>", 1)[0]
    assert calls[0][1] == {"path": "src/render.py", "content": body}
    assert '<parameter={name}>' in body and "</tool_call> inside" in body


def test_array_object_number_coercion():
    calls, _ = xml_tools.parse_tool_calls(TYPED, TOOLS)
    assert calls == [("edit", {"edits": [{"old": "a", "new": "b"}], "opts": {"dry_run": False},
                               "ratio": 0.5})]


def test_coerce_leaves_misfits_as_text():
    assert xml_tools.coerce("abc", {"type": "integer"}) == "abc"
    assert xml_tools.coerce("maybe", {"type": "boolean"}) == "maybe"
    assert xml_tools.coerce("[1,", {"type": "array"}) == "[1,"
    assert xml_tools.coerce("007", {"type": "string"}) == "007"
    assert xml_tools.coerce("42", None) == "42"
    assert xml_tools.coerce("x", {"type": ["string", "null"]}) == "x"


def test_missing_close_tags_still_parse():
    text = "<tool_call>\n<function=run_tests>\n<parameter=path>\na.py\n<parameter=timeout>\n5\n</function>"
    calls, _ = xml_tools.parse_tool_calls(text, TOOLS)
    assert calls == [("run_tests", {"path": "a.py", "timeout": 5})]


def test_bare_function_without_tool_call_wrapper():
    text = "<function=run_tests>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    calls, content = xml_tools.parse_tool_calls(text, TOOLS)
    assert calls == [("run_tests", {"path": "a.py"})] and content == ""


@pytest.mark.parametrize("text", [MALFORMED_UNCLOSED, MALFORMED_NO_FUNCTION,
                                  "<tool_call>\n<function=>\n</function>\n</tool_call>"])
def test_malformed_raises(text):
    with pytest.raises(xml_tools.XmlToolCallError):
        xml_tools.parse_tool_calls(text, TOOLS)


def test_plain_text_reply_has_no_calls():
    assert xml_tools.parse_tool_calls("All tests pass.", TOOLS) == ([], "All tests pass.")


def test_runaway_guard_counts_only_inside_an_open_call():
    guard = xml_tools.RunawayGuard(3)
    assert not any(guard.feed(p) for p in ["a", "b", "c", "d", "e"])  # prose: never cut
    assert not guard.feed("<tool_")
    assert not guard.feed("call>\n")  # tag split across pieces
    assert not guard.feed("x") and not guard.feed("y")
    assert guard.feed("z")
    closed = xml_tools.RunawayGuard(3)  # 3 pieces inside, then closed: never cut
    for piece in ["<tool_call>", "a", "</tool_", "call>", "b", "c", "d"]:
        assert not closed.feed(piece)


def test_prepare_messages_renders_tools_history_and_results():
    history = [
        {"role": "system", "content": "You are Wilbur."},
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": "Running.", "tool_calls": [
            {"function": {"name": "run_tests", "arguments": {"path": "a.py", "timeout": 5}}}]},
        {"role": "tool", "content": "1 failed"},
        {"role": "tool", "content": "log"},
    ]
    out = xml_tools.prepare_messages(history, TOOLS)
    assert out[0]["content"].startswith("You are Wilbur.\n\n# Tools")
    assert "<name>run_tests</name>" in out[0]["content"]
    assert "<type>integer</type>" in out[0]["content"]
    assert out[2] == {"role": "assistant", "content": (
        "Running.\n\n<tool_call>\n<function=run_tests>\n<parameter=path>\na.py\n</parameter>\n"
        "<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>")}
    assert out[3] == {"role": "user", "content":
                      "<tool_response>\n1 failed\n</tool_response>\n<tool_response>\nlog\n</tool_response>"}
    assert len(out) == 4
    assert history[2]["tool_calls"]  # caller's list untouched
    # round trip: what Wilbur replays is what it parses
    assert xml_tools.parse_tool_calls(out[2]["content"], TOOLS)[0] == [
        ("run_tests", {"path": "a.py", "timeout": 5})]


def test_catalog_flags_only_coder_next():
    assert tool_call_format_for("hf.co/unsloth/Qwen3-Coder-Next-GGUF:UD-IQ4_XS") == "qwen3_xml"
    assert tool_call_format_for("qwen3-coder:30b") == "native"
    assert tool_call_format_for("qwen3:14b") == "native"


def test_make_client_takes_catalog_then_config():
    cfg = Config()
    assert make_client(cfg, "hf.co/unsloth/Qwen3-Coder-Next-GGUF:Q4").tool_call_format == "qwen3_xml"
    assert make_client(cfg, "qwen3:14b").tool_call_format == "native"
    cfg.tool_call_format = "native"
    assert make_client(cfg, "hf.co/unsloth/Qwen3-Coder-Next-GGUF:Q4").tool_call_format == "native"
    cfg.tool_call_format = "json"
    with pytest.raises(ValueError, match="tool_call_format"):
        cfg.validate()


# ---- Ollama client --------------------------------------------------------

def _ollama_stream(pieces, sent):
    def urlopen(request, timeout=None):
        sent.append(json.loads(request.data))
        lines = [json.dumps({"message": {"content": p}, "done": False}) for p in pieces]
        lines.append(json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop",
                                 "eval_count": len(pieces)}))
        return io.BytesIO(("\n".join(lines) + "\n").encode())
    return urlopen


def _xml_client(cls=llm.OllamaClient):
    client = cls("http://x", "hf.co/unsloth/Qwen3-Coder-Next-GGUF:UD-IQ4_XS")
    client.tool_call_format = "qwen3_xml"
    return client


def test_ollama_xml_mode_sends_no_tools_and_parses(monkeypatch):
    sent = []
    monkeypatch.setattr(llm.urllib.request, "urlopen", _ollama_stream([SINGLE[:40], SINGLE[40:]], sent))
    reply = _xml_client().chat([{"role": "system", "content": "S"}, {"role": "user", "content": "go"}],
                               TOOLS, known_tools=KNOWN)
    assert "tools" not in sent[0] and "format" not in sent[0]
    assert "# Tools" in sent[0]["messages"][0]["content"]
    assert [(c.name, c.arguments) for c in reply.tool_calls] == [
        ("run_tests", {"path": "tests/test_cart.py", "timeout": 120, "verbose": True})]
    assert reply.content == "I'll run the failing test first."


def test_ollama_xml_malformed_raises_r1_parse_error(monkeypatch):
    monkeypatch.setattr(llm.urllib.request, "urlopen", _ollama_stream([MALFORMED_UNCLOSED], []))
    with pytest.raises(RuntimeError, match=r"^ollama: could not parse tool call") as info:
        _xml_client().chat([{"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN)
    from wilbur.agent import _TOOL_PARSE_ERROR
    assert _TOOL_PARSE_ERROR.search(str(info.value))


def test_ollama_xml_runaway_cut(monkeypatch):
    pieces = ["<tool_call>\n<function=write_file>\n<parameter=content>\n"] + ["x"] * 50
    monkeypatch.setattr(llm.urllib.request, "urlopen", _ollama_stream(pieces, []))
    client = _xml_client()
    client.xml_tool_call_max_tokens = 10
    with pytest.raises(RuntimeError, match="runaway"):
        client.chat([{"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN)


def test_ollama_xml_constrained_retry_uses_format_not_xml(monkeypatch):
    sent = []
    body = json.dumps({"content": "", "tool_calls": [{"name": "run_tests", "arguments": {"path": "a"}}]})
    monkeypatch.setattr(llm.urllib.request, "urlopen", _ollama_stream([body], sent))
    reply = _xml_client().chat([{"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN,
                               constrained=True)
    assert "format" in sent[0] and "tools" not in sent[0]
    assert sent[0]["messages"] == [{"role": "user", "content": "go"}]
    assert reply.tool_calls[0].arguments == {"path": "a"}


def test_json_path_payload_byte_identical_control(monkeypatch):
    """Control: tool_call_format "native" (every model but Coder-Next) sends
    the same bytes as before this change and reads native tool calls."""
    sent_raw = []

    def urlopen(request, timeout=None):
        sent_raw.append(request.data)
        return io.BytesIO(json.dumps({"message": {"content": "", "tool_calls": [
            {"function": {"name": "run_tests", "arguments": {"path": "a"}}}]}, "done": True}).encode())
    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    messages = [{"role": "user", "content": "go"}]
    reply = llm.OllamaClient("http://x", "qwen3:14b").chat(messages, TOOLS, known_tools=KNOWN)
    expected = json.dumps({"model": "qwen3:14b", "messages": messages, "stream": True,
                           "options": {"temperature": 0.15, "top_p": 0.9, "num_ctx": 65536},
                           "keep_alive": "30m", "tools": TOOLS}).encode()
    assert sent_raw[0] == expected
    assert [(c.name, c.arguments) for c in reply.tool_calls] == [("run_tests", {"path": "a"})]


# ---- OpenAI-compatible backend (llama-server) -----------------------------

def _sse(pieces, sent):
    def urlopen(request, timeout=None):
        sent.append(json.loads(request.data))
        lines = [("data: " + json.dumps({"choices": [{"delta": {"content": p}}]})) for p in pieces]
        lines.append("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}))
        lines.append("data: [DONE]")
        return io.BytesIO(("\n\n".join(lines) + "\n\n").encode())
    return urlopen


def test_openai_xml_mode_parses_multi(monkeypatch):
    sent = []
    monkeypatch.setattr(llm.urllib.request, "urlopen", _sse([MULTI[:30], MULTI[30:]], sent))
    reply = _xml_client(OpenAIClient).chat(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN)
    assert "tools" not in sent[0]
    assert "<tools>" in sent[0]["messages"][0]["content"]
    assert [c.name for c in reply.tool_calls] == ["run_tests", "write_file"]


def test_openai_xml_malformed_matches_r1(monkeypatch):
    monkeypatch.setattr(llm.urllib.request, "urlopen", _sse([MALFORMED_NO_FUNCTION], []))
    with pytest.raises(RuntimeError) as info:
        _xml_client(OpenAIClient).chat([{"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN)
    from wilbur.agent import _TOOL_PARSE_ERROR
    assert _TOOL_PARSE_ERROR.search(str(info.value))


def test_openai_xml_runaway_cut(monkeypatch):
    pieces = ["<tool_call>\n<function=write_file>\n"] + ["y"] * 40
    monkeypatch.setattr(llm.urllib.request, "urlopen", _sse(pieces, []))
    client = _xml_client(OpenAIClient)
    client.xml_tool_call_max_tokens = 5
    with pytest.raises(RuntimeError, match="runaway"):
        client.chat([{"role": "user", "content": "go"}], TOOLS, known_tools=KNOWN)


def test_r1_regex_now_catches_the_bakeoff_error():
    from wilbur.agent import _TOOL_PARSE_ERROR
    assert _TOOL_PARSE_ERROR.search(
        'ollama: llama-server returned invalid tool call arguments for "run_tests": '
        "unexpected end of JSON input")
    assert not _TOOL_PARSE_ERROR.search("ollama: model not found")
