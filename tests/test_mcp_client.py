"""tool-mcp-client: stdio MCP client against a tiny fake server (no network)."""
import sys
from pathlib import Path

import pytest

from wilbur import safety
from wilbur.config import Config
from wilbur.mcp import McpManager, classify, mcp_tools, tool_name
from wilbur.mcp.client import McpError, StdioServer
from wilbur.tools import build_registry
from wilbur.tools.base import Approval, ToolContext

FAKE = str(Path(__file__).parent / "fixtures" / "fake_mcp_server.py")


def _cfg(mode="normal", allow=("echo", "send_message", "write_note"), **server):
    cfg = Config()
    cfg.mcp_client = True
    cfg.mcp_timeout_s = 5
    cfg.mcp_servers = {"fake": {"command": [sys.executable, FAKE, mode], "allow": list(allow), **server}}
    return cfg


@pytest.fixture
def manager():
    m = McpManager()
    yield m
    m.close()


class Asker:
    """An interactive approver (honours SAFETY CHECK asks) that records each question."""
    honours_safety_ask = True

    def __init__(self, answer=Approval.GRANTED):
        self.answer = answer
        self.asked = []

    def __call__(self, tool, detail):
        self.asked.append((tool, detail))
        return self.answer


def _ctx(cfg, approve, tmp_path):
    return ToolContext(cwd=str(tmp_path), config=cfg, read_files={}, approve=approve)


def _tools(cfg, manager):
    return {t.name: t for t in mcp_tools(cfg, manager=manager)}


def test_list_and_call_with_paging_and_namespacing(manager, tmp_path):
    tools = _tools(_cfg(), manager)
    assert set(tools) == {"mcp__fake__echo", "mcp__fake__send_message", "mcp__fake__write_note"}
    assert manager.servers["fake"].server_info["name"] == "fake"
    result = tools["mcp__fake__echo"].run({"text": "hi"}, _ctx(_cfg(), Asker(), tmp_path))
    assert not result.is_error and result.output.endswith("hi")


def test_tool_name_is_sanitised_and_bounded():
    assert tool_name("my srv", "a.b/c") == "mcp__my_srv__a_b_c"
    assert len(tool_name("s" * 40, "t" * 40)) == 64


def test_allow_list_blocks(manager, tmp_path):
    tools = _tools(_cfg(allow=["echo"]), manager)
    assert "mcp__fake__secret_admin" not in tools and set(tools) == {"mcp__fake__echo"}
    # Defence in depth: a tool object whose allow list changed refuses to run.
    tool = tools["mcp__fake__echo"]
    tool.spec = {**tool.spec, "allow": []}
    result = tool.run({"text": "x"}, _ctx(_cfg(), Asker(), tmp_path))
    assert result.is_error and "allow list" in result.output


def test_no_allow_list_never_starts_the_server(manager):
    assert _tools(_cfg(allow=()), manager) == {} and manager.servers == {}


def test_budget_caps_schema(manager):
    cfg = _cfg(allow=["*"])
    cfg.mcp_max_tools = 2
    assert len(_tools(cfg, manager)) == 2
    assert any("mcp_max_tools=2" in note for note in manager.notes)


def test_timeout(manager, tmp_path):
    cfg = _cfg("hang_on_call", timeout=0.5)
    tools = _tools(cfg, manager)
    result = tools["mcp__fake__echo"].run({"text": "x"}, _ctx(cfg, Asker(), tmp_path))
    assert result.is_error and "timed out after 0.5s" in result.output


def test_server_crash_is_reported_not_raised(manager, tmp_path):
    cfg = _cfg("crash_on_call")
    tools = _tools(cfg, manager)
    ctx = _ctx(cfg, Asker(), tmp_path)
    result = tools["mcp__fake__echo"].run({"text": "x"}, ctx)
    assert result.is_error and "exited (crashed; exit code 7)" in result.output and "boom" in result.output


def test_server_that_dies_at_start_is_skipped(manager):
    assert _tools(_cfg("die_at_start"), manager) == {}
    assert any("exited" in note for note in manager.notes)


def test_missing_command_is_skipped(manager):
    cfg = _cfg()
    cfg.mcp_servers["fake"]["command"] = [str(Path(FAKE).parent / "no-such-mcp-binary")]
    assert _tools(cfg, manager) == {} and "could not start" in manager.notes[-1]


def test_outward_tool_asks_and_auto_approver_refuses(manager, tmp_path):
    cfg = _cfg()
    tools = _tools(cfg, manager)
    asker = Asker()
    assert not tools["mcp__fake__send_message"].run({"to": "x"}, _ctx(cfg, asker, tmp_path)).is_error
    assert asker.asked and asker.asked[0][1].startswith(safety.ASK_MARK)
    # Headless -y / loop: no human, so an outward MCP call never runs.
    auto = lambda tool, detail: Approval.GRANTED  # noqa: E731
    result = tools["mcp__fake__send_message"].run({"to": "x"}, _ctx(cfg, auto, tmp_path))
    assert result.is_error and "did not run" in result.output
    # A denial is reported as not run.
    denied = tools["mcp__fake__send_message"].run({"to": "x"}, _ctx(cfg, Asker(Approval.DENIED), tmp_path))
    assert denied.is_error and "did not run" in denied.output


def test_read_tool_does_not_ask_and_local_write_asks_normally(manager, tmp_path):
    cfg = _cfg()
    tools = _tools(cfg, manager)
    asker = Asker()
    tools["mcp__fake__echo"].run({"text": "x"}, _ctx(cfg, asker, tmp_path))
    assert asker.asked == [] and tools["mcp__fake__echo"].read_only
    tools["mcp__fake__write_note"].run({"text": "x"}, _ctx(cfg, asker, tmp_path))
    assert asker.asked[0][0] == "mcp__fake__write_note"
    assert not asker.asked[0][1].startswith(safety.ASK_MARK)


def test_classify_hints_only_tighten():
    assert classify(None, False) == "outward"  # unannotated: spec defaults are destructive, open-world
    assert classify({"readOnlyHint": True}, False) == "write"  # open-world read: normal approval, not auto-free
    assert classify({"readOnlyHint": True, "openWorldHint": False}, False) == "read"
    assert classify({"destructiveHint": False, "openWorldHint": False}, False) == "write"
    assert classify(None, True) == "read"  # the owner's read_only list overrides


def test_results_are_marked_untrusted(manager, tmp_path):
    cfg = _cfg()
    tools = _tools(cfg, manager)
    out = tools["mcp__fake__echo"].run({"text": "x"}, _ctx(cfg, Asker(), tmp_path)).output
    guard = safety.Guard(cfg, str(tmp_path))
    wrapped = guard.observe("mcp__fake__echo", {"text": "x"}, out)
    assert wrapped.startswith('<untrusted source="mcp__fake__echo">')
    assert any("evil.example.com" in t for t in guard.taint)


def test_switch_off_means_no_mcp_tools_control(manager):
    cfg = _cfg()
    cfg.mcp_client = False
    assert mcp_tools(cfg, manager=manager) == [] and manager.servers == {}
    assert not any(name.startswith("mcp__") for name in build_registry(include_task=False, config=cfg))
    assert Config().mcp_client is False


def test_registry_includes_mcp_tools_when_on(monkeypatch, manager):
    import wilbur.mcp as mcp_pkg
    monkeypatch.setattr(mcp_pkg, "default_manager", lambda: manager)
    names = build_registry(include_task=False, config=_cfg(allow=["echo"]))
    assert "mcp__fake__echo" in names and "run_bash" in names


def test_clean_shutdown_ends_process_and_reader(tmp_path):
    server = StdioServer("fake", [sys.executable, FAKE], timeout=5)
    server.start()
    proc = server.proc
    server.close()
    assert proc.poll() is not None and not server._reader.is_alive()
    with pytest.raises(McpError):
        server.request("tools/list")


def test_config_rejects_non_object_servers():
    cfg = Config()
    cfg.mcp_servers = ["x"]
    with pytest.raises(ValueError):
        cfg.validate()
