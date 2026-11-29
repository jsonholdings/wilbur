"""Runtime configuration for Wilbur."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("WILBUR_CONFIG", Path.home() / ".config" / "wilbur" / "config.json"))
SESSION_DIR = Path(os.environ.get("WILBUR_SESSIONS", Path.home() / ".local" / "share" / "wilbur" / "sessions"))
# prompt_toolkit's FileHistory for the pinned-bottom UI (wilbur.repl._ptk_pump).
# Kept alongside CONFIG_PATH/SESSION_DIR, env-overridable for the same reason:
# a test that exercises the real pump must not write into the real home dir.
HISTORY_PATH = Path(os.environ.get("WILBUR_HISTORY", Path.home() / ".config" / "wilbur" / "history"))
# User-scope SKILL.md folders (see wilbur/skills.py), same env-override
# pattern as the paths above so tests can redirect it without touching the
# owner's real ~/.config/wilbur/skills.
USER_SKILLS_DIR = Path(os.environ.get("WILBUR_USER_SKILLS_DIR", Path.home() / ".config" / "wilbur" / "skills"))


_NOT_SAVED = ("backend", "fake_script")


@dataclass
class Config:
    # --- model / endpoint ---
    base_url: str = "http://localhost:11434"
    # "ollama" (the real thing, default), "openai" (see below) or "fake": scripted replies from `fake_script`
    # with no model at all (wilbur.fake_backend), for tests and scripted runs.
    # Never chosen automatically -- only by setting it here or --backend.
    backend: str = "ollama"
    fake_script: str = ""
    # backend "openai" (ADR-0004 decision 3): `base_url` is an OpenAI-compatible
    # server (llama.cpp llama-server, vLLM, SGLang) answering /v1/chat/completions.
    # Its bearer token, if it needs one, is read from this 0600 file, never
    # stored in config.json. Empty = no Authorization header.
    openai_api_key_file: str = ""
    # Which card `nvidia-smi`'s per-row output the fit check reads -- the card
    # Ollama's `base_url` server will actually place a model on. 0 is the only
    # card on a single-GPU host; set alongside `base_url` when a second card
    # (or a second Ollama endpoint bound to it) is added.
    gpu_index: int = 0
    # Multi-card hosts (BACKLOG `dual-3090-enable`). `gpu_indices` lists every
    # card the `base_url` Ollama server may spread one model across (Ollama
    # splits a model that does not fit one card); the fit check then sums free
    # VRAM over exactly those cards. Empty = just `gpu_index` (today's
    # single-card behaviour).
    gpu_indices: list[int] = field(default_factory=list)
    # Optional second Ollama server (own port, pinned to the other card) for
    # `task` subagents and the compaction summariser, so they run in parallel
    # with the main agent instead of queueing behind it. Empty = use
    # `base_url` (off). `subagent_gpu_index` is that server's card for fit
    # checks; -1 = same as `gpu_index`.
    subagent_base_url: str = ""
    subagent_gpu_index: int = -1
    # Mainstream, tool-capable, and widely pulled -- a public release's shipped
    # default should work for someone who has never heard of this project's
    # abliterated-model history. `wilbur/__main__.py`'s first-run picker
    # catches the case where this isn't actually installed and offers what is.
    model: str = "qwen3:14b"
    subagent_model: str = ""          # falls back to `model`
    # 2.50.0: used for this session only when `model` cannot fit the cards in
    # `gpu_indices` (or their VRAM is unknown, e.g. a card is missing) and this
    # one does. Empty = off. A one-line notice always says so; never saved
    # over `model` (see `save`). Recommended two-card config: MODELS.md.
    fallback_model: str = ""
    temperature: float = 0.15
    top_p: float = 0.9

    # --- context budget ---
    # 64K is the largest window that stays fully GPU-resident on a 24GB card
    # with q4_0 KV cache. Going past it silently spills layers to CPU and
    # costs roughly 5x throughput, so it is a hard ceiling, not a suggestion.
    num_ctx: int = 65536
    # KV-cache element type the Ollama server uses; MUST match the server's
    # OLLAMA_KV_CACHE_TYPE (unset = f16). Drives the VRAM fit estimate.
    # One of "f16", "q8_0", "q4_0".
    kv_cache_type: str = "f16"
    compact_at: float = 0.75          # begin compaction at 75% of num_ctx
    reserve_output: int = 4096        # never let input crowd out the reply

    # --- tool output limits ---
    # A single `cat` of a large file can consume an entire local context
    # window. Every tool result is clamped before it reaches the model.
    max_tool_output_chars: int = 24000
    max_tool_output_lines: int = 800
    max_read_lines: int = 1500
    # --- diagnostics on edit (wilbur/tools/diagnostics.py) ---
    # After write_file/edit_file the matching fast checker (python compile,
    # ruff, pyright, shellcheck, clang-tidy or cc -fsyntax-only, gdlint) runs
    # on the touched file and its findings are appended to the result. False
    # = the pre-diagnostics result, byte for byte. A missing checker is named
    # as skipped. `diagnostics_commands` maps a checker name to an argv
    # prefix (e.g. a `tb` wrapper); `diagnostics_disabled` lists names to skip.
    diagnostics_on_edit: bool = True
    # tool-multi-patch: offer apply_patch (multi-file unified diff or edit
    # list, all or nothing). False = the tool is not in the registry.
    apply_patch_tool: bool = True
    # tool-code-intel (Python first, stdlib ast): code_intel symbols /
    # definition / references. Off by default until benched; True adds it.
    code_intel_tool: bool = False
    # tool-git: offer git_status/git_diff/git_log/git_blame/git_commit/git_push.
    # False = none of them is in the registry (run_bash's git guard stays on).
    git_tools: bool = True
    # tool-background-jobs: offer job_start/job_status/job_output/job_stop.
    # False = none of them is in the registry. jobs_max_running caps how many
    # run at once; jobs_dir holds their logs ("" = WILBUR_JOBS_DIR or
    # ~/.local/state/wilbur/jobs).
    background_jobs: bool = True
    jobs_max_running: int = 4
    jobs_dir: str = ""
    # Old job-log session dirs are pruned when a new one opens: a dir goes
    # once it is outside the newest jobs_keep_sessions AND older than
    # jobs_log_max_age_days (tools/jobs.py prune_job_logs).
    jobs_keep_sessions: int = 10
    jobs_log_max_age_days: float = 7.0
    diagnostics_timeout_s: float = 10.0
    diagnostics_max_lines: int = 40
    diagnostics_max_chars: int = 4000
    diagnostics_commands: dict[str, list[str]] = field(default_factory=dict)
    diagnostics_disabled: list[str] = field(default_factory=list)
    # Hard memory cap for every run_bash / run_tests command (systemd scope
    # MemoryMax, swap 0). A model-written infinite allocation hung pop-os
    # on 2026-11-23; see wilbur/tools/contained.py.
    tool_memory_max: str = "8G"
    # run_tests runs the tests that import the changed files first (static
    # import graph, wilbur/impact.py), then the full suite. False = old behaviour.
    test_impact: bool = True

    # --- agent loop ---
    max_turns: int = 60               # tool-call rounds per user message
    # Bounded message check (wilbur.inbox): a line typed while a turn runs
    # is read within this many seconds -- between tool rounds or
    # pre-empting a sleep/wait command -- and `wilbur status
    # --check` fails on one left unread past 2x this.
    message_check_max_s: float = 60.0
    request_timeout: int = 600
    # Longest silence (no bytes) from the model server before Wilbur reports
    # "model server not responding" and offers /retry, instead of waiting out
    # request_timeout. Covers model load + prompt reading before the first
    # token (~60 s for 64k tokens at 1,100 tok/s on this card).
    first_token_timeout_s: int = 120
    # When that window passes, ask the server whether it is still generating
    # before reporting it dead (2.41.1): Ollama sends no bytes while the model
    # writes a tool call, so a long write_file looked like a dead server.
    # "auto" = Ollama /api/ps, then local nvidia-smi; "ps"; "gpu"; "off" = the
    # old raise-at-the-window behaviour.
    stall_busy_check: str = "auto"
    # Longest continuous silence tolerated while the server reports busy.
    stall_busy_max_s: int = 600
    # Output cap per reply (Ollama num_predict; 0 = no cap). Runaway generation
    # ends with a clear "hit the output cap" notice instead of a hang. 32,768
    # tokens is ~7 min at 75 tok/s, above the longest real reply measured
    # (23,641 tokens, 2026-10-21).
    num_predict: int = 32768
    # Reasoning cap per reply, in tokens (0 = none). A thinking model that is
    # still reasoning past it, with no answer or tool call begun, is cut off
    # and asked again with thinking off (wilbur.agent). Measured 2026-10-26:
    # three ~6-minute calls each spent the whole 32k output cap reasoning on a
    # 30k prompt and came back empty, and the second cap hit ended the run.
    # 8,192 tokens is ~90 s at the 3090's ~90 tok/s.
    think_budget_tokens: int = 8192
    # Ollama keep_alive sent on EVERY /api/chat request, so Wilbur's model stays resident between
    # turns without any separate re-arm call (2.39.1: a bare /api/generate re-arm carried no
    # options, so Ollama reloaded the model at its default context and the next chat reloaded it
    # again at num_ctx). Exit still unloads with keep_alive 0.
    ollama_keep_alive: str = "30m"
    # A `task` subagent runs synchronously inside one of the parent's tool
    # calls, so nothing else bounds its wall time: max_turns * request_timeout
    # is its theoretical ceiling (up to 10h) with zero visibility to the user
    # in the meantime, which reads as "never returns". This is the hard cap
    # actually enforced, independent of the model finishing a turn.
    subagent_timeout_s: int = 300
    constrained_tool_calls: bool = False  # opt-in: Ollama `format` schema constrains tool calls
    # R1 (2.64.0): "auto" retries a turn whose tool call the server could not
    # parse once in constrained mode (`format` schema, no `tools`, so Ollama's
    # XML tool parser never runs), then falls back to the 2.62.0 note retry;
    # "native" is the 2.62.0 policy (note retry only).
    tool_call_mode: str = "auto"
    # How tool calls travel (xml_tools): "" takes the model catalog's choice
    # (catalog.tool_call_format_for), "native" lets the server parse them,
    # "qwen3_xml" sends no `tools` and parses Qwen3-Coder XML calls in Wilbur.
    tool_call_format: str = ""
    # qwen3_xml only: an unclosed <tool_call> longer than this many streamed
    # tokens is cut as a runaway and retried (R1). 0 = no cap.
    xml_tool_call_max_tokens: int = 8192
    critic_pass: bool = False         # opt-in: one extra model call reviews each write
    checkpoints: bool = True          # snapshot files before each write, per user turn; /rewind (wilbur.checkpoints)
    checkpoints_max_mb: int = 200     # per-project cap on checkpoint storage; oldest turns pruned first
    tool_hints: bool = True           # one-time steer when a call took the expensive road (2.41.0)
    image_generation: bool = False    # opt-in generate_image tool (runs through gpu-queue)
    image_model: str = "qwen-image-2512"  # or "qwen-image-2.1" (research-only licence)
    # headless-browser-tool: opt-in browser_* tools (Playwright in the pinned
    # jh-wilbur-browser container, containers/browser). Page text is untrusted.
    browser_tools: bool = False
    browser_image: str = "jh-wilbur-browser:1.63.0"
    browser_allow: list[str] = field(default_factory=list)  # hosts/CIDRs exempt from the LAN refusal
    browser_network: str = "bridge"   # docker network; "host" is refused
    browser_timeout: int = 20         # seconds per call (max 120)
    browser_max_chars: int = 12000    # page text returned to the model
    browser_max_page_bytes: int = 5_000_000  # any response body larger is aborted
    # A subagent's own tool-round budget, independent of the parent's
    # `max_turns`. Sharing the parent's (often much larger) budget let a
    # runaway subagent burn the wall-clock timeout above without ever
    # hitting a round limit that would make it stop and summarise instead.
    subagent_max_turns: int = 25

    # Printed by the REPL (not the model) when a turn ends and nothing is left in
    # flight: no subagents running, nothing queued, no round limit hit.
    idle_signoff: bool = True
    idle_signoff_text: str = "TASK COMPLETE \u2014 CAN YOU SLOP THE TROUGH?"

    # --- team mode ---
    # "auto" sizes the gate itself (wilbur.team.needs_team): a trivial,
    # single-file ask runs single-agent; a multi-file or risky one gets the
    # plan -> code -> test -> review -> merge team. "on"/"off" override it.
    team_mode: str = "auto"
    # /loop <goal>: loop turns and wall clock before Wilbur stops and reports.
    loop_max_turns: int = 20
    loop_max_minutes: int = 60
    # Keep going (wilbur.keepgoing): a plain prompt whose turn ends with the
    # model's own plan still open, or a "Next, I'll ..." with no tool call, is
    # nudged on automatically. A question to the user, an approval that was
    # refused, Ctrl-C, or a stuck run stops it. Off: auto_continue false, or
    # /keepgoing off.
    #
    # The old 10-continue / 30-minute caps are gone as the default stop (owner,
    # 2026-10-02: "if I tell him to work all night, he should do it"). They are
    # still honoured when set > 0, for a user who wants a hard numeric limit;
    # 0 means no cap and the run horizon + stuck detector bound it instead.
    auto_continue: bool = True
    auto_continue_max: int = 0            # 0 = no continue-count cap
    auto_continue_max_minutes: int = 0    # 0 = no keep-going wall-clock cap

    # Run horizon (wilbur.horizon): how long a long run may go. The default is
    # until the task's todo plan is complete; a horizon the user states ("all
    # night", "for 3 hours", "until done") overrides it; the safety maximum
    # bounds even that. The stuck detector is the real safety net -- it stops
    # a spinning run after this many consecutive turns with no progress.
    run_safety_max_minutes: int = 12 * 60
    stuck_limit: int = 5

    # Long-task robustness (wilbur.agent, 2.40.0). An abliterated thinking model
    # spends whole turns in `thinking` with empty `content`, reissues a failing
    # call the ledger already flagged, or dumps a wall of prose with no action.
    # Each knob bounds one of those so a long task keeps moving instead of
    # retrying, spinning out, or returning a "mountain of text".
    #
    # Empty replies (nothing in `content`, no tool call): nudge up to this many
    # times for a concrete answer or next action. On final give-up WITH
    # `thinking` present, a short summary of the thinking is surfaced and the
    # run is allowed to continue; truly empty (no thinking) stops the run.
    empty_reply_retries: int = 2
    # Tool-failure circuit breaker. After this many identical-signature
    # failures the harness HARD-BLOCKS that exact call -- it is not executed
    # again and a terminal result tells the model to change approach.
    tool_failure_block_at: int = 3
    # After this many consecutive failing tool calls with zero successful
    # writes/progress between them, the run checkpoints and stops cleanly with
    # a "stuck" summary instead of spinning to the round cap.
    tool_failure_stop_at: int = 6
    # Runaway output cap. A no-tool reply whose `content` exceeds this many
    # chars for two turns running is truncated in the transcript and nudged for
    # a concrete next action, so a wall of prose cannot recur every turn.
    runaway_content_chars: int = 8000
    # Never accept "done" without evidence (wilbur.doneclaim): a completion
    # claim with plan items open, or "tests pass" with no test run, makes the
    # harness run the project's own check -- pass ticks the plan and stops as
    # COMPLETE, fail sends a specific nudge.
    verify_done_claims: bool = True

    # Durability (wilbur.repl long runs): commit a tested checkpoint to the
    # current git branch every N auto-continues (never push), and write a
    # progress log the user can read in the morning. 0 disables checkpoint
    # commits.
    checkpoint_commit_every: int = 10
    progress_log: bool = True
    # Empty means the reviewer uses `model` too. If set, it is only used when
    # it fits free VRAM at review time (wilbur.team._reviewer_model), with a
    # logged fallback to `model` otherwise -- the GPU may be shared with
    # other local processes.
    reviewer_model: str = ""
    team_max_revisions: int = 2       # denial loops before asking the user
    team_role_timeout_s: int = 0      # 0 -> falls back to subagent_timeout_s
    team_reviewer_min_free_mb: int = 8192

    # --- stopped-state visibility (wilbur.runstate) ---
    # Bell (\a) and terminal title (OSC 0) on entering `stopped`.
    # Default on; off when stdout is not a tty (checked at call time).
    stop_bell: bool = True
    set_title: bool = True
    # `wilbur status --check`: a `working` run with no progress in this many
    # minutes is considered hung (exit 1). 0 = no hung detection.
    status_hung_minutes: int = 30
    # Optional idle exit: after a horizon-stop, if no input arrives within
    # this many minutes, save the session and exit. 0 = off (default).
    # Interactive sessions without a horizon are never auto-exited.
    idle_exit_minutes: int = 0

    # --- voice ---
    # "wilbur" for the Appalachian voice from the v1 SOUL.md, "none" for plain
    # prose. The identity lock (prompt-injection resistance) applies either way
    # -- it is a security property, not a character trait.
    persona: str = "wilbur"
    # Files whose contents are secrets (e.g. "~/Esp_Wifi.txt"). Every non-empty
    # line's value is replaced by <REDACTED> in saved session files
    # (wilbur/redact.py). Env WILBUR_SECRET_FILES (os.pathsep-separated) adds more.
    secret_files: list[str] = field(default_factory=list)

    # --- core reliability (lane A, programmes push 2026-11-28) ---
    # R2: compaction keeps the newest round verbatim and keeps file reads the
    # model has not acted on yet (no later edit/write of that path) instead of
    # summarising them; past the budget it keeps a file index (path, lines,
    # "re-read with offset"). False = the 2.62.0 policy.
    compact_keep_unacted: bool = True
    # R3: after this many rounds in a row that each made one read-only call,
    # a harness note asks for independent reads in one reply. 0 = off.
    batch_nudge_after: int = 3
    # R3b (2.70.0; on by default since 2.73.0 after M2): append the batching
    # note once, after the first user turn of a session, before round 1.
    batch_hint_first_turn: bool = True
    # R3b: a reply whose only calls are todo_write gets a note in the tool
    # result asking to send todo_write together with the next action.
    todo_write_pair_hint: bool = True
    # E3a/E3b (2.70.0): structured JSONL event log (wilbur.eventlog), 0600,
    # beside the sessions dir; scalars and safe labels only, no model text.
    event_log: bool = True
    event_log_max_bytes: int = 5 * 1024 * 1024
    # 2.74.0: per-project memory (wilbur.memory): load the index + newest
    # session summary at start, memory_* tools, a summary on exit/clear/compact.
    auto_memory: bool = True

    # --- terminal UX (lane B, programmes push 2026-11-28) ---
    # U1: show the reply as it streams (complete lines, rendered), on a tty
    # only; piped output still gets the finished reply once. False = 2.67.0.
    stream_replies: bool = True

    # --- permissions ---
    auto_approve: list[str] = field(default_factory=lambda: [
        "read_file", "list_files", "glob", "grep", "todo_write",
    ])
    # wilbur.safety (prompt-injection-guard, outbound-action-policy): untrusted
    # tool results are marked; destructive/outbound calls with arguments from
    # them, and any outbound action (git push, upload, publish, mail) not
    # matching an fnmatch pattern in outbound_allow, ask even in auto modes.
    # False = the pre-guard behaviour.
    safety_guard: bool = True
    outbound_allow: list[str] = field(default_factory=list)
    # tool-mcp-client (wilbur/mcp): stdio MCP servers, default off. Each entry
    # of mcp_servers is {"command": [...], "allow": [tool names/patterns],
    # "read_only": [...], "env": {...}, "timeout": s}; a server with no allow
    # list is never started. Tools are named mcp__<server>__<tool>.
    mcp_client: bool = False
    mcp_servers: dict = field(default_factory=dict)
    mcp_timeout_s: float = 30.0
    mcp_max_tools: int = 8
    denied_bash: list[str] = field(default_factory=lambda: [
        "rm -rf /", "mkfs", "dd if=", ":(){", "shutdown", "reboot",
    ])

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        if CONFIG_PATH.exists():
            data = json.loads(CONFIG_PATH.read_text())
            for key, value in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, value)
        if not cfg.subagent_model:
            cfg.subagent_model = cfg.model
        cfg.validate()
        return cfg

    # (field, minimum): integer knobs whose use-sites clamp with max(); 2.61.0
    # checks them once at load so a typo fails at startup, not mid-task.
    _INT_MINIMUMS = (("tool_failure_block_at", 1), ("tool_failure_stop_at", 1),
                     ("stuck_limit", 1), ("auto_continue_max", 0),
                     ("empty_reply_retries", 0), ("runaway_content_chars", 0),
                     ("batch_nudge_after", 0), ("xml_tool_call_max_tokens", 0), ("diagnostics_max_lines", 1),
                     ("diagnostics_max_chars", 200), ("mcp_max_tools", 0))

    def validate(self) -> None:
        """Fail fast on a config value no use-site can work with; clamp an
        out-of-range integer to the minimum its use-site already enforces."""
        if self.kv_cache_type not in ("f16", "q8_0", "q4_0"):
            raise ValueError(f"kv_cache_type {self.kv_cache_type!r} in {CONFIG_PATH}: "
                             "use f16, q8_0 or q4_0 (match OLLAMA_KV_CACHE_TYPE)")
        if self.tool_call_mode not in ("auto", "native"):
            raise ValueError(f"tool_call_mode {self.tool_call_mode!r} in {CONFIG_PATH}: "
                             "use auto or native")
        if not isinstance(self.mcp_servers, dict):
            raise ValueError(f"mcp_servers in {CONFIG_PATH}: must be an object of server name -> spec")
        if self.tool_call_format not in ("", "native", "qwen3_xml"):
            raise ValueError(f"tool_call_format {self.tool_call_format!r} in {CONFIG_PATH}: "
                             "use native or qwen3_xml (empty = catalog)")
        for name, minimum in self._INT_MINIMUMS:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} {value!r} in {CONFIG_PATH}: must be a number")
            setattr(self, name, max(minimum, int(value)))

    def save(self) -> None:
        data = asdict(self)
        # The backend is never persisted from a running session: a one-off
        # `--backend fake` followed by /context or /model must not leave the
        # config on the fake for every later run. Only a hand edit changes it.
        on_disk = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
        for key in _NOT_SAVED:
            if key in on_disk:
                data[key] = on_disk[key]
            else:
                data.pop(key, None)
        # A session running on `fallback_model` keeps the configured default
        # on disk: the fallback is a per-session answer to missing VRAM.
        fallback_from = getattr(self, "_fallback_from", None)
        if fallback_from and self.fallback_model:
            if data["model"] == self.fallback_model:
                data["model"] = fallback_from[0]
            if data["subagent_model"] == self.fallback_model:
                data["subagent_model"] = fallback_from[1]
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(data, indent=2))
