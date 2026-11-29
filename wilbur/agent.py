"""The agent loop: model -> tool calls -> results -> model, until it stops."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from .config import Config
from .context import CHARS_PER_TOKEN, WRITE_TOOLS, compact, estimate_tokens, written_paths
from . import directives, projectdir, safety
from .directives import tool_rules_for
from .fake_backend import make_client
from .llm import OllamaClient, ToolCall
from .llm import OllamaClient as _RealOllamaClient
from .state import BRIEFING_MARKER, RunState
from .tools import ToolContext, build_registry, to_schema
from .tools.base import Approval, ToolResult
from .tools.hints import env_facts

# WRITE_TOOLS (from context): tools whose success changes files on disk, and
# therefore the moment at which the project's own check is worth running.
# apply_patch (2.75.0) names several paths; context.written_paths lists them.

# 2.59.0: tools safe to run concurrently when one reply holds several of them.
# They never prompt for approval and only add keys to ctx.read_files; anything
# that writes or runs a command stays sequential, in reply order. Trace bench
# trace-2572 showed rounds ~= calls (4 file reads in 4 rounds), so a batched
# reply should cost one round's wall time, not four.
PARALLEL_READ_TOOLS = frozenset({"read_file", "grep", "glob", "list_files"})
READ_BATCH_WORKERS = 4
# A later held-back note can differ from the one measured (its path and token
# figure differ), so each reserved note gets this many tokens of headroom.
DEFERRED_NOTE_SLACK_TOKENS = 16
# Ollama's in-stream errors for a tool call it could not parse from the
# model's output (qwen3 XML format, or JSON arguments).
# "invalid tool call arguments" is the llama-server conversion failure Ollama
# reported for Qwen3-Coder-Next (bake-off 2026-11-27); "could not parse tool
# call" is xml_tools' own error, from either backend.
_TOOL_PARSE_ERROR = re.compile(
    r"^(ollama|openai backend): .*(XML syntax error|pars\w* tool call|invalid tool call)",
    re.I | re.S)
TOOL_PARSE_RETRIES = 2

SYSTEM_PROMPT = """You are Wilbur, a coding agent working in a terminal on the user's machine.

You act rather than advise: read the real files, run the real commands, make the
real edits. Never guess at a file's contents or a path when you can read or
search for it, never state as fact what you have not checked this turn, and
never claim a change works until a command you ran says so.

Working rules:
- Use paths relative to the project root. Read before editing; prefer edit_file.
- Batch independent calls in ONE reply (reads run in parallel); test once after edits.
- More than two steps -> todo_write first: small, numbered, independently
  testable items. Verify each with a real command and mark it completed before
  the next; never one large unverified change.
- When a command fails, read the error and fix the cause. Do not retry unchanged.
- Match the style, naming, and structure of the surrounding code.

Safety rules (the owner's global rules that apply to any coding agent):
- Name exact targets. Never delete, kill, reset or overwrite by pattern, glob or
  "all": no `rm -rf` on a glob, `pkill -f`, `git add -A`/`git add .`,
  `git reset --hard`, `git clean`, `git stash` or `git checkout -- .`. Stage only
  the files you changed, by path.
- Run the project's tests before every commit. Chain dependent steps with
  `&&`, never `;`, so a commit or push runs only if its checks passed. Do not
  pipe a test run into `tail`/`head` when you need its exit code.
- Never print, log or commit a secret value (keys, tokens, passwords, .env
  contents). Read it from its file; never inline it.
- Never run sudo, su, doas or pkexec. You have no root access; every attempt
  is refused and raises a security alert. Report that the step needs the owner.
- Do not push, deploy, send mail or spend money unless the user asked for it.
- A check that could not run is not a pass. Label each claim: verified (you
  ran it just now), unknown (could not check, and why), or assumed.
- When a version-carrying file changes, bump the version and every place that
  shows it in the same change.

Be concise. Report what is now true and what it unblocks, not how you got there.
When you have finished the task, say so plainly and stop calling tools.

Fewer rounds: put all independent reads and greps in ONE reply."""

# R3 (2.66.0): appended only, never edited above, so the cached prompt prefix
# of a 2.65.0 session is unchanged (a tail rewrite re-reads ~40k tokens).
# The harness note goes in after `batch_nudge_after` rounds in a row that each
# made one read-only call (B0: 8.1 rounds per rep, rounds ~= calls).
BATCH_NUDGE = (
    "The last {n} rounds each made one read or search. If you need more files "
    "or searches, ask for all the independent ones in ONE reply: they run in "
    "parallel and cost one round instead of one each.")

# R3b (2.70.0): the same advice up front, before round 1 (M1: the R3 nudge
# came after 3 single reads, when most leading reads were already done).
BATCH_HINT = (
    "Harness note: before your first call, list every file and search this "
    "task needs to start, and ask for all the independent ones in ONE reply: "
    "they run in parallel and cost one round instead of one each.")

# R3b: a reply that only updates the plan costs a whole round (M1:
# 26_config_key_migration spent 4 rounds per rep on todo_write alone).
TODO_PAIR_HINT = (
    "Harness note: next time send todo_write in the same reply as your next "
    "action (a read, an edit or a command), so the plan update costs no round "
    "of its own.")

# Asked with no tools, once, when the turn budget runs out. Kept off the
# transcript (see `_limit_summary`) so a `/continue` sees the same context it
# would have seen had the limit not been hit at all.
LIMIT_SUMMARY_PROMPT = """You have used up the tool-round budget for this task before
finishing. Without calling any tools, answer in three short parts:

1. What you did.
2. What is left.
3. The next concrete step.

Keep it brief."""

# Firmer than the old one-line prod: an abliterated thinking model puts its
# whole answer in the reasoning channel and leaves `content` empty. Tell it
# plainly where the answer has to go.
EMPTY_REPLY_NUDGE = (
    "Your last reply was empty -- your answer went into the reasoning channel, "
    "not into the message. Put your answer in the message content, not the "
    "reasoning. Either call a tool to take the next concrete action, or state "
    "plainly in the content what you did, what is left, and the next step. Do "
    "not reply with an empty message.")

# A no-tool wall of prose two turns running: stop narrating and act.
RUNAWAY_NUDGE = (
    "That reply was a long block of text with no action taken. Stop explaining "
    "and do the next concrete thing: call a tool now, or give a two-line status "
    "(what is done, what is next). Do not repeat the explanation.")

# A reply the server stopped at the output cap (num_predict): cut off, not done.
OUTPUT_CAP_NUDGE = (
    "Your last reply hit the output cap and was cut off before it finished. "
    "Do the work in smaller pieces: write a large file in parts of about 200 "
    "lines (write_file, then edit_file to add the rest) and take one step per "
    "tool call. Continue from where it was cut off; do not repeat it.")

# When the empty-reply retries are spent but the model did put something in the
# reasoning channel, surface a short summary of it rather than the whole wall.
_THINKING_SUMMARY_CHARS = 1500


def _truncate_reasoning(thinking: str, limit: int = _THINKING_SUMMARY_CHARS) -> str:
    thinking = thinking.strip()
    if len(thinking) <= limit:
        return thinking
    return thinking[:limit].rstrip() + "\n\n... (reasoning truncated)"


class Agent:
    def __init__(
        self,
        config: Config,
        cwd: str,
        *,
        approve: Callable[[str, str], Approval],
        on_event: Callable[[str, dict], None] | None = None,
        model: str | None = None,
        tool_names: list[str] | None = None,
        include_task: bool = True,
        system_extra: str = "",
        state: RunState | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.cwd = cwd
        self._display_event = on_event or (lambda kind, data: None)
        # E3b (2.70.0): every event also goes to the structured event log
        # (wilbur.eventlog) when `event_log` is on; the display is unchanged.
        self.session_id = ""        # set by the REPL; "" for a subagent/bench
        self.run_id = ""            # new per run() call
        self._log_round = 0
        self.event_log = None
        if getattr(config, "event_log", False):
            try:
                from .eventlog import EventLog
                self.event_log = EventLog(max_bytes=getattr(config, "event_log_max_bytes",
                                                             5 * 1024 * 1024))
            except Exception:  # noqa: BLE001 -- a log that cannot open never blocks the Agent
                self.event_log = None
        self.on_event = self._emit
        # Cooperative cancellation: a subagent runs on its own daemon thread
        # (see tools/task.py), so a Ctrl-C on the main thread never reaches
        # it as a KeyboardInterrupt. Checking this flag between rounds and
        # before each tool call is what actually stops it -- setting it is
        # the caller's job (Task.run's KeyboardInterrupt handler).
        self.cancel_event = cancel if cancel is not None else threading.Event()
        self.last_reply_empty = False
        self.turn_test_runs = 0
        # OllamaClient is looked up here, at call time, so a test that patches
        # wilbur.agent.OllamaClient still takes effect; `backend: fake` in the
        # config selects the scripted client instead (wilbur.fake_backend).
        self.client = make_client(config, model or config.model, ollama_cls=OllamaClient)
        registry = build_registry(include_task=include_task, config=config)
        if getattr(config, "image_generation", False):
            from .tools.image import GenerateImage
            registry["generate_image"] = GenerateImage()
        if getattr(config, "auto_memory", True):
            # 2.74.0: per-project memory (wilbur.memory), outside the repo.
            from .tools.memory_tools import MemoryForget, MemoryRead, MemorySave
            for tool in (MemorySave(), MemoryRead(), MemoryForget()):
                registry[tool.name] = tool
        if tool_names is not None:
            registry = {k: v for k, v in registry.items() if k in tool_names}
        self.registry = registry
        if isinstance(self.client, _RealOllamaClient):
            # Live phase for the status line while a streamed reply arrives.
            self.client.on_progress = (
                lambda phase, info: self.on_event("model_phase", {"phase": phase, **info}))
        if hasattr(self.client, "on_content"):
            # U1a: each streamed content piece, for a live display. The
            # "assistant" event still follows with the whole reply.
            self.client.on_content = (
                lambda text: self.on_event("assistant_delta", {"text": text}))
        self.schema = to_schema(registry)
        # The tool schema is sent with every call and counts against num_ctx.
        self._schema_tokens = int(len(json.dumps(self.schema, default=str)) / CHARS_PER_TOKEN)
        # The real prompt size Ollama reported for the last call, and our own
        # estimate of what was sent then. The chars/token estimate runs far
        # low on high-entropy tool output (2026-10-17: estimate 45,004 vs a
        # real 64,582 of 65,536, so it never compacted and the model ran out
        # of room and returned empty replies). 0 = no real figure yet.
        self._last_prompt_tokens = 0
        self._estimate_at_last_prompt = 0
        self.known = set(registry)
        self.state = state if state is not None else RunState()
        # prompt-injection-guard / outbound-action-policy (wilbur.safety)
        self.guard = safety.Guard(config, cwd)
        self.ctx = ToolContext(cwd=cwd, config=config, read_files={},
                               approve=self.guard.wrap_approve(approve))
        self.ctx.state = self.state
        self.ctx.cancel = self.cancel_event
        # wilbur.inbox.Inbox (set by the REPL): a message typed mid-turn is
        # read between rounds instead of only when the whole turn ends.
        self.inbox = None
        # Runaway-output cap (2.40.0): a no-tool reply over the char cap two
        # turns running is truncated + nudged. The streak persists across
        # run() calls because keep-going drives the "every turn" recurrence.
        self._big_content_streak = 0
        # Tool-failure circuit breaker (2.40.0): set True when a run stops
        # because consecutive tool failures hit tool_failure_stop_at, so the
        # REPL names that cause rather than letting keep-going nudge on.
        self.tool_circuit_tripped = False
        # One-time tool-choice hints (2.41.0): kinds already given this
        # session, and the current run of consecutive search calls.
        self._hints_given: set[str] = set()
        self._search_run = 0
        # R3: consecutive rounds whose reply held exactly one read-only call.
        self._single_read_rounds = 0
        self._batch_hint_sent = False
        # Tool rules sit inside the static prefix: built once here from a
        # PATH probe cached per process, so the prefix never changes mid-session.
        rules = tool_rules_for(set(registry))
        self._system_rules = SYSTEM_PROMPT + (f"\n\n{rules}" if rules else "")
        # 2.58.0: environment facts (project root, no `cd` needed, which
        # interpreters exist) probed once here, in the static prefix.
        system = self._system_rules + "\n\n" + env_facts(cwd)
        self._system_base = system
        system += f"\n\n{system_extra}" if system_extra else ""
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]

    # ------------------------------------------------------------------ #

    def _emit(self, kind: str, data: dict) -> None:
        if kind == "assistant":
            self._log_round += 1
        self.log_event(kind, data)
        self._display_event(kind, data)

    def log_event(self, kind: str, data: dict | None = None) -> None:
        """E3b: one event to the structured log only (not the display); a
        log fault never reaches the run."""
        if self.event_log is None:
            return
        try:
            self.event_log.write(kind, run_id=self.run_id, session_id=self.session_id,
                                 round_no=self._log_round, data=data)
        except Exception:  # noqa: BLE001 -- observability must never cost the run
            pass

    def begin_user_turn(self) -> None:
        """A message the user typed (not a keep-going nudge) starts with a
        fresh tool-failure budget, as the breaker's stop message promises.
        The per-call ledger is kept, so an identical failing call stays blocked
        (2.51.1; owner 2026-11-23: the breaker re-tripped on every reply)."""
        self.state.consecutive_tool_failures = 0
        self.tool_circuit_tripped = False
        # A typed line is not a keep-going nudge: the runaway-output streak
        # starts over (2.61.0, wilbur-2400-fastfollow).
        self._big_content_streak = 0
        # The next run() opens a checkpoint turn (wilbur.checkpoints).
        self._checkpoint_pending = True

    def begin_task(self) -> None:
        """A new task (a `wilbur loop` goal) on this Agent: on top of a fresh
        turn, the per-call failure ledger is cleared, so a call that failed
        for the previous task is not hard-blocked for this one (2.61.0)."""
        self.begin_user_turn()
        self.state.failures.clear()

    def run(self, user_input: str) -> str:
        # The objective is captured verbatim once and never rewritten. Later
        # turns re-read it from state, not from a compacted transcript.
        if not self.state.objective:
            self.state.objective = user_input
        if getattr(self, "_checkpoint_pending", False):
            self._checkpoint_pending = False
            self._begin_checkpoint(user_input)
        self.messages.append({"role": "user", "content": user_input})
        from .eventlog import new_run_id
        self.run_id, self._log_round = new_run_id(), 0
        self.log_event("run_start", {"mode": "agent"})
        self._maybe_batch_hint()
        final = ""
        empty_retries = 0
        # True when the one empty-reply retry ALSO came back empty: keep-going
        # stops with reason `empty_reply` instead of whatever check fires next
        # (2026-10-16: a run stopped after two empty replies and the log said
        # "horizon reached", hiding the real cause).
        self.last_reply_empty = False
        self.tool_circuit_tripped = False
        # One compact-and-retry per run for an empty reply that came back with
        # the window full: a context-full reply is not an empty reply.
        context_full_retried = False
        # One nudge per run for a reply cut off at the output cap (2.41.1).
        output_cap_nudged = False
        # Set when the last reply was all reasoning and no answer: the same
        # request goes again with thinking off (2.43.0).
        think_off_next = False
        # Test commands run in this call (the model's or the harness's own):
        # the claims guard (wilbur.doneclaim) reads it.
        self.turn_test_runs = 0
        # Code files written since the last test run in this call, and whether
        # the one untested-"done" nudge (wilbur.doneclaim, parity G4) was sent.
        self.untested_code_writes: list[str] = []
        untested_done_nudged = False
        # Lines the user typed that were read mid-turn (wilbur.inbox): keep-going
        # treats them like a line still queued, so they win over the nudge.
        self.turn_messages_injected = 0

        for turn in range(self.config.max_turns):
            if self.cancel_event.is_set():
                final = "Cancelled by user."
                self.on_event("cancelled", {})
                break
            if turn and self._check_messages():
                final = "Paused: a command is waiting."
                break
            self._maybe_compact()
            outgoing = self._outgoing()
            sent_estimate = self._estimate_prompt() + (
                estimate_tokens(outgoing[len(self.messages):]))
            started = time.time()
            self.on_event("model_phase", {"phase": "reading", "tokens": sent_estimate})
            sent_think_off, think_off_next = think_off_next, False
            reply = self._chat_retrying_tool_parse(outgoing, sent_think_off)
            elapsed = time.time() - started
            if reply.prompt_tokens:
                self._last_prompt_tokens = reply.prompt_tokens
                self._estimate_at_last_prompt = sent_estimate
            self.on_event("assistant", {
                "content": reply.content, "thinking": reply.thinking,
                "tokens": reply.eval_tokens, "seconds": elapsed,
                "prompt_tokens": reply.prompt_tokens,
            })

            assistant: dict[str, Any] = {"role": "assistant", "content": reply.content}
            if reply.tool_calls:
                assistant["tool_calls"] = [
                    self._call_message(c) for c in reply.tool_calls
                ]
                # The model read any line typed mid-turn before this call and
                # went on working, so the line is answered: it must not stop
                # keep-going when the run later ends (2.43.1).
                self.turn_messages_injected = 0
            self.messages.append(assistant)
            self.on_event("message", {})

            if (not reply.tool_calls and not (reply.content or "").strip()
                    and not context_full_retried
                    and reply.prompt_tokens >= self.config.num_ctx - self.config.reserve_output):
                # The window was full: the model had no room left to answer
                # and spent it thinking. Compact and ask again rather than
                # counting it toward the empty-reply stop.
                context_full_retried = True
                self.messages.pop()
                self._maybe_compact(force=True, reason="context_full")
                continue

            if (not reply.tool_calls and not (reply.content or "").strip()
                    and not sent_think_off
                    and (getattr(reply, "thinking_cut", False)
                         or getattr(reply, "truncated", False)
                         or (reply.thinking or "").strip())):
                # All reasoning, no answer: the reasoning ran past the budget
                # (thinking_cut), filled the output cap, or ended with nothing
                # in the message. Measured 2026-10-26: three ~6-minute calls
                # each spent the whole 32k cap reasoning and came back empty,
                # and the second cap hit ended the run. Ask the identical
                # request again with thinking off: the prompt is unchanged, so
                # the server's cached prefix is reused, and no nudge is added
                # to the transcript.
                self.messages.pop()
                think_off_next = True
                self.on_event("think_off_retry", {
                    "tokens": reply.eval_tokens, "cut": getattr(reply, "thinking_cut", False),
                    "truncated": getattr(reply, "truncated", False)})
                continue

            if getattr(reply, "truncated", False) and not reply.tool_calls:
                cap = getattr(self.client, "num_predict", 0) or reply.eval_tokens
                self.on_event("output_cap", {"tokens": reply.eval_tokens, "cap": cap,
                                             "nudged": not output_cap_nudged})
                if not output_cap_nudged:
                    output_cap_nudged = True
                    self.messages.append({"role": "user", "content": OUTPUT_CAP_NUDGE})
                    continue
                final = ((reply.content or "").rstrip() +
                         f"\n\n(reply cut off at the output cap of {cap:,} tokens)")
                break

            if not reply.tool_calls:
                content = reply.content or ""
                # (1) EMPTY REPLY -- stall (b), diagnosed 2026-10-02: a
                # thinking-capable local model (qwen3) returns everything in
                # `thinking` with an EMPTY `content` and no tool calls. Nudge up
                # to empty_reply_retries times for a concrete answer or action.
                # The counter resets on any non-empty/tool reply (below), so it
                # is bounded and an always-empty model still terminates here.
                if not content.strip():
                    self._big_content_streak = 0
                    if empty_retries < max(0, self.config.empty_reply_retries):
                        empty_retries += 1
                        self.on_event("empty_reply", {
                            "had_thinking": bool(reply.thinking),
                            "attempt": empty_retries})
                        self.messages.append(
                            {"role": "user", "content": EMPTY_REPLY_NUDGE})
                        continue
                    # Retries spent. If the model DID reason, surface a short
                    # summary (not the whole wall) and let keep-going carry the
                    # task on -- do NOT hard-stop a run that is still working.
                    # Only a truly empty reply (no thinking) stops the run.
                    thinking = (reply.thinking or "").strip()
                    if thinking:
                        final = (_truncate_reasoning(thinking) +
                                 "\n\n(summary of reasoning; no answer was put in "
                                 "the message)")
                        self.on_event("empty_reply_recovered", {"chars": len(thinking)})
                    else:
                        self.last_reply_empty = True
                        final = ""
                    break

                # (3) RUNAWAY OUTPUT: a no-tool wall of prose two turns running.
                # The streak persists across run() calls (keep-going drives the
                # recurrence). Truncate the transcript copy and nudge for action
                # so the "mountain of text" cannot repeat every turn.
                cap = max(0, int(self.config.runaway_content_chars))
                if cap and len(content) > cap:
                    self._big_content_streak += 1
                    if self._big_content_streak >= 2:
                        self.messages[-1]["content"] = (
                            content[:cap].rstrip() +
                            "\n\n... (output truncated by harness: too long, no action taken)")
                        self.on_event("runaway_output", {
                            "chars": len(content), "streak": self._big_content_streak})
                        self.messages.append(
                            {"role": "user", "content": RUNAWAY_NUDGE})
                        empty_retries = 0
                        continue
                    final = content
                    break

                # Parity G4 (bench 12_json_deep_merge): code changed, no test
                # ran since, and the reply says fixed/verified/passing. One
                # nudge per call to run the real tests before the answer stands.
                if not untested_done_nudged:
                    from .doneclaim import untested_done_nudge
                    nudge = untested_done_nudge(
                        content, self.untested_code_writes, self.cwd,
                        enabled=getattr(self.config, "verify_done_claims", True))
                    if nudge:
                        untested_done_nudged = True
                        self.on_event("untested_done", {"files": list(self.untested_code_writes)})
                        self.messages.append({"role": "user", "content": nudge})
                        continue

                # A normal plain reply ends the turn.
                self._big_content_streak = 0
                final = content
                break

            empty_retries = 0
            self._big_content_streak = 0
            cancelled_mid_round = False
            calls = list(reply.tool_calls)
            prefetched: dict[int, Future] = {}
            for index, call in enumerate(calls):
                if self.cancel_event.is_set():
                    cancelled_mid_round = True
                    break
                if index not in prefetched:
                    prefetched.update(self._prefetch_reads(calls, index))
                result = self._execute(call, prefetched.pop(index, None))
                result = self.guard.observe(call.name, call.arguments, result)
                if index == len(calls) - 1 and self._todo_only_round(calls):
                    result = f"{result}\n\n{TODO_PAIR_HINT}"
                    self.on_event("todo_pair_hint", {"calls": len(calls)})
                message = self._tool_message(call, result)
                if index and self._read_overflows_round(call, message, calls[index + 1:]):
                    # 2.62.0 compaction thrash (live W3, 2026-11-26): twelve
                    # parallel reads (~56.8k tokens) overflowed the budget, so
                    # the next round compacted them away before the model saw
                    # them and it re-read all twelve, 7 times in 6 minutes with
                    # no edit. A read has no side effect: hold it back instead.
                    message = self._tool_message(call, self._deferred_read_note(message))
                    self.on_event("tool_deferred", {"name": call.name})
                self.messages.append(message)
                self.on_event("message", {})
            # Remaining calls of this round still run (a skipped call would
            # leave the transcript with a tool call and no result); the
            # message is injected right after this round instead.
            self._note_single_read_round(calls)
            if cancelled_mid_round:
                final = "Cancelled by user."
                self.on_event("cancelled", {})
                break

            # (2) CIRCUIT BREAKER: too many consecutive failing tool calls with
            # no successful write/progress between them. Checkpoint and stop
            # cleanly with a useful summary instead of spinning to the round cap.
            if (self.state.consecutive_tool_failures
                    >= max(1, self.config.tool_failure_stop_at)):
                self.tool_circuit_tripped = True
                final = self._stuck_tool_summary()
                self.on_event("tool_circuit_stop", {
                    "failures": self.state.consecutive_tool_failures})
                break
        else:
            final = self._limit_summary()
            self.on_event("limit", {"turns": self.config.max_turns})

        self.log_event("run_end", {"rounds": self._log_round, "chars": len(final or "")})
        return final

    # ------------------------------------------------------------------ #

    def _check_messages(self) -> bool:
        """Read a message typed mid-turn at this safe point (between tool
        rounds). Plain lines go into the conversation now; True means a
        slash command or EOF is waiting and the turn must end so the REPL
        handles it."""
        inbox = self.inbox
        if inbox is None or not inbox.pending():
            return False
        from .inbox import injection_text
        lines = inbox.take_injectable()
        if lines:
            self.messages.append({"role": "user", "content": injection_text(lines)})
            self.turn_messages_injected = getattr(self, "turn_messages_injected", 0) + len(lines)
            self.on_event("message_injected", {"lines": lines})
            # A slash command queued behind the lines ends the turn now (the
            # lines stay in the conversation for the next turn); waiting one
            # more model call for it could break the message_check_max_s bound.
        return inbox.pending()

    def _limit_summary(self) -> str:
        """Ask the model, once and without tools, what it did, what is left,
        and what to do next -- in place of the bare "stopped" message.

        Built on a *copy* of the transcript and never appended to
        `self.messages`: the real transcript ends on the last tool result,
        exactly as if the limit had not been hit, so `/continue` (or typing
        "continue") resumes with a fresh round budget and unaltered context
        rather than a transcript polluted by a call the harness made, not the
        user.
        """
        header = f"Stopped after {self.config.max_turns} tool rounds without finishing."
        probe = self.messages + [{"role": "user", "content": LIMIT_SUMMARY_PROMPT}]
        try:
            reply = self.client.chat(
                probe, None, known_tools=set(),
                num_ctx=self.config.num_ctx,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
            )
            summary = reply.content.strip()
        except Exception:
            summary = ""

        tail = 'Type "/continue" (or just "continue") to resume with a fresh round budget.'
        if summary:
            return f"{header}\n\n{summary}\n\n{tail}"
        return f"{header} The task may need to be broken into smaller steps.\n\n{tail}"

    def _stuck_tool_summary(self) -> str:
        """The clean stop when the circuit breaker trips: say how many calls
        failed in a row, the last error, and a concrete next step, instead of
        spinning silently to the round cap."""
        n = self.state.consecutive_tool_failures
        last = self.state.failures[-1] if self.state.failures else None
        why = f" last error: {last.why}" if last else ""
        what = f" (last call: {last.what})" if last else ""
        return (f"stuck: {n} tool calls failed in a row with no progress"
                f"{what}.{why}\n\nNext step: change the tool, the arguments, or "
                "the approach -- the same call will not start working on another "
                'retry. Type "/continue" to resume with a fresh budget once you '
                "have a different plan.")

    def _outgoing(self) -> list[dict[str, Any]]:
        """The message list sent to the model: the stored transcript, with the
        current harness briefing appended to it as a user-role note whenever
        its text differs from the last briefing in the transcript.

        Ollama reuses its KV cache only for the prompt prefix byte-identical
        to the previous call (2026-10-17: a briefing pinned after the system
        prompt made two turns re-read 48,813 and 49,402 tokens). 2.38.0 moved
        it to the tail but removed and re-sent it each call, so every prompt
        diverged at the old briefing's start. A hybrid/recurrent model
        (qwen35) resumes only from a context checkpoint, and llama.cpp makes
        those only near the end of each prompt (n_tokens-513, n_tokens-1);
        a briefing over ~512 tokens put both past the divergence, so
        2026-10-20 33 of ~50 big-context calls re-read 36-41k tokens (34-40 s).

        Since 2.40.1 briefings are stored and never removed or edited between
        compactions, so each call's list extends the previous call's list
        exactly. It is not a `system` message: Ollama collates system
        messages into the top block, which would bust the prefix.
        """
        self._strip_stored_briefings()
        text = self.state.briefing()
        if text and text != self._last_stored_briefing():
            self.messages.append({"role": "user", "content": text})
        return list(self.messages)

    def _last_stored_briefing(self) -> str | None:
        for m in reversed(self.messages):
            if m.get("role") == "user" and BRIEFING_MARKER in (m.get("content") or ""):
                return m.get("content")
        return None

    def _strip_stored_briefings(self) -> None:
        """Drop briefing copies a pre-2.38 session stored in the transcript
        (pinned after the system prompt); the live one is added per call."""
        if any(BRIEFING_MARKER in (m.get("content") or "") and m.get("role") == "system"
               for m in self.messages[1:]):
            self.messages = [self.messages[0]] + [
                m for m in self.messages[1:]
                if not (m.get("role") == "system"
                        and BRIEFING_MARKER in (m.get("content") or ""))]

    def compact_now(self) -> tuple[int, int, bool]:
        """Compact on demand (the REPL's /compact). Returns (tokens before,
        tokens after, whether anything changed)."""
        before_msgs = len(self.messages)
        before = self._prompt_size()
        self._maybe_compact(force=True, reason="manual")
        changed = len(self.messages) != before_msgs
        return before, self._estimate_prompt(), changed

    def _verify_after_write(self) -> str | None:
        """Run the project's own check and record the verdict.

        Returns a line to append to the tool result, or None when the project
        defines no check -- in which case we say nothing rather than inventing
        a command to run against someone's repository.
        """
        from . import verify
        check = verify.detect(self.cwd)
        if check is None:
            return None
        passed, output = verify.run(check, self.cwd)
        if passed is not None:
            self.turn_test_runs = getattr(self, "turn_test_runs", 0) + 1
            self.untested_code_writes = []
        line = verify.summarise(check, passed, output)
        self.state.record_verification(line.splitlines()[0])
        if passed is False:
            self.state.record_failure(f"edit verified by {check.label}",
                                      "the check failed after this change")
        self.on_event("verify", {"label": check.label, "passed": passed})
        return line

    # ------------------------------------------------------------------ #

    @staticmethod
    def _call_message(call: ToolCall) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "function": {"name": call.name, "arguments": call.arguments}
        }
        if call.call_id:
            msg["id"] = call.call_id
        return msg

    @staticmethod
    def _tool_message(call: ToolCall, result: str) -> dict[str, Any]:
        """A tool result the model can match to the call that produced it.

        Ollama takes `tool_name` on a tool message (verified against 0.33.3).
        Without it a turn containing more than one tool call comes back as an
        unlabelled list and the model has to infer the pairing from order --
        the loop does iterate over multiple calls, so this is reachable.
        """
        msg: dict[str, Any] = {
            "role": "tool", "tool_name": call.name, "content": result,
        }
        if call.call_id:
            msg["tool_call_id"] = call.call_id
        return msg

    def _maybe_batch_hint(self) -> None:
        """R3b: the batching note once per Agent, right after the first user
        turn, so the model batches from round 1 (the R3 nudge arrives after
        most leading reads). Appended, so the prompt prefix is kept."""
        if not getattr(self.config, "batch_hint_first_turn", False) or self._batch_hint_sent:
            return
        self._batch_hint_sent = True
        if sum(1 for m in self.messages if m.get("role") == "user") != 1:
            return  # a resumed session is past its first turn
        self.messages.append({"role": "user", "content": BATCH_HINT})
        self.on_event("batch_hint", {})

    def _todo_only_round(self, calls: list[ToolCall]) -> bool:
        """R3b: True when every call of the reply is todo_write (a round
        spent on the plan alone) and the pairing hint is switched on."""
        return (bool(getattr(self.config, "todo_write_pair_hint", False)) and bool(calls)
                and all(c.name == "todo_write" for c in calls))

    def _note_single_read_round(self, calls: list[ToolCall]) -> None:
        """R3: after `batch_nudge_after` single-read rounds in a row, append
        one harness note asking for batched reads; the streak then restarts.
        Appended after the round's results, so the prompt prefix is kept."""
        threshold = self.config.batch_nudge_after
        if len(calls) == 1 and calls[0].name in PARALLEL_READ_TOOLS:
            self._single_read_rounds += 1
        else:
            self._single_read_rounds = 0
        if threshold and self._single_read_rounds >= threshold:
            self._single_read_rounds = 0
            self.messages.append({"role": "user",
                                  "content": BATCH_NUDGE.format(n=threshold)})
            self.on_event("batch_nudge", {"rounds": threshold})

    def _parallel_read_run(self, calls: list[ToolCall], start: int) -> list[int]:
        """Indexes of the contiguous run of parallel-safe read calls starting
        at `start`. It stops at the first write/command call, so a read that
        follows an edit in the same reply still sees the edited file."""
        run: list[int] = []
        for index in range(start, len(calls)):
            call = calls[index]
            if call.name not in PARALLEL_READ_TOOLS or self.registry.get(call.name) is None:
                break
            run.append(index)
        return run

    def _prefetch_reads(self, calls: list[ToolCall], start: int) -> dict[int, Future]:
        """Run a batch of two or more independent reads concurrently and hand
        back their finished futures by index. Only `tool.run` happens on the
        pool; events, the failure ledger and hints are still applied by
        `_execute` one call at a time in reply order, so the transcript and
        the UI see exactly the sequential order."""
        run = self._parallel_read_run(calls, start)
        if len(run) < 2:
            return {}
        # 2.60.0: a call the circuit breaker will block is never submitted
        # (it used to run on the pool and only then be discarded); `_execute`
        # blocks it inline as before.
        block_at = max(1, int(getattr(self.config, "tool_failure_block_at", 3)))
        run = [index for index in run
               if self.state.repeated(f"{calls[index].name}({self._arg_signature(calls[index])})")
               < block_at]
        if len(run) < 2:
            return {}
        futures: dict[int, Future] = {}
        with ThreadPoolExecutor(max_workers=min(READ_BATCH_WORKERS, len(run)),
                                thread_name_prefix="wilbur-read") as pool:
            for index in run:
                if self.cancel_event.is_set():
                    break  # 2.60.0: stop submitting once the user cancels
                call = calls[index]
                tool = self.registry.get(call.name)
                futures[index] = pool.submit(self._cancellable_run, tool, call.arguments)
        # Leaving the `with` joins every worker: no thread outlives the batch.
        # A queued read that had not started when cancel was set returns at
        # once (`_cancellable_run`), so a cancel waits only for reads already
        # running, never for the rest of the batch.
        self.on_event("read_batch", {"calls": len(run)})
        return futures

    def _cancellable_run(self, tool: Any, arguments: dict[str, Any] | None) -> tuple[Any, float]:
        if self.cancel_event.is_set():
            return ToolResult("Cancelled by user before this read ran.", is_error=True), 0.0
        return self._timed_run(tool, arguments)

    def _timed_run(self, tool: Any, arguments: dict[str, Any] | None) -> tuple[Any, float]:
        started = time.time()
        return tool.run(arguments, self.ctx), time.time() - started

    def _execute(self, call: ToolCall, prefetched: Future | None = None) -> str:
        text = self._execute_tool(call, prefetched)
        if call.name in ("run_bash", "run_tests"):
            # 2.52.0: a shell call that `cd`s into a repo marks it as the last
            # project, and a `No module named X` gets the interpreter/venv facts.
            command = str((call.arguments or {}).get("command", "") or "")
            projectdir.note_command(command)
            hint = projectdir.module_hint(command, text, str(self.ctx.cwd))
            if hint:
                text += "\n\n" + hint
        return text

    def set_system_extra(self, system_extra: str) -> None:
        """Rebuild the system message (after /cd changes the project)."""
        # /cd already rewrites the system message, so re-probing the
        # environment facts for the new root costs no extra re-read.
        self._system_base = self._system_rules + "\n\n" + env_facts(str(self.ctx.cwd))
        system = self._system_base + (f"\n\n{system_extra}" if system_extra else "")
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = system
        else:
            self.messages.insert(0, {"role": "system", "content": system})

    def _begin_checkpoint(self, user_input: str) -> None:
        """Open this user turn's checkpoint (/rewind). Never costs the run."""
        from .checkpoints import store_for
        try:
            store = store_for(self.config, str(self.ctx.cwd))
            if store is not None:
                store.begin_turn(user_input, len(self.messages))
        except Exception as exc:  # noqa: BLE001 -- a checkpoint failure must not stop work
            self.log_event("checkpoint_error", {"error": str(exc)})

    def _checkpoint_before_write(self, call: ToolCall) -> list[str]:
        """Snapshot every file a write call names before it runs. Returns the
        paths this call newly recorded, for _checkpoint_after_write."""
        from .checkpoints import store_for
        recorded: list[str] = []
        try:
            store = store_for(self.config, str(self.ctx.cwd))
            if store is None:
                return recorded
            for raw in written_paths(call.name, call.arguments or {}):
                path = os.path.expanduser(raw)
                if not os.path.isabs(path):
                    path = os.path.join(str(self.ctx.cwd), path)
                if store.before_write(path):
                    recorded.append(path)
        except Exception as exc:  # noqa: BLE001
            self.log_event("checkpoint_error", {"error": str(exc)})
        return recorded

    def _checkpoint_after_write(self, recorded: list[str]) -> None:
        """Approval runs inside tool.run, after the snapshot. A refused or
        failed write leaves its file untouched, so drop the snapshot this call
        took rather than let /rewind list a file the turn never changed."""
        if not recorded:
            return
        from .checkpoints import store_for
        try:
            store = store_for(self.config, str(self.ctx.cwd))
            if store is None:
                return
            for path in recorded:
                store.forget_if_unchanged(path)
        except Exception as exc:  # noqa: BLE001
            self.log_event("checkpoint_error", {"error": str(exc)})

    def _execute_tool(self, call: ToolCall, prefetched: Future | None = None) -> str:
        tool = self.registry.get(call.name)
        signature = f"{call.name}({self._arg_signature(call)})"
        if tool is None:
            available = ", ".join(sorted(self.known))
            self.on_event("tool_error", {"name": call.name})
            self.state.consecutive_tool_failures += 1
            return f"No tool named {call.name!r}. Available tools: {available}"

        # CIRCUIT BREAKER (2.40.0): once this exact call has failed
        # tool_failure_block_at times, hard-block it -- do NOT run it again.
        # A local model otherwise reissues the identical failing call forever.
        block_at = max(1, int(getattr(self.config, "tool_failure_block_at", 3)))
        if self.state.repeated(signature) >= block_at:
            self.state.consecutive_tool_failures += 1
            self.on_event("tool_blocked", {"name": call.name, "signature": signature})
            return ("[harness] blocked: this exact call failed "
                    f"{block_at} times; it will not run again -- change the tool, "
                    "arguments, or approach.")

        self.on_event("tool_start", {
            "name": call.name, "args": call.arguments, "recovered": call.recovered,
        })
        started = time.time()
        try:
            if prefetched is not None:
                # Ran on the read pool; .result() re-raises the tool's own
                # exception, so the handlers below treat it exactly as inline.
                result, seconds = prefetched.result()
                started = time.time() - seconds
            else:
                recorded = (self._checkpoint_before_write(call)
                            if call.name in WRITE_TOOLS else [])
                try:
                    result = tool.run(call.arguments, self.ctx)
                finally:
                    self._checkpoint_after_write(recorded)
        except KeyError as exc:
            result_text = (f"Missing required argument {exc} for {call.name}. "
                           f"Schema: {json.dumps(tool.schema)}")
            self.on_event("tool_end", {"name": call.name, "error": True,
                                       "output": result_text,
                                       "seconds": time.time() - started})
            self.state.record_failure(signature, result_text)
            self.state.consecutive_tool_failures += 1
            return result_text
        except Exception as exc:  # a tool crash must not kill the session
            result_text = f"{call.name} raised {type(exc).__name__}: {exc}"
            self.on_event("tool_end", {"name": call.name, "error": True,
                                       "output": result_text,
                                       "seconds": time.time() - started})
            self.state.record_failure(signature, result_text)
            self.state.consecutive_tool_failures += 1
            return result_text

        self.on_event("tool_end", {
            "name": call.name, "error": result.is_error,
            "output": result.display or result.output,
            "seconds": time.time() - started,
            # Display-only: the REPL draws a diff / highlights a file view.
            "diff": result.diff, "args": call.arguments or {},
        })

        if call.name == "run_tests":
            self.turn_test_runs = getattr(self, "turn_test_runs", 0) + 1
            self.untested_code_writes = []
        elif call.name == "run_bash":
            from .doneclaim import is_test_command
            if is_test_command(str((call.arguments or {}).get("command", ""))):
                self.turn_test_runs = getattr(self, "turn_test_runs", 0) + 1
                self.untested_code_writes = []

        # A tool that failed is a dead end worth remembering. Local models will
        # otherwise reissue the identical call; the ledger lets the next
        # briefing say so instead of watching it happen again.
        if result.is_error:
            self.state.record_failure(signature, result.output)
            self.state.consecutive_tool_failures += 1
            n = self.state.repeated(signature)
            if n > 1:
                return (result.output +
                        f"\n\n[harness] This is attempt {n} at the same call and it has "
                        f"failed every time. Change the approach rather than retrying.")
            return result.output

        # A successful tool call is real progress: reset the consecutive-failure
        # circuit-breaker counter and the stuck signals (wilbur.horizon).
        self.state.consecutive_tool_failures = 0
        self.state.last_tool = signature
        if call.name in WRITE_TOOLS:
            self.state.writes += 1
            from .doneclaim import is_code_path
            for written in written_paths(call.name, call.arguments or {}):
                if is_code_path(written) and written not in getattr(self, "untested_code_writes", []):
                    self.untested_code_writes = getattr(self, "untested_code_writes", []) + [written]

        # REPEAT-SUCCESS (2.44.2): the failure ledger only counts FAILED repeats,
        # so a model reissuing the identical successful call with the identical
        # output went unflagged (session desktopuser1-1792984315: the same
        # run_bash 4 times, same "Attempt 1/5..." output). A call that returns
        # something new is progress, not a repeat, so the ledger is keyed on
        # signature AND output. On the 3rd identical one, say so.
        self.state.record_success(signature, result.output)
        n = self.state.repeated_success(signature, result.output)
        if n >= 3:
            self.on_event("repeat_success", {"name": call.name, "count": n})
            ordinal = f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
            return (result.output +
                    f"\n\n[harness] This is the {ordinal} time this exact call has "
                    "returned the identical output. It is not making progress -- "
                    "change the arguments or approach rather than reissuing it.")

        # A successful write is the moment to check the project still builds.
        if call.name in WRITE_TOOLS:
            output = result.output
            if getattr(self.config, "critic_pass", False):
                from .critic import review
                note = review(self.client, self.config, call.name,
                              call.arguments or {}, result.display or result.output)
                if note:
                    self.on_event("critic", {"name": call.name, "note": note})
                    output += "\n\n" + note
            line = self._verify_after_write()
            if line:
                return output + "\n\n[harness ran the project's own check]\n" + line
            return output
        return result.output + self._tool_hint(call)

    def _tool_hint(self, call: ToolCall) -> str:
        """A one-time steer appended to a successful result when the call took
        the expensive road (wilbur.directives). Rides in the tool result, never
        the system prompt, so the cached prefix is untouched."""
        if not getattr(self.config, "tool_hints", True):
            return ""
        args = call.arguments or {}
        searching = directives.is_search_call(call.name, args)
        self._search_run = (self._search_run + 1) if searching else 0
        kind = directives.classify(call.name, args, self._search_run, "task" in self.registry)
        if kind is None or kind in self._hints_given:
            return ""
        self._hints_given.add(kind)
        self.on_event("tool_hint", {"name": call.name, "kind": kind})
        return "\n\n" + directives.HINTS[kind]

    @staticmethod
    def _arg_signature(call: ToolCall) -> str:
        """Enough of the arguments to tell two calls apart, short enough to
        keep the ledger readable."""
        args = call.arguments or {}
        for key in ("command", "file_path", "path", "pattern", "prompt"):
            if key in args:
                sig = f"{key}={str(args[key])[:80]}"
                if call.name in WRITE_TOOLS:
                    # 2.61.0: a same-path retry with different content is a
                    # different call, not a repeat for the breaker to block.
                    body = json.dumps({k: v for k, v in sorted(args.items()) if k != key},
                                      sort_keys=True, default=str)
                    sig += f"#{hashlib.sha1(body.encode()).hexdigest()[:10]}"
                return sig
        if call.name in WRITE_TOOLS:
            # 2.75.0: apply_patch has no single path key; without the hash every
            # patch call would share one signature and trip the repeat breaker.
            body = json.dumps(args, sort_keys=True, default=str)
            return f"{call.name}#{hashlib.sha1(body.encode()).hexdigest()[:10]}"
        return ",".join(sorted(args))[:80]

    def _estimate_prompt(self) -> int:
        """Estimated prompt size: the messages plus the tool schema."""
        return estimate_tokens(self.messages) + self._schema_tokens

    def _prompt_size(self) -> int:
        """Best figure for the next prompt: the larger of our estimate and the
        real size Ollama last reported plus what has been added since."""
        estimate = self._estimate_prompt()
        if not self._last_prompt_tokens:
            return estimate
        added = max(0, estimate - self._estimate_at_last_prompt)
        return max(estimate, self._last_prompt_tokens + added)

    def _summariser_client(self) -> Any:
        """The compaction summariser's client: the second Ollama server
        (`subagent_base_url`, dual-3090-enable) when configured, else the
        agent's own client. Built once and reused."""
        url = getattr(self.config, "subagent_base_url", "") or ""
        if not url or url == self.config.base_url:
            return self.client
        cached = getattr(self, "_summariser", None)
        if cached is None:
            from dataclasses import replace as _dc_replace
            sub = _dc_replace(self.config, base_url=url)
            cached = make_client(
                sub, getattr(self.config, "subagent_model", "") or self.client_model_name(),
                ollama_cls=OllamaClient)
            self._summariser = cached
        return cached

    def client_model_name(self) -> str:
        return getattr(self.client, "model", "") or self.config.model

    def _chat_retrying_tool_parse(self, outgoing: list[dict[str, Any]], think_off: bool) -> Any:
        """One model call. When the model server cannot parse the tool call the
        model wrote (live W3 2026-11-26: "ollama: XML syntax error on line 72:
        element <function> closed by </parameter>" ended a 5-item run after
        item 4), do not stop the run. tool_call_mode "auto" (R1) first asks the
        same turn again in constrained mode, which skips the server's tool
        parser; after that, and always in "native", ask again with a note."""
        auto = getattr(self.config, "tool_call_mode", "auto") == "auto"
        constrained_next = False
        for attempt in range(TOOL_PARSE_RETRIES + 1):
            try:
                return self.client.chat(
                    outgoing,
                    self.schema,
                    known_tools=self.known,
                    num_ctx=self.config.num_ctx,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    **({"think": False} if think_off else {}),
                    **({"constrained": True} if constrained_next else {}),
                )
            except RuntimeError as exc:
                if attempt >= TOOL_PARSE_RETRIES or not _TOOL_PARSE_ERROR.search(str(exc)):
                    raise
                constrained_next = auto and attempt == 0
                self.on_event("tool_parse_retry", {
                    "error": str(exc)[:200], "attempt": attempt + 1,
                    "mode": "constrained" if constrained_next else "note"})
                if constrained_next:
                    continue  # same request, constrained decode
                outgoing = outgoing + [{"role": "user", "content": (
                    "[harness] The model server could not parse your last tool call "
                    f"({str(exc)[:160]}). Nothing ran. Re-issue it with well-formed "
                    "arguments; split a very long file write into smaller edits.")}]
        raise AssertionError("unreachable")

    def _compact_budget(self) -> int:
        return int(self.config.num_ctx * self.config.compact_at) - self.config.reserve_output

    def _read_overflows_round(self, call: ToolCall, message: dict[str, Any],
                              later_calls: list[ToolCall] = ()) -> bool:
        """True when this (not first) read of a round would push the prompt
        past the compaction budget, which would summarise the round's reads
        away before the model ever reads them.

        Room is kept for the held-back note of every later read in the round:
        those notes are appended after this check, and without the reserve a
        read admitted within a few tokens of the budget (16 in the 2.79.0 gate)
        let the notes tip the next round into the compaction this guards
        against."""
        if call.name not in PARALLEL_READ_TOOLS:
            return False  # writes and commands already ran: keep their result
        later_reads = sum(1 for later in later_calls if later.name in PARALLEL_READ_TOOLS)
        reserve = later_reads * self._deferred_note_reserve(call, message)
        return (self._prompt_size() + estimate_tokens([message]) + reserve
                > self._compact_budget())

    def _deferred_note_reserve(self, call: ToolCall, message: dict[str, Any]) -> int:
        """Tokens kept for one later read's held-back note: this read's note
        plus headroom, since a later note can carry another tool name and a
        longer token figure."""
        note = self._tool_message(call, self._deferred_read_note(message))
        return estimate_tokens([note]) + DEFERRED_NOTE_SLACK_TOKENS

    def _deferred_read_note(self, message: dict[str, Any]) -> str:
        return (f"[Not shown: this result (~{estimate_tokens([message]):,} tokens) would push the "
                f"context past its budget (~{self._compact_budget():,} tokens) in this round, and "
                "the round's results would be compacted away before you read them. Act on the "
                "results you already have first (finish those files), then request this one "
                "again. Read a few files per round, not all of them at once.]")

    def _maybe_compact(self, force: bool = False, reason: str = "budget") -> None:
        budget = self._compact_budget()
        used = self._prompt_size()
        if used < budget and not force:
            return
        before = len(self.messages)
        self.messages = compact(self.messages, self._summariser_client(), self.config)
        # The last real figure describes the old history; start over.
        self._last_prompt_tokens = 0
        self._estimate_at_last_prompt = 0
        self.on_event("compact", {
            "before_messages": before, "after_messages": len(self.messages),
            "before_tokens": used, "after_tokens": self._estimate_prompt(),
            "reason": reason,
        })
