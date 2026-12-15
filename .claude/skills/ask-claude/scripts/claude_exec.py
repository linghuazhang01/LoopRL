#!/usr/bin/env python3
"""Ask a separate Claude Code process (claude -p, default Fable 5.2) for a read-only second opinion,
then continue that conversation.

  start  new session with a fixed --session-id
  reply  continue a session with --resume, re-applying the model, effort and working directory
         it was started with

Read-only: the child gets only Read, Grep, Glob, WebSearch and WebFetch (--tools), every other
tool is denied by --permission-mode dontAsk, MCP servers are skipped (--strict-mcp-config) and
skills and slash commands are off (--disable-slash-commands).

The child is a fresh process with its own context: it has not seen the moderator's conversation,
which is what makes it an independent reviewer. It needs the claude CLI to be logged in
(`claude auth status`); when it is not, the round fails and says so.

With --dir, every round keeps its receipts the same way ask-codex and ask-antigravity do:
round-NN-prompt.md, round-NN-response.md (only on success), round-NN-meta.json and
round-NN-events.jsonl. A failed round writes no response file.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import uuid

SKILL_DIR = pathlib.Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = SKILL_DIR / "assets" / "reviewer-system-prompt.md"
STATE_DIR = pathlib.Path(os.environ.get("ASK_CLAUDE_STATE_DIR", str(pathlib.Path.home() / ".local" / "state" / "ask-claude")))
THREADS_DIR = STATE_DIR / "threads"
DEFAULT_MODEL = "claude-fable-5-2"
DEFAULT_EFFORT = "high"
TOOLS = "Read,Grep,Glob,WebSearch,WebFetch"
AUTH_MARKERS = ("Failed to authenticate", "OAuth session expired", "Invalid API key", "Please run /login",
                "not logged in", "authentication_error")
FAMILIES = ("fable", "opus", "sonnet", "haiku")


class Failure(Exception):
    """The round did not happen; the message says why."""


def claude_binary():
    configured = os.environ.get("CLAUDE_BIN")
    candidates = [configured] if configured else [shutil.which("claude"), str(pathlib.Path.home() / ".local" / "bin" / "claude")]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    raise Failure("claude not found; install Claude Code or set CLAUDE_BIN")


def remember(session_id, settings):
    THREADS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = THREADS_DIR / f"{session_id}.json.tmp"
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(THREADS_DIR / f"{session_id}.json")


def recall(session_id):
    try:
        data = json.loads((THREADS_DIR / f"{session_id}.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def child_env():
    """Drop the variables that mark this process as running inside a Claude Code session."""
    env = dict(os.environ)
    for key in list(env):
        if key == "CLAUDECODE" or key.startswith("CLAUDE_CODE_SESSION") or key == "CLAUDE_CODE_ENTRYPOINT":
            env.pop(key)
    return env


def run_claude(prompt, settings, timeout, session_id, resume):
    argv = [claude_binary(), "-p", "--model", settings["model"], "--effort", settings["effort"],
            "--tools", TOOLS, "--allowedTools", TOOLS, "--permission-mode", "dontAsk",
            "--strict-mcp-config", "--disable-slash-commands",
            "--output-format", "stream-json", "--verbose",
            "--append-system-prompt", SYSTEM_PROMPT.read_text(encoding="utf-8")]
    argv += ["--resume", session_id] if resume else ["--session-id", session_id]
    outcome = {"events": "", "session_id": session_id, "model": None, "response": "", "error": None,
               "usage": None, "cost_usd": None, "exit_code": None, "tools_used": []}
    try:
        done = subprocess.run(argv, input=prompt, capture_output=True, text=True, cwd=settings["cwd"],
                              timeout=timeout, env=child_env())
    except subprocess.TimeoutExpired:
        outcome["error"] = f"claude did not finish within {timeout}s"
        return outcome
    outcome["events"], outcome["exit_code"] = done.stdout, done.returncode
    result = None
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            outcome["model"] = event.get("model") or outcome["model"]
            outcome["session_id"] = event.get("session_id") or outcome["session_id"]
        elif kind == "assistant":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    target = block.get("input") or {}
                    outcome["tools_used"].append(f"{block.get('name')} {target.get('file_path') or target.get('pattern') or target.get('query') or target.get('url') or ''}".strip())
        elif kind == "result":
            result = event
    if result is None:
        outcome["error"] = done.stderr.strip()[-1500:] or f"claude exited with status {done.returncode} and no result"
        return outcome
    text = (result.get("result") or "").strip()
    outcome.update(usage=result.get("usage"), cost_usd=result.get("total_cost_usd"),
                   session_id=result.get("session_id") or outcome["session_id"])
    used = list((result.get("modelUsage") or {}).keys())
    if used and not outcome["model"]:
        outcome["model"] = used[0]
    if result.get("is_error") or result.get("subtype") != "success":
        outcome["error"] = text or str(result.get("subtype"))
    elif not text:
        outcome["error"] = "claude finished without a final answer"
    else:
        outcome["response"] = text
    if outcome["error"] and any(marker.lower() in outcome["error"].lower() for marker in AUTH_MARKERS):
        outcome["error"] = (f"claude CLI is not logged in ({outcome['error'][:200]}). Ask the user to run `claude` in a "
                            "terminal and complete /login (or `claude setup-token`); never type credentials for them.")
    return outcome


def check_model(actual, requested):
    """Fail closed: the reply must come from the Claude model that was asked for."""
    actual = actual or ""
    family = next((f for f in FAMILIES if f in requested), None)
    if requested in FAMILIES:
        ok = requested in actual
    else:
        ok = actual == requested or actual.startswith(requested)
    if not ok:
        raise Failure(f"claude ran model {actual or 'unknown'!r} instead of the requested {requested!r}"
                      + (f" (expected a {family} model)" if family else "") + "; refusing to return it")


def read_prompt(args):
    if args.prompt is not None:
        text = args.prompt
    elif args.prompt_file == "-":
        text = sys.stdin.read()
    else:
        text = pathlib.Path(args.prompt_file).read_text(encoding="utf-8")
    if not text.strip():
        raise Failure("the prompt is empty")
    return text


def receipts(folder):
    folder.mkdir(parents=True, exist_ok=True)
    number = len(list(folder.glob("round-[0-9][0-9]-response.md"))) + 1
    previous = None
    for meta_path in sorted(folder.glob("round-[0-9][0-9]-meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("status") == "ok" and meta.get("conversation_id"):
            previous = meta
    return number, previous


def keep_failed_attempt(folder, tag):
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for suffix in ("prompt.md", "meta.json", "events.jsonl"):
        old = folder / f"{tag}-{suffix}"
        if old.exists():
            old.rename(folder / f"{tag}-failed-{stamp}-{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "reply"):
        p = sub.add_parser(name)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--prompt-file", help="message file, or - for stdin")
        source.add_argument("--prompt", help="message text (short questions only)")
        p.add_argument("--dir", help="receipts folder for this discussion (round-NN-prompt/response/meta/events)")
        p.add_argument("--timeout", type=int, default=1500, help="seconds for one round (default 1500)")
        if name == "start":
            p.add_argument("--cwd", default=os.getcwd(), help="directory the reviewer works in (default: current)")
            p.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}; aliases like 'fable' also work")
            p.add_argument("--effort", default=DEFAULT_EFFORT, help="low/medium/high/xhigh/max")
        else:
            p.add_argument("--conversation", help="session id; omit to continue the latest successful round in --dir")
    args = parser.parse_args()

    folder = pathlib.Path(args.dir).expanduser().resolve() if args.dir else None
    number, previous = receipts(folder) if folder else (None, None)
    meta = {"command": args.command, "started": dt.datetime.now().isoformat(timespec="seconds"),
            "reviewer": "claude", "interface": "claude -p stream-json (read-only tools)"}
    outcome = None
    try:
        prompt = read_prompt(args)
        if args.command == "start":
            session_id, resume = str(uuid.uuid4()), False
            settings = {"model": args.model, "effort": args.effort,
                        "cwd": str(pathlib.Path(args.cwd).expanduser().resolve())}
        else:
            session_id, resume = args.conversation or (previous or {}).get("conversation_id"), True
            if not session_id:
                raise Failure("reply needs --conversation, or a --dir with an earlier successful round")
            saved = recall(session_id)
            if saved is None and previous and previous.get("conversation_id") == session_id:
                saved = {"model": previous.get("requested_model"), "effort": previous.get("effort"), "cwd": previous.get("cwd")}
            if not saved or not saved.get("model") or not saved.get("cwd"):
                raise Failure(f"no saved settings for session {session_id}; it was not started by this script, so start a new one")
            settings = {"model": saved["model"], "effort": saved.get("effort") or DEFAULT_EFFORT, "cwd": saved["cwd"]}
        if not pathlib.Path(settings["cwd"]).is_dir():
            raise Failure(f"working directory does not exist: {settings['cwd']}")
        meta.update(requested_model=settings["model"], effort=settings["effort"], cwd=settings["cwd"],
                    conversation_id=session_id, sent_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    sent_chars=len(prompt))
        if folder:
            tag = f"round-{number:02d}"
            keep_failed_attempt(folder, tag)
            (folder / f"{tag}-prompt.md").write_text(prompt, encoding="utf-8")
            meta["round"] = number
        outcome = run_claude(prompt, settings, args.timeout, session_id, resume)
        meta.update(model=outcome["model"], conversation_id=outcome["session_id"], exit_code=outcome["exit_code"],
                    usage=outcome["usage"], cost_usd=outcome["cost_usd"], tools_used=outcome["tools_used"])
        if folder:
            (folder / f"{tag}-events.jsonl").write_text(outcome["events"], encoding="utf-8")
        if outcome["error"]:
            raise Failure(outcome["error"])
        check_model(outcome["model"], settings["model"])
        if args.command == "start":
            remember(outcome["session_id"], settings | {"started": meta["started"]})
        meta["status"] = "ok"
    except (Failure, OSError, KeyError) as exc:
        meta.update(status="failed", error=str(exc)[:1500])

    meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    response_path = None
    if folder and "round" in meta:
        (folder / f"round-{number:02d}-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if meta["status"] == "ok":
            response_path = folder / f"round-{number:02d}-response.md"
            response_path.write_text(outcome["response"] + "\n", encoding="utf-8")
    keys = ("command", "round", "status", "conversation_id", "model", "cwd", "error")
    summary = {k: meta.get(k) for k in keys if meta.get(k) is not None}
    if response_path:
        summary["response_file"] = str(response_path)
    print(json.dumps(summary, ensure_ascii=False))
    if meta["status"] != "ok":
        print("Claude 审核人没有返回有效回复：这一轮没有发生，不要编写它的意见。", file=sys.stderr)
        return 1
    print()
    print(outcome["response"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
