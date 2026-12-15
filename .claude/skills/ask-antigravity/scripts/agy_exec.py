#!/usr/bin/env python3
"""Ask Antigravity (agy CLI, Gemini) for a read-only second opinion, then continue that conversation.

  start  new conversation (like `codex` in ARIS's codex-exec server)
  reply  continue a conversation by id, re-applying the model and working directory it was
         started with (like `codex-reply`); `agy --conversation` alone would fall back to the
         settings.json model and the caller's cwd

Read-only is enforced twice: agy runs the hidden custom agent `claude-readonly-reviewer`, whose
only tools are read_file and search_web, and `--settings` adds deny rules for file writes,
commands, MCP tools and browser actions underneath it.

With --dir, every round keeps its receipts (prompt, events, meta, response) the same way the
skills' ask_codex.py does. A failed round writes no response file.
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

SKILL_DIR = pathlib.Path(__file__).resolve().parent.parent
AGENT_NAME = "claude-readonly-reviewer"
AGENT_SOURCE = SKILL_DIR / "assets" / f"{AGENT_NAME}.md"
AGENT_TARGET = pathlib.Path.home() / ".gemini" / "config" / "agents" / f"{AGENT_NAME}.md"
STATE_DIR = pathlib.Path(os.environ.get("AGY_EXEC_STATE_DIR", str(pathlib.Path.home() / ".gemini" / "state" / "agy-exec")))
THREADS_DIR = STATE_DIR / "threads"
DEFAULT_MODEL = "gemini-4-carbon-high"
DENY_SETTINGS = {"permissions": {"deny": ["write_file(*)", "command(*)", "mcp(*)", "execute_url(*)"]}}


class Failure(Exception):
    """The round did not happen; the message says why."""


def agy_binary():
    configured = os.environ.get("AGY_BIN")
    candidates = [configured] if configured else [shutil.which("agy"), str(pathlib.Path.home() / ".local" / "bin" / "agy")]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    raise Failure("agy not found; install the Antigravity CLI or set AGY_BIN")


def ensure_agent():
    """Install or refresh the read-only agent in ~/.gemini/config/agents (agy's --agent takes names, not paths)."""
    wanted = AGENT_SOURCE.read_text(encoding="utf-8")
    try:
        if AGENT_TARGET.read_text(encoding="utf-8") == wanted:
            return
    except OSError:
        pass
    AGENT_TARGET.parent.mkdir(parents=True, exist_ok=True)
    AGENT_TARGET.write_text(wanted, encoding="utf-8")
    print(f"installed {AGENT_TARGET}", file=sys.stderr)


def remember(conversation_id, settings):
    THREADS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = THREADS_DIR / f"{conversation_id}.json.tmp"
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(THREADS_DIR / f"{conversation_id}.json")


def recall(conversation_id):
    try:
        data = json.loads((THREADS_DIR / f"{conversation_id}.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def final_answer(steps, fallback):
    """The text the agent wrote after its last tool call, without the narration that came before it."""
    last_tool = max((i for i, s in steps.items() if s["type"] == "tool"), default=-1)
    text = "".join(s["text"] for i, s in sorted(steps.items()) if s["type"] == "agent_response" and i > last_tool)
    return text.strip() or (fallback or "").strip()


def run_agy(prompt, model, cwd, timeout, conversation_id=None):
    argv = [
        agy_binary(), "-p=", "--input-format", "stream-json", "--output-format", "stream-json",
        "--disable-slash-commands", "--agent", AGENT_NAME, "--model", model,
        "--settings", json.dumps(DENY_SETTINGS), "--print-timeout", f"{timeout}s",
    ]
    if conversation_id:
        argv += ["--conversation", conversation_id]
    message = json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"
    outcome = {"events": "", "conversation_id": conversation_id, "model": None, "status": None,
               "error": None, "usage": None, "response": ""}
    try:
        done = subprocess.run(argv, input=message, capture_output=True, text=True, cwd=cwd, timeout=timeout + 120)
    except subprocess.TimeoutExpired:
        outcome["error"] = f"agy did not finish within {timeout + 120}s"
        return outcome
    outcome["events"] = done.stdout
    outcome["exit_code"] = done.returncode
    steps, fallback = {}, ""
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("event")
        if kind == "init":
            outcome["model"] = (event.get("init") or {}).get("model")
            outcome["conversation_id"] = event.get("conversation_id") or outcome["conversation_id"]
        elif kind == "step_update":
            step = event.get("step_update") or {}
            entry = steps.setdefault(step.get("step_index", -1), {"type": step.get("step_type"), "text": ""})
            entry["text"] += step.get("text_delta") or ""
        elif kind == "result":
            result = event.get("result") or {}
            outcome.update(status=result.get("status"), usage=result.get("usage"),
                           conversation_id=result.get("conversation_id") or outcome["conversation_id"])
            outcome["error"] = result.get("error") or None
            fallback = result.get("response") or ""
    outcome["response"] = final_answer(steps, fallback)
    if outcome["status"] != "SUCCESS":
        stderr_tail = done.stderr.strip()[-1500:]
        outcome["error"] = outcome["error"] or stderr_tail or f"agy exited with status {done.returncode} and no result"
    elif not outcome["response"]:
        outcome["error"] = "agy finished without a final answer"
    return outcome


def check_model(outcome, requested):
    """Fail closed: the reply must come from the Gemini model that was asked for, or it is not a cross-model opinion."""
    actual = outcome.get("model") or ""
    if not actual.startswith("gemini"):
        raise Failure(f"agy ran model {actual or 'unknown'!r}, not a Gemini model; refusing to return it")
    if actual != requested:
        raise Failure(f"agy ran {actual!r} instead of the requested {requested!r}; refusing to return it")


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
    """Next round number, and the conversation/model/cwd of the latest successful round in this folder."""
    folder.mkdir(parents=True, exist_ok=True)
    number = len(list(folder.glob("round-*-response.md"))) + 1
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
    """A retry reuses the round number; move the failed attempt's files aside instead of overwriting them."""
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
            p.add_argument("--cwd", default=os.getcwd(), help="directory Antigravity works in and may read (default: current)")
            p.add_argument("--model", default=DEFAULT_MODEL, help=f"agy model id, effort included (default {DEFAULT_MODEL}); see `agy models`")
        else:
            p.add_argument("--conversation", help="conversation id; omit to continue the latest successful round in --dir")
    args = parser.parse_args()

    folder = pathlib.Path(args.dir).expanduser().resolve() if args.dir else None
    number, previous = receipts(folder) if folder else (None, None)
    meta = {"command": args.command, "started": dt.datetime.now().isoformat(timespec="seconds"),
            "reviewer": "agy", "agent": AGENT_NAME, "interface": "agy -p stream-json"}
    try:
        prompt = read_prompt(args)
        if args.command == "start":
            conversation_id, model, cwd = None, args.model, str(pathlib.Path(args.cwd).expanduser().resolve())
        else:
            conversation_id = args.conversation or (previous or {}).get("conversation_id")
            if not conversation_id:
                raise Failure("reply needs --conversation, or a --dir with an earlier successful round")
            settings = recall(conversation_id)
            if settings is None and previous and previous.get("conversation_id") == conversation_id:
                settings = previous
            if settings is None:
                raise Failure(f"no saved model/cwd for conversation {conversation_id}; it was not started by this script, so start a new one")
            model, cwd = settings["model"], settings["cwd"]
        if not pathlib.Path(cwd).is_dir():
            raise Failure(f"working directory does not exist: {cwd}")
        meta.update(requested_model=model, cwd=cwd, conversation_id=conversation_id,
                    sent_sha256=hashlib.sha256(prompt.encode()).hexdigest(), sent_chars=len(prompt))
        if folder:
            tag = f"round-{number:02d}"
            keep_failed_attempt(folder, tag)
            (folder / f"{tag}-prompt.md").write_text(prompt, encoding="utf-8")
            meta["round"] = number
        ensure_agent()
        outcome = run_agy(prompt, model, cwd, args.timeout, conversation_id)
        meta.update(conversation_id=outcome["conversation_id"], model=outcome["model"],
                    agy_status=outcome["status"], usage=outcome["usage"], exit_code=outcome.get("exit_code"))
        if folder:
            (folder / f"{tag}-events.jsonl").write_text(outcome["events"], encoding="utf-8")
        if outcome["error"]:
            raise Failure(outcome["error"])
        check_model(outcome, model)
        if args.command == "start":
            remember(outcome["conversation_id"], {"model": model, "cwd": cwd, "agent": AGENT_NAME,
                                                  "started": meta["started"]})
        meta["status"] = "ok"
    except (Failure, OSError, KeyError) as exc:
        meta.update(status="failed", error=str(exc))
        outcome = None

    meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    response_path = None
    if folder and "round" in meta:
        (folder / f"round-{number:02d}-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if meta["status"] == "ok":
            response_path = folder / f"round-{number:02d}-response.md"
            response_path.write_text(outcome["response"] + "\n", encoding="utf-8")
    summary = {k: meta.get(k) for k in ("command", "round", "status", "conversation_id", "model", "cwd", "error") if meta.get(k) is not None}
    if response_path:
        summary["response_file"] = str(response_path)
    print(json.dumps(summary, ensure_ascii=False))
    if meta["status"] != "ok":
        print("Antigravity 没有返回有效回复：这一轮没有发生，不要编写它的意见。", file=sys.stderr)
        return 1
    print()
    print(outcome["response"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
