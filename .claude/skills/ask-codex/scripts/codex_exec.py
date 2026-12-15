#!/usr/bin/env python3
"""Ask Codex (codex exec, read-only) for a second opinion, then continue that conversation.

  start  new conversation; the thread is persisted so it can be resumed
  reply  continue a thread by id with `codex exec resume`, re-applying the model, effort,
         web-search setting and working directory it was started with

Read-only: `--sandbox read-only` on start and `-c sandbox_mode="read-only"` on resume.
`--search` turns on Codex's live web search tool (used for literature co-search).

If the requested model is not in the account's catalog (for example gpt-6.3-astra on a
Codex CLI that is too old to know it), the round is retried once with --fallback-model and the substitution is
recorded in the meta file and printed, so nobody mistakes which model answered.

With --dir, every round keeps its receipts the same way ask-antigravity and ask-claude do:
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
import tempfile

STATE_DIR = pathlib.Path(os.environ.get("ASK_CODEX_STATE_DIR", str(pathlib.Path.home() / ".local" / "state" / "ask-codex")))
THREADS_DIR = STATE_DIR / "threads"
DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_FALLBACK = "gpt-6-astra"
DEFAULT_EFFORT = "high"
UNAVAILABLE_MARKERS = ("model_not_in_accessible_catalog", "is not supported when using Codex", "model_not_found")


class Failure(Exception):
    """The round did not happen; the message says why."""


def codex_binary():
    configured = os.environ.get("CODEX_BIN")
    candidates = [configured] if configured else [shutil.which("codex"), str(pathlib.Path.home() / ".local" / "bin" / "codex")]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    raise Failure("codex not found; install the Codex CLI or set CODEX_BIN")


def remember(thread_id, settings):
    THREADS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = THREADS_DIR / f"{thread_id}.json.tmp"
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(THREADS_DIR / f"{thread_id}.json")


def recall(thread_id):
    try:
        data = json.loads((THREADS_DIR / f"{thread_id}.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def parse_events(stdout):
    """Thread id, the fatal error (if any) and the web searches Codex ran."""
    thread, errors, searches = None, [], []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "thread.started":
            thread = event.get("thread_id")
        elif kind == "turn.failed":
            errors.append(str((event.get("error") or {}).get("message") or event))
        elif kind == "error":
            errors.append(str(event.get("message") or event))
        elif kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "web_search":
                action = item.get("action") or {}
                searches.append(item.get("query") or action.get("query") or "")
    return thread, errors, [s for s in searches if s]


def run_codex(prompt, settings, timeout, thread_id=None):
    """One codex exec call. Returns a dict with response text, thread id, errors, searches."""
    out = tempfile.NamedTemporaryFile(prefix="codex-last-", suffix=".md", delete=False)
    out.close()
    out_path = pathlib.Path(out.name)
    out_path.unlink()
    common = ["-m", settings["model"], "-c", f"model_reasoning_effort={settings['effort']}"]
    if not settings.get("user_config"):
        # Skip ~/.codex/config.toml: its MCP servers, plugins and notify hook make every call
        # minutes slower and are useless to a read-only reviewer. Keep the proxy feature it sets.
        common += ["--ignore-user-config", "--enable", "respect_system_proxy"]
    if settings.get("search"):
        common += ["-c", 'web_search="live"']
    if settings.get("output_schema"):
        common += ["--output-schema", settings["output_schema"]]
    common += ["--skip-git-repo-check", "--json", "-o", str(out_path)]
    if thread_id:
        argv = [codex_binary(), "exec", "resume", thread_id, "-c", 'sandbox_mode="read-only"', *common, "-"]
    else:
        argv = [codex_binary(), "exec", "--sandbox", "read-only", "-C", settings["cwd"], *common, "-"]
    outcome = {"events": "", "thread_id": thread_id, "errors": [], "searches": [], "response": "", "exit_code": None}
    try:
        done = subprocess.run(argv, input=prompt, capture_output=True, text=True, cwd=settings["cwd"], timeout=timeout)
    except subprocess.TimeoutExpired:
        outcome["errors"] = [f"codex did not finish within {timeout}s"]
        return outcome
    outcome["events"], outcome["exit_code"] = done.stdout, done.returncode
    thread, errors, searches = parse_events(done.stdout)
    outcome.update(thread_id=thread or thread_id, errors=errors, searches=searches)
    if out_path.exists():
        outcome["response"] = out_path.read_text(encoding="utf-8").strip()
        out_path.unlink()
    if done.returncode != 0 and not errors:
        outcome["errors"] = [done.stderr.strip()[-1500:] or f"codex exited with status {done.returncode}"]
    return outcome


def model_unavailable(outcome):
    return any(marker in error for error in outcome["errors"] for marker in UNAVAILABLE_MARKERS)


UNAVAILABLE_FILE = STATE_DIR / "unavailable_models.json"
UNAVAILABLE_TTL = dt.timedelta(hours=12)


def known_unavailable(model):
    """The recorded refusal for this model if it is younger than 12 hours, so we skip straight to the fallback."""
    try:
        record = json.loads(UNAVAILABLE_FILE.read_text(encoding="utf-8")).get(model)
        if record and dt.datetime.now() - dt.datetime.fromisoformat(record["since"]) < UNAVAILABLE_TTL:
            return record
    except (OSError, ValueError, KeyError):
        pass
    return None


def note_unavailable(model, error):
    try:
        data = json.loads(UNAVAILABLE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data[model] = {"since": dt.datetime.now().isoformat(timespec="seconds"), "error": error[:300]}
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    UNAVAILABLE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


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
    """Next round number, and the meta of the latest successful round in this folder."""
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
        p.add_argument("--output-schema", help="JSON Schema file for the final answer (passed to codex exec)")
        if name == "start":
            p.add_argument("--cwd", default=os.getcwd(), help="directory Codex works in and may read (default: current)")
            p.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
            p.add_argument("--fallback-model", default=DEFAULT_FALLBACK,
                           help=f"used once if the account cannot run --model (default {DEFAULT_FALLBACK}; 'none' to fail instead)")
            p.add_argument("--effort", default=DEFAULT_EFFORT, help="model_reasoning_effort: low/medium/high/xhigh/max")
            p.add_argument("--search", action="store_true", help="enable Codex's live web search tool")
            p.add_argument("--use-user-config", action="store_true",
                           help="load ~/.codex/config.toml (MCP servers, plugins); default skips it for speed")
        else:
            p.add_argument("--conversation", help="thread id; omit to continue the latest successful round in --dir")
    args = parser.parse_args()

    folder = pathlib.Path(args.dir).expanduser().resolve() if args.dir else None
    number, previous = receipts(folder) if folder else (None, None)
    meta = {"command": args.command, "started": dt.datetime.now().isoformat(timespec="seconds"),
            "reviewer": "codex", "interface": "codex exec --json (read-only)"}
    outcome = None
    try:
        prompt = read_prompt(args)
        if args.command == "start":
            thread_id = None
            settings = {"model": args.model, "effort": args.effort, "search": args.search,
                        "user_config": args.use_user_config,
                        "cwd": str(pathlib.Path(args.cwd).expanduser().resolve())}
            fallback = None if args.fallback_model.lower() == "none" else args.fallback_model
        else:
            thread_id = args.conversation or (previous or {}).get("conversation_id")
            if not thread_id:
                raise Failure("reply needs --conversation, or a --dir with an earlier successful round")
            saved = recall(thread_id)
            if saved is None and previous and previous.get("conversation_id") == thread_id:
                saved = {"model": previous.get("model"), "effort": previous.get("effort"),
                         "search": previous.get("search"), "cwd": previous.get("cwd")}
            if not saved or not saved.get("model") or not saved.get("cwd"):
                raise Failure(f"no saved settings for thread {thread_id}; it was not started by this script, so start a new one")
            settings = {k: saved.get(k) for k in ("model", "effort", "search", "cwd", "user_config")}
            settings["effort"] = settings["effort"] or DEFAULT_EFFORT
            fallback = None
        settings["output_schema"] = str(pathlib.Path(args.output_schema).resolve()) if args.output_schema else None
        if not pathlib.Path(settings["cwd"]).is_dir():
            raise Failure(f"working directory does not exist: {settings['cwd']}")
        meta.update(requested_model=settings["model"], effort=settings["effort"], search=bool(settings["search"]),
                    cwd=settings["cwd"], conversation_id=thread_id,
                    sent_sha256=hashlib.sha256(prompt.encode()).hexdigest(), sent_chars=len(prompt))
        if folder:
            tag = f"round-{number:02d}"
            keep_failed_attempt(folder, tag)
            (folder / f"{tag}-prompt.md").write_text(prompt, encoding="utf-8")
            meta["round"] = number

        cached = known_unavailable(settings["model"]) if fallback and fallback != settings["model"] else None
        if cached:
            meta["fallback_from"] = settings["model"]
            meta["fallback_reason"] = f"refused at {cached['since']} (rechecked after 12h): {cached['error'][:200]}"
            print(f"WARNING: {settings['model']} was refused for this Codex account at {cached['since']}; using {fallback}",
                  file=sys.stderr)
            settings["model"] = fallback
        outcome = run_codex(prompt, settings, args.timeout, thread_id)
        if model_unavailable(outcome) and fallback and fallback != settings["model"]:
            note_unavailable(settings["model"], outcome["errors"][-1])
            meta["fallback_from"] = settings["model"]
            meta["fallback_reason"] = outcome["errors"][-1][:500]
            print(f"WARNING: {settings['model']} is not available to this Codex account; retrying with {fallback}",
                  file=sys.stderr)
            settings["model"] = fallback
            first_events = outcome["events"]
            outcome = run_codex(prompt, settings, args.timeout, thread_id)
            outcome["events"] = first_events + outcome["events"]
        meta.update(model=settings["model"], conversation_id=outcome["thread_id"], exit_code=outcome["exit_code"],
                    web_searches=outcome["searches"])
        if folder:
            (folder / f"{tag}-events.jsonl").write_text(outcome["events"], encoding="utf-8")
        if not outcome["response"]:
            raise Failure(outcome["errors"][-1] if outcome["errors"] else "codex finished without a final answer")
        if args.command == "start" and outcome["thread_id"]:
            remember(outcome["thread_id"], {k: settings[k] for k in ("model", "effort", "search", "cwd", "user_config")}
                     | {"started": meta["started"]})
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
    keys = ("command", "round", "status", "conversation_id", "model", "fallback_from", "cwd", "error")
    summary = {k: meta.get(k) for k in keys if meta.get(k) is not None}
    if response_path:
        summary["response_file"] = str(response_path)
    print(json.dumps(summary, ensure_ascii=False))
    if meta["status"] != "ok":
        print("Codex 没有返回有效回复：这一轮没有发生，不要编写它的意见。", file=sys.stderr)
        return 1
    print()
    print(outcome["response"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
