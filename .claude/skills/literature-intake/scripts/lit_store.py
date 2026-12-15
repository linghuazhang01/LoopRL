#!/usr/bin/env python3
"""Project side of literature intake: find a paper across local stores, or save it to the wiki.

check  reports where a paper already exists, without truncating the hit list.
save   downloads the PDF into <wiki>/pdf/ and creates the page through research_wiki.py.

Zotero is reached through its MCP tools, so it is not handled here.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_VAULT = Path.home() / "Desktop/Project/Notes"
VAULT_ROOTS = ("Obsidian", "papers")
WIKI_NAMES = ("research-wiki", "research_wiki")

# Generated data, environments and vendored code: large, and they never hold paper notes.
SKIP_DIRS = ("code/data", "code/outputs", "code/models", "code/vendor", ".venv", ".git", "node_modules")
# Raw search dumps (.json, .xml) only show a paper was seen, not that it is stored.
CONTENT_GLOBS = ("*.md", "*.txt", "*.tsv", "*.bib")


def find_wiki(project, explicit=None):
    if explicit:
        path = Path(explicit).expanduser()
        return path if (path / "papers").is_dir() else None
    for name in WIKI_NAMES:
        path = Path(project) / name
        if (path / "papers").is_dir():
            return path
    return None


def find_helper():
    candidates = []
    repo_file = Path.home() / ".aris/repo"
    for repo in (os.environ.get("ARIS_REPO"), repo_file.read_text().strip() if repo_file.exists() else None):
        if repo:
            candidates.append(Path(repo) / "tools/research_wiki.py")
    candidates += [Path(p) for p in glob.glob(str(Path.home() / ".claude/plugins/synced/*/*/tools/research_wiki.py"))]
    return next((p for p in candidates if p.is_file()), None)


def run_rg(args):
    done = subprocess.run(["rg", *args], capture_output=True, text=True, errors="replace")
    return [line for line in done.stdout.splitlines() if line]


def search(root, needle, skip=()):
    """Return every file under root whose content or path contains needle."""
    root = Path(root)
    if not root.is_dir():
        return []
    excludes = [f"!{d}/**" for d in skip]
    if shutil.which("rg"):
        common = ["--no-ignore", "--ignore-case", "--fixed-strings"]
        globs = [arg for g in (*CONTENT_GLOBS, *excludes) for arg in ("-g", g)]
        content = run_rg([*common, "--files-with-matches", *globs, "--", needle, str(root)])
        names = [
            path for path in run_rg(["--no-ignore", "--files", *[a for g in excludes for a in ("-g", g)], str(root)])
            if needle.lower() in path.lower()
        ]
        return sorted(set(content) | set(names))
    command = ["grep", "-rIlFi", *[f"--include={g}" for g in CONTENT_GLOBS]]
    command += [f"--exclude-dir={Path(d).name}" for d in skip]
    done = subprocess.run([*command, "--", needle, str(root)], capture_output=True, text=True, errors="replace")
    return sorted(done.stdout.splitlines())


def find_note(wiki, arxiv_id=None, title=None):
    for page in sorted((wiki / "papers").glob("*.md")):
        head = page.read_text(encoding="utf-8", errors="replace")[:1500]
        if arxiv_id and f'arxiv: "{arxiv_id}"' in head:
            return page
        if title and title.lower() in head.lower():
            return page
    return None


def describe_wiki(wiki, arxiv_id=None, title=None):
    if wiki is None:
        return {"root": None, "note": None, "unfilled_sections": None, "pdf": None}
    note = find_note(wiki, arxiv_id, title)
    pdf_stem = arxiv_id or (note.stem if note else None)
    pdf = wiki / "pdf" / f"{pdf_stem}.pdf" if pdf_stem else None
    return {
        "root": str(wiki),
        "note": str(note) if note else None,
        "unfilled_sections": note.read_text(encoding="utf-8").count("_TODO") if note else None,
        "pdf": str(pdf) if pdf and pdf.exists() else None,
    }


def cmd_check(args):
    project = Path(args.project).resolve()
    wiki = find_wiki(project, args.wiki)
    needles = [n for n in (args.id, args.title) if n]
    project_hits, vault_hits = set(), set()
    for needle in needles:
        project_hits.update(search(project, needle, SKIP_DIRS))
        for name in VAULT_ROOTS:
            vault_hits.update(search(Path(args.vault).expanduser() / name, needle))
    report = {
        "query": needles,
        "wiki": describe_wiki(wiki, args.id, args.title),
        "project_hits": {"total": len(project_hits), "files": sorted(project_hits)},
        "obsidian_hits": {"total": len(vault_hits), "files": sorted(vault_hits)},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def fetch_pdf(url, dest):
    """Download to a temporary name so a failed transfer never leaves a broken PDF behind."""
    if dest.exists():
        return "exists"
    dest.parent.mkdir(exist_ok=True)
    partial = dest.with_suffix(".part")
    done = subprocess.run(["curl", "-sSL", "-m", "180", "-o", str(partial), url], capture_output=True, text=True)
    if done.returncode != 0 or not partial.exists() or partial.read_bytes()[:5] != b"%PDF-":
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"no PDF from {url}: {done.stderr.strip()}")
    partial.replace(dest)
    return "downloaded"


def cmd_save(args):
    project = Path(args.project).resolve()
    wiki = find_wiki(project, args.wiki)
    if wiki is None:
        sys.exit(f"No wiki with papers/ under {project}. Ask the user before creating a new top-level folder.")
    helper = find_helper()
    if helper is None:
        sys.exit("research_wiki.py not found. Set ARIS_REPO or install the research-workflow plugin.")

    command = [sys.executable, str(helper), "ingest_paper", str(wiki)]
    options = {
        "--arxiv-id": args.id, "--title": args.title, "--authors": args.authors, "--year": args.year,
        "--venue": args.venue, "--external-id-doi": args.doi, "--thesis": args.thesis, "--tags": args.tags,
    }
    command += [item for key, value in options.items() if value for item in (key, str(value))]
    if args.update:
        command.append("--update-on-exist")
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"ingest_paper failed:\n{done.stdout}\n{done.stderr}")

    note = find_note(wiki, args.id, args.title)
    warnings = [line for line in done.stderr.splitlines() if line.strip()]
    pdf_status = "skipped"
    url = args.pdf_url or (f"https://arxiv.org/pdf/{args.id}" if args.id else None)
    stem = args.id or (note.stem if note else None)
    if not args.no_pdf and url and stem:
        try:
            pdf_status = fetch_pdf(url, wiki / "pdf" / f"{stem}.pdf")
        except RuntimeError as error:
            pdf_status = "failed"
            warnings.append(str(error))

    report = describe_wiki(wiki, args.id, args.title)
    report.update(helper_output=done.stdout.strip(), pdf_status=pdf_status, warnings=warnings)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="Report where a paper already exists")
    check.add_argument("--id", help="arXiv ID without version, such as 2604.06374")
    check.add_argument("--title")
    check.set_defaults(run=cmd_check)

    save = commands.add_parser("save", help="Create the wiki page and store the PDF")
    save.add_argument("--id", help="arXiv ID without version; metadata is fetched from arXiv")
    for name in ("title", "authors", "venue", "doi", "thesis", "tags", "pdf-url"):
        save.add_argument(f"--{name}", default="")
    save.add_argument("--year", type=int, default=0)
    save.add_argument("--no-pdf", action="store_true")
    save.add_argument("--update", action="store_true", help="Rewrite an existing page from the empty template")
    save.set_defaults(run=cmd_save)

    for command in (check, save):
        command.add_argument("--project", default=".")
        command.add_argument("--wiki", help="Wiki folder when it is not research-wiki/ or research_wiki/")
        command.add_argument("--vault", default=str(DEFAULT_VAULT))

    args = parser.parse_args()
    if args.command == "check" and not (args.id or args.title):
        parser.error("check needs --id or --title")
    if args.id:
        args.id = re.sub(r"v\d+$", "", args.id)
    args.run(args)


if __name__ == "__main__":
    main()
