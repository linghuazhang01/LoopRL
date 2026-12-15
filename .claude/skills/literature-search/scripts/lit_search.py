#!/usr/bin/env python3
"""Helper CLI for the literature-search skill.

Subcommands:
  init       Initialize <root>/search/<slug>/ ledger and shared research-wiki/
  arxiv      Search arXiv Atom API, deduplicate into papers.tsv, cache abstracts
  openalex   Search OpenAlex Works API (supports Top-10 conference filtering)
  citations  Chase forward citations / backward references via Semantic Scholar / OpenAlex
  verify     Anti-hallucination hard verification for WebSearch / Codex candidates
  fetch-pdf  Download public PDFs, verify %PDF- header, run pdftotext & -layout
  mark-read  Record lines_read & refs_lines, compute coverage (>=95% -> full)
  audit      Deterministically audit papers.tsv, coverage, and [key:Lstart-end] citations
"""
import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PAPERS_COLS = [
    "arxiv_id",
    "date",
    "title",
    "last_author",
    "sources",
    "screen",
    "read_level",
    "txt_lines",
    "lines_read",
    "refs_lines",
    "coverage",
    "venue",
    "url",
]
SEARCH_LOG_COLS = ["timestamp", "source", "query", "window", "hits", "new_added", "notes"]
FULLTEXT_REQ_COLS = ["key", "title", "why", "tried", "link", "status", "requested", "tier", "blocks"]
HOOKS_COLS = ["hook_id", "source_key", "target_issue", "priority", "query", "yield", "hits_added"]

USER_AGENT = "LiteratureSearchSkill/1.0 (Academic Research Workflow; mailto:research@localhost)"
ARXIV_ID_RE = re.compile(r"(?:arxiv[:/\s]*)?(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)

TOP10_VENUES = {
    "ICML": ("ICML", "International Conference on Machine Learning"),
    "ICLR": ("ICLR", "International Conference on Learning Representations"),
    "NEURIPS": ("NeurIPS", "Neural Information Processing Systems", "Advances in Neural Information Processing Systems"),
    "ACL": ("ACL", "Annual Meeting of the Association for Computational Linguistics"),
    "NAACL": ("NAACL", "North American Chapter of the Association for Computational Linguistics"),
    "EMNLP": ("EMNLP", "Empirical Methods in Natural Language Processing"),
    "ICCV": ("ICCV", "International Conference on Computer Vision"),
    "CVPR": ("CVPR", "Computer Vision and Pattern Recognition"),
    "AAAI": ("AAAI", "AAAI Conference on Artificial Intelligence"),
    "IJCAI": ("IJCAI", "International Joint Conference on Artificial Intelligence"),
}

OFFICIAL_VENUE_HOSTS = (
    "arxiv.org",
    "openreview.net",
    "aclanthology.org",
    "proceedings.mlr.press",
    "openaccess.thecvf.com",
    "proceedings.neurips.cc",
    "papers.nips.cc",
    "ojs.aaai.org",
    "ijcai.org",
    "dl.acm.org",
    "ieeexplore.ieee.org",
)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def date_window(months: int, since: str = None, until: str = None):
    today = dt.date.today()
    end = dt.date.fromisoformat(until) if until else today
    if since:
        start = dt.date.fromisoformat(since)
    else:
        start = end - dt.timedelta(days=int(round(months * 30.5)))
    return start, end


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\t", " ")).strip()


def norm_tokens(title: str) -> set:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (title or "").lower())
    return {t for t in cleaned.split() if len(t) > 1}


def title_similarity(a: str, b: str) -> float:
    ta, tb = norm_tokens(a), norm_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    jaccard = inter / union
    containment = inter / min(len(ta), len(tb))
    return max(jaccard, containment * 0.9)


def normalize_arxiv_id(raw: str):
    if not raw:
        return None
    m = ARXIV_ID_RE.search(raw.strip())
    return m.group(1) if m else None


def make_ext_key(venue: str, year: str, first_author: str, title: str) -> str:
    v = re.sub(r"[^a-z0-9]", "", (venue or "ext").lower().split()[0])[:10] or "ext"
    y = re.sub(r"[^0-9]", "", str(year or ""))[:4] or "0000"
    author_last = re.sub(r"[^a-z]", "", (first_author or "anon").split()[-1].lower())[:12] or "anon"
    stopwords = {"a", "an", "the", "on", "for", "of", "in", "to", "with", "via", "towards", "from", "by", "and"}
    words = [w for w in re.sub(r"[^a-z0-9\s]", " ", (title or "").lower()).split() if w not in stopwords and len(w) > 2]
    word = (words[0] if words else "paper")[:14]
    return f"ext-{v}{y}-{author_last}-{word}"


def resolve_wiki(root: Path, explicit: str = None, create: bool = False) -> Path:
    if explicit:
        wiki = Path(explicit).expanduser().resolve()
    else:
        wiki = None
        for name in ("research-wiki", "research_wiki"):
            cand = root / name
            if cand.exists():
                wiki = cand
                break
        if wiki is None:
            wiki = root / "research-wiki"
    if create:
        for sub in ("papers", "pdf", "txt", "inbox"):
            (wiki / sub).mkdir(parents=True, exist_ok=True)
    return wiki


def resolve_wiki_from_sd(sd: Path, explicit: str = None) -> Path:
    if explicit:
        return resolve_wiki(sd.parent.parent, explicit, create=True)
    marker = sd / ".wiki_path"
    if marker.is_file():
        p = Path(marker.read_text(encoding="utf-8").strip())
        if p.exists():
            return resolve_wiki(p.parent, str(p), create=True)
    root = sd.resolve().parent.parent
    return resolve_wiki(root, None, create=True)


def ensure_tsv(path: Path, cols: list):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(cols)


def load_papers(sd: Path) -> dict:
    path = sd / "papers.tsv"
    ensure_tsv(path, PAPERS_COLS)
    rows = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (row.get("arxiv_id") or "").strip()
            if key:
                rows[key] = {c: (row.get(c) or "").strip() for c in PAPERS_COLS}
    return rows


def save_papers(sd: Path, rows: dict):
    path = sd / "papers.tsv"
    ordered = sorted(rows.values(), key=lambda r: (r.get("date") or "", r.get("arxiv_id") or ""), reverse=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAPERS_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in ordered:
            writer.writerow({c: clean_ws(str(r.get(c, ""))) for c in PAPERS_COLS})


def append_tsv(path: Path, cols: list, row_dict: dict):
    ensure_tsv(path, cols)
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        writer.writerow({c: clean_ws(str(row_dict.get(c, ""))) for c in cols})


def find_sibling_full_read(root: Path, key: str, wiki: Path):
    """Inherit full-read metadata if another search/<slug>/papers.tsv already read this key."""
    txt_file = wiki / "txt" / f"{key}.txt"
    if not txt_file.is_file() or txt_file.stat().st_size < 5000:
        return None
    search_root = root / "search"
    if not search_root.is_dir():
        return None
    for tsv in search_root.glob("*/papers.tsv"):
        try:
            with tsv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    if row.get("arxiv_id") == key and row.get("read_level") == "full":
                        return row
        except OSError:
            continue
    return None


def upsert_paper(sd: Path, rows: dict, entry: dict, wiki: Path) -> bool:
    """Insert or merge a paper into rows and write abstracts/<key>.md. Returns True if newly added."""
    key = entry["arxiv_id"]
    is_new = key not in rows
    root = sd.resolve().parent.parent

    if is_new:
        record = {
            "arxiv_id": key,
            "date": entry.get("date", ""),
            "title": clean_ws(entry.get("title", "")),
            "last_author": clean_ws(entry.get("last_author", "")),
            "sources": entry.get("source", ""),
            "screen": entry.get("screen", "unscreened"),
            "read_level": "abstract",
            "txt_lines": "",
            "lines_read": "",
            "refs_lines": "",
            "coverage": "",
            "venue": clean_ws(entry.get("venue", "")),
            "url": clean_ws(entry.get("url", "")),
        }
        inherited = find_sibling_full_read(root, key, wiki)
        if inherited:
            for col in ("read_level", "txt_lines", "lines_read", "refs_lines", "coverage"):
                record[col] = inherited.get(col, record[col])
        elif (wiki / "txt" / f"{key}.txt").is_file() and (wiki / "txt" / f"{key}.txt").stat().st_size >= 5000:
            n_lines = sum(1 for _ in (wiki / "txt" / f"{key}.txt").open("r", encoding="utf-8", errors="replace"))
            record["read_level"] = "unread-downloaded"
            record["txt_lines"] = str(n_lines)
        rows[key] = record
    else:
        rec = rows[key]
        srcs = [s for s in rec["sources"].split(",") if s]
        new_src = entry.get("source", "")
        if new_src and new_src not in srcs:
            srcs.append(new_src)
            rec["sources"] = ",".join(srcs)
        if not rec["venue"] and entry.get("venue"):
            rec["venue"] = clean_ws(entry["venue"])
        if not rec["url"] and entry.get("url"):
            rec["url"] = clean_ws(entry["url"])
        if not rec["date"] and entry.get("date"):
            rec["date"] = entry["date"]
        if not rec["last_author"] and entry.get("last_author"):
            rec["last_author"] = clean_ws(entry["last_author"])

    abs_dir = sd / "abstracts"
    abs_dir.mkdir(parents=True, exist_ok=True)
    abs_file = abs_dir / f"{key}.md"
    abstract_text = clean_ws(entry.get("abstract", ""))
    if not abs_file.exists() or (abstract_text and len(abstract_text) > 80):
        authors_str = ", ".join(entry.get("authors", [])) or rows[key]["last_author"]
        content = (
            f"# {rows[key]['title']}\n\n"
            f"- **Key**: `{key}`\n"
            f"- **Date**: {rows[key]['date']}\n"
            f"- **Authors**: {authors_str}\n"
            f"- **Venue**: {rows[key]['venue'] or 'arXiv / Preprint'}\n"
            f"- **URL**: {rows[key]['url']}\n"
            f"- **Sources**: {rows[key]['sources']}\n\n"
            f"## Abstract\n\n"
            f"{abstract_text or '(No abstract returned by source)'}\n"
        )
        abs_file.write_text(content, encoding="utf-8")
    return is_new


def http_get(url: str, timeout: int = 45, accept: str = "*/*") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def reconstruct_openalex_abstract(inv: dict) -> str:
    if not inv or not isinstance(inv, dict):
        return ""
    pos_to_word = {}
    for word, positions in inv.items():
        for p in positions:
            pos_to_word[p] = word
    if not pos_to_word:
        return ""
    return " ".join(pos_to_word[i] for i in sorted(pos_to_word))


def cmd_init(args):
    root = Path(args.root).expanduser().resolve()
    sd = root / "search" / args.slug
    wiki = resolve_wiki(root, args.wiki, create=True)
    for sub in ("abstracts", "screening", "cosearch", "notes"):
        (sd / sub).mkdir(parents=True, exist_ok=True)
    ensure_tsv(sd / "papers.tsv", PAPERS_COLS)
    ensure_tsv(sd / "search_log.tsv", SEARCH_LOG_COLS)
    ensure_tsv(sd / "fulltext_requests.tsv", FULLTEXT_REQ_COLS)
    ensure_tsv(sd / "hooks.tsv", HOOKS_COLS)
    (sd / ".wiki_path").write_text(str(wiki) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "ok",
                "root": str(root),
                "sd": str(sd),
                "wiki": str(wiki),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_arxiv(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    start_date, end_date = date_window(args.months, args.since, args.until)

    q = args.query.strip()
    if args.categories:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
        if cats:
            cat_expr = " OR ".join(f"cat:{c}" for c in cats)
            q = f"({q}) AND ({cat_expr})"

    rows = load_papers(sd)
    page_size = min(100, args.max_results)
    offset = 0
    total_hits = 0
    new_added = 0
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    while offset < args.max_results:
        params = urllib.parse.urlencode(
            {
                "search_query": q,
                "start": offset,
                "max_results": min(page_size, args.max_results - offset),
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"https://export.arxiv.org/api/query?{params}"
        if offset > 0:
            time.sleep(3.1)
        try:
            raw = http_get(url, timeout=60, accept="application/atom+xml")
        except urllib.error.URLError as exc:
            append_tsv(
                sd / "search_log.tsv",
                SEARCH_LOG_COLS,
                {
                    "timestamp": now_iso(),
                    "source": "arxiv",
                    "query": q,
                    "window": f"{start_date}..{end_date}",
                    "hits": total_hits,
                    "new_added": new_added,
                    "notes": f"ERROR: {exc}",
                },
            )
            print(json.dumps({"status": "error", "error": str(exc), "hits": total_hits, "new_added": new_added}))
            sys.exit(1)

        feed = ET.fromstring(raw)
        entries = feed.findall("atom:entry", ns)
        if not entries:
            break

        older_streak = 0
        for entry in entries:
            id_text = entry.findtext("atom:id", default="", namespaces=ns)
            aid = normalize_arxiv_id(id_text)
            if not aid:
                continue
            pub_raw = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            try:
                pub_date = dt.date.fromisoformat(pub_raw)
            except ValueError:
                continue
            if pub_date > end_date:
                continue
            if pub_date < start_date:
                older_streak += 1
                continue
            older_streak = 0
            total_hits += 1
            title = clean_ws(entry.findtext("atom:title", default="", namespaces=ns))
            summary = clean_ws(entry.findtext("atom:summary", default="", namespaces=ns))
            authors = [
                clean_ws(a.findtext("atom:name", default="", namespaces=ns))
                for a in entry.findall("atom:author", ns)
            ]
            comment = clean_ws(entry.findtext("arxiv:comment", default="", namespaces=ns))
            journal_ref = clean_ws(entry.findtext("arxiv:journal_ref", default="", namespaces=ns))
            venue = journal_ref or ""
            if not venue and comment:
                for v_key, aliases in TOP10_VENUES.items():
                    if re.search(rf"\b{re.escape(aliases[0])}\b", comment, re.IGNORECASE):
                        venue = f"{aliases[0]} (arXiv comment)"
                        break
            added = upsert_paper(
                sd,
                rows,
                {
                    "arxiv_id": aid,
                    "date": pub_raw,
                    "title": title,
                    "authors": authors,
                    "last_author": authors[-1] if authors else "",
                    "source": "arxiv",
                    "venue": venue,
                    "url": f"https://arxiv.org/abs/{aid}",
                    "abstract": summary,
                },
                wiki,
            )
            if added:
                new_added += 1

        if len(entries) < page_size or older_streak >= min(25, len(entries)):
            break
        offset += len(entries)

    save_papers(sd, rows)
    append_tsv(
        sd / "search_log.tsv",
        SEARCH_LOG_COLS,
        {
            "timestamp": now_iso(),
            "source": "arxiv",
            "query": q,
            "window": f"{start_date}..{end_date}",
            "hits": total_hits,
            "new_added": new_added,
            "notes": "ok",
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "source": "arxiv",
                "query": q,
                "window": f"{start_date}..{end_date}",
                "hits_in_window": total_hits,
                "new_added": new_added,
                "total_ledger": len(rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def match_venue_label(source_name: str, requested_venues: list) -> str:
    if not source_name:
        return ""
    low = source_name.lower()
    if "workshop" in low:
        return ""
    for code in requested_venues:
        aliases = TOP10_VENUES.get(code.upper())
        if not aliases:
            if code.lower() in low:
                return code
            continue
        for alias in aliases:
            if len(alias) <= 6:
                if re.search(rf"\b{re.escape(alias)}\b", source_name, re.IGNORECASE):
                    return aliases[0]
            elif alias.lower() in low:
                return aliases[0]
    return ""


def extract_openalex_item(work: dict, requested_venues: list, source_tag: str):
    title = clean_ws(work.get("title") or work.get("display_name") or "")
    if not title:
        return None
    pub_date = (work.get("publication_date") or "")[:10]
    pub_year = str(work.get("publication_year") or pub_date[:4] or "")

    # Identify venue name across primary_location and locations
    venue_display = ""
    oa_pdf = ""
    landing_url = ""
    arxiv_id = None

    doi = work.get("doi") or ""
    if "10.48550/arxiv." in doi.lower():
        arxiv_id = normalize_arxiv_id(doi)

    locations = [work.get("primary_location") or {}] + (work.get("locations") or [])
    if work.get("best_oa_location"):
        locations.insert(0, work["best_oa_location"])

    for loc in locations:
        if not isinstance(loc, dict):
            continue
        pdf_u = loc.get("pdf_url") or ""
        land_u = loc.get("landing_page_url") or ""
        if not oa_pdf and pdf_u:
            oa_pdf = pdf_u
        if not landing_url and land_u:
            landing_url = land_u
        for u in (pdf_u, land_u):
            if "arxiv.org" in u and not arxiv_id:
                arxiv_id = normalize_arxiv_id(u)
        src = loc.get("source") or {}
        sname = src.get("display_name") or ""
        if requested_venues:
            matched = match_venue_label(sname, requested_venues)
            if matched and not venue_display:
                venue_display = f"{matched} {pub_year}".strip()
        elif sname and "arxiv" not in sname.lower() and not venue_display:
            venue_display = sname

    if requested_venues and not venue_display:
        return None

    authors = []
    for auth in work.get("authorships") or []:
        name = ((auth.get("author") or {}).get("display_name") or "").strip()
        if name:
            authors.append(name)

    first_author = authors[0] if authors else "anon"
    key = arxiv_id or make_ext_key(venue_display or "oa", pub_year, first_author, title)
    best_url = oa_pdf or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (landing_url or doi))
    abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))

    return {
        "arxiv_id": key,
        "date": pub_date or f"{pub_year}-01-01",
        "title": title,
        "authors": authors,
        "last_author": authors[-1] if authors else "",
        "source": source_tag,
        "venue": venue_display,
        "url": best_url,
        "abstract": abstract,
    }


def cmd_openalex(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    start_date, end_date = date_window(args.months, args.since, args.until)

    requested_venues = []
    if args.venues and args.venues.lower() != "off":
        if args.venues.lower() == "all":
            requested_venues = list(TOP10_VENUES.keys())
        else:
            requested_venues = [v.strip() for v in args.venues.split(",") if v.strip()]

    rows = load_papers(sd)
    per_page = 100
    max_pages = max(1, (args.max_results + per_page - 1) // per_page)
    if requested_venues:
        # Scan deeper when post-filtering specific top conferences
        max_pages = max(max_pages, 5)

    hits = 0
    new_added = 0
    filt = f"from_publication_date:{start_date.isoformat()},to_publication_date:{end_date.isoformat()}"

    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode(
            {
                "search": args.query,
                "filter": filt,
                "per-page": per_page,
                "page": page,
            }
        )
        url = f"https://api.openalex.org/works?{params}"
        if page > 1:
            time.sleep(1.0)
        try:
            data = json.loads(http_get(url, timeout=60, accept="application/json").decode("utf-8"))
        except Exception as exc:
            append_tsv(
                sd / "search_log.tsv",
                SEARCH_LOG_COLS,
                {
                    "timestamp": now_iso(),
                    "source": "openalex",
                    "query": f"{args.query} [venues={args.venues}]",
                    "window": f"{start_date}..{end_date}",
                    "hits": hits,
                    "new_added": new_added,
                    "notes": f"ERROR: {exc}",
                },
            )
            print(json.dumps({"status": "error", "error": str(exc), "hits": hits, "new_added": new_added}))
            sys.exit(1)

        results = data.get("results") or []
        if not results:
            break

        for work in results:
            item = extract_openalex_item(work, requested_venues, "venue" if requested_venues else "openalex")
            if not item:
                continue
            hits += 1
            if upsert_paper(sd, rows, item, wiki):
                new_added += 1
            if hits >= args.max_results:
                break
        if hits >= args.max_results or len(results) < per_page:
            break

    save_papers(sd, rows)
    append_tsv(
        sd / "search_log.tsv",
        SEARCH_LOG_COLS,
        {
            "timestamp": now_iso(),
            "source": "venue-openalex" if requested_venues else "openalex",
            "query": f"{args.query} [venues={args.venues}]",
            "window": f"{start_date}..{end_date}",
            "hits": hits,
            "new_added": new_added,
            "notes": "ok",
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "source": "venue-openalex" if requested_venues else "openalex",
                "venues": requested_venues or "any",
                "window": f"{start_date}..{end_date}",
                "hits_matched": hits,
                "new_added": new_added,
                "total_ledger": len(rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_citations(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    start_date, end_date = date_window(args.months, args.since, args.until)
    rows = load_papers(sd)

    directions = ["citations", "references"] if args.direction == "both" else [args.direction]
    paper_id = args.paper_id.strip()
    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", paper_id):
        paper_id = f"ARXIV:{normalize_arxiv_id(paper_id)}"

    total_hits = 0
    new_added = 0
    notes_list = []

    for direction in directions:
        fields = "title,year,publicationDate,authors,externalIds,venue,openAccessPdf,abstract,url"
        s2_url = (
            f"https://api.semanticscholar.org/graph/v1/paper/{urllib.parse.quote(paper_id)}"
            f"/{direction}?fields={fields}&limit={min(500, args.max_results)}"
        )
        items_parsed = []
        try:
            payload = json.loads(http_get(s2_url, timeout=45, accept="application/json").decode("utf-8"))
            key_field = "citingPaper" if direction == "citations" else "citedPaper"
            for edge in payload.get("data") or []:
                p = edge.get(key_field) or {}
                title = clean_ws(p.get("title") or "")
                if not title:
                    continue
                pub_date = (p.get("publicationDate") or "")[:10]
                year = str(p.get("year") or pub_date[:4] or "")
                if direction == "citations" and pub_date:
                    try:
                        d_obj = dt.date.fromisoformat(pub_date)
                        if d_obj < start_date or d_obj > end_date:
                            continue
                    except ValueError:
                        pass
                elif direction == "citations" and year.isdigit() and int(year) < start_date.year:
                    continue
                ext_ids = p.get("externalIds") or {}
                aid = normalize_arxiv_id(ext_ids.get("ArXiv") or "")
                authors = [a.get("name", "").strip() for a in (p.get("authors") or []) if a.get("name")]
                venue = clean_ws(p.get("venue") or "")
                oa_url = ((p.get("openAccessPdf") or {}).get("url") or "").strip()
                url_val = oa_url or (f"https://arxiv.org/abs/{aid}" if aid else (p.get("url") or ""))
                key = aid or make_ext_key(venue or "s2", year, authors[0] if authors else "anon", title)
                items_parsed.append(
                    {
                        "arxiv_id": key,
                        "date": pub_date or (f"{year}-01-01" if year else ""),
                        "title": title,
                        "authors": authors,
                        "last_author": authors[-1] if authors else "",
                        "source": f"s2-{direction}",
                        "venue": venue,
                        "url": url_val,
                        "abstract": clean_ws(p.get("abstract") or ""),
                    }
                )
            notes_list.append(f"{direction}:s2-ok")
        except Exception as exc:
            notes_list.append(f"{direction}:s2-err({exc})")
            # Fallback to OpenAlex cites: for forward citations of arXiv papers
            aid_seed = normalize_arxiv_id(paper_id)
            if direction == "citations" and aid_seed:
                try:
                    seed_url = f"https://api.openalex.org/works/https://doi.org/10.48550/arXiv.{aid_seed}"
                    seed_obj = json.loads(http_get(seed_url, timeout=30, accept="application/json").decode("utf-8"))
                    oa_id = (seed_obj.get("id") or "").rsplit("/", 1)[-1]
                    if oa_id:
                        cites_url = (
                            f"https://api.openalex.org/works?filter=cites:{oa_id},"
                            f"from_publication_date:{start_date.isoformat()}&per-page=100"
                        )
                        cdata = json.loads(http_get(cites_url, timeout=45, accept="application/json").decode("utf-8"))
                        for w in cdata.get("results") or []:
                            it = extract_openalex_item(w, [], "oa-citations")
                            if it:
                                items_parsed.append(it)
                        notes_list.append("oa-fallback-ok")
                except Exception as oa_exc:
                    notes_list.append(f"oa-fallback-err({oa_exc})")

        for item in items_parsed[: args.max_results]:
            total_hits += 1
            if upsert_paper(sd, rows, item, wiki):
                new_added += 1

    save_papers(sd, rows)
    append_tsv(
        sd / "search_log.tsv",
        SEARCH_LOG_COLS,
        {
            "timestamp": now_iso(),
            "source": "citations",
            "query": f"{paper_id} ({args.direction})",
            "window": f"{start_date}..{end_date}",
            "hits": total_hits,
            "new_added": new_added,
            "notes": "; ".join(notes_list),
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "seed": paper_id,
                "direction": args.direction,
                "hits": total_hits,
                "new_added": new_added,
                "notes": notes_list,
                "total_ledger": len(rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_verify(args):
    """Anti-hallucination verifier for WebSearch / Codex co-search candidates."""
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    rows = load_papers(sd)

    aid = normalize_arxiv_id(args.arxiv_id or "")
    expected_title = clean_ws(args.expected_title or args.title or "")
    verified = False
    reason = ""
    entry = None

    if aid:
        # 1. Verify against arXiv Atom API id_list
        try:
            raw = http_get(f"https://export.arxiv.org/api/query?id_list={aid}", timeout=30)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            feed = ET.fromstring(raw)
            el = feed.find("atom:entry", ns)
            official_title = clean_ws(el.findtext("atom:title", default="", namespaces=ns)) if el is not None else ""
            if official_title and official_title.lower() != "error":
                sim = title_similarity(official_title, expected_title) if expected_title else 1.0
                if sim >= 0.55:
                    pub_raw = (el.findtext("atom:published", default="", namespaces=ns) or "")[:10]
                    summary = clean_ws(el.findtext("atom:summary", default="", namespaces=ns))
                    authors = [
                        clean_ws(a.findtext("atom:name", default="", namespaces=ns))
                        for a in el.findall("atom:author", ns)
                    ]
                    verified = True
                    reason = f"Verified via arXiv API (title_similarity={sim:.2f})"
                    entry = {
                        "arxiv_id": aid,
                        "date": pub_raw,
                        "title": official_title,
                        "authors": authors,
                        "last_author": authors[-1] if authors else "",
                        "source": args.source,
                        "venue": args.venue or "",
                        "url": f"https://arxiv.org/abs/{aid}",
                        "abstract": summary,
                    }
                else:
                    reason = f"REJECTED: arXiv {aid} title mismatch ('{official_title}' vs '{expected_title}', sim={sim:.2f})"
            else:
                reason = f"REJECTED: arXiv ID {aid} does not exist"
        except Exception as exc:
            reason = f"arXiv verify error: {exc}"

    if not verified and expected_title:
        # 2. Try OpenAlex title lookup
        try:
            q_enc = urllib.parse.urlencode({"search": expected_title, "per-page": 5})
            data = json.loads(http_get(f"https://api.openalex.org/works?{q_enc}", timeout=30).decode("utf-8"))
            for w in data.get("results") or []:
                cand_title = clean_ws(w.get("title") or w.get("display_name") or "")
                sim = title_similarity(cand_title, expected_title)
                if sim >= 0.78:
                    item = extract_openalex_item(w, [], args.source)
                    if item:
                        if args.venue and not item["venue"]:
                            item["venue"] = args.venue
                        if args.url and not item["url"]:
                            item["url"] = args.url
                        verified = True
                        entry = item
                        reason = f"Verified via OpenAlex (title_similarity={sim:.2f})"
                        break
            if not verified and not reason:
                reason = "Not found in OpenAlex with matching title"
        except Exception as exc:
            reason = f"OpenAlex verify error: {exc}"

    if not verified and expected_title and args.url:
        # 3. Official conference proceedings page fallback for newly released venues not yet in OpenAlex
        host = (urllib.parse.urlparse(args.url).hostname or "").lower()
        if any(host == h or host.endswith("." + h) for h in OFFICIAL_VENUE_HOSTS):
            try:
                page_html = html.unescape(http_get(args.url, timeout=30).decode("utf-8", errors="replace"))
                if expected_title.lower()[:40] in clean_ws(page_html).lower():
                    year_m = re.search(r"202[0-9]", args.venue or args.url)
                    yr = year_m.group(0) if year_m else str(dt.date.today().year)
                    key = make_ext_key(args.venue or host.split(".")[0], yr, "verified", expected_title)
                    verified = True
                    reason = f"Verified directly on official proceedings host ({host})"
                    entry = {
                        "arxiv_id": key,
                        "date": f"{yr}-01-01",
                        "title": expected_title,
                        "authors": [],
                        "last_author": "",
                        "source": args.source,
                        "venue": args.venue or host,
                        "url": args.url,
                        "abstract": "",
                    }
            except Exception as exc:
                reason = f"Official URL check failed ({host}): {exc}"

    added = False
    if verified and entry and not args.dry_run:
        added = upsert_paper(sd, rows, entry, wiki)
        save_papers(sd, rows)

    print(
        json.dumps(
            {
                "verified": verified,
                "added_to_ledger": added,
                "key": entry["arxiv_id"] if entry else None,
                "official_title": entry["title"] if entry else None,
                "reason": reason,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not verified:
        sys.exit(2)


def record_fulltext_request(sd: Path, key: str, title: str, why: str, tried: str, link: str, tier: str = "blocking"):
    path = sd / "fulltext_requests.tsv"
    ensure_tsv(path, FULLTEXT_REQ_COLS)
    existing = []
    found = False
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("key") == key:
                row["tried"] = tried
                row["link"] = link or row.get("link", "")
                found = True
            existing.append(row)
    if not found:
        existing.append(
            {
                "key": key,
                "title": title,
                "why": why,
                "tried": tried,
                "link": link,
                "status": "waiting",
                "requested": now_iso()[:10],
                "tier": tier,
                "blocks": "fulltext-reading",
            }
        )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FULLTEXT_REQ_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in existing:
            writer.writerow({c: clean_ws(str(r.get(c, ""))) for c in FULLTEXT_REQ_COLS})


def extract_pdf_to_txt(pdf_path: Path, txt_path: Path, layout_path: Path):
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext binary not found on PATH (install poppler)")
    subprocess.run(["pdftotext", str(pdf_path), str(txt_path)], check=True)
    subprocess.run(["pdftotext", "-layout", str(pdf_path), str(layout_path)], check=True)
    if not txt_path.is_file() or txt_path.stat().st_size < 5000:
        size = txt_path.stat().st_size if txt_path.exists() else 0
        for p in (txt_path, layout_path):
            if p.exists():
                p.unlink()
        raise RuntimeError(f"Extracted text too small ({size} bytes < 5000 bytes; likely scanned/incomplete PDF)")
    return sum(1 for _ in txt_path.open("r", encoding="utf-8", errors="replace"))


def cmd_fetch_pdf(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    rows = load_papers(sd)

    if args.all_relevant:
        keys = [k for k, r in rows.items() if r.get("screen") == "relevant"]
    else:
        keys = [k.strip() for k in (args.keys or "").split(",") if k.strip()]

    results = []
    for idx, key in enumerate(keys):
        rec = rows.get(key)
        title = rec["title"] if rec else key
        txt_path = wiki / "txt" / f"{key}.txt"
        layout_path = wiki / "txt" / f"{key}.layout.txt"
        pdf_path = wiki / "pdf" / f"{key}.pdf"
        inbox_pdf = wiki / "inbox" / f"{key}.pdf"

        # 1. Reuse existing txt if >= 5000 bytes
        if txt_path.is_file() and txt_path.stat().st_size >= 5000:
            n_lines = sum(1 for _ in txt_path.open("r", encoding="utf-8", errors="replace"))
            if rec:
                rec["txt_lines"] = str(n_lines)
                if rec["read_level"] in ("", "abstract", "none"):
                    rec["read_level"] = "unread-downloaded"
            results.append({"key": key, "status": "cached_txt", "txt_lines": n_lines, "txt": str(txt_path)})
            continue

        # 2. Check inbox or existing pdf
        if inbox_pdf.is_file() and not pdf_path.is_file():
            shutil.copy2(inbox_pdf, pdf_path)

        if pdf_path.is_file():
            head = pdf_path.read_bytes()[:5]
            if head == b"%PDF-":
                try:
                    n_lines = extract_pdf_to_txt(pdf_path, txt_path, layout_path)
                    if rec:
                        rec["txt_lines"] = str(n_lines)
                        if rec["read_level"] in ("", "abstract", "none"):
                            rec["read_level"] = "unread-downloaded"
                    results.append({"key": key, "status": "extracted_local_pdf", "txt_lines": n_lines, "txt": str(txt_path)})
                    continue
                except Exception as exc:
                    pdf_path.unlink(missing_ok=True)

        # 3. Determine download candidate URLs
        cand_urls = []
        if args.url and len(keys) == 1:
            cand_urls.append(args.url)
        aid = normalize_arxiv_id(key)
        if aid and aid == key:
            cand_urls.append(f"https://arxiv.org/pdf/{aid}.pdf")
        if rec and rec.get("url"):
            u = rec["url"]
            if "arxiv.org/abs/" in u:
                cand_urls.append(u.replace("/abs/", "/pdf/") + ".pdf")
            elif u.lower().endswith(".pdf") or "pdf" in u.lower():
                cand_urls.append(u)
            elif "aclanthology.org/" in u and not u.endswith(".pdf"):
                cand_urls.append(u.rstrip("/") + ".pdf")

        if idx > 0 and cand_urls:
            time.sleep(2.5)

        downloaded = False
        tried_notes = []
        for u in dict.fromkeys(cand_urls):
            tmp_pdf = pdf_path.with_suffix(".pdf.part")
            try:
                data = http_get(u, timeout=180, accept="application/pdf,*/*")
                if not data.startswith(b"%PDF-"):
                    tried_notes.append(f"{u} -> non-PDF header (possible paywall/CAPTCHA gate, stopped)")
                    continue
                tmp_pdf.write_bytes(data)
                tmp_pdf.replace(pdf_path)
                n_lines = extract_pdf_to_txt(pdf_path, txt_path, layout_path)
                if rec:
                    rec["txt_lines"] = str(n_lines)
                    if rec["read_level"] in ("", "abstract", "none"):
                        rec["read_level"] = "unread-downloaded"
                results.append({"key": key, "status": "downloaded", "url": u, "txt_lines": n_lines, "txt": str(txt_path)})
                downloaded = True
                break
            except Exception as exc:
                tmp_pdf.unlink(missing_ok=True)
                tried_notes.append(f"{u} -> {exc}")

        if not downloaded:
            link = (rec.get("url") if rec else "") or (cand_urls[0] if cand_urls else "")
            why = "Core relevant paper requires full-text reading"
            tried_str = "; ".join(tried_notes) if tried_notes else "no direct public PDF link"
            record_fulltext_request(sd, key, title, why, tried_str, link, tier=args.tier)
            results.append({"key": key, "status": "missing_logged", "reason": tried_str})

    save_papers(sd, rows)
    print(json.dumps({"status": "ok", "results": results}, ensure_ascii=False, indent=2))


def parse_ranges(spec: str, max_line: int = None) -> set:
    covered = set()
    spec = (spec or "").strip()
    if not spec or spec.lower() == "none":
        return covered
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_str, b_str = part.split("-", 1)
            a, b = int(a_str), int(b_str)
        else:
            a = b = int(part)
        if a < 1 or b < a:
            raise ValueError(f"Invalid line range '{part}'")
        if max_line is not None and b > max_line:
            raise ValueError(f"Line range '{part}' exceeds txt_lines ({max_line})")
        covered.update(range(a, b + 1))
    return covered


def cmd_mark_read(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    rows = load_papers(sd)
    key = args.key.strip()
    if key not in rows:
        print(json.dumps({"status": "error", "error": f"Key '{key}' not in papers.tsv"}))
        sys.exit(1)

    txt_path = wiki / "txt" / f"{key}.txt"
    if not txt_path.is_file() or txt_path.stat().st_size < 5000:
        print(json.dumps({"status": "error", "error": f"Missing valid fulltext {txt_path}"}))
        sys.exit(1)

    total_lines = sum(1 for _ in txt_path.open("r", encoding="utf-8", errors="replace"))
    read_set = parse_ranges(args.lines_read, total_lines)
    refs_set = parse_ranges(args.refs_lines, total_lines)
    cov = len(read_set | refs_set) / total_lines if total_lines else 0.0
    level = "full" if cov >= 0.95 else "partial"

    rec = rows[key]
    rec["txt_lines"] = str(total_lines)
    rec["lines_read"] = args.lines_read.strip()
    rec["refs_lines"] = (args.refs_lines or "").strip()
    rec["coverage"] = f"{cov:.4f}"
    rec["read_level"] = level
    save_papers(sd, rows)

    print(
        json.dumps(
            {
                "status": "ok",
                "key": key,
                "txt_lines": total_lines,
                "coverage": round(cov, 4),
                "read_level": level,
                "meets_95pct_gate": cov >= 0.95,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if cov < 0.95:
        sys.exit(2)


def cmd_audit(args):
    sd = Path(args.sd).expanduser().resolve()
    wiki = resolve_wiki_from_sd(sd, args.wiki)
    errors = []
    warnings = []

    papers_path = sd / "papers.tsv"
    if not papers_path.is_file():
        print(json.dumps({"status": "fail", "errors": [f"Missing {papers_path}"]}))
        sys.exit(1)

    rows = {}
    with papers_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != PAPERS_COLS:
            errors.append(f"papers.tsv columns mismatch: got {reader.fieldnames}, expected {PAPERS_COLS}")
        for idx, row in enumerate(reader, start=2):
            key = (row.get("arxiv_id") or "").strip()
            if not key:
                errors.append(f"papers.tsv line {idx}: empty arxiv_id")
                continue
            if key in rows:
                errors.append(f"papers.tsv line {idx}: duplicate key '{key}'")
            rows[key] = row

    full_keys = set()
    non_full_keys = set()
    read_ranges_by_key = {}

    for key, row in rows.items():
        rl = (row.get("read_level") or "").strip()
        if rl == "full":
            full_keys.add(key)
            txt_path = wiki / "txt" / f"{key}.txt"
            if not txt_path.is_file() or txt_path.stat().st_size < 5000:
                errors.append(f"[{key}] marked read_level=full but {txt_path} missing or <5000 bytes")
                continue
            actual_lines = sum(1 for _ in txt_path.open("r", encoding="utf-8", errors="replace"))
            try:
                r_set = parse_ranges(row.get("lines_read", ""), actual_lines)
                ref_set = parse_ranges(row.get("refs_lines", ""), actual_lines)
                cov = len(r_set | ref_set) / actual_lines if actual_lines else 0.0
                read_ranges_by_key[key] = (actual_lines, r_set)
                if cov < 0.95:
                    errors.append(f"[{key}] read_level=full but computed coverage={cov:.3f} < 0.95")
            except ValueError as exc:
                errors.append(f"[{key}] invalid line range in papers.tsv: {exc}")
            note_file = sd / "notes" / f"{key}.md"
            if not note_file.is_file():
                warnings.append(f"[{key}] marked read_level=full but missing note {note_file.name}")
        else:
            non_full_keys.add(key)

    # Check inline citations [key:Lstart-end] across notes/*.md and landscape.md
    cite_re = re.compile(r"\[([A-Za-z0-9._-]+):L(\d+)(?:[-–](\d+))?\]")
    md_targets = sorted((sd / "notes").glob("*.md")) if (sd / "notes").is_dir() else []
    landscape = sd / "landscape.md"
    if landscape.is_file():
        md_targets.append(landscape)

    citations_checked = 0
    for md in md_targets:
        lines = md.read_text(encoding="utf-8", errors="replace").splitlines()
        for lno, line in enumerate(lines, start=1):
            for m in cite_re.finditer(line):
                citations_checked += 1
                ckey, s_str, e_str = m.group(1), m.group(2), m.group(3) or m.group(2)
                start_l, end_l = int(s_str), int(e_str)
                if ckey not in rows:
                    errors.append(f"{md.name}:{lno} cites unknown key '{ckey}'")
                    continue
                if ckey not in full_keys:
                    errors.append(f"{md.name}:{lno} cites line numbers [{ckey}:L{start_l}-{end_l}] on non-full paper")
                    continue
                if ckey in read_ranges_by_key:
                    max_l, r_set = read_ranges_by_key[ckey]
                    if start_l < 1 or end_l < start_l or end_l > max_l:
                        errors.append(
                            f"{md.name}:{lno} citation [{ckey}:L{start_l}-{end_l}] out of bounds (txt_lines={max_l})"
                        )
                    elif not set(range(start_l, end_l + 1)).issubset(r_set):
                        warnings.append(
                            f"{md.name}:{lno} citation [{ckey}:L{start_l}-{end_l}] falls outside recorded lines_read"
                        )

    # Check non-full keys mentioned in landscape.md carry [ABSTRACT-ONLY] or [FULLTEXT-MISSING]
    if landscape.is_file():
        for lno, line in enumerate(landscape.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for nf_key in non_full_keys:
                if re.search(rf"(?<![A-Za-z0-9._-]){re.escape(nf_key)}(?![A-Za-z0-9._-])", line):
                    if "[ABSTRACT-ONLY]" not in line and "[FULLTEXT-MISSING]" not in line:
                        errors.append(
                            f"landscape.md:{lno} mentions non-full paper '{nf_key}' without [ABSTRACT-ONLY] or [FULLTEXT-MISSING]"
                        )

    screen_counts = {}
    for r in rows.values():
        sc = r.get("screen") or "unscreened"
        screen_counts[sc] = screen_counts.get(sc, 0) + 1

    report = {
        "status": "ok" if not errors else "fail",
        "total_papers": len(rows),
        "screen_counts": screen_counts,
        "full_read_papers": len(full_keys),
        "citations_checked": citations_checked,
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Literature Search helper CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize search/<slug>/ and research-wiki/")
    p_init.add_argument("--root", default=".", help="Project root directory")
    p_init.add_argument("--slug", required=True, help="Topic slug under search/<slug>/")
    p_init.add_argument("--wiki", default=None, help="Explicit research-wiki directory")
    p_init.set_defaults(func=cmd_init)

    p_arxiv = sub.add_parser("arxiv", help="Query arXiv Atom API and update papers.tsv")
    p_arxiv.add_argument("--sd", required=True, help="Search ledger directory <root>/search/<slug>")
    p_arxiv.add_argument("--query", required=True, help="arXiv API search_query expression")
    p_arxiv.add_argument("--categories", default="", help="Comma-separated arXiv categories, e.g. cs.CL,cs.LG")
    p_arxiv.add_argument("--months", type=int, default=12, help="Lookback window in months")
    p_arxiv.add_argument("--since", default=None, help="Explicit start date YYYY-MM-DD")
    p_arxiv.add_argument("--until", default=None, help="Explicit end date YYYY-MM-DD")
    p_arxiv.add_argument("--max-results", type=int, default=200)
    p_arxiv.add_argument("--wiki", default=None)
    p_arxiv.set_defaults(func=cmd_arxiv)

    p_oa = sub.add_parser("openalex", help="Query OpenAlex Works API (with optional Top-10 conference filter)")
    p_oa.add_argument("--sd", required=True)
    p_oa.add_argument("--query", required=True)
    p_oa.add_argument("--venues", default="all", help="'all' (10 top venues), comma list (ICLR,ACL), or 'off'")
    p_oa.add_argument("--months", type=int, default=12)
    p_oa.add_argument("--since", default=None)
    p_oa.add_argument("--until", default=None)
    p_oa.add_argument("--max-results", type=int, default=150)
    p_oa.add_argument("--wiki", default=None)
    p_oa.set_defaults(func=cmd_openalex)

    p_cit = sub.add_parser("citations", help="Fetch forward citations / backward references")
    p_cit.add_argument("--sd", required=True)
    p_cit.add_argument("--paper-id", required=True, help="e.g. ARXIV:2402.12345 or DOI:...")
    p_cit.add_argument("--direction", choices=("citations", "references", "both"), default="both")
    p_cit.add_argument("--months", type=int, default=24)
    p_cit.add_argument("--since", default=None)
    p_cit.add_argument("--until", default=None)
    p_cit.add_argument("--max-results", type=int, default=200)
    p_cit.add_argument("--wiki", default=None)
    p_cit.set_defaults(func=cmd_citations)

    p_ver = sub.add_parser("verify", help="Verify WebSearch / Codex candidate against arXiv / OpenAlex / official host")
    p_ver.add_argument("--sd", required=True)
    p_ver.add_argument("--arxiv-id", default="")
    p_ver.add_argument("--expected-title", default="")
    p_ver.add_argument("--title", default="")
    p_ver.add_argument("--venue", default="")
    p_ver.add_argument("--url", default="")
    p_ver.add_argument("--source", default="cosearch")
    p_ver.add_argument("--dry-run", action="store_true")
    p_ver.add_argument("--wiki", default=None)
    p_ver.set_defaults(func=cmd_verify)

    p_pdf = sub.add_parser("fetch-pdf", help="Download public PDFs and run pdftotext")
    p_pdf.add_argument("--sd", required=True)
    p_pdf.add_argument("--keys", default="", help="Comma-separated keys from papers.tsv")
    p_pdf.add_argument("--all-relevant", action="store_true", help="Fetch all papers with screen=relevant")
    p_pdf.add_argument("--url", default="", help="Explicit PDF URL override (single key)")
    p_pdf.add_argument("--tier", choices=("blocking", "deferred"), default="blocking")
    p_pdf.add_argument("--wiki", default=None)
    p_pdf.set_defaults(func=cmd_fetch_pdf)

    p_mr = sub.add_parser("mark-read", help="Record read line ranges and verify >=95%% coverage")
    p_mr.add_argument("--sd", required=True)
    p_mr.add_argument("--key", required=True)
    p_mr.add_argument("--lines-read", required=True, help="e.g. 1-679,896-1180")
    p_mr.add_argument("--refs-lines", default="", help="e.g. 680-895")
    p_mr.add_argument("--wiki", default=None)
    p_mr.set_defaults(func=cmd_mark_read)

    p_aud = sub.add_parser("audit", help="Audit ledger, coverage >=95%%, and inline [key:Lstart-end] citations")
    p_aud.add_argument("--sd", required=True)
    p_aud.add_argument("--wiki", default=None)
    p_aud.set_defaults(func=cmd_audit)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
