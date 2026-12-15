#!/usr/bin/env python3
"""Mechanical checks before a paper draft goes to the user.

1. Every \\cite key exists in a .bib file of the paper (multi-line \\cite included).
2. Every \\includegraphics / \\input / \\include target exists.
3. Every decimal or percentage in the LaTeX source can be found in the results files
   (after rounding to the paper's precision, as a fraction x100, or by absolute value).
   Unmatched numbers are listed for a manual trace.
4. Leftover markers: TODO, TBD, XXX, \\pending{...} uses, [CITE], ??.
5. With --root: every cited .bib entry carries an arXiv ID (eprint) or an ext-<slug> key (note), and
   that paper is recorded as read in full in some <root>/search/*/papers.tsv ledger.

Macro definition lines (\\newcommand, \\renewcommand, \\def, \\providecommand) are skipped.
Exit 1 when citations or files are missing, or (with --root) a cited paper was not read in full
(or, with --strict, when numbers are unmatched).
"""
import argparse
import csv
import pathlib
import re
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

CITE = re.compile(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", re.S)
BIBKEY = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
GRAPHIC = re.compile(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]*)\}")
INPUT = re.compile(r"\\(?:input|include)\{([^}]*)\}")
DEFINITION = re.compile(r"\\(?:newcommand|renewcommand|providecommand|def)\b")
# Arguments that hold labels, keys, paths or lengths, not reported numbers.
NON_PROSE = re.compile(
    r"\\(?:label|ref|eqref|cref|Cref|autoref|cite\w*|includegraphics|input|include|url|href|"
    r"vspace|hspace|setlength|addtolength|resizebox|scalebox|rule|definecolor|usepackage|documentclass|"
    r"arraystretch|tabcolsep|multicolumn|multirow|cline|cmidrule|fontsize)"
    r"\*?(?:\[[^\]]*\])*(?:\{[^}]*\})*")
KEYVAL_OPTIONS = re.compile(r"\[[^\]]*=[^\]]*\]")  # [width=0.48\linewidth], [scale=0.9]
TEX_LENGTH = re.compile(r"\d+(?:\.\d+)?\s*\\(?:linewidth|textwidth|columnwidth|hsize|textheight|baselineskip)")
MATH_PREFIX = re.compile(r"\\(?:pm|mp|times|approx|sim|leq|geq|le|ge|uparrow|downarrow)(?![A-Za-z])")
DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")
PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?=\s*\\%)")
MARKERS = re.compile(r"TODO|TBD|XXX|\\pending\{|\[CITE\]|\?\?")
# Plain numbers with non-alphanumeric boundaries, so hashes like 9f2e1003ab are not parsed.
RESULT_NUMBER = re.compile(r"(?<![0-9A-Za-z.])-?\d{1,15}(?:\.\d{1,12})?(?![0-9A-Za-z])")
# Same keys as future-work-search/scripts/fw_lit.py.
ARXIV_ID = re.compile(r"(?<![\d.])(\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})(?:v\d+)?(?!\d)")
EXT_KEY = re.compile(r"(?<![\w-])(ext-[a-z0-9][a-z0-9-]*[a-z0-9])(?![\w-])")


def bib_entries(text):
    starts = list(BIBKEY.finditer(text))
    return {m.group(1): text[m.start():(starts[i + 1].start() if i + 1 < len(starts) else len(text))]
            for i, m in enumerate(starts)}


def read_in_full(root):
    full = set()
    for ledger in pathlib.Path(root).glob("search/*/papers.tsv"):
        with open(ledger, newline="") as f:
            full.update(row["arxiv_id"] for row in csv.DictReader(f, delimiter="\t") if row.get("read_level") == "full")
    return full


def strip_comments(line):
    return re.sub(r"(?<!\\)%.*$", "", line)


def tex_files(paper):
    skip = {"build", "template", "_minted", ".git"}
    return sorted(p for p in paper.rglob("*.tex") if not skip & set(p.relative_to(paper).parts))


def exists_with_ext(base, name, exts):
    return any((base / f"{name}{ext}").exists() for ext in exts)


def numbers_in(text):
    values = set()
    for token in RESULT_NUMBER.findall(text):
        try:
            values.add(abs(Decimal(token)))
        except InvalidOperation:
            pass
    return values


def matches(token, pool):
    value = Decimal(token)
    places = Decimal(1).scaleb(-len(token.split(".")[1])) if "." in token else Decimal(1)
    for candidate in pool:
        for scaled in (candidate, candidate * 100):
            try:
                if scaled.quantize(places, rounding=ROUND_HALF_UP) == value:
                    return True
            except InvalidOperation:
                continue
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", required=True, help="paper/<fw-slug>")
    parser.add_argument("--results", nargs="+", required=True, help="results.md and any metrics files numbers come from")
    parser.add_argument("--strict", action="store_true", help="fail on unmatched numbers too")
    parser.add_argument("--root", help="project root; check every cited paper was read in full (search/*/papers.tsv)")
    args = parser.parse_args()

    paper = pathlib.Path(args.paper)
    bibs = [b for b in paper.rglob("*.bib") if not {"template", "build"} & set(b.relative_to(paper).parts)]
    entries = {}
    for bib in bibs:
        entries.update(bib_entries(bib.read_text(errors="ignore")))
    keys = set(entries)
    cited = set()
    pool = set()
    for name in args.results:
        pool |= numbers_in(pathlib.Path(name).read_text(errors="ignore"))

    missing_cites, missing_files, unmatched, markers = [], [], [], []
    cites_seen = 0
    for tex in tex_files(paper):
        rel = tex.relative_to(paper)
        lines = [strip_comments(raw) for raw in tex.read_text(errors="ignore").splitlines()]
        joined = "\n".join(lines)
        for match in CITE.finditer(joined):
            number = joined.count("\n", 0, match.start()) + 1
            for key in filter(None, (k.strip() for k in match.group(1).split(","))):
                cites_seen += 1
                cited.add(key)
                if key not in keys:
                    missing_cites.append(f"{rel}:{number}: {key}")
        for number, line in enumerate(lines, 1):
            if DEFINITION.search(line):
                continue
            for target in GRAPHIC.findall(line):
                if not exists_with_ext(paper, target.strip(), ("", ".pdf", ".png", ".jpg", ".jpeg", ".eps")):
                    missing_files.append(f"{rel}:{number}: figure {target}")
            for target in INPUT.findall(line):
                if not exists_with_ext(paper, target.strip(), ("", ".tex")):
                    missing_files.append(f"{rel}:{number}: input {target}")
            if MARKERS.search(line):
                markers.append(f"{rel}:{number}: {line.strip()[:100]}")
            prose = NON_PROSE.sub(" ", line)
            prose = KEYVAL_OPTIONS.sub(" ", prose)
            prose = TEX_LENGTH.sub(" ", prose)
            prose = MATH_PREFIX.sub(" ", prose)
            for token in set(DECIMAL.findall(prose)) | set(PERCENT.findall(prose)):
                if not matches(token, pool):
                    unmatched.append(f"{rel}:{number}: {token}   | {line.strip()[:90]}")

    if cites_seen and not bibs:
        missing_cites.insert(0, "no .bib file found under the paper directory")

    def show(title, items):
        print(f"== {title}: {len(items)}")
        for item in items:
            print("  " + item)

    show("citation keys missing from .bib", missing_cites)
    show("figure / input files missing", missing_files)
    show("numbers not found in results files (trace each by hand)", unmatched)
    show("leftover markers", markers)
    not_full = []
    if args.root:
        full = read_in_full(args.root)
        for key in sorted(cited & keys):
            ids = set(ARXIV_ID.findall(entries[key])) | set(EXT_KEY.findall(entries[key]))
            if not ids:
                not_full.append(f"{key}: no arXiv ID or ext- key in the .bib entry; add eprint = {{...}} "
                                "or note = {wiki: ext-...} so the reading record can be checked")
            elif not ids & full:
                not_full.append(f"{key}: {', '.join(sorted(ids))} not read in full in any search/*/papers.tsv")
        show("cited papers not read in full", not_full)
    failed = bool(missing_cites or missing_files or not_full or (args.strict and unmatched))
    print("RESULT:", "FAIL" if failed else "PASS" + (" (with unmatched numbers to trace)" if unmatched else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
