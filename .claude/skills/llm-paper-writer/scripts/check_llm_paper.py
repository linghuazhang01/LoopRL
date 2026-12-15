#!/usr/bin/env python3
"""Automated quality gate for LLM conference papers written with `llm-paper-writer`.

Checks enforced:
1. Prose punctuation rules:
   - No em-dashes (`---`) or prose en-dashes (` -- `, `word--word`) outside math, TikZ paths,
     comments, and numeric ranges (`1--8`, `2024--2026`, `N1--N3`).
   - No multi-semicolon or multi-colon sentences/paragraphs (also reports single semicolons in prose).
2. Prose typography, tone & rhythm rules:
   - Zero italics (`\\emph{`, `\\textit{`, `{\\it `, `{\\em `) in prose and captions.
   - Minimal bold (`\\textbf{` outside tables flagged when used mid-sentence or excessively).
   - Sentence-opening monotony check (flags 3+ consecutive sentences starting with the same word).
   - Strict anti-defensive writing check (no preemptive disclaimers, self-doubt framing, or self-undercutting).
   - AI-cliche vocabulary check (`delve`, `seamlessly`, `groundbreaking`, `pivotal`, etc.).
3. Proper-noun & terminology discipline:
   - No invented / over-capitalized mid-sentence proper nouns: capitalized multi-word or hyphenated terms
     must exist in cited `.bib` literature (or standard mathematical eponyms / `--allow-terms`); ordinary
     mechanisms and internal components must stay lowercase.
   - First-mention brief explanation check: domain proper nouns and acronyms appearing for the first time
     in main-body prose must be accompanied by a brief parenthetical `(...)` or comma-appositive `, ...,`
     explanation.
4. Visual & structural rules:
   - Vector-only graphics check (flags `.png`/`.jpg` in `\\includegraphics` unless `% allow-raster`).
   - Anti-box-soup check for TikZ figures (warns when boxed/rectangle nodes exceed `--max-tikz-boxes`).
   - Required 8-part narrative coverage check (Abstract, Introduction, Related Work, Method,
     Experiment & Analysis, Ablation, Conclusion, Limitations).
   - Minimal Appendix gate (flags bloated Appendix line/section counts or unreferenced Appendix labels).
5. Fact & reference integrity:
   - Every `\\cite*` key exists in `.bib`.
   - Every `\\input`, `\\include`, and `\\includegraphics` file exists.
   - Leftover markers (`\\tbd`, `\\todo`, `TODO`, `TBD`, `??`) inventoried cleanly.
   - With `--results`: traces decimals and percentages in prose/tables back to local record files.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import pathlib
import re
import sys
from typing import Dict, Iterable, List, Set, Tuple

CITE_RE = re.compile(r"\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", re.S)
BIBKEY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")
GRAPHIC_RE = re.compile(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]*)\}")
INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]*)\}")
MACRO_DEF_RE = re.compile(r"^\s*\\(?:newcommand|renewcommand|providecommand|def)\b")
OURS_DEF_RE = re.compile(r"\\newcommand\{\\ours\}\{(?:\\[a-zA-Z]+\{)?([A-Za-z0-9_-]+)\}?\}")
SECTION_RE = re.compile(r"\\(section|subsection|paragraph)\*?\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
REF_RE = re.compile(r"\\(?:c|C|auto|eq)?ref\{([^}]*)\}")

ITALIC_RE = re.compile(r"\\(?:emph|textit)\s*\{|\{\\(?:em|it)\b")
TEXTBF_RE = re.compile(r"\\textbf\s*\{")
EM_DASH_RE = re.compile(r"---")
SPACED_EN_DASH_RE = re.compile(r"\s--\s")
WORD_EN_DASH_RE = re.compile(r"\b[A-Za-z]{2,}--[A-Za-z]{2,}\b")

INLINE_MATH_RE = re.compile(r"\$(?:\\.|[^\$])+\$|\\\((?:\\.|[^)])+\\\)")
DISPLAY_MATH_ENV_RE = re.compile(
    r"\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|tikzpicture|tabular\*?|tabularx|algorithmic)\}"
    r".*?\\end\{\1\}",
    re.S,
)
TIKZ_ENV_RE = re.compile(r"\\begin\{tikzpicture\}(.*?)\\end\{tikzpicture\}", re.S)
TIKZ_BOX_NODE_RE = re.compile(
    r"\\node\s*\[[^\]]*(?:box|draw|rectangle|rounded\s+corners|data|comp)[^\]]*\]"
    r"|\\draw\s*\[[^\]]*\]\s*\([^)]*\)\s*rectangle\s*\([^)]*\)",
    re.S,
)

NON_PROSE_CMD_RE = re.compile(
    r"\\(?:label|ref|eqref|cref|Cref|autoref|cite\w*|includegraphics|input|include|url|href|"
    r"vspace|hspace|setlength|addtolength|resizebox|scalebox|rule|definecolor|usepackage|documentclass|"
    r"bibliography|bibliographystyle|arraystretch|tabcolsep|multicolumn|multirow|cline|cmidrule|"
    r"section|subsection|subsubsection|title|author)\*?"
    r"(?:\[[^\]]*\])*(?:\{[^}]*\})*"
)
STRUCTURAL_HEADING_RE = re.compile(r"\\(?:paragraph|caption)\*?\{[^}]*\}")
KEYVAL_OPT_RE = re.compile(r"\[[^\]]*=[^\]]*\]")
TEX_LEN_RE = re.compile(
    r"\d+(?:\.\d+)?\s*\\(?:linewidth|textwidth|columnwidth|hsize|textheight|baselineskip)"
)

AI_CLICHE_RE = re.compile(
    r"\b(?:delve|delves|delving|seamlessly|groundbreaking|pivotal|tapestry|testament|"
    r"realm|underscores|underscoring|paramount|meticulously|revolutionize|revolutionizing)\b",
    re.I,
)
DEFENSIVE_RE = re.compile(
    r"\b(?:we\s+do\s+not\s+claim|not\s+(?:our|a)\s+contributions?|our\s+goal\s+is\s+not\s+to|"
    r"we\s+do\s+not\s+aim\s+to|not\s+(?:intended|meant)\s+to\s+(?:beat|replace|outperform)|"
    r"easy\s+to\s+over-?read|over-?interpret(?:ed)?|"
    r"one\s+(?:might|may|could)\s+(?:argue|worry|object|question|criticize|ask)|"
    r"a\s+(?:skeptic|reviewer)\s+(?:might|may|could)|"
    r"not\s+a\s+weak\s+(?:baseline|reference)|strongest\s+[\w\s]{1,25}we\s+could\s+build|"
    r"does\s+not\s+by\s+itself\s+(?:explain|prove|show|establish)|"
    r"interpreted\s+with\s+caution|merely\s+descriptive)\b",
    re.I,
)
MARKER_RE = re.compile(r"\\(?:tbd|todo|pending|figpending)\b|TODO|TBD|XXX|\?\?")

# Mid-sentence multi-word Title-Case, hyphenated Title-Case, or article + Capitalized Common Noun.
MID_SENT_TITLE_PHRASE_RE = re.compile(
    r"\b[A-Z][a-z]{2,}(?:-[A-Z][a-z0-9]{1,})+(?:\s+[A-Z][a-z]{2,})*"
    r"|\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b"
)
ARTICLE_CAP_NOUN_RE = re.compile(
    r"\b(?:the|a|an|each|every|this|that|our|its|their)\s+([A-Z][a-z]{3,})\b"
)
# Domain proper nouns / acronyms requiring brief explanation on first main-text mention.
DOMAIN_PROPER_TERM_RE = re.compile(
    r"\b(?:[A-Z]{2,7}(?:-[A-Za-z0-9]{2,})?|[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]{2,}\d+(?:\.\d+)?(?:-[A-Za-z0-9]+)?)\b"
)

STANDARD_EPONYMS = {
    "monte carlo",
    "markov chain",
    "kullback-leibler",
    "kullback leibler",
    "bellman-ford",
    "gauss-newton",
    "cholesky",
    "gaussian",
    "bayesian",
    "hessian",
    "pareto",
    "taylor",
    "laplace",
    "shannon",
    "jensen",
    "boltzmann",
    "cauchy",
    "frobenius",
    "euclidean",
    "hilbert",
    "fourier",
    "riemann",
    "transformer",
    "transformers",
    "python",
    "english",
    "chinese",
    "openreview",
    "github",
    "hugging face",
    "huggingface",
}
CROSSREF_WORDS = {
    "table",
    "tables",
    "figure",
    "figures",
    "section",
    "sections",
    "appendix",
    "equation",
    "equations",
    "algorithm",
    "algorithms",
    "theorem",
    "lemma",
    "proposition",
    "corollary",
    "generation",
    "layer",
    "layers",
    "step",
    "stage",
    "part",
}
UNIVERSAL_ACRONYMS = {
    "LLM",
    "LLMS",
    "NLP",
    "AI",
    "ML",
    "DL",
    "RL",
    "GPU",
    "GPUS",
    "CPU",
    "CPUS",
    "TPU",
    "TPUS",
    "RAM",
    "VRAM",
    "API",
    "APIS",
    "GB",
    "GIB",
    "MB",
    "MIB",
    "KIB",
    "KB",
    "TB",
    "PDF",
    "URL",
    "JSON",
    "CSV",
    "TSV",
    "SQL",
    "HTML",
    "RGB",
    "II",
    "III",
    "IV",
    "VI",
    "VII",
    "VIII",
    "IX",
    "MATH",
    "ABBR",
    "TBD",
    "TODO",
    "XXX",
    "ACL",
    "ARR",
    "ICML",
    "ICLR",
    "NEURIPS",
    "AAAI",
    "IJCAI",
    "EMNLP",
    "NAACL",
    "COLM",
    "CVPR",
    "ICCV",
    "SOTA",
    "OOD",
    "ID",
    "CI",
    "SD",
    "SE",
}
SHORT_EXP_CODE_RE = re.compile(r"^[A-Z]\d+[a-z]?$")

DECIMAL_RE = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")
PERCENT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?=\s*\\%)")
RESULT_NUM_RE = re.compile(r"(?<![0-9A-Za-z.])-?\d{1,15}(?:\.\d{1,12})?(?![0-9A-Za-z])")


def strip_comment(line: str) -> str:
    return re.sub(r"(?<!\\)%.*$", "", line)


def collect_tex_files(paper_dir: pathlib.Path) -> List[pathlib.Path]:
    skip_dirs = {"build", "template", "_minted", ".git", ".agents"}
    all_tex = sorted(
        p for p in paper_dir.rglob("*.tex") if not (skip_dirs & set(p.relative_to(paper_dir).parts))
    )
    main_tex = paper_dir / "main.tex"
    if not main_tex.exists():
        return all_tex

    ordered: List[pathlib.Path] = [main_tex]
    seen = {main_tex.resolve()}
    main_lines = [strip_comment(l) for l in main_tex.read_text(encoding="utf-8", errors="ignore").splitlines()]
    for line in main_lines:
        for target in INPUT_RE.findall(line):
            cand = paper_dir / (target.strip() if target.strip().endswith(".tex") else f"{target.strip()}.tex")
            if cand.exists() and cand.resolve() not in seen:
                ordered.append(cand)
                seen.add(cand.resolve())
    for p in all_tex:
        if p.resolve() not in seen:
            ordered.append(p)
            seen.add(p.resolve())
    return ordered


def collect_bib_info(paper_dir: pathlib.Path) -> Tuple[Set[str], str]:
    skip_dirs = {"build", "template"}
    keys: Set[str] = set()
    corpus_chunks: List[str] = []
    for bib in paper_dir.rglob("*.bib"):
        if skip_dirs & set(bib.relative_to(paper_dir).parts):
            continue
        raw = bib.read_text(encoding="utf-8", errors="ignore")
        keys.update(BIBKEY_RE.findall(raw))
        cleaned = re.sub(r"[{}\\\"'`~]", " ", raw).lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        corpus_chunks.append(cleaned)
    return keys, " ".join(corpus_chunks)


def normalize_term(term: str) -> str:
    return re.sub(r"[\s\-]+", " ", term.strip().lower())


def term_in_literature(term: str, bib_corpus: str, allowed_extra: Set[str]) -> bool:
    norm = normalize_term(term)
    if norm in STANDARD_EPONYMS or norm in allowed_extra:
        return True
    first_tok = norm.split()[0] if norm else ""
    if first_tok in CROSSREF_WORDS:
        return True
    bib_norm = re.sub(r"[\s\-]+", " ", bib_corpus)
    return norm in bib_norm


def has_brief_explanation_nearby(sentence: str, start: int, end: int) -> bool:
    """Check whether a first-mention proper noun has `(...)` or `, ...,` explanation nearby."""
    left_window = sentence[max(0, start - 95) : start]
    right_window = sentence[end : min(len(sentence), end + 110)]
    # 1. Parenthetical explanation before or after: `full name (TERM)` or `TERM (explanation)`
    if "(" in right_window and ")" in sentence[end:]:
        return True
    if "(" in left_window and ")" in right_window[:15]:
        return True
    # 2. Comma appositive / insertion: `TERM, <brief explanation>,`
    if re.match(r"^\s*,\s+(?:[a-z]+\s+){1,12}[^.?!]*,", right_window):
        return True
    if re.match(r"^\s*,\s+(?:a|an|the|which|where|whose|i\.e\.|or|our)\b", right_window, re.I):
        return True
    # 3. Defined right before acronym/name: `... called TERM` / `... denoted TERM`
    if re.search(r"\b(?:called|termed|named|denoted)\s+$", left_window, re.I):
        return True
    return False


def collect_result_numbers(paths: Iterable[str]) -> Set[Decimal]:
    values: Set[Decimal] = set()
    allowed_exts = {".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".log"}
    for raw in paths:
        p = pathlib.Path(raw)
        targets = (
            [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in allowed_exts]
            if p.is_dir()
            else ([p] if p.is_file() else [])
        )
        for f in targets:
            text = f.read_text(encoding="utf-8", errors="ignore")
            for tok in RESULT_NUM_RE.findall(text):
                try:
                    values.add(abs(Decimal(tok)))
                except InvalidOperation:
                    continue
    return values


def number_matches(token: str, pool: Set[Decimal]) -> bool:
    val = Decimal(token)
    places = Decimal(1).scaleb(-len(token.split(".")[1])) if "." in token else Decimal(1)
    for cand in pool:
        for scaled in (cand, cand * 100):
            try:
                if scaled.quantize(places, rounding=ROUND_HALF_UP) == val:
                    return True
            except InvalidOperation:
                continue
    return False


def exists_with_ext(base: pathlib.Path, target: str, exts: Tuple[str, ...]) -> bool:
    return any((base / f"{target}{ext}").exists() for ext in exts)


def split_sentences(paragraph: str) -> List[str]:
    cleaned = re.sub(r"\b(?:e\.g|i\.e|et al|vs|cf|Fig|Tab|Eq|Sec)\.", "ABBR", paragraph)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\\])", cleaned.strip())
    return [s.strip() for s in parts if len(s.strip()) > 8]


def first_word(sentence: str) -> str:
    s = re.sub(r"^\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", sentence).strip()
    m = re.match(r"^([A-Za-z]+)", s)
    return m.group(1).lower() if m else ""


def is_appendix_file(rel: pathlib.Path) -> bool:
    return "appendix" in rel.stem.lower() or "appendix" in "/".join(rel.parts).lower()


def is_figure_only_file(rel: pathlib.Path) -> bool:
    return bool({"figures", "figures_src"} & {p.lower() for p in rel.parts})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", required=True, help="Path to paper directory (containing main.tex)")
    parser.add_argument("--results", nargs="*", default=[], help="Local experiment/method record files or dirs")
    parser.add_argument(
        "--allow-terms",
        nargs="*",
        default=[],
        help="Additional verified literature proper nouns allowed to be capitalized",
    )
    parser.add_argument("--max-tikz-boxes", type=int, default=6, help="Max boxed nodes per TikZ figure")
    parser.add_argument("--max-appendix-lines", type=int, default=180, help="Max non-empty lines in Appendix")
    parser.add_argument("--max-appendix-sections", type=int, default=3, help="Max top-level sections in Appendix")
    parser.add_argument("--skip-style-guide", action="store_true", help="Skip checking notes/exemplar_style_guide.md")
    parser.add_argument("--strict-numbers", action="store_true", help="Exit non-zero on unmatched numbers")
    args = parser.parse_args()

    paper_dir = pathlib.Path(args.paper).resolve()
    if not paper_dir.exists():
        print(f"ERROR: paper directory does not exist: {paper_dir}", file=sys.stderr)
        return 2

    tex_files = collect_tex_files(paper_dir)
    bib_keys, bib_corpus = collect_bib_info(paper_dir)
    allowed_extra = {normalize_term(t) for t in args.allow_terms}
    result_pool = collect_result_numbers(args.results) if args.results else set()

    # Detect paper's own primary method macro name (\ours) if defined in main.tex
    for tex in tex_files:
        for m_ours in OURS_DEF_RE.finditer(tex.read_text(encoding="utf-8", errors="ignore")):
            allowed_extra.add(normalize_term(m_ours.group(1)))

    dash_hits: List[str] = []
    punct_hits: List[str] = []
    italic_hits: List[str] = []
    bold_hits: List[str] = []
    monotony_hits: List[str] = []
    cliche_hits: List[str] = []
    defensive_hits: List[str] = []
    invented_term_hits: List[str] = []
    unexplained_term_hits: List[str] = []
    tikz_box_hits: List[str] = []
    raster_hits: List[str] = []
    missing_cites: List[str] = []
    missing_files: List[str] = []
    unmatched_nums: List[str] = []
    markers: List[str] = []

    section_titles: List[str] = []
    has_abstract = False
    all_main_refs: Set[str] = set()
    appendix_labels: List[Tuple[str, str]] = []
    appendix_nonempty_lines = 0
    appendix_top_sections = 0

    seen_proper_terms: Set[str] = set()
    flagged_invented: Set[str] = set()

    for tex in tex_files:
        rel = tex.relative_to(paper_dir)
        raw_lines = tex.read_text(encoding="utf-8", errors="ignore").splitlines()
        in_appendix_here = is_appendix_file(rel)
        is_abstract_file = rel.stem.lower() == "abstract"
        is_fig_file = is_figure_only_file(rel)

        clean_lines: List[str] = []
        for idx, raw in enumerate(raw_lines, 1):
            stripped = strip_comment(raw)
            clean_lines.append(stripped)
            if "\\begin{abstract}" in stripped or is_abstract_file:
                has_abstract = True
            if "\\appendix" in stripped:
                in_appendix_here = True

            if MACRO_DEF_RE.search(stripped):
                continue

            for target in GRAPHIC_RE.findall(stripped):
                t = target.strip()
                if not exists_with_ext(paper_dir, t, ("", ".pdf", ".eps", ".svg", ".png", ".jpg", ".jpeg")):
                    missing_files.append(f"{rel}:{idx}: missing graphic '{t}'")
                if pathlib.Path(t).suffix.lower() in {".png", ".jpg", ".jpeg"} and "allow-raster" not in raw:
                    raster_hits.append(f"{rel}:{idx}: raster image '{t}' (export vector .pdf instead)")

            for target in INPUT_RE.findall(stripped):
                t = target.strip()
                if not exists_with_ext(paper_dir, t, ("", ".tex")):
                    missing_files.append(f"{rel}:{idx}: missing input '{t}'")

            if MARKER_RE.search(stripped):
                markers.append(f"{rel}:{idx}: {stripped.strip()[:95]}")

            if in_appendix_here:
                if stripped.strip():
                    appendix_nonempty_lines += 1
                for level, _ in SECTION_RE.findall(stripped):
                    if level == "section":
                        appendix_top_sections += 1
                for lbl in LABEL_RE.findall(stripped):
                    appendix_labels.append((f"{rel}:{idx}", lbl.strip()))
            else:
                for ref_group in REF_RE.findall(stripped):
                    for r in ref_group.split(","):
                        if r.strip():
                            all_main_refs.add(r.strip())

            for _, sec_title in SECTION_RE.findall(stripped):
                section_titles.append(sec_title.lower())

        joined = "\n".join(clean_lines)

        # Citations
        for m in CITE_RE.finditer(joined):
            line_no = joined.count("\n", 0, m.start()) + 1
            for key in (k.strip() for k in m.group(1).split(",")):
                if key and key not in bib_keys:
                    missing_cites.append(f"{rel}:{line_no}: missing bib key '{key}'")

        # TikZ box-soup check
        for m in TIKZ_ENV_RE.finditer(joined):
            line_no = joined.count("\n", 0, m.start()) + 1
            box_count = len(TIKZ_BOX_NODE_RE.findall(m.group(1)))
            if box_count > args.max_tikz_boxes:
                tikz_box_hits.append(
                    f"{rel}:{line_no}: TikZ diagram has {box_count} boxed nodes/rectangles "
                    f"(limit {args.max_tikz_boxes}; replace abstract boxes with concrete visual objects)"
                )

        # Strip non-prose display blocks (TikZ, equations, tabulars) for prose checks
        prose_doc = DISPLAY_MATH_ENV_RE.sub(lambda m: "\n" * m.group(0).count("\n"), joined)
        prose_lines = prose_doc.splitlines()

        for idx, pline in enumerate(prose_lines, 1):
            if MACRO_DEF_RE.search(pline):
                continue
            no_math = INLINE_MATH_RE.sub(" MATH ", pline)
            no_cmd = NON_PROSE_CMD_RE.sub(" ", no_math)
            no_cmd = KEYVAL_OPT_RE.sub(" ", no_cmd)

            if ITALIC_RE.search(pline):
                italic_hits.append(f"{rel}:{idx}: italic command forbidden -> {pline.strip()[:90]}")

            if TEXTBF_RE.search(pline):
                is_structural = bool(re.search(r"\\(?:paragraph|caption)\*?\{|\\item\s*\\textbf", pline))
                if not is_structural:
                    bold_hits.append(f"{rel}:{idx}: inline \\textbf in prose -> {pline.strip()[:90]}")

            if EM_DASH_RE.search(no_cmd) or SPACED_EN_DASH_RE.search(no_cmd) or WORD_EN_DASH_RE.search(no_cmd):
                dash_hits.append(f"{rel}:{idx}: prose dash (`--`/`---`) -> {pline.strip()[:90]}")

            for m_cliche in AI_CLICHE_RE.finditer(no_cmd):
                cliche_hits.append(f"{rel}:{idx}: AI cliche '{m_cliche.group(0)}' -> {pline.strip()[:85]}")

            for m_def in DEFENSIVE_RE.finditer(no_cmd):
                defensive_hits.append(
                    f"{rel}:{idx}: defensive phrasing '{m_def.group(0)}' -> {pline.strip()[:85]}"
                )

            if result_pool:
                num_scan = TEX_LEN_RE.sub(" ", no_cmd)
                for tok in set(DECIMAL_RE.findall(num_scan)) | set(PERCENT_RE.findall(num_scan)):
                    if not number_matches(tok, result_pool):
                        unmatched_nums.append(f"{rel}:{idx}: {tok} | {pline.strip()[:85]}")

        # Paragraph-level sentence checks (semicolons, colons, monotony, proper-noun rules)
        if is_fig_file:
            continue
        prose_no_headings = STRUCTURAL_HEADING_RE.sub(" ", prose_doc)
        prose_clean = NON_PROSE_CMD_RE.sub(" ", INLINE_MATH_RE.sub(" MATH ", prose_no_headings))
        paragraphs = re.split(r"\n\s*\n", prose_clean)
        check_first_mention_here = not (is_abstract_file or in_appendix_here or is_fig_file or rel.name == "main.tex")

        for para in paragraphs:
            p_flat = " ".join(line.strip() for line in para.splitlines() if not line.strip().startswith("\\"))
            if len(p_flat) < 40:
                continue
            sentences = split_sentences(p_flat)
            openers: List[str] = []
            para_colons = 0
            for sent in sentences:
                semi_n = sent.count(";")
                colon_n = sent.count(":")
                para_colons += colon_n
                if semi_n >= 2 or colon_n >= 2:
                    punct_hits.append(
                        f"{rel}: multi-semicolon/colon in sentence ({semi_n} ';', {colon_n} ':') -> {sent[:90]}"
                    )
                elif semi_n == 1:
                    punct_hits.append(f"{rel}: semicolon in prose (prefer smooth transition) -> {sent[:90]}")
                w = first_word(sent)
                openers.append(w)

                # Proper-noun Rule A: Mid-sentence Title-Cased phrases / capitalized nouns must exist in literature (.bib)
                sent_tail = re.sub(r"^\S+\s+", "", sent)  # drop sentence-initial word
                sent_tail_plain = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", sent_tail)
                cap_candidates = [m.group(0).strip() for m in MID_SENT_TITLE_PHRASE_RE.finditer(sent_tail_plain)]
                cap_candidates += [m.group(1).strip() for m in ARTICLE_CAP_NOUN_RE.finditer(sent_tail_plain)]
                for phrase in cap_candidates:
                    norm_p = normalize_term(phrase)
                    if norm_p in flagged_invented:
                        continue
                    if not term_in_literature(phrase, bib_corpus, allowed_extra):
                        flagged_invented.add(norm_p)
                        invented_term_hits.append(
                            f"{rel}: unverified capitalized term '{phrase}' (not in .bib; "
                            f"do not invent proper nouns or capitalize ordinary terms)"
                        )

                # Proper-noun Rule B: First mention in main body requires brief `(...)` or `, ...,` explanation
                if check_first_mention_here:
                    sent_plain = re.sub(r"\\[a-zA-Z]+\*?\{([^}]*)\}", r"\1", sent)
                    for m_term in DOMAIN_PROPER_TERM_RE.finditer(sent_plain):
                        term = m_term.group(0)
                        upper_t = term.upper()
                        prefix_t = term.split("-", 1)[0].upper()
                        is_univ_modifier = (
                            "-" in term and prefix_t in UNIVERSAL_ACRONYMS and term.split("-", 1)[1].islower()
                        )
                        if upper_t in UNIVERSAL_ACRONYMS or is_univ_modifier or SHORT_EXP_CODE_RE.match(term):
                            continue
                        if normalize_term(term) in allowed_extra:
                            continue
                        if term in seen_proper_terms:
                            continue
                        seen_proper_terms.add(term)
                        if not has_brief_explanation_nearby(sent_plain, m_term.start(), m_term.end()):
                            unexplained_term_hits.append(
                                f"{rel}: first mention of '{term}' lacks brief `(...)` or `, ...,` explanation -> "
                                f"{sent_plain[:85]}"
                            )

            if para_colons >= 2:
                punct_hits.append(
                    f"{rel}: paragraph contains {para_colons} colons (rewrite into flowing transitions) -> {p_flat[:85]}..."
                )

            for i in range(len(openers) - 2):
                if openers[i] and openers[i] == openers[i + 1] == openers[i + 2]:
                    monotony_hits.append(
                        f"{rel}: 3 consecutive sentences start with '{openers[i]}' -> {sentences[i][:75]}..."
                    )

    # Check 8 required sections
    joined_titles = " | ".join(section_titles)
    required_parts = {
        "Abstract": has_abstract,
        "Introduction": "intro" in joined_titles,
        "Related Work": "related" in joined_titles,
        "Method": any(k in joined_titles for k in ("method", "approach", "framework")),
        "Experiment and Analysis": ("experiment" in joined_titles or "result" in joined_titles)
        and ("analys" in joined_titles or "experiment and analys" in joined_titles),
        "Ablation Study": "ablat" in joined_titles,
        "Conclusion": "conclu" in joined_titles,
        "Limitations": "limit" in joined_titles,
    }
    missing_sections = [name for name, ok in required_parts.items() if not ok]

    # Check Appendix bloat
    appendix_warnings: List[str] = []
    if appendix_top_sections > args.max_appendix_sections:
        appendix_warnings.append(
            f"Appendix has {appendix_top_sections} top-level sections (limit {args.max_appendix_sections}; keep only key items)"
        )
    if appendix_nonempty_lines > args.max_appendix_lines:
        appendix_warnings.append(
            f"Appendix has {appendix_nonempty_lines} non-empty lines (limit {args.max_appendix_lines}; trim secondary material)"
        )
    for loc, lbl in appendix_labels:
        if lbl not in all_main_refs:
            appendix_warnings.append(f"{loc}: Appendix label '{lbl}' is never referenced in main text")

    # Check notes/exemplar_style_guide.md completeness
    style_guide_issues: List[str] = []
    if not args.skip_style_guide:
        sg_path = paper_dir / "notes" / "exemplar_style_guide.md"
        if not sg_path.exists():
            style_guide_issues.append(
                "missing notes/exemplar_style_guide.md (must read ~5 accepted A-tier papers in full first)"
            )
        else:
            sg_text = sg_path.read_text(encoding="utf-8", errors="ignore")
            sg_lines = [ln for ln in sg_text.splitlines() if ln.strip()]
            if len(sg_lines) < 120:
                style_guide_issues.append(
                    f"notes/exemplar_style_guide.md is too shallow ({len(sg_lines)} non-empty lines; "
                    f"expected ~200-300 lines covering all 9 analysis & paper-specific advice modules)"
                )
            sg_lower = sg_text.lower()
            expected_topics = [
                ("section proportions (篇幅/配比)", ("篇幅", "配比", "proportion")),
                ("Introduction funneling (Introduction)", ("introduction", "引言")),
                ("Related Work boundaries (Related Work / 边界)", ("related work", "相关工作")),
                ("Method intuition-before-formula (Method / 直觉 / 公式)", ("method", "公式", "直觉")),
                ("Abstract transition skeletons (衔接 / 句式)", ("衔接", "句式", "transition")),
                ("Main-figure style analysis (主图 / 配图)", ("主图", "配图", "figure 1")),
                ("Section-specific recommendations for this paper (具体建议)", ("建议", "recommendation")),
            ]
            for label_desc, keywords in expected_topics:
                if not any(k in sg_lower for k in keywords):
                    style_guide_issues.append(f"notes/exemplar_style_guide.md missing module: {label_desc}")

    def report_block(title: str, items: List[str], limit: int = 25) -> None:
        status = "OK" if not items else f"{len(items)} issue(s)"
        print(f"== {title}: {status}")
        for item in items[:limit]:
            print(f"  - {item}")
        if len(items) > limit:
            print(f"  ... ({len(items) - limit} more omitted)")

    if not args.skip_style_guide:
        report_block("0. Exemplar style guide (`notes/exemplar_style_guide.md`)", style_guide_issues)
    report_block("1. Required 8-section coverage missing", missing_sections)
    report_block("2. Prose dashes (`--` / `---`)", dash_hits)
    report_block("3. Semicolons / multiple colons in prose", punct_hits)
    report_block("4. Forbidden italics (`\\emph` / `\\textit`)", italic_hits)
    report_block("5. Inline bold (`\\textbf` outside tables/headings)", bold_hits)
    report_block("6. Monotonous sentence openings (3x identical start)", monotony_hits)
    report_block("7. Defensive expressions (forbidden)", defensive_hits)
    report_block("8. Unverified/invented capitalized terms (not in .bib)", invented_term_hits)
    report_block("9. First-mention proper nouns lacking `(...)` or `, ...,` explanation", unexplained_term_hits)
    report_block("10. AI cliche vocabulary", cliche_hits)
    report_block("11. TikZ excessive box nodes & raster graphics", tikz_box_hits + raster_hits)
    report_block("12. Appendix minimalism violations", appendix_warnings)
    report_block("13. Missing citations or missing files", missing_cites + missing_files)
    if args.results:
        report_block("14. Numbers not found in local experiment records", unmatched_nums)
    report_block("15. Pending markers (`\\tbd` / `TODO` — informational)", markers)

    hard_failures = bool(
        style_guide_issues
        or missing_sections
        or dash_hits
        or punct_hits
        or italic_hits
        or bold_hits
        or monotony_hits
        or defensive_hits
        or invented_term_hits
        or unexplained_term_hits
        or cliche_hits
        or tikz_box_hits
        or raster_hits
        or appendix_warnings
        or missing_cites
        or missing_files
        or (args.strict_numbers and unmatched_nums)
    )
    print("\nOVERALL QUALITY GATE:", "FAIL" if hard_failures else "PASS")
    return 1 if hard_failures else 0


if __name__ == "__main__":
    sys.exit(main())
