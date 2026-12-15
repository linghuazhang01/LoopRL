# 检索与筛选的细节

用于 `SKILL.md` 第 2 步（及 3.5 / 4B.2 / 第 6 步补充检索）。原则：只找与核心问题直接相关论文，不用宽 query 或高施引枢纽论文撑大台账。手工记录进 `landscape.md`，每次检索尝试（含 query、来源、时间窗、命中数及失败原因）追加记入 `<sd>/search_log.tsv`，去重后的论文记入 `<sd>/papers.tsv`（摘要存 `<sd>/abstracts/<key>.md`）。

## 1. 本地优先：台账、`research-wiki`、Zotero 与 Obsidian

- 先用 `rg -i "<核心词正则>" <root>/search/*/` 检索同项目已有台账与 `abstracts/`；其他台账里已 `read_level=full` 的论文直接继承其 `research-wiki/txt/<key>.txt`、阅读行段与 `notes/`；
- 运行 `python3 .claude/skills/literature-intake/scripts/lit_store.py check --project <root> --title "<关键词>"` 查项目 `research-wiki/papers/` 与 Obsidian Vault；若配有 Zotero MCP，调用 `zotero_search_items` 检索用户 Zotero 收藏，命中的相关论文并入 `<sd>/papers.tsv`。

## 2. arXiv 检索

- 构造 3–6 组多角度（问题、方法、核心机制同义词）`AND` 检索式，通过 arXiv Atom API（`https://export.arxiv.org/api/query?search_query=...&sortBy=submittedDate&sortOrder=descending&max_results=100`，请求间隔 ≥ 3 秒防限流；限流时切 OpenAlex `https://api.openalex.org/works`）拉取近 `<months>` 个月结果；
- 总命中在几百篇内时翻页取全；上千篇说明 query 过宽，须收窄后再入账。

## 3. 十大顶会检索（`— venues` 非 `off` 时）

- 通过 OpenAlex Works API（按十大顶会 ICML / ICLR / NeurIPS / ACL / NAACL / EMNLP / ICCV / CVPR / AAAI / IJCAI 的 source ID 或会议全称 + 发表日期 `from_publication_date` 过滤）检索近 `<venue-months>` 个月主会、Findings 与 Datasets & Benchmarks（不含 workshop）；
- 有 arXiv 版本的归入对应 arXiv ID 并填 `venue` 列；无 arXiv 版本的按 `ext-<会议简称年份>-<一作姓氏>-<核心词>` 命名主键并记录会议 PDF / 页面 `url`；OpenAlex 尚未收录的当年新放榜会议用 `WebSearch` 与 Codex 协同检索补齐，写入定稿文档前到会议官网 / OpenReview / ACL Anthology 核实会名与年份。

## 4. 正向施引追踪

- 选 1–3 篇核心种子论文（避开 >300 施引枢纽论文），通过 Semantic Scholar Graph API（`https://api.semanticscholar.org/graph/v1/paper/ARXIV:<id>/citations?fields=title,year,publicationDate,externalIds,venue,openAccessPdf,abstract`）或 OpenAlex `cites:` 拉取近 24 个月施引论文写入 `papers.tsv`。

## 5. `WebSearch` 全网语义补盲 + Codex 协同检索

- **主会话 `WebSearch`**：搜 Google Scholar / Semantic Scholar / OpenReview / ACL Anthology / PMLR / CVF / 技术报告（补摘要布尔检索搜不到正文细节与新放榜顶会的盲区）。
- **Codex 独立联网协同检索（`— cosearch: on` 时后台并行）**：
  将检索要求（核心问题、应排除方向、起止日期、十大顶会要求及已知部分 ID）写入 `<sd>/cosearch/cs-domain/request.md`，后台运行：
  ```bash
  python3 .claude/skills/ask-codex/scripts/codex_exec.py start \
    --search --cwd <root> \
    --prompt-file <sd>/cosearch/cs-domain/request.md \
    --dir <sd>/cosearch/cs-domain/codex \
    --effort high
  ```
- **防幻觉硬校验**：`WebSearch` 与 Codex 返回的每一篇候选，必须在 arXiv 摘要页、OpenAlex 或会议官方页面核对 ID/链接真实存在且标题一致后，才准写入 `<sd>/papers.tsv`（校验不通过的严禁入账）。Codex 调用失败如实记入 `README.md`，绝不编造结果。

## 6. 筛选与扩窗

- 先在 `README.md` 写明 `relevant / maybe / irrelevant` 二值化标准，所有批次共用。
- 候选超 ~150 篇时，将未筛论文的 `arxiv_id + title + abstract` 拆成每批 30–50 篇写入 `<sd>/screening/batch_NN.md`，并行启动子 agent 初筛：
  - **Claude Code** 按 `— screen-model`（默认内置 `Agent(model: "sonnet")`，不用 `haiku`），写 `<sd>/screening/result_NN.tsv`；
  - **Antigravity** 按 `— screen-model` 用只读进程 `agy_exec.py start --model <screen-model> --cwd <root> --dir <sd>/screening/worker_NN --prompt-file ...`（默认 `gemini-4-neon-high`，不要用 `invoke_subagent` 的 `inherit`；因 `agy_exec.py` 禁写文件，要求其在回复正文直接输出 `arxiv_id\tscreen\treason` 纯 TSV，由主持人校验 ID 完整无重后存为 `screening/result_NN.tsv` 并写回 `papers.tsv`）；
  - 主持人从每档随机抽查约 8 篇；若宽严失真则调整提示重筛。
- 统计窗口内 arXiv `relevant` 篇数：少于 `min-relevant`（默认 20）时将 arXiv 检索与 Codex 协同检索扩窗至 24 个月补搜再筛；顶会窗口保持 `venue-months` 不扩。
