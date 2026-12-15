---
name: literature-search
description: >-
  系统化多源文献检索、筛选、全文拉取精读与领域综述台账工具（从 future-work-search 独立抽离的纯文献检索模块，无缝联动 literature-intake）。先复用本地 Zotero / Obsidian / research-wiki 与已有台账，再覆盖 arXiv API、十大顶会（ICML、ICLR、NeurIPS、ACL、NAACL、EMNLP、ICCV、CVPR、AAAI、IJCAI，经 OpenAlex 与官网核验）、正反向引文追踪（Semantic Scholar / OpenAlex）、网页语义补盲及可选 Codex 协同检索，并对检索结果做防幻觉真实性硬校验；支持快速建账（catalog）、深度调研综述（survey，公开 PDF 经 curl + pdftotext 抽全文、≥95% 覆盖率精读并用 `[<key>:Lstart-end]` 行号溯源）与定向检索（targeted，如找顶会范文、Baseline 或评测协议），最后按需调用 literature-intake 同步存入 Zotero、Obsidian 与 research-wiki/。当用户说“搜文献”“检索相关论文”“查一下这个方向近一年的文章”“做个文献调研 / 文献综述”“找某个方向的顶会论文 / Baseline / Related Work 文献”“拉一份文献清单”时使用。要从文献局限或模块组合中破题找新 Idea 用 future-work-search；只验证单个具体 Idea 有没有人做过用 novelty-check；单篇已知论文直接入库用 literature-intake。
argument-hint: "[topic / 检索主题或具体需求] [— mode: survey|catalog|targeted] [— root: 项目根目录] [— slug: 台账子目录名] [— months: 12] [— venues: all|会议列表|off] [— venue-months: 12] [— min-relevant: 15] [— read: all|篇数|0] [— categories: cs.CL,cs.LG] [— cosearch: on|off] [— hooks: on|off] [— screen-model: 模型] [— read-model: 模型] [— intake: selected|all-read|none]"
---

# Literature Search（系统化多源文献检索与全文调研）

对 **$ARGUMENTS** 执行系统化文献检索、去重核验、分级筛选、公开 PDF 全文拉取精读与领域全景整理，并联动 `literature-intake` 入库。过程文档与汇报使用 **中文**，专业术语保留 **English**，所有时间窗口均换算为绝对起止日期（如 `2025-12-14 至 2026-12-14`）。

---

## 与相邻 Skill 的分工边界

| 需求场景 | 使用的 Skill |
|---|---|
| **搜集某方向/子问题的论文、摸清流派脉络、找 Related Work / 顶会范文 / Baseline、拉台账与全文精读** | **本 Skill（`literature-search`）** |
| 基于文献局限（`L`）、互补模块组合（`A+B`）或跨问题迁移（`X`）开多模型讨论组破题找新 Idea | `future-work-search`（可直接复用本 Skill 产出的 `<root>/search/<slug>/papers.tsv` 与 `research-wiki/txt/`） |
| 已有具体 Idea / 方法方案，严格核查近两年文献有没有人做过并打新颖分 | `novelty-check` |
| 已有单篇或几篇明确论文，直接查重并存入 Zotero + Obsidian + `research-wiki/` | `literature-intake`（本 Skill 第 6 步自动调用它完成入库） |

---

## 三种运行模式（`— mode:`）

1. **`survey`（默认：多源检索 + 全文精读 + 领域全景报告）**
   定范围 → 多源检索与防幻觉校验 → 摘要筛选（不足自动扩窗） → 集中拉取 PDF 与 `pdftotext` 抽全文 → 核心相关论文全文精读（覆盖率 ≥ 95%，可选一跳 `hooks` 补搜） → 输出带 `[<key>:Lstart-end]` 行号溯源的 `landscape.md` 综述报告 → 按 `--intake` 入库。
2. **`catalog`（快速检索建账与分类清单，不强制全文精读）**
   定范围 → 多源检索与防幻觉校验 → 摘要筛选与子方向归类 → 输出去重核验后的 `papers.tsv`、`abstracts/` 与基于摘要的概览 `landscape.md`（所有未读全文条目显式标 `[ABSTRACT-ONLY]`）。适合先快速摸底某方向近期发表体量与分布。
3. **`targeted`（定向精准检索）**
   面向具体工程或写作目标检索并精读全文，例如：
   - 为 `llm-paper-writer` 检索 4–6 篇**已正式录用的 CCF-A / 顶会同方向范文**（强制核验会议官方录用状态，排除纯预印本）；
   - 为 `idea-iteration` / `future-work-experiment` 检索同任务的**主流开源 Baselines、标准数据集、评测指标与官方代码库链接**；
   - 围绕 1–3 篇种子论文追踪其前序原始前提与后续全部施引改进工作。

---

## 五条铁律

1. **本地优先复用，绝不重复造轮子。** 联网前先查同项目已有 `<root>/search/*/papers.tsv`、`<root>/research-wiki/`（若项目已用下划线 `research_wiki/` 则直接沿用）、Obsidian（`lit_store.py check` / `obsidian-vault` MCP）与 Zotero（`zotero` MCP）。已在其他台账 `read_level=full` 的论文直接继承其 `txt/<key>.txt`、阅读行段与笔记。
2. **多源交叉检索 + 防幻觉真实性硬校验。** 组合 `arXiv API` + `十大顶会（OpenAlex）` + `正反向引文（Semantic Scholar / OpenAlex）` + `WebSearch` + 可选 `Codex 协同检索`。**凡由 `WebSearch` 或 Codex 返回的论文，必须经 arXiv / OpenAlex / 会议官方页面核实 ID 或链接真实存在且标题吻合后，才准写入 `papers.tsv`**，严禁未核验条目入账。
3. **没读全文不下深层结论，严格区分阅读程度。** 摘要只能决定“读不读”，不能用来断言具体机制细节、实验成败或局限。凡写入精读笔记 `notes/<key>.md` 或作为事实论据写入 `landscape.md` 的论文，必须读完 `txt/<key>.txt` 正文与附录（`(已读行数 + 参考文献行数) / 总行数 ≥ 95%` 方可标 `read_level=full`），并用 **`[<key>:Lstart-end]`** 标注原文行号；只读摘要的条目每次提及必须带 **`[ABSTRACT-ONLY]`**，拿不到全文的带 **`[FULLTEXT-MISSING]`**。
4. **合规获取全文，遇验证墙即停。** 仅从本地缓存、arXiv 或公开正式版开放获取渠道（ACL Anthology、PMLR、CVF、NeurIPS/AAAI/IJCAI 论文集、OpenReview、作者主页、Semantic Scholar / OpenAlex OA 直链）拉取 PDF；**遇到 CAPTCHA / 人机验证墙或付费墙立即停止，绝不绕过验证、绝不用盗版镜像**，统一登记到 `fulltext_requests.tsv` 请用户提供。
5. **克制且干净地联动 `literature-intake` 入库。** 检索阶段仅看标题/摘要筛掉的候选留在 `<sd>/papers.tsv`，不塞进 Zotero 污染文献库；仅按 `— intake`（默认 `selected`，即核心代表作与重点引用论文；或 `all-read` 全部已读全文论文）调用 `literature-intake` 同步写入 Zotero、Obsidian 与 `research-wiki/papers/`。

---

## 0. 参数与目录结构

| 参数 | 默认值 | 说明 |
|---|---|---|
| `topic` | 必填 | 检索主题、研究问题、种子论文或定向检索需求 |
| `— mode:` | `survey` | `survey`（检索+精读+全景综述）、`catalog`（仅建账筛选）、`targeted`（定向检索精读） |
| `— root:` | 当前工作目录 | 项目根目录，其下存放共享 `research-wiki/`（或已有 `research_wiki/`）与 `search/` |
| `— slug:` | 依 topic 自动生成英文短横线名 | 台账目录 `<sd>` = `<root>/search/<slug>/` |
| `— months:` | `12` | arXiv 检索窗口月数（`relevant` 不足 `min-relevant` 时自动扩至 `24`） |
| `— venues:` | `all` | 十大顶会（`ICML,ICLR,NeurIPS,ACL,NAACL,EMNLP,ICCV,CVPR,AAAI,IJCAI`）、自定义逗号列表或 `off` |
| `— venue-months:` | `12` | 顶会检索窗口月数（`targeted` 找顶会范文时可设为 `24` 或 `36`） |
| `— min-relevant:` | `15`（`targeted` 按目标篇数） | 窗口内 `relevant` 少于此数时将 arXiv 与协同检索扩窗至 24 个月补搜 |
| `— read:` | `survey`: `all`（超 25 篇时先精读核心 Top 15–20 并询问用户）；`catalog`: `0` | 第 4 步全文精读篇数上限 |
| `— categories:` | 依 topic 推断（如 `cs.CL,cs.LG,cs.AI`） | arXiv 学科分类过滤 |
| `— cosearch:` | `on`（`catalog` 快查可设 `off`） | 是否后台调用 `ask-codex`（`--search`）独立联网协同补搜 |
| `— hooks:` | `survey`: `on`；其余 `off` | 精读后是否顺着关键弱点/缺失基线/原始前提做一跳定向补搜 |
| `— screen-model:` / `— read-model:` | Claude: `sonnet` / `opus`；AGY: `flash` / `gemini-4-neon-high` | 批量初筛（>150 篇）与并行精读（>4 篇）使用的子进程模型 |
| `— intake:` | `selected` | `selected`（重点代表作入库）、`all-read`（全部 `full` 论文入库）、`none`（仅留台账暂不入库） |

### 目录与台账约定（与下游 `future-work-search` / `novelty-check` / `check_paper.py` 完全兼容）

```text
<root>/
├── research-wiki/                 # 共享全文与笔记库（若项目已有 research_wiki/ 则自动复用它）
│   ├── papers/<slug>.md           # literature-intake 生成的正式 wiki 页
│   ├── pdf/<key>.pdf              # 原始 PDF（校验 %PDF- 文件头）
│   ├── txt/<key>.txt              # pdftotext 纯文本（阅读覆盖率与 [key:Lstart-end] 行号唯一基准）
│   ├── txt/<key>.layout.txt       # pdftotext -layout 文本（用于对齐核对复杂实验表格）
│   └── inbox/                     # 用户手动补充受限 PDF 的投递目录
└── search/<slug>/                 # 本次检索台账目录，记为 <sd>
    ├── README.md                  # 检索目标、包含/排除边界、同义词、起止日期、筛选标准、检索统计
    ├── papers.tsv                 # 13 列标准去重总账（首列 arxiv_id，兼容全部下游脚本）
    ├── search_log.tsv             # 每次 API / Web / 本地检索的 query、时间窗、命中与新增日志
    ├── abstracts/<key>.md         # 候选论文元数据与摘要缓存
    ├── screening/                 # 候选 >150 篇时的分批初筛输入 batch_NN.md 与结果 result_NN.tsv
    ├── cosearch/                  # Codex 协同检索请求与原始返回存档
    ├── notes/<key>.md             # 单篇全文精读笔记（带 [key:Lstart-end] 溯源）
    ├── hooks.tsv                  # （可选）一跳延伸检索与引文回溯记录
    ├── fulltext_requests.tsv      # 公开渠道缺失全文的分级请求清单（blocking / deferred）
    └── landscape.md               # 领域文献全景综述报告（流派分类、方法与实验对比总表、阅读建议）
```

- **辅助脚本**：[`scripts/lit_search.py`](./scripts/lit_search.py) 封装了目录初始化、arXiv / OpenAlex / Semantic Scholar API 检索去重、防幻觉校验、PDF 下载 + `pdftotext` 抽取、阅读覆盖率登记与终验审计。
- **`papers.tsv` 固定 13 列（制表符分隔）**：
  `arxiv_id	date	title	last_author	sources	screen	read_level	txt_lines	lines_read	refs_lines	coverage	venue	url`
  （无 arXiv ID 的顶会或外部论文主键统一命名为 `ext-<venue><year>-<firstauthor>-<word>`，如 `ext-iclr2026-chen-routing`。）

---

## 标准执行工作流（6 步）

### Step 1：初始化目录与锁定检索边界

1. **初始化台账与共享 `research-wiki`**：
   运行 [`scripts/lit_search.py`](./scripts/lit_search.py) 初始化目录（若断点续跑，先读已有 `<sd>/README.md` 与 `papers.tsv`）：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py init --root "<root>" --slug "<slug>"
   ```
2. **编写 `<sd>/README.md` 检索方案**：
   - **原始需求与运行模式**：照录用户检索目标，明确 `mode`（`survey` / `catalog` / `targeted`）。
   - **包含边界 vs 排除边界**：列出核心问题、方法族、任务设定，以及容易混入但应排除的同名/远隔方向。
   - **检索词矩阵**：拆出 3–6 组英文核心术语、同义词与缩写组合（区分问题词、机制词、评测/基准词）及目标 arXiv 分类。
   - **绝对时间窗与目标会议**：写出精确起止日期（如 `2025-12-14 .. 2026-12-14`）和会议范围。
   - **筛选判准（二值/三档可检验标准）**：明确写出什么算 `relevant`（直接研究该核心问题或核心机制）、什么算 `maybe`（近邻设定或重要背景方法）、什么算 `irrelevant`。

---

### Step 2：多源互补检索与防幻觉入账（细则见 [`references/search_sources.md`](./references/search_sources.md)）

按“先本地、再结构化 API、后语义网页与协同补盲”依次检索，所有查询记入 `<sd>/search_log.tsv`，去重论文入 `<sd>/papers.tsv`：

1. **本地四处先查**：
   - 查同项目已有台账：`rg -i "<核心词正则>" <root>/search/*/ <root>/research-wiki/ <root>/research_wiki/`（已 `read_level=full` 的直接把记录和已读状态迁入本次 `papers.tsv`）；
   - 查本地项目与 Obsidian：`python3 .claude/skills/literature-intake/scripts/lit_store.py check --project "<root>" --title "<关键词>"`（若配有 `obsidian-vault` MCP，也可配合 `search_notes`）；
   - 查 Zotero：若配有 `zotero` MCP，调用 `zotero_search_items` 搜索相关收藏条目并并入台账。
2. **arXiv 多角度布尔检索**：
   构造 3–6 组多角度 `AND` 查询，调用脚本拉取并自动去重缓存摘要（请求间隔 ≥ 3 秒）：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py arxiv \
     --sd "<sd>" --query 'all:"model editing" AND (all:"lifelong" OR all:"sequential")' \
     --categories "cs.CL,cs.LG" --months 12 --max-results 200
   ```
3. **十大顶会专项检索（`— venues` 非 `off` 时）**：
   通过 OpenAlex API 按十大顶会（ICML / ICLR / NeurIPS / ACL / NAACL / EMNLP / ICCV / CVPR / AAAI / IJCAI）及发表时间过滤主会、Findings 与 Datasets & Benchmarks（若 `mode=targeted` 要求纯 CCF-A 主会已录用范文，在筛选时进一步到 ACL Anthology / OpenReview / PMLR 核验主会录用状态）：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py openalex \
     --sd "<sd>" --query "sequential model editing" --venues "all" --months 12
   ```
4. **正反向引文图谱追踪**：
   选定 1–3 篇高度贴题的核心种子论文（避开 >300 引用的泛枢纽综述），用脚本拉取近 24 个月正向施引（`citations`）及关键反向基础引文（`references`）：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py citations \
     --sd "<sd>" --paper-id "ARXIV:2402.12345" --direction both --months 24
   ```
5. **`WebSearch` 语义补盲 + 可选 Codex 独立协同检索（`— cosearch: on`）**：
   - 主会话用 `WebSearch` 搜索 Google Scholar / OpenReview / ACL Anthology / PMLR / GitHub / 最新放榜尚未进 OpenAlex 索引的顶会论文与技术报告；
   - 开启 `— cosearch: on` 时，将检索需求与已知部分 ID 写入 `<sd>/cosearch/request.md`，后台调用 `ask-codex`：
     ```bash
     python3 .claude/skills/ask-codex/scripts/codex_exec.py start \
       --search --cwd "<root>" \
       --prompt-file "<sd>/cosearch/request.md" \
       --dir "<sd>/cosearch/codex" \
       --effort high
     ```
   - **防幻觉硬校验（必做）**：对 `WebSearch` 和 Codex 返回的每一篇新候选，运行 `lit_search.py verify` 在 arXiv / OpenAlex 官方接口核实真实存在且标题匹配后方可入账（会议新放榜未入 OpenAlex 的，须通过官方论文集 URL 核验标题与作者后再入账；校验失败的一律丢弃，Codex 报错则如实记录，绝不编造结果）。

---

### Step 3：摘要分级筛选与自动扩窗

1. **统一标准筛选**：对照 `<sd>/README.md` 中的标准，逐篇阅读 `<sd>/abstracts/<key>.md`，在 `papers.tsv` 的 `screen` 列填入 `relevant`、`maybe` 或 `irrelevant`。
2. **大规模候选并行分批初筛（未筛候选 > 150 篇时）**：
   - 将未筛论文按每批 30–50 篇导出为 `<sd>/screening/batch_NN.md`（含 `key + date + venue + title + abstract`）；
   - 并行启动子 agent（Claude Code 用 `Agent(model="sonnet")`；Antigravity 用 `invoke_subagent` `research` `Model: "flash"` 或 `agy_exec.py --model gemini-4-neon-high`）输出 `arxiv_id\tscreen\treason` TSV 至 `<sd>/screening/result_NN.tsv`，校验 ID 无遗漏后写回 `papers.tsv`；
   - **主持人抽查**：从 `relevant`、`maybe`、`irrelevant` 每档随机抽查约 8 篇复核；若某档误判率 > 15%，收紧提示重筛该批。
3. **不足自动扩窗**：若当前窗口内 `relevant` 论文少于 `min-relevant`（默认 15），自动将 arXiv 检索与协同检索时间窗扩至 **24 个月** 补搜并筛选（顶会窗口保持 `venue-months` 不变，除非用户同意同扩）。
   - *注：若 `— mode: catalog`，完成本步后直接跳至 **Step 5** 生成分类目录与概览报告。*

---

### Step 4：全文获取、≥95% 覆盖率精读与顺藤摸瓜补搜（细则见 [`references/fulltext_and_reading.md`](./references/fulltext_and_reading.md)）

对选定精读的 `relevant` 论文（默认全部实质相关的核心论文；若超过 25 篇且用户未指定 `— read: all`，先按贴题度、会议录用级别与代表性精读 Top 15–20 篇并在汇报中列出其余待读清单）：

1. **主持人集中下载 PDF 与抽取 `txt/`（防并行触发 429 限流）**：
   - 先查本地 `research-wiki/txt/<key>.txt`、`lit_store.py check` 与本机 `~/Zotero/storage/`；
   - 本地未命中时，用 `lit_search.py fetch-pdf` 串行拉取公开 PDF（自动校验 `%PDF-` 头、用 `pdftotext` 生成 `txt/<key>.txt` 与 `txt/<key>.layout.txt`、校验文本 ≥ 5000 字节并回填 `papers.tsv` 的 `txt_lines`）：
     ```bash
     python3 .claude/skills/literature-search/scripts/lit_search.py fetch-pdf --sd "<sd>" --keys "2501.01234,2503.05678"
     ```
   - 公开渠道失败或遇人机验证墙的论文自动记入 `<sd>/fulltext_requests.tsv`（核心必读标 `blocking`，次要线索标 `deferred`）；将 `blocking` 清单合并为一条消息请用户把 PDF 放入 `<wiki>/inbox/`，切勿拿摘要冒充全文。
2. **分段全文精读（覆盖率硬门槛 ≥ 95%）与笔记撰写**：
   - 分段（每次约 800 行）通读 `<wiki>/txt/<key>.txt` 全文（含引言、方法公式、实验主表/消融表、局限与附录；仅 References 参考文献列表可定位起止行后跳过，复杂表格配合 `.layout.txt` 核对列对齐）；
   - 运行 `lit_search.py mark-read` 如实登记 `lines_read` 与 `refs_lines`，**校验 `(已读行数 + 参考文献行数) / txt_lines ≥ 0.95` 后方可置 `read_level=full`**；
   - 按 [`references/fulltext_and_reading.md`](./references/fulltext_and_reading.md) 模板撰写 `<sd>/notes/<key>.md`（含核心 claim、方法机制与关键公式、实验设置/数据集/开源代码链接、关键实验数字、局限与未解边界、全部事实论据标明 `[<key>:Lstart-end]` 行号）。
   - **多篇并行精读（待读 > 4 篇时）**：完成集中下载后，可并行启动子 agent（Claude Code 用 `Agent(model="opus")`；Antigravity 用 `invoke_subagent` `research` 或 `agy_exec.py --model gemini-4-neon-high`）每进程精读 1–2 篇 `txt/<key>.txt` 输出笔记；**主持人必须核对其实际读取行段覆盖率 ≥ 95%，并用 `rg -n` / `Read` 每篇至少抽查 2 处 `[<key>:Lstart-end]` 行号与原文一致**后才落盘更新 `papers.tsv`。
3. **可选一跳延伸检索（`— hooks: on` 时）**：
   - 若精读多篇论文发现它们共同依赖某篇更早的原始前提论文、存在实验结论直接冲突、或某子方向明显缺了一类最新对照，提取高优检索式记入 `<sd>/hooks.tsv`，补搜并按本步标准读完全文。

---

### Step 5：撰写领域全景综述报告（`<sd>/landscape.md`）与自动化终验

汇总全部检索与精读产出，生成结构清晰、可溯源的 `<sd>/landscape.md`：

1. **`landscape.md` 必备结构**：
   - **检索覆盖概览**：检索主题、起止日期、各来源命中数、初筛 `relevant / maybe / irrelevant` 统计、全文精读篇数与未获全文篇数。
   - **研究脉络与流派分类（Taxonomy）**：按核心技术路线或子问题将 `relevant` 论文划分为 2–5 个清晰流派，阐明各流派的核心假设、演进关系与分歧点。
   - **核心论文多维对比总表**：列明 `Key | 年份/会议 | 代表方法 | 核心机制 | 数据集与评测指标 | 开源代码 | 关键结论与局限 [key:Lstart-end]`。
   - **共性实验标准与开源资产清单**（方便下游做实验或写论文直接复用）：高频基准数据集、主流对比 Baselines、标准评测指标、已确认可用的官方代码仓库。
   - **方法边界、分歧与开放问题（基于实证原文）**：总结已读论文中暴露出的共性瓶颈、评测盲区或相互矛盾的实验观测（必须附 `[<key>:Lstart-end]`）。
   - **重点阅读推荐清单**：按“必读奠基/标杆作”“最新 SOTA 代表作”“近邻参考”给出阅读优先级建议。
2. **自动化确定性终验（交付前必跑）**：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py audit --sd "<sd>"
   ```
   确保：① `papers.tsv` 格式合法且无重复主键；② 所有 `read_level=full` 论文的 `txt/<key>.txt` 存在、≥ 5000 字节且 `coverage ≥ 0.95`；③ `notes/*.md` 与 `landscape.md` 中所有 `[<key>:Lstart-end]` 对应的 `txt/<key>.txt` 真实存在、`end ≤ txt_lines` 且该文为 `full`；④ 凡 `read_level != full` 的论文 `key` 在 `landscape.md` 出现的每一行都显式标有 `[ABSTRACT-ONLY]` 或 `[FULLTEXT-MISSING]`。

---

### Step 6：按需联动 `literature-intake` 入库与向用户汇报

1. **执行文献入库（按 `— intake` 参数）**：
   - `selected`（默认）：将 `landscape.md` 中列为重点代表作（或 `targeted` 模式命中的目标论文）且已全文精读的论文，按 [`literature-intake`](../literature-intake/SKILL.md) 流程依次执行三处查重（`lit_store.py check` + `zotero_search_items`），同步存入 **Zotero 项目同名 Collection（含 PDF）**、**Obsidian 中文总结笔记** 与 **`research-wiki/papers/<slug>.md`（填齐全部小节，不留 `_TODO`）**；
   - `all-read`：将本次 `papers.tsv` 中全部 `read_level=full` 的论文按 `literature-intake` 批量入库（注意单次请求间隔，防 arXiv 429）；
   - `none`：仅保留 `<sd>/` 台账与 `research-wiki/pdf,txt` 缓存，暂不写入 Zotero / Obsidian。
2. **向用户结构化汇报**：
   - 检索范围、时间窗、各数据源（本地 / arXiv / 十大顶会 / 引文 / Web / Codex）命中与筛选漏斗统计；
   - 领域流派核心结论与 Top 代表作速览（附 `[<key>:Lstart-end]` 关键依据）；
   - 产物文件路径（`<sd>/landscape.md`、`<sd>/papers.tsv`、`<sd>/notes/`）与三处入库状态表（Zotero / Obsidian / `research-wiki`）；
   - 若有未获取到的 `blocking` 全文（`fulltext_requests.tsv`），清晰列出并提示投递到 `research-wiki/inbox/`。
