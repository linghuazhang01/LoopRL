---
name: future-work-search
description: >-
  从近一年 arXiv 和十个顶会（ICML、ICLR、NeurIPS、ACL、NAACL、EMNLP、ICCV、CVPR、AAAI、IJCAI）的论文里找可做的 idea，或验证一个 idea 有没有被做过、够不够新。先查本地 Zotero / Obsidian / 已有台账，再查 arXiv、顶会、施引、WebSearch（公开 PDF 经 curl + pdftotext 统一存入 research-wiki/），Codex 协同检索补漏；所有相关论文读全文并用行内 `[<key>:Lstart-end]` 溯源。覆盖单篇局限 L、设计极简与互补模块组合拼接 D（A+B）、跨论文重构与当前方法外迁其他问题组合落地 X/D-out（A_源+B_目标）；向多模型讨论组直接开放论文原文 `txt/` 与 L/D/X 轻导航原料，在单一合并讨论组内完成“原文直读—自由破题（不限个数）—8 透镜扫盲—交叉对抗攻击与机制优化—两两排序”；严格遵守否定证据的 Domain 邻近性铁律（严禁拿远隔 domain 经验结论否定本 domain 新颖性或可行性）；经质量粗筛取 Top-K（默认 10）进入 novelty-check 跨窗口全文查新（<6 分严格淘汰）与工程预检，最终输出按 4 种主 claim 类型分支、可直接接下游 idea-iteration 的定稿文档。用户说“找 future work”“找 idea”“这个方向还有什么没解决的”“从局限找 idea”“模块组合 A+B”“把当前方法迁移到其他问题”“这个 idea 有没有人做过”“够不够新”“idea 验证”，或作为 future-work-pipeline 第一阶段时使用，即使没提 skill 名字。从大佬课题组找 idea 用 idea-discovery；只查单个具体方法有没有人做过用 novelty-check；只评估 idea 价值用 idea-evaluator。
argument-hint: "[domain] [— idea: 文件或文字，可多次] [— root: 项目根目录] [— months: 12] [— venues: all] [— venue-months: 12] [— min-relevant: 20] [— read: all|篇数] [— components: 4] [— top-k: 10] [— novelty-min: 6] [— outward: off|on] [— categories: cs.CL,cs.LG] [— reviewers: codex,agy,claude] [— screen-model: 模型] [— read-model: 模型] [— cosearch: on|off] [— intake: final-only|all-read] [— pipeline-file: 路径]"
---

# Future Work / Idea Search

对 **$ARGUMENTS** 执行。中文写作，专业术语保留 English，日期写绝对值（“近 N 个月”要算出起止日期）。

**两种模式：**

- **找 idea**（默认，给 domain）：第 1–8 步。定锚点 → 检索筛选 → 核心精读与 Hook 扩展 → 轻导航原料与原文索引 → 单组“原文直读—自由出题—对抗优化—排序” → 质量粗筛与 Top-K → `novelty-check`（`<6` 淘汰）与工程预检 → 写定稿文档、入库、终验与汇报。
- **idea 验证**（给了 `— idea:`，或问某个 idea 够不够新）：见 `references/idea-verify.md`（I1–I7；I6 第 1 轮必须加 `--search`）。

**出题框架：3 入口（灵感来源）× 4 主 claim 类型（论文最终证什么）**

- **3 个入口（共享同一讨论组与排序池）：**
  1. **`L`（单篇局限）：** 原文读出的局限（【推断】）、作者自认局限与失败（【作者】）、未解释现象（【现象】）。
  2. **`D`（设计替换、极简减法与本域模块组合 `A + B`）：** 关键组件（网络层、loss、**数据构造、采样、训练配方、推理策略、评测协议，直至“整体方法”级**）的三类构造：
     - **本问题内互补模块组合拼接（`A + B`）**：不同模块分别解除当前问题的不同子瓶颈或处于互补 trade-off，通过明确接口耦合或联合训练消除硬拼冲突、实现协同增益；
     - **跨领域同构组件替代**：借外部成熟机制替换本域薄弱组件；
     - **做减法**：去掉冗余重模块或换成最简替代。高 Demand 的 `L` 障碍共享 `4B.2` 外部检索名额。
  3. **`X`（跨论文重构与方法跨问题迁移拼接 `A_源 + B_目标`）：** 单篇看不见的发现——**跨论文冲突/协议错位**、**多方法族共用默认前提与结构反例**、**等价归约新自由度**，以及**将当前方法迁移到其他问题上并与目标问题原生模块/约束组合拼接实现落地（`A_源方法 + B_目标问题模块`，含方法前提 × 新工况硬约束碰撞）**（只给源方法未定目标问题且开启 `— outward: on`、或题目要求找外迁落地场景时，进 `D-out` 独立排序；题目已定目标场景直接进主池 `X`）。
- **作者写的 future work（参考）：** 仅用来佐证问题（标 `+FW`）、提示竞争或回原文挖背后障碍；空泛扩展不立项。
- **4 种主 claim 类型：** `性能增益`（胜过基线）、`竞争解释`（机理诊断/冲突调和）、`实际等效`（做减法在预设容差内打平并降本）、`测量效度`（新评测/指标更好预测独立外部效标）。

**五条底线：**

1. **没读全文不下结论。** 除第 2 步筛摘要外，凡写入笔记、总账、候选、idea 文档或支撑/反驳判断的论文，必须全文读完（覆盖率 ≥ 95%），严禁摘要顶替。
2. **用单表 + 内联行号替代重型图谱。** 状态与分数只存于 **`ideas_index.json`**，检索与阅读台账存于 **`papers.tsv`**，论据直接写 **`[<key>:Lstart-end]`**（标明角色：`出发点 / 裂缝 / 来源结果 / 已有覆盖`），终验逐一核对原文存在、读全且行号未越界。
3. **原文直达为主、`L/D/X` 为辅。** 第 4.2 步向讨论组直接开放核心与外部论文的 `txt/` 与 `notes/`；R1 自由破题不设个数上限或下限，仅以通用 4 关底线卡质量。
4. **先打通对抗优化，再严卡新颖性与工程闸门。** 第 4.2 步内完成交叉攻击与机制修补；第 5 步取消机械分桶，仅做质量粗筛取 Top-K；第 6 步用 `novelty-check` 严卡 `< novelty-min`（默认 `<6`）淘汰。
5. **跨模型查证与否定证据的 Domain 邻近性铁律。** 协同检索与多模型讨论组共同审视；成员引用一律回原文核对，不按票数定对错。**检索可宽（含脱域搜同构机制），但否定新颖性或否定可行性必须严格按 Domain 与机制等价性分级**：
   - **本 domain 同设定（或换任务学名但操作对象/信息/算子/约束/终点逐项数学等价的同构先例）**：唯一可直接判某条 Claim 已被覆盖（`ABANDON` / `<6` 分）或同设定已证伪的一等否定证据；
   - **紧邻 domain**（共享底层操作但目标设定不同，如 PEFT / Unlearning 之于 Model Editing）：判新颖性时算近邻参考（须写清消除了哪项迁移障碍或 `A+B` 耦合差异，若 delta 过薄可判 `CAUTION`）；判可行性时须先核实两域共享同一失效前提；
   - **远隔 domain**（任务动力学隔得很远，如拿 RSI 经验结论去否定 Model Editing）：**严禁拿远域经验负结果扣减新颖分、判撞车或直接淘汰候选**（仅当指出与任务无关的定理级不可能性或结构性零梯度死锁时，记为下游 `iter-0` 单 batch 探针核查项）。

## 0. 参数与目录

| 参数 | 默认 | 说明 |
|---|---|---|
| domain | 默认必填；验证可省 | 模糊词先写出你的理解（问题、方法族、设定）继续 |
| `— idea:` | 无 | 进 idea 验证模式；文字或文件路径，可写多次 |
| `— root:` | 当前工作目录 | 下放 `research-wiki/` 和 `search/` |
| `— months:` / `— venue-months:` | 12 / 12（验证 24） | arXiv 窗口（不够可扩至 24）；顶会窗口固定 |
| `— venues:` | `all` | 十大顶会或逗号列表；`off` 时跳过顶会专项检索 |
| `— min-relevant:` | 20 | 少于此数扩 arXiv 窗口至 24 个月 |
| `— read:` | `all`（不限） | 第 3 步精读篇数上限（默认不限篇数，贴题且有实质贡献的 `relevant` 全部全文精读；显式传整数时取前 N 篇，不含 3.5 / 4B.2 / 6 必读） |
| `— components:` | 4 | 4B.2 外部找替代的组件与高 Demand `L` 障碍总上限 |
| `— top-k:` | 10 | 两池合计的首批送检数与最终推荐数上限 K（宁缺毋滥；缺额按第 6 步有界递补） |
| `— novelty-min:` | 6 | `novelty-check` 通过线（`< novelty-min` 或 `ABANDON` 一律淘汰） |
| `— outward:` | `off`（若题目要求找外迁落地场景自动置 `on`） | `on` 时 4.1 另做 `D-out` 外迁探索（最多 3 个场景，独立排） |
| `— categories:` | 依 domain 推断 | arXiv 分类过滤 |
| `— reviewers:` | `codex,agy,claude` | **全员最高推理强度**：`codex`（`gpt-6.3-astra`，回退 `gpt-6-astra`，`effort=max`）、`agy`（`gemini-4-carbon-high`，Carbon 最高档）、`claude`（Fable 5.2，`effort=max`）；主持人主会话：Claude Code 用 **`Claude Opus 5.5`（`effort=max`）**，Antigravity 用 **`gemini-4-carbon-high`（Carbon 最高档）** |
| `— screen-model:` / `— read-model:` | Claude: `sonnet` / `opus`；AGY: `gemini-4-neon-high` / `gemini-4-neon-high` | 第 2 步初筛 / 第 3 步并行精读子 agent 模型（可传如 `opus`、`fable`、`gemini-4-neon-xhigh`、`gemini-4-carbon-high` 等） |
| `— cosearch:` / `— intake:` | `on` / `final-only` | `intake`: `final-only`（仅定稿引用入库）或 `all-read` |
| `— pipeline-file:` | `<root>/pipelines/<domain-slug>.md` | pipeline 状态文件路径 |

```
<root>/
├── research-wiki/                 # 本地全文与笔记共享缓存：papers/<slug>.md  pdf/<key>.pdf  txt/<key>.txt  inbox/
└── search/<domain-slug>/          # 记为 <sd>
    ├── README.md                  # 题目（硬锚点 vs 文献惯例）、范围、窗口、筛选标准、步骤进度、检索覆盖
    ├── papers.tsv  search_log.tsv  landscape.md  fulltext_requests.tsv  hooks.tsv
    ├── abstracts/  screening/  cosearch/<name>/  notes/<key>.md
    ├── limitations.md             # 原文索引清单 + L 局限导航账 + X 综合表 + 作者 FW 分流表
    ├── components.md              # D 组件表（含本域 A+B 互补配对）+ 外部替代设计摘要
    ├── ideas_index.json           # 单一状态源（route、claim_type、status、done_before、novelty_score、rank 等）
    ├── pairs.tsv  history.md      # 两两比较记录与跨运行查重
    ├── idea_log.md  candidates.md # 全部候选记录表与粗筛/工程预检表
    ├── novelty/<idea-id>/         # 第 6 步按候选隔离的 NOVELTY_DOSSIER.md、NOVELTY_REPORT.md
    ├── discussion/ideation/       # 第 4.2 步唯一多轮讨论组（R1 出题 + R2 攻击优化排序 + 可选 R3 + decisions.md）
    └── ideas/  README.md  IDEA-NN-<slug>.md
```

**开始前：** 读 `<root>/CLAUDE.md`；确保 `<root>/research-wiki/{papers,pdf,txt,inbox}` 存在（有 `research_wiki.py` 时可用 `init`）；断点续跑先读 `README.md` 与 `papers.tsv`；成员含 `claude` 时先测 `claude auth status`。下文 `<sd>` = `<root>/search/<domain-slug>`，`LIT_STORE=.claude/skills/literature-intake/scripts/lit_store.py`，Obsidian 默认 `VAULT_DIR=~/Desktop/Project/Notes`。
- **`papers.tsv` 标准列（制表符分隔，首列 `arxiv_id` 兼容下游 `check_paper.py`）：**
  `arxiv_id	date	title	last_author	sources	screen	read_level	txt_lines	lines_read	refs_lines	coverage	venue	url`
  （无 arXiv ID 的顶会/外部论文主键统一按 `ext-<venue><year>-<firstauthor>-<word>` 命名，如 `ext-acl2025-smith-routing`。）

## 全文规则（各步通用，细节见 `references/fulltext.md`）

1. **取全文顺序：** 先查本地（`research-wiki/txt/<key>.txt` → `lit_store.py check` 查项目与 Obsidian → Zotero MCP / 本机 `~/Zotero/storage/` 现成 PDF）→ 联网用 `curl -sSLf` 拉取 arXiv PDF（`https://arxiv.org/pdf/<id>`）或会议/作者主页公开正式版 PDF（ACL Anthology、PMLR、CVF、NeurIPS/AAAI/IJCAI 论文集；遇人机验证墙即停，不用镜像、不绕过验证）。校验 `%PDF-` 文件头后存入 `research-wiki/pdf/<key>.pdf`，用 `pdftotext` 生成 `research-wiki/txt/<key>.txt`（阅读与行号基准，须 ≥ 5000 字节）和 `pdftotext -layout` 生成 `research-wiki/txt/<key>.layout.txt`（核对实验表对齐）。
2. **都失败时：** 写入 `<sd>/fulltext_requests.tsv`，分级 `blocking`（核心精读/候选查新/反例裁决在等）或 `deferred`；将未询问的 `blocking` 项合并一条消息请用户放到 `<root>/research-wiki/inbox/`。等待期依赖结论写“待定”；用户确认拿不到时标 `unavailable`，文档出现该 `key` 的每一行标 `[FULLTEXT-MISSING]`，结论写“未核实”。

## 1. 定检索范围与两级锚点

1. **抄录题目：** 用户 topic 原话照抄进 `README.md` 的 `## 题目`。
2. **拆分“问题硬锚点”与“文献默认惯例”（2–4 条可二值判断锚点）：**
   - **问题硬锚点（不可破坏）：** 定义核心目标与用户明定的硬约束；
   - **文献默认惯例（允许被打破）：** 现有主流常见做法（如特定模型族、监督形式、离线假设），供第 4 步挑战。
3. **展开 domain：** 在 `## 范围` 与 `## 窗口` 写核心问题、方法族、紧邻 domain vs 远隔 domain 边界、同义词、分类、起止绝对日期与会议列表（开 `— outward: on` 时列出拟考察的 2–3 个目标场景）。

## 2. 检索与筛选（细节见 `references/search.md`）

检索过程记入 `<sd>/search_log.tsv` 与 `landscape.md`，去重后的论文写入 `<sd>/papers.tsv`（摘要缓存在 `<sd>/abstracts/<key>.md`）。

1. **本地优先：** 查 Zotero MCP、`lit_store.py check`（Obsidian 与 `research-wiki/papers/`）、以及同 `<root>/search/*/` 其他台账（`rg` 检索）；其他台账已 `read_level=full` 的直接继承其 `txt/`、`notes/` 与阅读行段。
2. **arXiv + 顶会 + 施引 + WebSearch/Codex：**
   - **arXiv API**（3–6 组多角度 `AND` 式，覆盖近 `<months>` 个月）与 **`— venues` 十大顶会**（通过 OpenAlex API 按会议过滤近 `<venue-months>` 个月主会/Findings/D&B）；
   - **正向施引**：选 1–3 篇核心种子（避 >300 施引枢纽）通过 Semantic Scholar / OpenAlex API 拉取近 24 个月施引文献；
   - **`WebSearch` + Codex 协同检索**：主会话用 `WebSearch` 补综述、最新放榜未入库顶会与 Tech Report；`— cosearch: on` 时后台调用 `ask-codex`（`codex_exec.py start --search --cwd <root> --dir <sd>/cosearch/cs-domain`）独立联网补搜最多 40 篇——**所有搜回的论文必须在 arXiv / OpenAlex / 会议官网核实真实存在且标题吻合后才准写入 `papers.tsv`**。
3. **筛选与扩窗：** `README.md` 写明 relevant / maybe / irrelevant 标准。超 150 篇将摘要拆成每批 30–50 篇放 `<sd>/screening/batch_NN.md`，按 `— screen-model` 启动并行子 agent 筛（**Claude Code 默认 `Agent(model="sonnet")`；Antigravity 默认 `agy_exec.py --model gemini-4-neon-high`，要求子进程直接在回复正文输出 `arxiv_id\tscreen\treason` 纯 TSV，由主持人校验后落盘写入 `papers.tsv`**），主持人每档随机抽查约 8 篇。窗口内 arXiv `relevant` 少于 `min-relevant`（20）时扩至 24 个月补搜；顶会窗口不扩。

## 3. 全文精读 & 3.5 顺着弱点扩展

**核心精读 + 原始前提回溯：** 将 `relevant` 中贴题度高、实质贡献大的论文**全部全文精读**（同作有会议版读 camera-ready；仅当显式指定 `— read: N` 时按贴题度与实质贡献取前 N 篇）；若多篇沿用同一关键前提或引文指向相冲的原始观测，可一跳回溯，补充精读 1–2 篇原始证据（年份非硬约束时可出窗；显式设 `read` 上限时可替换同质新作；3.5 / 4B.2 / 6 必读另计）。

1. **继承与集中下载：** 先查 `lit_store.py check` 与本地缓存；未下载的**先由主持人集中下载 PDF 并用 `pdftotext` 备齐 `research-wiki/txt/<id>.txt`，避免并行请求 429**。
2. **全文精读与笔记：** 分段 `Read`（每次约 800 行，仅参考文献列表跳读）读完正文与附录，用 `wc -l` 核对 `txt_lines`，在 `papers.tsv` 如实登记 `lines_read`、`refs_lines` 与 `coverage`（**`(已读行数 + 参考文献行数) / 总行数 ≥ 0.95` 方可记 `read_level=full`**，不足 95% 必须补读）。写 `<sd>/notes/<id>.md`（先 `## 批判`，格式见 `references/critique.md`，后总结 `## 核心 claim` / `## 方法` / `## 实验设置` / `## 关键数字` / `## 和题目的关系` / `## 当前工作的局限`（标【推断】【作者】【现象】+ `txt` 行号）/ `## 作者自述的未竟工作` / `## Hook queries`）；顺手记录 **3 条提示**（算出被丢中间信号、与均值反向子群、未汇报代价轴）。
3. **并行（> 4 篇）：** 按 `— read-model` 启动子 agent，每个负责 1–2 篇（**Claude Code 默认 `Opus 5.5`（`model: "opus"`）；Antigravity 默认用 `agy` 的 `gemini-4-neon-high`，每个只读进程读 1 篇**：`agy_exec.py start --model <read-model> --cwd <root> --dir <sd>/readers/<id> --prompt-file <消息>`，要求回复第一行写 `<!-- READ id=<id> lines_read=1-<N> refs_lines=<a>-<b> -->` 且正文即笔记；主持人将 `round-01-response.md` 存为 `notes/<id>.md`，按 `round-01-events.jsonl` 实际 `read_file` 行段核对 ≥95% 覆盖率，不信自报）。返回后**每篇至少 `grep -n` 抽查 2 条局限行号**，对不上让它重读，核实后更新 `papers.tsv`。
4. **3.5 弱点扩展闭环：** 汇总各篇 `HIGH` 优先的 Hook query 记入 `<sd>/hooks.tsv`，执行近 24 个月检索并记录 `yield`（`HIGH / MEDIUM / LOW`，连续 2 条 `LOW` 即停）。命中相关工作**立刻按第 3 步读完全文**；仅当**本 domain 可比设定**全文确认解决该弱点时，在 `limitations.md` 标“已解决/部分解决”。

## 4. 轻导航原料 + 单组“原文直读—出题—对抗优化—排序”

### 4.1 准备三份轻导航（不代替原文）

1. **原文索引清单 + `L` 局限账（`limitations.md`）：** 顶部列核心与外部论文的**原文路径速查表**（`key`、标题、一句话定位、`research-wiki/txt/<key>.txt`、`notes/<key>.md`）；汇总局限（带 `[<key>:Lstart-end]` 与 3.5 已解决标）及 `## 作者 future work 分流` 表。
2. **入口 `D`（含 `A+B` 互补配对）与 `4B.2` 外部药库（`components.md`，细节见 `references/design.md`）：** 拆组件（结构、loss、数据、采样、配方、推理、评测至整体方法），记子任务、前提分类、`已有贡献 vs Headroom`、`最简替代/去掉` 以及**本域互补可拼的 `A + B` 模块对（各自解除的子瓶颈与硬拼冲突点）**；选前 `components`（4）个组件与高 Demand `L` 障碍做 **4B.2 跨领域检索**（近 60 个月 + Codex 协同搜），读完全文在 `papers.tsv` 记 `screen=outside, read_level=full` 后**其 `txt/` 一并开放给讨论组**。（`— outward: on` 时同时读完外迁目标域 1–2 篇代表论文，提取目标问题需与源方法组合的原生模块/约束 `B_目标`）。
3. **入口 `X` 综合表（`limitations.md` 末尾，≤8 行，有才写）：** 每行 `各篇原文 [key:L] ｜ 设定/前提差异 ｜ 综合推断/冲突或跨问题迁移拼接切口 ｜ 区分性观测`——涵盖**跨论文冲突/协议错位**、**共同默认前提/等价归约**、**源方法 `A` 外迁目标问题与原生模块 `B_目标` 的组合适配（含前提 `P` × 目标硬约束 `K` 碰撞 `B` + 可用红利 `G` + 目标端最简可行基线）**。

### 4.2 单组开放出题 + 对抗优化 + 排序（`discussion/ideation/`）

启动唯一多模型面板（`agent-panel`，`--cwd <root>`，**第 1 轮必加 `--search --codex-effort max --claude-effort max`**，`agy` 用 `gemini-4-carbon-high`；完整提示词与标准见 `references/discovery.md`）：

- **第 1 轮（原文直读 + 无限制自由破题 + 透镜扫盲）：**
  向成员提供题目与两级锚点、**全部 `research-wiki/txt/<key>.txt` 与 `notes/<key>.md` 索引路径**、`limitations.md`、`components.md`、`history.md`、`references/discovery.md`。要求：
  1. **先直读原文、不把 `L/D/X` 当上限：** 按索引挑核心与外部论文直接读/检 `txt/` 原文的 Method、推导、主表与附录，寻找主持人摘要未写出的第一手洞见，并核对 `X` 表是否成立；
  2. **先自由原创突破（不限制个数）：** 不套任何清单，自由提出你认为最强、最反直觉或最有顶会价值的原创突破（不限多寡、也不强行凑数）；
  3. **再用 `discovery.md` 的 8 组非封闭盲区透镜（含本域 `A+B` 互补耦合与跨问题迁移拼接 `A_源+B_目标`）+ `L/D/X` 导航扫漏；**
  4. **交齐通用 4 关准入底线（缺一淘汰）：** ① 已读全文的真实 `[<key>:Lstart-end]` 锚点；② 指明要检验的前提、解释、测量或干预；③ 按主 claim 类型给最小判别观测与撤回条件；④ 非平庸增量（分支判据见 `references/discovery.md`；组合、借鉴与迁移执行 `references/design.md` 对应检查）。同步标入口与主 claim 类型。
  - 未读全文的外部引文只算线索，主持人按第 3 步补读全文方能作依据。
- **轮间 1 + `probe` 快查 + `pairs` 配对：** 去重合并、按 4 关初筛并记入 `ideas_index.json`（含 `evidence` 角色标）；对保留候选在本地 `papers.tsv` / `history.md` 及 arXiv（近 36 个月）做一次轻量 `probe` 快查；同池（`本题` 池与 `D-out` 外迁池分开）活跃 ≥ 2 个时，在 `<sd>/pairs.tsv` 构造两两配对（**提案人不评自己提的候选，AB/BA 均衡防位置偏置**；缺第三名非提案成员时主持人可作参考裁判，但如实注明实际独立裁判数）。
- **第 2 轮（交叉攻击 + 当场优化修补 + `pairs` 投票，合并原对抗审核）：**
  在**同一线程**给出合并候选表、`probe` 线索与按人分节 `pairs`。成员兼任**严厉审稿人与 co-author**：
  1. **逐条对抗攻击（CRITICAL / MAJOR / MINOR，严守底线 5 Domain 邻近性铁律）：** 核对 `txt/` 原文引用、按分工联网搜漏网撞车反例、检查可证伪性、打假虚假增益/泄露、`A+B` 接口必要性、`D` 同构障碍与 `X` 跨问题拼接适配（引用反例须标明所属 Domain，严禁拿远隔 domain 经验结论判撞车或直接判死刑）；
  2. **当场给出机制修补方案或判淘汰：** 对有潜力但有漏洞的候选提具体改动（不加无关新 claim），对本 domain 实锤撞车或无解硬伤建议淘汰；
  3. **投 `pairs` 票：** 按 `references/discovery.md` 的 R2 判据投 `A / B / tie` + 一句理由（先写明哪种可信结果会改变哪项领域判断或默认做法，后果相近再比止损成本）。
- **轮间 2 + 反例补读 + 收口 / 可选第 3 轮：**
  R2 抛出的本 domain / 紧邻 domain（或疑似换皮数学等价）新反例论文按第 3 步读完全文再裁决（缺关键全文仅挂起所涉候选）；原问题、硬锚点、具体主 claim 及其撤回判据不变时，可沿原 `idea_id` 替换失效机制并将新机制提出者追加至 `proposer`（换题或换主张另记线索，原案按原证据裁决）；按 `references/graph.md` 的有效票写回 `ideas_index.json` 的 `rank`，改动与归属记入 `decisions.md` 并同步 `idea_log.md`、`candidates.md`。**常规在 R2 直接收口；仅当前列候选经历重大重构或存在未决 CRITICAL 分歧时，才在同一线程用 R3 复核定版及受影响配对（须至少 1 名未参与该案提案的跨家族成员核实）。**

## 5. 质量粗筛与 Top-K 选入（默认 10）

取消机械设定/范式冻结壁垒（不再划分 `近邻备选` / `换范式备选` 隔离区）：

1. **质量粗筛：** 综合 4.2 攻击与修补结果，过滤修补失败、空洞/平庸或严重偏离目标的坏 idea（`ideas_index.json` 记 `decision: "淘汰"` + `decision_reason`，更新进 `idea_log.md`）。
2. **对齐备注 + 选入 Top-K：** 对通过粗筛的候选附一句轻量对齐备注（如“贴题”“本域 A+B 接口耦合”或“跨问题迁移拼接，需先做目标端基线试点”），按排名选前 **`top-k`（默认 10，宁缺毋滥）**送第 6 步；超出 `top-k` 的合格候选留备选区待命。

## 6. Top-K `novelty-check`（`< novelty-min` 淘汰）与工程预检

对每个送检候选在 `<sd>/novelty/<idea-id>/` 独立深查（防多候选文件互相覆盖）：批量检索默认覆盖截至今天的**近 24 个月**（仅复用适用于定版的检索记录）；被直接改进的核心基线更早时，仅沿该主 claim 的引证与机制线索定向补查至基线首次公开日（纯前提溯源引文不扩批量窗；用户或 pipeline 明定查新硬窗时依其范围）：

1. **增量查新与 `novelty-check`（遵守底线 5 Domain 邻近性铁律）：** 先继承本地库（`papers.tsv`、`research-wiki/`、Zotero、Obsidian）及 4.2 步 `probe`/R2 已执行的检索记录，只补未覆盖的时间窗、正向施引、顶会、**一次脱域纯数学算子/机制检索**、WebSearch 与 Codex 协同搜。**所有本 domain、紧邻 domain 及疑似数学同构竞品全部读全文**（缺全文记入 `fulltext_requests.tsv` 并置该候选为 `待定`）。按 `novelty-check` 在 `<sd>/novelty/<idea-id>/` 写 `NOVELTY_DOSSIER.md` 与 `NOVELTY_REPORT.md`，打 `novelty_score`（1–10）。
   - **轻量防漏核验：** 仅当本步挖出 **4.2 未曾见过的本 domain / 紧邻 domain / 数学等价新强竞品全文**，或候选分数卡在 **`novelty-min`（默认 6）临界**时，针对该新竞品单轮核对一次重合度，**不重审已过关的机制/可行性**。
2. **严格准入与递补（先判准入、再分池）：**
   - 凡全文确认 `已解决` / `已做过`（`ABANDON`）、**缺关键全文处于 `待定`（或无有效 `novelty_score`）**、或 **`novelty_score < novelty-min`（默认 `< 6`）** 的候选——**不论属于主池还是 `D-out` 外迁池，一律不得进入推荐表**（在 `ideas_index.json` 保持 `decision: "保留"` 并如实填 `status / done_before / novelty_score`，归入 `ideas/README.md` 的“不进推荐 / 待定”分区）。推荐有缺额才从两池顺位递补，合计最多另送 `ceil(K/2)` 个不同 `idea_id`（首次派发即占额，待定占额，同 ID 续查或补文不重复计数；满 K、备选耗尽或触及预算即停）；过线者按原送检顺位取前 K 为最终准入，补文后同序重算，在 `recommendation` 中区分推荐与过线备选。
3. **5 分钟工程预检：** 核验相关 GitHub / HuggingFace / 数据集 / 官方评测脚本与显存预算，写进 `candidates.md`。

## 7. 写定稿文档（含下游接口）、入库与终验

为通过第 6 步准入的候选写定稿 `ideas/IDEA-NN-<slug>.md`（完整 6 节格式见 `references/idea-doc.md`），重点含：
- **第 4 节 `## 相关文章记录`：** 提及论文全部入行；`[ABSTRACT-ONLY]` / `[FULLTEXT-MISSING]` 论文 `key` 出现的**每一行**都必须带对应标签；
- **第 5 节 `## 讨论记录`：** 汇总 4.2 步第 1–2 轮（及如有第 3 轮）的提出、对抗攻击、修补改动与排序结果；
- **第 6 节 `## 下游实验接口`：** 开源资产与预算表 + **按 4 种主 claim 类型与组合形式（含 `A+B` 接口失活对照 / `A_源+B_目标` 原生基线对照）定制的最小止损 Pilot 与 `iter-0` 核心方案** + 消融与核查项。

顺序入库并做确定性终验：
1. **入库（按 `— intake`：`final-only` 取定稿文档引用的已读 `full` 论文；`all-read` 取 `papers.tsv` 全部 `full` 论文）：** 按 `literature-intake` Skill 执行——运行 `lit_store.py save`（或由已有 `notes/<key>.md` 填齐 `research-wiki/papers/<slug>.md`，确保无未填 `_TODO`）、写入 Obsidian 中文笔记，并用 Zotero MCP 补齐项目同名 Collection 条目与 PDF；
2. **确定性终验（全部通过方可交付）：** 核对每份定稿 `IDEA-*.md`：① 6 节标题完整；② 所有行内 `[<key>:Lstart-end]` 对应的 `research-wiki/txt/<key>.txt` 真实存在、`end ≤ txt_lines`、在 `papers.tsv` 中 `read_level=full`（覆盖率 ≥ 95%）且 `lines_read` 覆盖该行段；③ 凡 `papers.tsv` 非 `full` 的 `key` 出现的每一行均带有 `[ABSTRACT-ONLY]` 或 `[FULLTEXT-MISSING]`；④ 定稿引用的 `full` 论文均已在 `research-wiki/papers/` 生成完整 wiki 页。

## 8. 终态归档与汇报

1. **刷新视图与总结：** 根据 `ideas_index.json` 同步生成最终版 `ideas/README.md`（先通过准入校验者按主池与 `D-out` 外迁池分别排序；低分、已做过与待定缺全文者统一列在下方“不进推荐 / 待定”区）、`candidates.md`、`idea_log.md`，并追加 `<sd>/history.md`。若 `VAULT_DIR/.obsidian` 存在，将本次运行概览写入 Obsidian 研究目录。
2. **完整汇报用户：**
   - **推荐 idea（按排序）：** 一句话、入口、主 claim 类型、对齐备注、`novelty-check` 分数与结论、已核验资产、最小止损 Pilot 与 4.2 修补要点；
   - **粗筛与 `< novelty-min` 淘汰 / 待定列表：** 各一句依据与撞车/缺全文论文；
   - **检索、精读、讨论与对抗统计：** 窗口/会议覆盖、Codex 协同检索独有数、Hook 收获、core/外部深读数、讨论成员与实际模型、是否开 R3；
   - **全文缺失清单（`fulltext_requests.tsv` 中 waiting 的 blocking 项）** + 产物路径与直接传给 `idea-iteration` 的启动命令。

## 被 future-work-pipeline 调用时

遵守 pipeline 指定的 `root`、窗口、预算、`— reviewers`、`— top-k` 与 `— pipeline-file:`；写回已准入 idea 列表（含 `idea_id`、主 `claim_type`、定稿文档路径、独立查新报告路径 `<sd>/novelty/<idea-id>/NOVELTY_REPORT.md`）、`ideas/README.md` 与 `<domain-slug>__IDEA-NN-<slug>`。缺 blocking 全文时立即照实写入状态文件并汇报用户。
