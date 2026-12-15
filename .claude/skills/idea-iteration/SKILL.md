---
name: idea-iteration
description: >-
  Idea 的迭代化方法与实验验证规划（合并原 pre-method 与 post-method）：支持直接基于用户提供的文档/文字或上游 IDEA 文档启动，将当前最新的完整 Idea 与方法始终维护在 research-plan/[<slug>/]idea.md，并在每一轮 research-plan/[<slug>/]iter-n/ 中同时保存当时的 idea.md 历史快照（含本轮修改原因与支撑修改的前几轮实验证据）、本轮实验方案 plan.md、单模型讨论记录与实验结果 results.md。每次设计新实验前强制纵向 Review 历轮（iter-0..n-1）的 idea.md 演变与实验结果，防重蹈覆辙与无效补丁堆积。自动按进度路由：尚无轮次时生成 iter-0（以同管线 Baseline 复现与硬对比为核心标尺的最低成本 MVP 验证方案——只有基于扎实 Baseline 的正面对比才能证明 Idea 是否 work）；已有结果时生成 iter-n（排噪、根因诊断与方法/实验优化、扩展消融直至定稿），并与 Codex gpt-6.3-astra 或 Claude Fable 5.2 进行 1v1 讨论。当用户说“做 idea 的迭代化验证”“基于这个文档设计 iter-0”“设计最低成本验证实验”“先看看这个 idea work 不 work”“实验结果出来了，设计下一轮 / iter-n”“根据前几轮结果调整优化 idea / 方法和实验”“判断方法打没打过 baseline”“方法 work 了，设计扩展实验和消融”，都要使用本 skill。
argument-hint: "[用户提供的 idea 文档路径 / IDEA-*.md / 一段描述] [— results: 结果文件或运行目录,...] [— reviewer: astra|fable] [— slug: 子目录名] [— context: 项目文件,...] [— domain: 检索与查新范围] [— root: 项目根目录] [— budget: 资源与 GPU 小时上限] [— max-iters: 3]"
---

# Idea 迭代化验证：最低成本启动（`iter-0`）→ 历轮 Idea 快照演进与实验优化（`iter-n`）

对 **$ARGUMENTS** 执行：检查 `<plan-dir>` 当前轮次状态 → 自动进入 **`iter-0`（冷启动最低成本验证方案，建立初始 `iter-0/idea.md` 与 `research-plan/idea.md`）** 或 **`iter-n`（纵向 Review 历轮 `iter-0..n-1` 的 `idea.md` 与 `results.md` → 诊断并优化 Idea/方法与实验 → 归档带修改原因与实验证据的 `iter-n/idea.md` 并同步更新顶层 `research-plan/idea.md`）** → 与 **Astra 6.3（Codex）或 Fable 5.2（Claude）** 1v1 讨论打磨 → 定稿 `<plan-dir>/iter-n/plan.md` 并向用户汇报。

中文写作，专业术语保留 English，日期写绝对值。

## 核心状态机与七条铁律

```text
输入：用户提供的任意文档 / 项目提案 / IDEA-*.md
  ▼
[iter-0] 写出初始 iter-0/idea.md（同步至顶层 research-plan/idea.md）
         + 以 Baseline 硬对比为核心标尺的最低成本 iter-0/plan.md
           （先立住同管线最强/最简 Baseline → 带 Baseline 参照的快速排雷 → 主验证集正面硬对比 + 机制探针）
  │  （实验执行后，基于与 Baseline 的实测对比结果写入 research-plan/[<slug>/]iter-0/results.md）
  ▼
[iter-1 .. iter-n] 每次设计新实验前，完整 Review 历轮 iter-0..(n-1) 的 {idea.md, plan.md, results.md}：
  ├─ 合理性未过（评测不一致 / 泄漏 / Baseline 未复现） ──► 仅出修复验证单（idea.md 不变、不计调整轮数）
  ├─ Stage A 波动内无法判断 ──────────────────────────► 补 seed / 扩验证子集消噪（idea.md 不变）
  ├─ Stage A 不如预期 ────────────────────────────────► 错误分析 + 按 Domain 邻近性查全文文献 → 演化 iter-n/idea.md（写明修改原因+实验证据）并同步顶层 idea.md
  ├─ Stage A 达成预注册标准（Idea 已证明 Work） ────────► 进入 Stage B：扩展通用 Benchmark / 规模 + 核心模块逐一消融（消融发现冗余模块则做减法更新 idea.md）
  └─ Stage B 扩展与消融完备 ──────────────────────────► 进入 Stage C：锁定最终 idea.md 版本跑唯一一次测试集 + 完整性核查 → final_report.md
```

**全程严守七条铁律：**

1. **最新 Idea 归口顶层 `idea.md`，每轮冻结 `iter-n/idea.md` 快照与实验证据链。**
   - `<plan-dir>/idea.md`（默认即 `research-plan/idea.md`）始终保存**当前最新定稿生效**的完整 Idea 与方法定义；
   - 每一轮 `<plan-dir>/iter-n/idea.md` 保存**该轮开跑时的当时快照**（一旦该轮开跑即冻结为历史档案，**严禁事后回改历史轮次的 `iter-k/idea.md`**），且当 `n ≥ 1` 时必须在开头写明**本轮相对上一版修改了什么、修改原因、以及支撑修改的前几轮具体实验证据（数字/曲线/失败样本路径）与文献依据**；
   - **每次设计新一轮实验前，必须纵向 Review 之前所有轮次的 `iter-0 .. iter-(n-1)/idea.md` 与 `results.md`**，防止改回已被证伪的老路，并及时回滚前几轮没带来净收益的无效补丁。
2. **文献必读全文、共享 `research-wiki/`，设置不拍脑袋。** 实验设置优先沿用同领域多篇论文共用的数据集、指标和 Baseline（项目已有设置优先沿用保证新旧结果直接可比）。凡用作设置依据、模块出处、查新近邻、失败诊断参考或讨论反驳依据的论文，先复用本地已有缓存（`<root>/research-wiki/`、`<root>/search/*/papers.tsv`、Obsidian `lit_store.py check`、Zotero），未缓存的公开 PDF 用 `curl` 下载并用 `pdftotext` 抽进 `research-wiki/txt/<key>.txt` 分段精读（阅读覆盖率 ≥ 95%，入库走 `literature-intake`）；找不到公开全文就登记并立即请用户提供，拿到并全文读完前不用它下决定。
3. **`iter-0` 极致精简且以 Baseline 对比为唯一判准（无 Baseline 不谈 Work）。** Idea 还没证明 work 前，严禁把多数据集扩展、大模型规模、周边消融排进 `iter-0`；但**精简绝不等于省略或弱化 Baseline**——脱离同设置 Baseline 参照、只跑方法自身看单边曲线或绝对分，根本无法证明 Idea 是否 work。`iter-0` 必须在同一套数据/评测管线和匹配预算下先立住核心 Baseline（最强竞争 Baseline + 最简直接 Baseline；`A+B` 类含单模块与接口失活 Baseline），**一切“是否 work”的结论必须建立在与 Baseline 的正面实测对比之上**。
4. **成功标准按主 Claim 类型在 `iter-0` 跑前写死，绝不事后搬门柱。** 在 `iter-0` 开跑前于 `README.md` 锁定主 Claim 类型（`性能增益 / 竞争解释 / 实际等效 / 测量效度`）及对应的两级成功标准（Stage A 验证通过标准、Stage C 论文最终 Claim 标准）。后续即使 `idea.md` 的具体方法模块在迭代优化，目标成功标准也不降低、不换指标、不挑好 seed；所有诊断、调参与修改只看**验证集**，**测试集**仅在 Stage C 锁定最终版 `idea.md` 后跑一次。
5. **先排工程 Bug 再改 Idea/方法；否定与避坑严格遵守 Domain 邻近性。** 数字追不到原始文件或合理性检查未过时，不拿来否定 Idea。引用文献负结果或审稿讨论质疑可行性时，严格按 Domain 距离采信：**本 domain 同设定优先 > 紧邻 domain 次之（须核实共享同一失效前提） >> 隔得很远的 domain（如拿 RSI 经验结论否定 Model Editing）严禁直接否决实验或淘汰方案**（仅当指出与任务无关的纯数学不可能性或结构性零梯度死锁时，才安排 1 个目标域 mini-batch 梯度探针实测）。
6. **Baseline 绝对公平（同设置 + 累计对等调参预算）。** 核心对比的 Baseline（至少最强 Baseline + 最简直接 Baseline；`A+B` 类含单模块与朴素组合/接口失活对照）必须在同一套数据加载、划分与评测脚本下运行并核对论文复现差距。我们在 `iter-1..n` 每多投入一轮调参或训练预算，核心 Baseline 也必须补齐对等预算。
7. **尊重项目既有硬约束。** 项目原有的代码、配置文档和预注册标准默认只读；方法或实验若需突破项目硬约束，先列出冲突请用户拍板。项目旧有结果若无运行前预注册标准，只做描述性参考，不事后追认“达标”。

---

## 0. 参数、目录结构与自动路由

| 参数 | 默认 | 说明 |
|---|---|---|
| 输入文档 / Idea | `iter-0` 必填；`iter-n` 自动读顶层 `idea.md` 与历轮档案 | 支持用户直接提供的任意文档（如自定义的 `my_idea.md`、`proposal.md`、设计笔记）、直接在对话里输入的一段想法，或 `future-work-search` 产出的 `IDEA-*.md` 路径 |
| `— results:` | 自动读上轮 `results.md` | 跑完上一轮后传入的新结果文件、运行目录或日志路径（逗号分隔）。若 `iter-(n-1)/results.md` 尚未生成，本 skill 先核验并整理归档进 `iter-(n-1)/results.md` |
| `— reviewer:` | `astra` | 每轮 1v1 讨论对象：`astra`（Codex `gpt-6.3-astra`，账号不支持 6.3 时自动回退 `gpt-6-astra`，不可用时本 skill 自动切换 `fable`）或 `fable`（Claude `claude-fable-5-2`，不可用时自动切换 `astra`）。传 `codex` / `claude` 分别等价于 `astra` / `fable` |
| `— slug:` | 空（默认扁平目录） | 不传时直接用 `<root>/research-plan/`（最新 Idea 即 `research-plan/idea.md`）；传 `--slug <name>`（或 `<root>/research-plan/` 下已有多个候选子目录）时用 `<root>/research-plan/<slug>/` |
| `— context:` | 自动发现 | 额外要读的项目代码、配置、runbook 或已有实验记录（逗号分隔） |
| `— domain:` | 从输入文档推断，推断不出则问用户 | 文献检索与查新范围，对应共享台账目录 `<root>/search/<domain-slug>/` |
| `— root:` | 当前工作目录 | 项目根目录（下含 `research-plan/`、`research-wiki/`、`search/`） |
| `— budget:` | 读项目规则或 `README.md`，无则问用户 | 可用机器、GPU 卡数与总 GPU 小时上限 |
| `— max-iters:` | `3` | Stage A“诊断 → 修改 `idea.md` 方法”的最大允许轮数（工程修复、补 seed、Stage B 扩展与消融、Stage C 定稿运行不计入） |

### 统一目录结构（`<plan-dir>`）

记 `<plan-dir>` 为 `<root>/research-plan/`（未传 `— slug`）或 `<root>/research-plan/<slug>/`（传了 `— slug`）：

```text
<plan-dir>/
├── idea.md                       # 【始终最新】当前最新生效的完整 Idea 与方法定义（每次 iter-n 定稿后同步更新至此，末尾附 iter-0..n 演进简表）
├── README.md                     # 全局看板：主 Claim 类型、写死的两级成功标准、当前阶段（A/B/C）与终态标记（in_progress / finalized / stopped_negative）、已用调整轮数/max-iters、累计 GPU 小时、轮次总表
├── context_and_novelty.md        # 领域通用设置对照表（全文溯源）+ 项目已有代码/设置/历史结果映射 + 查新报告结论与路径
├── novelty/                      # 若本阶段兜底执行了 novelty-check，存放 NOVELTY_DOSSIER.md 与 NOVELTY_REPORT.md
├── iter-0/                       # 第 0 轮：最低成本、最直接验证 Idea 是否 work
│   ├── idea.md                   # 【冻结快照】iter-0 当时的初始 Idea、核心假设与 MVP 方法完整定义
│   ├── plan.md                   # iter-0 最小验证实验方案（Pilot + Baseline/耦合对照清单 + 核心对比 + 机制探针 + 预期与熔断规则）
│   ├── discussion/               # 与 Astra 6.3 或 Fable 5.2 的讨论存档（moderator-r*.md、astra/ 或 fable/、decisions.md）
│   └── results.md                # iter-0 实验结果表（每个数字追到运行文件）、Baseline 复现核对、合理性检查、曲线与预测导出路径
├── iter-1/                       # 第 1 轮（及后续 iter-2, iter-3 ...）：每轮 Idea 快照、计划与结果同目录闭环
│   ├── idea.md                   # 【冻结快照】iter-1 当时的完整 Idea 与方法定义 + 顶部专节《本轮修改原因与实验证据（相对 iter-0/idea.md）》
│   ├── plan.md                   # ① 历轮（iter-0..n-1 的 idea.md + results.md）纵向 Review 与阶段判断；② 根因诊断与文献全文对照；③ 本轮实验调整与按成本排序的实验清单、预期及决策规则
│   ├── discussion/               # 本轮与 Astra 6.3 或 Fable 5.2 的讨论存档与 decisions.md
│   └── results.md                # 本轮实验跑完后的结果、合理性检查与分析材料路径
└── final_report.md               # Stage C 定稿测试集核查（或止损负结果，由 README 终态标记区分）及 Idea 全程演进总报告
```

### `idea.md` 的标准结构（顶层最新 `idea.md` 与每轮 `iter-n/idea.md` 共用）

每份 `idea.md` 都是自包含的完整文档（读这一份就能完全明白当前版本的思考与方法，不需要拼凑碎片）：
1. **头部状态元信息**：当前所属轮次（如 `Version: iter-2`）、更新日期、主 Claim 类型（`性能增益 / 竞争解释 / 实际等效 / 测量效度`）、一句话核心主张。
2. **`## 0. 本轮修改原因与实验证据（相对 iter-(n-1)/idea.md）`**（`iter-0/idea.md` 写“初始版本来源与立项依据”；`iter-1+` 必填）：
   - **改动清单**：具体新增、修改、删减或回滚了哪条假设、哪个模块/耦合接口或训练目标（若本轮未改方法仅做修复/补 seed/扩展消融，明确写“本轮保持 `iter-(n-1)/idea.md` 核心设计不变”及原因）；
   - **修改原因（根因诊断）**：为什么要改这一处？之前版本的哪个假设在什么边界下不成立？
   - **支撑证据链（必带真实路径与数字）**：精确引用前几轮 `iter-0 .. iter-(n-1)/results.md` 里的对比数字、训练曲线偏离步数、失败样本错误分类统计及原始运行文件路径，以及支撑该修改的本 domain / 紧邻 domain 全文文献 `[<key>:Lstart-end]`。
3. **`## 1. 核心问题、痛点与假设`**：要解决的具体问题、现有方法为何失效、1–3 个子问题拆解与可证伪核心假设。
4. **`## 2. 方法设计与模块/耦合机制`**：当前生效的完整架构/公式/伪代码、模块或 `A+B` 耦合接口细节、关键超参与额外开销、与最接近工作的本质差异。
5. **`## 3. 可测机制中间量与消融映射`**：方法起效必经的中间观测指标 X（供机制探针检验），以及每个模块/接口对应的消融验证项。
6. **`## 4. 历轮演进简表`**（仅顶层 `<plan-dir>/idea.md` 底部维护，一行一轮：`iter-k | 核心变化 | 触发该变化的实验证据摘要 | 快照链接 iter-k/idea.md`）。

**开始前先检查环境与路由：**

1. 读 `<root>/CLAUDE.md`（及 `AGENTS.md`，如有）：遵守项目的目录、服务器、GPU 与代码改动规范（若禁止新建一级目录且 `research-plan/` 不存在，先问用户存放路径）。
2. 全文文献统一缓存在 `<root>/research-wiki/{pdf,txt,papers}/`，检索台账如有则复用 `<root>/search/<domain-slug>/papers.tsv`（用 `lit_store.py` 与 `literature-intake` 入库），保证读过的全文可被后续论文写作零成本复用。
3. **自动路由判断：**
   - `<plan-dir>/iter-0/plan.md` 不存在（或尚未完成 `iter-0` 讨论定稿）→ 进入 **分支 A：设计 `iter-0`（生成 `iter-0/idea.md`、顶层 `idea.md` 与 `iter-0/plan.md`）**。
   - 已有最新一轮 `iter-k/plan.md`：
     - 若 `iter-k/results.md` 已存在，或用户本次提供了 `— results:` / 可读取的运行产出 → 进入 **分支 B：纵向 Review 历轮 `idea.md` + `results.md`，设计 `iter-(k+1)`**（若 `iter-k` 本身已是 Stage C 定稿测试集运行，则完成终态核查并输出 `final_report.md`）。
     - 若 `iter-k/results.md` 不存在且无新运行结果 → 停下并告知用户当前待执行的是 `iter-k/plan.md`（对应 `iter-k/idea.md`），请实验跑完（写入 `iter-k/results.md` 或传入 `— results:`）后再进入下一轮；除非用户明确要求修订尚未开跑的 `iter-k`。

---

## 分支 A：`iter-0` —— 成本最低、最直接判断 Idea 是否 Work

### A1. 锚定初始 Idea、项目约束与基准实验设置

1. **梳理初始 Idea 与项目约束（准备 `README.md` 与 `iter-0/idea.md` 原料）：**
   - **支持直接基于用户提供的任意文档或上游 `IDEA-*.md` 启动**：整理出五要素——**要解决的具体问题、现有方法为何不够（引用论文行号或项目已有运行结果）、核心方法构想（标明属于单点机制、本问题模块组合 `A+B`、还是跨问题方法迁移拼接 `A_源+B_目标`）、主 Claim 类型（`性能增益 / 竞争解释 / 实际等效 / 测量效度`）、具体可证伪预测**（用户文档若有模糊处先问用户确认，不擅自篡改原意）；同时扫描项目规则、现有代码入口、已有数据集/评测脚本、已有 Baseline 结果与硬约束。
2. **对齐领域实验设置（写入 `context_and_novelty.md`）：**
   - 汇总用户文档/来源论文、本地已读全文笔记与项目现有设置；需补同领域基准论文时，先查本地 `research-wiki/`、`<root>/search/*/papers.tsv`（`rg`）、Obsidian（`lit_store.py check`）与 Zotero，再用 arXiv / OpenAlex / `WebSearch` 补齐代表论文，通过 `curl` + `pdftotext` 抽入 `research-wiki/txt/` 读完全文（覆盖率 ≥ 95%，并按 `literature-intake` 入库），列出一张对照表：

     | 来源（论文 key 或项目配置） | 任务与数据集划分 | 模型与规模 | 对比 Baseline | 指标与评测协议 | 关键超参与算力 | 官方代码 / 权重 | 报告的关键数字 |
     |---|---|---|---|---|---|---|---|

   - **选定 `iter-0` 最小可信设置：**
     - **主 Benchmark**：优先项目已在用或多篇论文共用的最核心数据集，只用其**验证集**（无自带验证集则从训练集固定 seed 切分，严禁碰测试集）；其余数据集留到 Stage B。
     - **模型规模**：来源论文/项目认可的规模中**算力最省、但足以暴露核心问题并体现机制信号**的一档（偏离通用规模时写明原因及结论边界）。
     - **核心 Baseline**：锁定最关键对象——**最强竞争 Baseline** + **最简直接 Baseline**（对两类 `A+B` 组合型 Idea，自动加入下方 A4 的单模块与朴素耦合对照）。查清每个 Baseline 的实现路径（官方仓库与 commit / 成熟库实现 / 按论文全文行号重写）与复现目标数字。

### A2. 早期查新关口（防白烧 GPU，复用本地文献库）

- **复用已有查新：** 若输入是已通过查新的 `IDEA-*.md`（达到 `novelty-min`，默认 `≥ 6`），或用户项目内已有审过**同一核心 Claim** 且近邻均读过全文的查新报告，在 `context_and_novelty.md` 记录复用路径；仅当 A3 组装的具体模块耦合引入了原查新未覆盖的新机制时，针对新组合做一次增量补查。
- **未查新时兜底：** 调用 `novelty-check`（指定 `WORK_DIR = <plan-dir>/novelty/`、`WIKI_DIR = <root>/research-wiki/`、`LEDGER_DIR = <root>/search/<domain-slug>/`，严格遵守 Domain 邻近性原则，不拿远隔 domain 论文否定新颖性）：
  - 查新读完的核心近邻笔记与实验设置信息直接回哺 A1 与 A3；
  - 按结论分流：`PROCEED` 直接继续；`PROCEED WITH CAUTION` 在 A3 针对薄弱 Delta 强化耦合机制或实验区分度；关键近邻缺公开全文时置为 `待定（等全文）` 请用户提供后再开 GPU；本 domain 实锤撞车（`ABANDON`）时退回 A3 调整切入点（最多 2 次），仍撞车则停下向用户如实汇报撞车论文。

### A3. 编写初始 `iter-0/idea.md`（极简 MVP 方法）并同步至顶层 `idea.md`

按上文“`idea.md` 的标准结构”写出 `<plan-dir>/iter-0/idea.md`（同时复制为顶层 `<plan-dir>/idea.md`）。方法必须从核心问题倒推，**砍掉一切在 `iter-0` 非必需的周边装饰技巧**：

1. **子问题拆解（1–3 个）：** 说清核心瓶颈在哪（附来源论文 `txt` 行号或项目实验日志路径）。
2. **MVP 模块选型与组装（专门适配 `A+B` 两类组合）：**
   - 优先复用项目已有组件或全文读过论文中最干净的机制（严禁来自仅读摘要的论文）。
   - **若为 `A + B` 组合型 Idea（① 当前问题不同模块互补拼接 `A+B`；② 当前方法迁移到其他问题与目标模块拼接 `A_源+B_目标`）**：**`iter-0/idea.md` 必须保留 `A + B` 的最小耦合核心**（不要为了精简把 `+ B` 砍掉退化成单模块，砍的是 `A + B` 之外的辅助技巧），并重点写清 `A` 的哪项输出/状态如何改变 `B`（或 `B_目标` 如何修复 `A_源` 在目标问题上的不适配）。
   - 给出完整前向/训练流程、核心公式或伪代码、引入的新超参（控制在最少）与额外开销。
3. **一句话核心差异：** 与本 domain / 紧邻 domain 最接近工作相比，评审一眼能核对的本质区别。
4. **可测机制链条（Mechanism）：** 写清“模块/耦合接口 M 改变中间观测指标 X → 进而实现主 Claim 目标 Y”的因果链，`iter-0` 必须测 X。
5. **消融分流登记：** **界定 `A+B` 核心耦合净贡献所必需的单模块与接口失活对照，直接排入 `iter-0` 实验 0.3**；其余子组件消融与超参敏感性预登记在 `idea.md` 第 3 节，留到 Stage B 排期。

### A4. 设计 `iter-0/plan.md`：以 Baseline 正面对比为核心标尺的最低成本验证方案

**核心原则：只有基于扎实、同管线、预算对等的 Baseline 对比，才能证明 Idea 是否真的 work。** 严禁在 `iter-0` 只跑新方法自身而不跑 Baseline，严禁拿别人论文不同设置下的数字空对空比较，也严禁跑残血 Baseline 衬托新方法。

`iter-0/plan.md` 围绕**“先立准 Baseline 标尺 → 再用最小算力完成正面对比”**排布 4 项核心内容，每项写清**配置、划分（仅验证集）、seed 数、预计 GPU 小时、相对 Baseline 的可证伪定量预期、字面决策规则**：

1. **实验 0.1 —— 核心 Baseline 建立与复现校准清单（一切判断的基准线，必先立住）：**
   先把核心对比必须对齐的 Baseline 接入**与我们方法完全一致的数据加载、验证集划分、评测脚本与日志格式**：

   | Baseline | 角色（最强竞争 / 最简直接 / `A+B` 单模块或耦合对照） | 实现来源（官方仓库 commit / 成熟库版本 / 全文重写行号） | 配置与超参（出处） | 对等调参预算（搜哪几个超参、几组） | 论文复现目标数字与可接受波动 | 预计 GPU 小时 |
   |---|---|---|---|---|---|---|

   - **必选阵容**：① **最强竞争 Baseline**（证明真有竞争力）；② **最简直接 Baseline**（如标准底座/基础 loss，排除纯训练管线工程红利）；③ 若为 `A+B` 或跨问题迁移拼接，包含下方 0.3 的**单模块 / 目标域原生基线 / 朴素组合对照**。
   - 项目内已有**完全同设置、调参预算对等且数字可追到原始指标文件**的 Baseline 运行，核验无误后可直接引用其结果与路径免重跑；否则必须在 `iter-0` 一并跑出并先核对与原论文报告数字的复现差距（Baseline 复现严重偏低时先修 Baseline，不拿偏弱 Baseline 判自己赢）。
2. **实验 0.2 —— 带 Baseline 参照的极低成本快速排雷（Pilot / Fast Kill）：**
   - 当完整主实验单次较贵时，先在单卡/小数据子集/短训练步数上**并排同条件运行最简/最强 Baseline 与我们的 MVP 方法**（绝不脱离 Baseline 单跑自嗨），用最小代价检验：① 梯度/数值路径畅通无崩溃（含跨域提示的结构性零梯度单 batch 探针）；② 核心机制中间量 X 与目标趋势**相对同条件 Baseline** 出现预期方向的分化。
   - 写死**字面熔断条件**：“仅当相对同条件 Baseline 满足 `<具体信号条件>` 时才继续跑满 0.3；若同条件下机制信号完全反向或严重劣于最简 Baseline，立即停止烧卡，将对比日志写入 `iter-0/results.md` 转入 `iter-1` 诊断”。（若主实验本身已经非常便宜，可将 0.2 与 0.3 合并直接跑。）
3. **实验 0.3 —— 主 Benchmark 验证集 Baseline 正面硬对比（判定 Idea 是否 Work 的决定性实验）：**
   在同一主 Benchmark 验证集、同一评测脚本与**严格对等的调参预算**下，完成 MVP 方法对 0.1 全部核心 Baseline 的正面对比：
   - **常规单点机制**：`MVP 方法` vs `最强竞争 Baseline` + `最简直接 Baseline`；
   - **本问题互补拼接 `A + B`**：同预算下正面对比 `最简底座 Baseline / 单 A Baseline / 单 B Baseline / 所提耦合 A+B`；若创新点在耦合接口，再加一组**“保留 A 和 B，但朴素串联或切断/置乱耦合接口信号”**作为组合 Baseline（能复用同一 checkpoint 推理屏蔽信号时零额外训练成本；若训练期强耦合则短程匹配预算重训），直接证明耦合设计优于单模块和朴素拼接；
   - **跨问题迁移拼接 `A_源 + B_目标`**：正面对比 `目标问题原生强 Baseline（若即 B_目标 则合并只跑一次） / A_源 最小可运行裸迁 Baseline / 朴素组合 Baseline / 所提耦合 A_源+B_目标`。
4. **实验 0.4 —— 相对 Baseline 的机制探针对比（Mechanism Check）：**
   - 在 Baseline 与 MVP 方法上同步输出并对比 `iter-0/idea.md` 定义的中间量 X，证明相对 Baseline 的指标改善确实由声称的核心机制驱动，而非输出变长、额外算力或偶然超参偏差。
5. **基于 Baseline 对比写死两级成功标准（按 4 类主 Claim 定制，跑前同步锁入 `README.md`）：**
   - **Stage A 验证通过标准（全部以相对 Baseline 的实测对比定义）：**
     - *性能增益*：预算对等下相对最强竞争 Baseline（`A+B` 含相对单模块与朴素组合 Baseline）均值提升 ≥ Δ，跨 seed 区间不跨 0，且相对 Baseline 的机制中间量 X 变化方向符合预测；
     - *实际等效（极简/降本）*：目标指标落在同管线最强完整 Baseline 的预注册非劣容差 `-Δ` 以内，且相对该 Baseline 实测成本（显存 / 延迟 / 训练 GPU 时）降低 ≥ 预定比例；
     - *竞争解释*：在同管线复现 Baseline 的争议现象，且预注册干预相对对照组让竞争假设 H1 与 H2 产生统计显著的反向区分；
     - *测量效度*：相对既有评测 Baseline，新协议/指标与独立外部效标的相关性/预测力显著更优，且通过正负已知对照。
     （项目无现成标准时由你起草并在汇报时请用户确认锁定。）
   - **Stage C 最终 Claim 标准：** 论文最终在测试集与多设置上相对各 Baseline 要达成的目标。
6. **后续 Stage B 蓝图概要与总预算估算：** 简列 `iter-0` 打赢核心 Baseline 后拟扩展的其余通用 Benchmark、额外 Baseline、模块消融与预留给迭代调优的 GPU 小时（`iter-0` 估计算力时必须把 Baseline 复现与调参的 GPU 小时单独算清），确认总盘子在 `— budget` 以内。

### A5. 与 Astra 6.3 或 Fable 5.2 讨论并定稿 `iter-0`

按本文末 **“单模型 1v1 讨论协议”** 将 `README.md`、`context_and_novelty.md`、`iter-0/idea.md` 和 `iter-0/plan.md` 初稿发给选定审稿模型，**把 Baseline 标尺审计放在第一位**请它挑刺：
1. **Baseline 选得够不够硬、对不公平？** 最强竞争 Baseline 和最简直接 Baseline（以及 `A+B` 的单模块与朴素组合 Baseline）有无选弱或漏掉评审必问的对手？Baseline 的实现来源、复现目标与调参预算是否和我们的方法绝对对等？
2. **还能不能在保留硬核 Baseline 对比的前提下更省、更快证伪？** `iter-0/idea.md` 里有没有核心之外可砍的装饰技巧？Pilot 对比与熔断条件是否足够敏锐？
3. **相对 Baseline 的机制探针与混淆排除：** 实验 0.4 能否把“核心机制起效”同“参数量/训练步数/输出长度/采样温度差异”彻底区分开？
4. **本 domain 新颖性与硬伤（遵守铁律 5 Domain 邻近性）：** 与本 domain / 紧邻 domain 最接近工作相比是否存在实质重叠或本域已知陷阱？（远隔 domain 经验结论不作否决依据。）

核对原文与代码后定稿 **`iter-0/idea.md`（定稿后冻结为 `iter-0` 历史快照）**，同步覆盖至顶层 **`<plan-dir>/idea.md`**，更新 `iter-0/plan.md` 和 `README.md`（轮次总表记 `iter-0 | MVP 最低成本验证 | Stage A | 待执行实验`，终态标记 `in_progress`），向用户汇报。

---

## 分支 B：`iter-n`（`n ≥ 1`）—— 纵向 Review 历轮 `idea.md` 与实验情况，演进新一轮 Idea 与实验

每一次设计新实验（`iter-n`）之前，**必须把历轮 `iter-0 .. iter-(n-1)` 的 `idea.md` 快照演变与 `results.md` 实验结果放在一起全盘 Review**。

### B1. 归档并核验上一轮结果（确保 `iter-(n-1)/results.md` 完整可信）

1. **整理/读取 `iter-(n-1)/results.md`：**
   - 若用户通过 `— results:` 或运行目录提供了新结果而 `iter-(n-1)/results.md` 尚未写入，先从原始 `metrics.json`/打分文件/日志提取数字写入 `iter-(n-1)/results.md`（严禁手抄无出处的数字）：
     - 每个实验的数字标明 **`均值 ± 标准差（或区间）` + 原始文件路径 + seed 数 + 数据划分（验证集 / 定稿测试集）**；
     - Baseline 复现数字与原论文报告数字并列；未跑或中途熔断的实验如实记录原因；记录导出的训练曲线与验证集逐样本预测路径。
2. **七项合理性门禁检查（写入或核对 `iter-(n-1)/results.md`）：**
   - ① 评测脚本与官方打分是否完全一致；② Baseline 复现差距是否在正常波动内；③ 训练/验证/测试有无数据或预处理泄漏；④ 训练是否正常收敛；⑤ 跨 seed 方差有无异常离群；⑥ 有无 NaN、崩溃、输出失控或 reward hacking；⑦ 实际运行配置有无偏离 `iter-(n-1)/plan.md` 与 `iter-(n-1)/idea.md`。
   - **拦截规则：** 只要存在未排除的实现/评测 Bug、Baseline 严重复现偏低或数字追不到文件，**本轮严禁修改核心 Idea/方法**！`iter-n/idea.md` 沿用上一版并在第 0 节注明“因上轮存在工程/评测问题未排除，本轮冻结 Idea 不变，仅执行修复验证”，在 `iter-n/plan.md` 写明修复与重跑方案（不计入 `max-iters`）。

### B2. 纵向 Review：历轮 `iter-0 .. iter-(n-1)/idea.md` × 历轮实验结果

在动手设计本轮方案前，先通读 `iter-0/idea.md` 直至 `iter-(n-1)/idea.md` 及各轮 `plan.md`、`results.md`，在 `iter-n/plan.md` 第一节写出结构化 Review：

1. **上轮预期逐项对照表：**
   `| 实验项 | 对应 iter-(n-1)/idea.md 假设 | 事先预期 | 实际结果（数字 + 文件路径） | 跨 seed 波动 | 结论（符合预期 / 不如预期 / 波动内无法判断 / 超出预期需排错） |`
2. **历轮 Idea 演变与实验效果总复盘（防走回头路、防无效补丁堆积）：**

   | 轮次 | 当时的核心设计/修改（`iter-k/idea.md`） | 当时为什么这么改 | 实际实验结果与中间量表现（`iter-k/results.md`） | 事后定性（有效保留 / 无效待回滚 / 负作用必撤 / 假设未测清） |
   |---|---|---|---|---|

   - **强制清理包袱**：如果 `iter-(n-1)` 加的某个模块或改动在实验上毫无正收益甚至带来副作用，本轮必须**显式回滚到更干净的前序版本**，绝不在无效补丁之上继续叠新补丁；同时确认本轮拟尝试的方向没有重复 `iter-0 .. iter-(n-2)` 已经证伪过的死路。
3. **对照主 Claim 标准与预算对等核查：** 按 `README.md` 锁定的 `claim_type` 核对 Stage A / B / C 预注册标准是否达成；核查累计到 `iter-(n-1)` 核心 Baseline 是否获得了对等调参预算。

### B3. 分阶段演进：更新 `iter-n/idea.md`（同步顶层 `idea.md`）并设计实验

根据 B2 的纵向 Review 结果，严格按以下五条路径之一推进：

#### 路径 1：关键差距落在跨 seed 波动内（无法判断，不计入 `max-iters`）
- 不盲目改 Idea 架构：`iter-n/idea.md` 保持上一版设计（第 0 节写明“上轮效应量处于跨 seed 波动区间，本轮保持设计不变，补 seed / 扩验证子集消噪”），同步顶层 `idea.md`；`iter-n/plan.md` 仅安排补 seed 或扩验证样本。

#### 路径 2：Stage A 未达预期（根因诊断 → 演化 `iter-n/idea.md` 与实验优化，计入 `max-iters`）
未达到本 `claim_type` 的 Stage A 通过标准且未超 `max-iters` 时，按**“先诊断实验证据、再按 Domain 邻近性查全文文献、后演化 `idea.md`”**三步走：

1. **从历轮实验数据与错误样本挖根因：**
   - 对比 `iter-0 .. iter-(n-1)` 各配置/中间 checkpoint 的训练曲线（loss、梯度、KL、长度、耦合接口中间量 X 等）从哪一步开始偏离预期（对 `A+B` 类重点排查：是单模块本身没起效，还是耦合接口信号饱和/梯度冲突抵消了收益）；
   - **错误分析**：抽检验证集至少 50 个失败样本（以及“Baseline 对而我们错”的退化样本），按错误模式分类计数，定位卡在 `iter-(n-1)/idea.md` 的哪个子假设或哪类样本分布上；
   - 列出 2–4 条可证伪的**原因假设**（超参/训练配方失配 vs 数据分布特征 vs `idea.md` 某模块/耦合接口前提不成立 vs 预期幅度定高），按证据强弱排序。
2. **查阅相关与类似论文全文找解法（严守 Domain 邻近性分级）：**
   - 针对头号障碍/现象（用**现象与机制关键词**而非自己的方法名），先查本地 `research-wiki/`、已有 `search/*/papers.tsv`（`rg`）、Obsidian（`lit_store.py check`）与 Zotero，再用 arXiv / OpenAlex / Codex `--search` 及 **`WebSearch` 全网语义补盲**（专搜正文消融/附录/工业界 Tech Report 里的同现象修法；公开 PDF 经 `curl` + `pdftotext` 抽入 `research-wiki/txt/` 读完全文并按 `literature-intake` 入库）。
   - 在 `iter-n/plan.md` 列对照表，并**显式标注每篇参考论文的 Domain 距离**：

     | 针对假设 | 论文 key | Domain 距离（本 domain / 紧邻 / 远隔启发） | 报告的同款现象（`txt` 行号） | 他们的解决做法与超参范围 | 原文消融/对比证据（表号与行号） | 迁移改法或避坑结论 |
     |---|---|---|---|---|---|---|

   - **反面避坑证据的采信边界**：**本 domain 同设定**试过无效/有害的报告直接作为避坑铁证；**紧邻 domain** 须核实失效前提在当前设定同样存在才避坑；**远隔 domain** 可以借正面修法启发，但**绝不拿远隔 domain 的经验负结果直接枪毙本 domain 合理的候选修改**。
3. **生成 `iter-n/idea.md` 并同步更新顶层 `<plan-dir>/idea.md`：**
   - 将“文献验证过的做法、历轮实验数据启发、审稿模型建议”并表权衡，选定最干净、有据可查的修改（同时回滚前几轮证实无效的旧补丁）；
   - **若修改颠覆了原始核心机制**（而非局部模块修补、接口调整或训练配方优化），先按 A2 对新机制补做一次查新，确认本 domain 不撞车再排实验；
   - 写出完整的 **`<plan-dir>/iter-n/idea.md`**：在 **`## 0. 本轮修改原因与实验证据`** 中详实写清改了哪里、为什么改、以及对应 `iter-0..n-1/results.md` 的哪组实验数字/错误样本和哪篇文献 `[<key>:Lstart-end]`（若有新模块同步补登记消融；**两级成功标准保持不变**）；定稿后同步覆盖至顶层 **`<plan-dir>/idea.md`**（并在顶层第 4 节演进简表追加 `iter-n` 行）；
   - **实验编排优化**：若多条原因假设尚难一眼定生死，在 `iter-n/plan.md` 最前面先排一个**最便宜的区分性诊断小实验**（写明“若现象为 P 则说明 H1 成立 → 走配置 A；若为 Q 则走配置 B”），随后接调整后的 Pilot 确认与主验证集核心对比，并为 Baseline 同步安排对等的补充调参预算。

#### 路径 3：Stage A 已达成预注册标准（Idea 已 Work → 进入/推进 Stage B 扩展与消融）
当主验证集达成 `README.md` 中本 `claim_type` 的 Stage A 通过标准且机制探针成立时，转向把证据链做扎实（每轮同样归档当时的 `iter-n/idea.md` 快照）：

1. **扩大实验范围：** 对照 `context_and_novelty.md` 中同领域论文的实验表，排入其余领域通用 Benchmark（新数据集上的超参确认仍只看其验证集）、更大模型规模或跨模型族、更多 seed、评审必问的额外强 Baseline（同样附完整实现与复现清单及对等预算），以及泛化/OOD 与训练/推理开销对比。
2. **系统消融与敏感性实验：**
   - 当前 `idea.md` 每个模块与关键耦合设计对应一个干净消融（去掉该模块/接口或换成最简合理替代，做成配置开关，保证数据、步数、seed、调参预算与完整方法完全一致）；
   - 2–3 个关键超参的敏感性扫描与失败边界分析。
3. **Stage B 动态反馈（用消融证据给 `idea.md` 做减法）：** 若消融实验证据显示某个模块（或 `A+B` 中的某一半）毫无增益甚至负作用，在下一轮 **`iter-n/idea.md` 中凭该消融证据果断做减法删掉冗余模块**（在第 0 节写明删减依据的消融数字，并回主验证集确认精简版仍满足 Stage A 标准，同步更新顶层 `idea.md`）；若在某个扩展设置上不 work，排查非 Bug 后如实记入 `idea.md` 的适用边界（绝不悄悄删掉不利实验）。

#### 路径 4：Stage B 扩展与消融完备 → 进入 Stage C 定稿测试集运行与终态核查
- **锁定最终版 `idea.md` 并排定稿运行：** 生成锁定版 `iter-n/idea.md` 并同步至顶层 `<plan-dir>/idea.md`，在 `README.md` 记录锁定的轮次版本号与代码 git commit，写出最后一轮 `iter-n/plan.md`——将锁定方法、全部对比 Baseline、需在测试集汇报的核心扩展与消融明确标注为 **`测试集（定稿）`**，按预定 seed 数一次性跑完。
- **定稿结果出来后：** 严禁根据测试集数字再回头改 `idea.md` 或调超参！直接核对 Stage C 最终 Claim 标准，执行**完整性审计**（评测脚本官方一致、零数据泄漏、测试集仅用一次、Baseline 累计预算对等、无挑 seed、每次 `idea.md` 迭代均有实验证据且未改成功标准、每个模块均有干净消融），与 `astra` / `fable` 交叉核查通过后写出 `<plan-dir>/final_report.md`（含最终结果总表、`iter-0 .. iter-n` 的 Idea 演进与实验证据全表、方法适用边界与未决风险），`README.md` 终态标记置为 **`finalized`**（阶段记 `完成`）。

#### 路径 5：止损停止
- 若 Stage A 调整轮数已用完 `max-iters`（默认 3 轮）或耗尽算力预算仍未达标，或本 domain 历轮实证与审稿讨论均确认核心假设不成立：立即停止硬凑（严禁降标准、换指标或挑 seed），在 `<plan-dir>/final_report.md` 如实汇总 `iter-0 .. iter-(n-1)` 每一版 `idea.md` 试过的机制、对应的实验结果与根本障碍，`README.md` 终态标记置为 **`stopped_negative`**，交用户决定（换方向、大改原始立项重开新目录，或整理负结果分析报告）。

### B4. 编写自包含的 `iter-n/idea.md` 与 `iter-n/plan.md`

- **`<plan-dir>/iter-n/idea.md`**：按前文 6 节标准结构完整保存当轮生效的 Idea 与方法，确保第 0 节把“修改点 + 修改原因 + 前几轮实验证据与文献依据”写透；定稿后同步更新顶层 **`<plan-dir>/idea.md`**。
- **`<plan-dir>/iter-n/plan.md`** 统一包含四个清晰小节：
  1. **历轮 Idea 与实验纵向 Review 及本轮判定：** `iter-0 .. iter-(n-1)` 的 `idea.md → results.md` 演变复盘表、上轮预期对照结论、当前阶段（Stage A / B / C）及本轮路线。
  2. **诊断证据与文献对照（或 Stage B/C 覆盖矩阵）：** 错误样本分析、训练动态线索、带 Domain 距离标注的相关/类似论文全文做法对照表。
  3. **本轮方法/代码改动与对等预算说明：** 对应 `iter-n/idea.md` 的代码/配置相对上一轮运行目录的 diff 要点、回滚了哪些无效旧改动、对 Baseline 补齐的对等预算。
  4. **按成本排序的本轮实验清单：** 每项写明**类型（修复 / 补 seed / 诊断 / 调整验证 / 扩展 / 消融 / 测试集定稿）、具体配置与运行命令模板、数据划分、seed 数、预计 GPU 小时、可证伪的预期结果、字面熔断/分支决策规则**，并在末尾汇总本轮及累计 GPU 小时（超预算或需新下载权重/外部仓库时显式标出请用户确认）。

### B5. 与 Astra 6.3 或 Fable 5.2 讨论并定稿 `iter-n`

按下方 **“单模型 1v1 讨论协议”** 将**历轮 `iter-0..(n-1)/{idea.md, results.md}` 路径**、本轮拟定的 **`iter-n/idea.md` 初稿**与 **`iter-n/plan.md` 初稿**一并发给选定审稿模型，重点请它结合完整演化历史审视：
1. 上轮 `iter-(n-1)/results.md` 的数字与合理性检查是否站得住，有没有把工程 Bug 误判成 Idea 问题（或把噪声当提升）？
2. 纵向看 `iter-0` 到 `iter-n` 的 `idea.md` 演变：本轮修改原因是否有扎实的实验证据支撑？有没有在无效旧补丁上叠床架屋、或者改回前几轮已失败的老路？
3. 引用的文献做法迁移过来有无设定错位（严守铁律 5，不拿远隔 domain 经验结论硬否本域尝试）？有没有更简洁的修法或遗漏的本 domain / 紧邻 domain 关键文献？
4. 本轮实验顺序是否最省算力？Baseline（含 `A+B` 对照）的累计调参预算是否依然公平？是否有本 domain 实证表明该及早止损？
（若处于 Stage C 终态核查，则请它按完整性审计清单逐项挑刺代码、日志、各轮 `idea.md` 演进证据与 `results.md`。）

核对意见后定稿 **`iter-n/idea.md`（冻结本轮快照）** 并**同步覆盖更新顶层 `<plan-dir>/idea.md`**，定稿 `iter-n/plan.md` 与 `README.md` 轮次总表，向用户汇报。

---

## 单模型 1v1 讨论协议（Astra 6.3 或 Fable 5.2）

所有轮次（`iter-0` 与 `iter-n`）都与**一个独立只读审稿模型**（看不到当前会话推理过程，只能自己去读项目文件、历轮 `iter-k/{idea.md, plan.md, results.md}` 与 `research-wiki/txt/` 原文）做高质量 1v1 对抗讨论。

### 1. 审稿模型选择与自动回退

- **默认（未传 `— reviewer` 或传 `astra` / `codex`）：** 优先调用 Codex **`gpt-6.3-astra`**（`ask-codex`，开启 `--search` 允许联网查漏补缺；若当前账号无 6.3 权限，脚本自动回退 `gpt-6-astra` 并在 `meta.json` 记录 `fallback_from`）。若 Codex 调用失败（未登录、额度耗尽、重试一次仍超时），检查 `claude auth status` 后**自动回退至 Claude Fable 5.2**，并在汇报中如实说明。
- **指定 `— reviewer: fable`（或 `claude`）：** 先检查 `claude auth status`；已登录则调用独立进程 Claude **`claude-fable-5-2`**（`ask-claude`）。若 CLI 未登录或调用失败，**自动回退至 Codex `gpt-6.3-astra`** 并向用户说明（若用户专门指定必须用 Fable，则提示用户在终端运行 `claude` 完成 `/login` 后继续）。
- **双双不可用时：** 立即停下如实告知用户具体报错，**绝不编造审稿意见，也不用当前会话自己审自己**。

### 2. 调用命令与目录存档（`<plan-dir>/iter-<N>/discussion/`）

先把自成一体的提问消息写入 `$DISC/moderator-r1.md`（必须给出：`<plan-dir>/README.md`、`context_and_novelty.md`、顶层 `<plan-dir>/idea.md`、**历轮 `iter-0..N-1` 的 `idea.md` 快照 + `plan.md` + `results.md`**、本轮拟定的 `iter-N/idea.md` 与 `iter-N/plan.md`、`research-wiki/txt/` 相关论文路径、资源预算、铁律 5 的 Domain 邻近性裁决边界，以及你最拿不准的 2–3 个问题；要求对方先 Review 历轮 Idea 演变与实验轨迹，引用论文或数据时必须写 `文件:行号` 或 URL），再用后台任务启动：

```bash
DISC=<plan-dir>/iter-<N>/discussion

# 方案 A：Codex Astra 6.3（默认）
python3 .claude/skills/ask-codex/scripts/codex_exec.py start \
  --prompt-file $DISC/moderator-r1.md \
  --cwd <root> \
  --dir $DISC/astra \
  --model gpt-6.3-astra \
  --effort high \
  --search

# 如第 1 轮存在关键分歧或 Idea/方案大改，核对证据后写 moderator-r2.md 在同一线程追问第 2 轮：
python3 .claude/skills/ask-codex/scripts/codex_exec.py reply \
  --dir $DISC/astra \
  --prompt-file $DISC/moderator-r2.md

# 方案 B：Claude Fable 5.2（传 — reviewer: fable，或 Astra 失败回退时）
claude auth status
python3 .claude/skills/ask-claude/scripts/claude_exec.py start \
  --prompt-file $DISC/moderator-r1.md \
  --cwd <root> \
  --dir $DISC/fable \
  --model claude-fable-5-2 \
  --effort high

# 同一 session 追问第 2 轮（按需）：
python3 .claude/skills/ask-claude/scripts/claude_exec.py reply \
  --dir $DISC/fable \
  --prompt-file $DISC/moderator-r2.md
```

### 3. 核对与收口（`decisions.md`）

1. **原文与数据核对（不盲从 + 拦截远域乱否）：** 收到回复后，对审稿模型指出的问题、引用的论文行号或实验数字逐一回到原文和各轮 `results.md` / 日志核对。审稿模型新提及、而本地尚未读过全文的本 domain / 紧邻 domain 关键相关论文，只算线索——先按铁律 2 下载并用 `pdftotext` 抽全文读完再决定是否采纳；若审稿模型拿远隔 domain 的经验结论直接否定本方法，按铁律 5 驳回并记录理由。
2. **轮数控制（1–2 轮即止）：** 若第 1 轮意见事实清楚、无重大遗漏，核对吸收后直接 1 轮收口；仅当针对核心机制去留、根因排序或是否止损存在实质分歧，或你对 `iter-<N>/idea.md` 做了大改需要对方复核时，才写 `moderator-r2.md` 追问第 2 轮（最多不超过 2 轮）。
3. **写 `$DISC/decisions.md` 并同步两处 `idea.md`：** 记录实际应答的模型（含请求的型号、实际运行型号及回退原因）、每条核心意见的核对结果（`采纳 / 不采纳 / 保留分歧` + 原文或数据依据），将采纳的优化落进 **`iter-<N>/idea.md`（冻结本轮快照）**、**同步覆盖顶层 `<plan-dir>/idea.md`（保持最新）**，并定稿 `iter-<N>/plan.md`。

---

## 每轮结束向用户汇报

每次生成并定稿 `iter-<N>/idea.md` 与 `iter-<N>/plan.md`（或 `final_report.md`）后，简明汇报：

1. **当前轮次与阶段定位：** `iter-<N>`（主 Claim 类型、Stage A 最小验证 / Stage B 扩展与消融 / Stage C 定稿；若 `N ≥ 1` 简述历轮 Idea 演变脉络、上轮是否达成阶段标准及已用调整轮数 `k / max-iters`）。
2. **本轮 `idea.md` 演进与实验方案要点：**
   - `iter-0`：初始 `iter-0/idea.md` 核心模块（及 `A+B` 耦合接口）与机制中间量、查新结论、最低成本实验清单（Pilot 熔断条件 + 核心 Baseline / 接口失活对照 + 机制探针）及两级成功标准；
   - `iter-n`：相对上一版 `idea.md` 改了什么（及回滚了什么无效旧补丁）、**修改原因与支撑它的具体实验证据（数字/错误样本）及文献依据**、本轮实验优化与 Baseline 对等预算处理。
3. **与 Astra 6.3 / Fable 5.2 的讨论纪要：** 实际使用的模型（及回退情况）、对方结合历轮轨迹给出的最有价值批评或优化建议、你采纳与驳回了什么及未决风险。
4. **算力预算与待办事项：** 本轮预计 GPU 小时与累计用量（是否需用户批准下载/算力）、是否有缺全文待用户提供的相关论文。
5. **落盘文件路径与下一步：** 给出最新顶层 `<plan-dir>/idea.md`、本轮快照 `<plan-dir>/iter-<N>/idea.md` 与实验方案 `<plan-dir>/iter-<N>/plan.md` 链接，说明实验跑完后将结果写入 `<plan-dir>/iter-<N>/results.md`（或下次调用 `idea-iteration` 时通过 `— results:` 传入）即可进入 `iter-<N+1>`。
