---
name: llm-paper-writer
description: >-
  撰写科研严谨的 LLM（大语言模型）顶会论文：先指定 LaTeX 会议模板，再读取本地实验记录与方法记录建立可溯源证据账本，
  检索并精读约 5 篇最相关的已录用 CCF-A 类/顶会论文全文以提取叙事风格，
  按统一严谨视觉风格绘制主图、可选 Motivation 图与实验图表（拒绝方块流程图堆砌），
  参考 A 会范文叙事逻辑撰写 Abstract、Introduction、Related Work、Method、Experiment and Analysis、
  Ablation Study、Conclusion、Limitations 八个部分与极简关键 Appendix，并通过自动化文风与事实质检。
  当用户要求“写 LLM paper”“根据本地实验和方法写论文”“按顶会风格写大语言模型论文”时使用。
---

# LLM 顶会论文写作（LLM Paper Writer）

以本地真实实验与方法记录为唯一事实来源，对标 **约 5 篇最相关的已录用 A 类顶会论文** 的叙事节奏与视觉表达，产出结构完整、图表统一、行文流畅自然的英文 LaTeX 论文手稿。

**全局语言约定**：论文正文、图表与 LaTeX 注释用学术 **English**；过程规划笔记、风格拆解报告与向用户的汇报用 **中文**。所有实验数字必须 100% 溯源至本地文件，未跑完或缺失的数字一律用显式红色占位宏 `\tbd{}` 标记，严禁编造或外推。

---

## 标准端到端工作流（6 步主流程 + 自动化质检）

### Step 1：指定并锁定 LaTeX 模版

动笔前必须先确定目标会议 LaTeX 模版，绝不擅自替用户拍板：

1. **确认模版选择**：若用户未在指令中指明，先询问目标会议模版（常见选项：`ACL / ARR`、`ICML`、`NeurIPS`、`ICLR`、`COLM`、`AAAI`，或用户指定的本地模版目录路径）。
2. **获取与初始化模版**：
   - 先检索工作区（如 `paper/`）及本机已有论文目录中的官方样式文件（`.sty` / `.cls` / `.bst`）；若本地不存在，请用户提供路径或经用户确认后拉取官方模版原件。
   - 保持官方 `.sty` / `.bst` 原件不篡改，在 `paper/main.tex` 中建立模块化 `\input{sections/...}` 结构与编译输出隔离目录（如 `build/`）。
3. **锁定模版硬约束**（写入 `paper/notes/writing_plan.md`）：
   - 正文页数上限（如 ACL/ARR 正文 8 页、NeurIPS/ICLR/ICML 8–9 页）；
   - 双盲审稿匿名模式（如 `\usepackage[review]{acl}`，隐藏作者、致谢与仓库链接）；
   - 单栏/双栏精确宽度（决定所有图片的原生画布尺寸）、引用宏规范（`\citep` 与 `\citet` 区分）以及 `Limitations` 是否计入正文页数。

---

### Step 2：读取本地实验记录与方法记录（建立证据账本）

全面扫描并精读当前项目的本地记录，建立论文的“唯一事实底座”：

1. **自动发现并通读两类本地材料**：
   - **方法记录**：如 `research_plan/`、`research-plan/`、`plan/`、`idea.md`、`method*.md`、预注册协议 `prereg/` 以及核心实现源码（核对公式符号、超参默认值、模块输入输出与实际代码完全一致）。
   - **实验记录**：如 `experiment_records/`、`eval/`、`runs/`、`results*.md`、评测 JSON/CSV/TSV 汇总表与统计日志。
2. **输出《方法与实验证据账本》（`paper/notes/evidence_ledger.md`）**：
   - **问题与方法台账**：符号表（Notation）、核心目标函数、算法步骤、相比基线的机制差异与计算开销。
   - **Claim → 证据映射表**：每一条拟写入论文的结论，必须绑定本地具体结果文件路径、数据表行号、均值/标准差/置信区间、随机种子数及评测口径（等步数 / 等评测次数 / 等 GPU 小时）。
   - **缺口清单**：本地尚无结果的实验单元格统一登记，在正文中只写 `\tbd{}`，绝不把旧版废弃运行或预估趋势当成正式实验结论写进正文。

---

### Step 3：检索并精读 5 篇左右最相关的已录用 A 类会议论文

找到与当前课题在**任务设定、核心机制或实验范式**上最贴近的 **约 5 篇已正式录用的 A 类顶会论文**，作为全文叙事与图表设计的标尺：

1. **严格筛选标准（必须是已中稿 A 类/顶会论文）**：
   - 目标会议范围：**ICML、NeurIPS、ICLR、ACL（Main）、AAAI、IJCAI**（NLP 方向投稿 ACL/ARR 时可含 EMNLP / NAACL Main 高口碑长文）。
   - **核验已录用状态**：必须通过会议官方论文集（ACL Anthology、OpenReview Accepted、PMLR、NeurIPS Proceedings、DBLP）确认为**正式录用文章**，**严禁拿未经同行评审的纯 arXiv 预印本充当文风范文**。
   - 数量控制在 **5 篇左右（4–6 篇）**：例如 2 篇同子问题核心代表作 + 2 篇同方法范式顶会代表作 + 1 篇目标投稿会议近期高分/获奖同风格论文。
2. **本地优先 + 全文与源码级精读并落盘缓存**：
   - 优先查询本地 `research-wiki/`、`research_wiki/`、Zotero（`zotero` MCP）、Obsidian（`obsidian-vault` MCP）与已有 `.bib`；不足 5 篇时联网检索补齐。
   - 下载原版 PDF（有 arXiv 版本的同步拉取 `e-print` `.tex` 源码包）并用 `pdftotext` 提取全文（同时保留 `-layout` 版与流式文本），统一缓存在项目本地（如 `research_wiki/exemplars/<key>/`），**必须通读全文与原图，并在后续写正文、画主图时随时回翻原文与原图**。
3. **撰写深度风格笔记 `paper/notes/exemplar_style_guide.md`（目标深度约 200–300 行，严禁敷衍成几十行摘要）**：
   必须完整包含以下 **9 个核心模块**（详细模板见 [prose_and_narrative_guide.md](./references/prose_and_narrative_guide.md)）：
   1. **范文清单与本地全文路径**：官方录用核验链接、本地 PDF / `.txt` 全文路径、与本文的具体关联点。
   2. **各章节篇幅占比**：统计 5 篇范文各章页数与占正文百分比、小节粒度规律（如是否用 `\paragraph` run-in 段首代替三级标题），并换算出本文目标页数下的精确章节篇幅预算。
   3. **Introduction 怎样从背景收束到具体问题**：拆解每篇如何从大背景一步步落到“现有方法隐含的可检验假设 → 反例/可测事实 → 形式化设定定义 → 本文解法与带预算结果 → 贡献写法”，以及首图/首表摆放位置。
   4. **Related Work 按主题分段且每段结尾落到与本文的边界**：记录范文如何按机理/假设分主题段（同机理文献合流讨论），以及**每段最后 1–2 句如何落在一个具体可检验属性的边界上**（而非空喊“我们更好”或写免责声明）。
   5. **Method 先讲直觉再给公式**：拆解范文如何建立“需求 → 设计”映射、如何在**每个公式前先讲“为什么需要这个量 / 物理直觉”，再给公式，公式后紧跟“换句话说它衡量什么”与具体实例/数字**。
   6. **Experiment / Analysis / Ablation 组织规律**：设置交代顺序、表格如何总起引入、数字如何连回机制解释（含上界距离、收益较小处的机制归因）、分析小节如何以问题驱动。
   7. **句子之间怎么衔接的抽象句式骨架**：从 5 篇原文中提炼 **12–15 条分场景的英文抽象衔接句式骨架**（方括号 `[...]` 占位，涵盖已知接新知段首承接、从流派到隐含假设、设定定义、引入图表、带预算报增益、受控消融发问、段尾收束引出下一问；**只提炼抽象句法骨架，严禁照抄原句**）。
   8. **配图手法（重点拆解每篇主图风格）与文献真实专有名词白名单**：逐篇拆解 5 篇范文的主图、动机图、实验图画了哪些具体微观对象、版式如何组织；同步列出文献真实专有名词及首次出现解释方式。
   9. **最后一节必写《针对本文每一节的具体建议》**：结合 Step 2 的 `evidence_ledger.md`，逐节（`Abstract`、`Introduction`、`Related Work`、`Method`、`Experiments`、`Analysis`、`Ablation`、`Conclusion`、`Limitations`）写出针对当前论文的具体段落推进、取舍与配图落地建议。

---

### Step 4：规划并制作全篇风格统一的科研图表（主图必先由用户选定参考范文）

在写长正文前（或与 Method/Experiment 同步），按 [figure_design_guide.md](./references/figure_design_guide.md) 与共享样式模块 [paper_plot_style.py](./resources/paper_plot_style.py) 完成全套图表设计。

#### 4.1 必备与可选图表清单
1. **主图（Main / Overview Figure，必有 —— 必须参考范文主图风格并先让用户选择）**：
   - 核心使命：让审稿人在 **30 秒内** 看懂 **你做了什么、核心方法怎么运作、带来了什么关键结果/收益**。
   - **强制交互比选流程（严禁不问用户直接擅自画主图）**：
     1. **检视原图**：用文件读取工具（`read_file` / `Read`）逐一查看 Step 3 那 ~5 篇已录用 A 会范文原版 PDF 中的主图（Figure 1 / Overview 图），对照 `notes/exemplar_style_guide.md` 第 8 节的主图拆解。
     2. **呈现候选方案供用户拍板**：向用户清晰列出这 ~5 篇范文各自的主图风格选项（例如：`方案 A — 参考 SqueezeLLM (ICML'24)：左具象微观机制+指标阶梯，右定量权衡曲线双联合图`；`方案 B — 参考 OPRO (ICLR'24)：极简评估闭环 + 真实输入/程序色彩标注图`；`方案 C — 参考 Self-Refine (NeurIPS'23)：单模型编号回路 + 前后真实样本对照` 等），每项写明 **原图版式特点** 与 **迁移到本文主图后左右/上下区域具体画什么内容**，并给出你的推荐项。
     3. **按用户选定范文绘制**：**必须等用户明确选择参考哪一篇文章（或哪两篇组合）的主图风格后**，再再次打开该篇范文原图核对版式比例、留白与具象表达手法，严格按所选风格结合本文全篇统一色板完成绘制。
2. **Motivation 图（可选，按需设置）**：
   - 核心使命：直观回答 **为什么要做这件事**（例如现有方法/代理指标的真实失效案例、关键统计反常现象、或旧范式与我们切入点的具体行为对比）。
   - 克制原则：只有当本地有**真实的先导实验数据（pilot data）或具体可核实的失效实例**时才画 Motivation 图；若没有实证支撑，绝不硬凑空洞的概念口号图。
3. **实验图表（Experimental Tables & Figures，必有）**：
   - **数值结果表（LaTeX `booktabs` 表格）**：严谨展示主实验、多维度评测与消融的精确数值（含方差/置信区间、指标方向箭头 `$\uparrow$`/`$\downarrow$`、公平预算列），由脚本直接从结果文件生成，禁止手抄数字。
   - **直观实验结果图**：将关键规律可视化（如不同预算/规模下的趋势曲线、准确率-开销 Pareto 散点图、层间/token 级分布热力图、关键超参敏感度或消融对比图），与表格形成互补而非简单重复同一组柱状图。

#### 4.2 图片风格两条硬性铁律
1. **科研严谨，拒绝“过多方块 + 抽象化表达”**：
   - **严禁画成“彩色方块连线迷宫”（Box-and-Arrow Soup）**：禁止在主图或方法图中堆砌大量圆角矩形框并只写 `Module A`、`Encoder`、`Gate`、`Optimizer` 这类空泛标签（单张机制图中封闭矩形容器框严格控制在极少数必要分组内，优先用无框排版、细分割线与留白分区）。
   - **具象化科学对象**：凡是能画具体对象的绝不画抽象方块——展示真实的短文本/token 片段、具体的矩阵/层权重网格、概率/KL 分布示意曲线、目标函数变换式、输入前后的状态差异，让读者看到数据在方法里“长什么样、怎么变”。
2. **整篇文章图片视觉风格保持高度一致**：
   - **先定全篇唯一视觉规范表再画第一张图**：所有数据图统一导入 `paper/figures/plot_style.py`（可基于 [paper_plot_style.py](./resources/paper_plot_style.py) 定制），所有 TikZ/矢量架构图复用同一套 RGB 色板宏与字号定义。
   - **四统一标准**：
     - **配色统一**：全篇最多使用 **3–4 个低饱和科研色 + 中性灰**（色盲友好），且**语义绑定全篇锁定**（例如本文方法 `Ours` 在 Motivation 图、主图、所有实验曲线与消融图中**永远使用同一个主高亮色**；最强基线永远使用同一个对照色/深灰）。
     - **字体与字号统一**：图片字体族与 LaTeX 正文保持一致（如 Times/Serif 体系或统一无衬线体系），按实际栏宽（单栏约 `3.25 in`、双栏约 `6.75 in`）1:1 设定画布，确保插入 LaTeX 后最终字号在 `8pt–10pt` 之间，禁止大画布小字缩印。
     - **线条、箭头与图例统一**：统一线宽（`0.8–1.2pt`）、箭头样式、marker 形状、网格线深浅与坐标轴边框风格（如统一去掉上方和右侧多余边框或统一细框）。
     - **全矢量导出与视觉自检**：所有图片导出矢量 `.pdf`（严禁插模糊 `.png`/`.jpg` 截图），编译进 PDF 后渲染页面并用文件读取工具（`read_file` / `Read`）逐张目视检查排版、对齐、字号与跨图一致性。

---

### Step 5：双重对照（范文原文 + `notes/exemplar_style_guide.md`），撰写八个核心部分

先建好 `refs.bib`（所有条目核对真实发表会议与年份，已正式发表的优先引正式会议版本而非旧 arXiv 版本）。

**每章动笔前的“双重对照”强制动作（严禁脱离原文与风格笔记凭印象盲写）**：
1. **查风格笔记**：精读 `paper/notes/exemplar_style_guide.md` 中对应该章的篇幅预算、结构规律、**第 7 节句间衔接抽象句式骨架**，以及 **第 9 节（最后一节）针对本文该章节的具体写作建议**，逐条列入本章提纲；
2. **读范文原文**：打开本地缓存的 5 篇 A 会范文中与本章写法最贴近的 **1–2 篇原文全文（`.txt` / `.tex`）**，重读其对应章节的真实段落，校准段落长度、过渡手感、直觉与公式比例后，再落笔撰写本章（详细蓝图与正反例见 [prose_and_narrative_guide.md](./references/prose_and_narrative_guide.md)）：

| 章节文件 | 章节名称 | 核心叙事任务与对标要求 |
|---|---|---|
| `sections/abstract.tex` | **Abstract** | **放在正文写完后定稿**（150–220 词，单段连贯）。依次交代：研究问题与核心矛盾 → 现有范式关键瓶颈 → 本文方法核心机制（1–2 句具象说明）→ 带明确预算/评测口径的核心定量结果 → 一个具体机制洞察收尾。 |
| `sections/introduction.tex` | **Introduction** | 严格按 `exemplar_style_guide.md` 拆解的收束路径推进（通常 5–6 段，严格匹配篇幅占比）：从大背景收束到**现有方法隐含的可检验假设与反例/可测事实** → 明确问题形式化设定定义（给定什么约束与信号、求什么）→ 本文方法核心闭环（配合主图）→ 同时交代“提升幅度与评估成本”的结果概览 → **3 条左右可核验的 Contributions**（每条含对应局限、解法、定量/结果指向与章节号）。 |
| `sections/related_work.tex` | **Related Work** | **按 2–4 个研究主题/机理流派分段**（同机理的 2–5 篇合在一句归纳共性假设，绝不逐篇罗列摘要）。**每段最后 1–2 句必须落到与本文的具体属性边界上**（如谁做决策、反馈信号来源、是否跨代迭代、是否固定预算等客观差异，零免责声明）。 |
| `sections/method.tex` | **Method** | 先给出“需求 → 设计”映射与清晰的问题形式化定义（符号在首次出现句内定义），再结合 **主图** 概述整体流程，随后分模块深入（善用粗体 `\paragraph` run-in 段首控制层级）。**严格执行“先讲直觉再给公式”：每个公式前必有一句“为什么需要这个量”，再给数学公式，公式后必紧跟一句“换句话说它衡量什么”并配具体实例或数字**。 |
| `sections/experiments.tex` | **Experiment and Analysis** | 设置按范文统一顺序（模型与预算 → 数据划分 → 基线机理与公平对齐说明 → 指标协议）；引入表格先给分组逻辑与全局格局，再围绕主例展开并给出距上界参照的位置；紧接着以**问题驱动的深度 Analysis** 把数字连回机制（解释差距在何处扩大、收益较小处的具体机制原因、学到了什么内部模式）。 |
| `sections/ablation.tex` | **Ablation Study** | 用受控科学发问开段（“收益来自核心机制还是更多采样/评估？”），第一句先写固定了哪些预算与组件、只替换哪一项，结合同预算曲线或精炼消融表量化各组件真实贡献。 |
| `sections/conclusion.tex` | **Conclusion** | 精炼收束全文（通常 1 段 4–5 句，与 Abstract 换角度组织）：回顾展示的核心设定与机制、带预算的最关键定量发现、核心机制边界发现，并点出 1–2 个具体可落地的后续方向。 |
| `sections/limitations.tex` | **Limitations** | 诚实、具体、平实地列出实验未覆盖的客观维度、方法依赖的能力前提与计算开销（并指明可改进方向），按目标会议模版要求放置。 |

---

### Step 6：Appendix 极简克制原则（只放最关键内容）

**初稿 Appendix 必须严格克制，绝不倾倒材料**：

1. **准入红线**：只有满足**“正文某处明确引用（`\cref{app:...}`），且缺失它会直接阻碍审稿人核验核心方法可复现性或关键定理/协议严谨性”**的内容才能进 Appendix。
2. **推荐保留范围（通常控制在 1–2 页、最多 2–3 个小节）**：
   - 正文放不下的完整算法伪代码或核心数学推导关键步骤；
   - 核心复现超参数与数据集划分/去污染关键配置简表。
3. **初稿严禁塞入 Appendix 的内容**：
   - 大段冗长的 Prompt 原文墙、多页原始对话/轨迹日志倾倒；
   - 次要或探索性的边缘实验表、与主线无关的附加消融排列组合；
   - 正文从未引用过的孤立图表或背景科普。

---

## 文字书写八条硬性规范（逐段写作与润色时强制执行）

每写完一节，必须对照以下 8 条逐句审读（并用质检脚本自动扫描）：

1. **严禁在行文中使用破折号（`--` / `---`）连接或插入句子**：
   - 正文与图注叙述中**零破折号插叙**（不要写 `model compression --- especially at low bit-widths --- degrades reasoning` 或 `a clear trade-off -- accuracy drops sharply`）。
   - 需要补充说明或转折时，改用逗号从句、括号（克制使用）或拆成有自然衔接的前后两句。（注：仅页码/层号等纯数字区间如 `Layers 1--8` 及 `.bib` 页码允许标准数字连字符。）
2. **避免多分号、多冒号表达**：
   - 严禁写出包含多个分号的长句（如 `A does X; B does Y; and C does Z.`），正文普通叙述句中尽量**不使用分号**；也严禁单句出现多个冒号，或频繁使用 `结论词: 解释句`（如 `Existing methods fail for one reason: they ignore...` 应直接改为自然的因果从句 `Existing methods fail because they ignore...`）。
3. **句与句之间必须有自然过渡，保证段落顺滑连贯**：
   - 遵循 **已知接新知（Given-to-New）** 推进原则：下一句的开头自然承接上一句结尾引入的概念、现象或悬念（如借助指代锚点 `This rank mismatch...`、`Under such tight budgets...`，或逻辑衔接短语 `Beyond local reconstruction error,...`、`To separate these two factors,...`）。
   - 严禁把几句毫无过渡、像幻灯片要点一样的孤立短句硬拼成一个自然段。
4. **句式结构与长短节奏必须富于变化**：
   - 同一段落内交替使用不同句式开头与语法结构：让步/条件状语从句开头（`While uniform quantization preserves..., it...`）、目的/方式介词短语开头（`By grounding allocation in..., our approach...`）、名词短语主语与简洁有力的短判断句穿插。
   - **反单调红线**：严禁连续 3 句使用相同的主语或句式起手（如连续 `We propose... We evaluate... We find...`，或连续 `The first... The second... The third...`，或连续 `Table 1 shows... Figure 2 shows... Table 2 shows...`）。
5. **严控加粗，正文与图注禁用斜体**：
   - **零斜体（No Italics）**：正文与图注中**严禁使用 `\emph{...}` 或 `\textit{...}`** 做强调、对比或术语标注（数学符号一律进 `$...$` 数学模式；方法名可用正体或 `\textsc{...}`；拉丁缩写如 `e.g.,`、`i.e.,`、`et al.` 若使用也一律保持正体）。
   - **极少加粗（Minimal Bold）**：正文句子内部**严禁加粗词语或短句**。`\textbf{...}` 仅限用于：① 实验数值表中标出最优结果；② 模版与 A 会范文通用的小节段首标题 `\paragraph{Title.}`（每大节不超过 2–4 处）或图注首句短标题。
6. **严禁防御性表达（No Defensive Writing）**：
   - **严禁自证清白式免责声明**：禁止在正文与 Related Work 中写 `we do not claim X as our contribution`、`these are not our contributions`、`our goal is not to beat X`、`we do not aim for SOTA` 等画蛇添足的退让句；沿用前人组件时直接正面自然引用（如 `Following \citet{...}, we adopt ... and extend it to ...`），只正面陈述本文做了什么与贡献是什么。
   - **严禁预设审稿人质疑或自我怀疑式铺垫**：禁止写 `Because a positive result is easy to over-read, we...`、`One might argue / worry / object that...`、`To prove our baseline is not weak...`、`Although our gain may appear modest...`；实验设计（如调优基线、盲态评测集、等预算对照）直接客观陈述做法与观测结果，靠严谨事实说话，绝不写心虚的自辩旁白。
   - **严禁刚下结论立刻自我拆台**：禁止在正文分析中边给证据边自我否定（如 `This diagnoses X, though it does not by itself prove Y`、`should be interpreted with caution`）；每一句结论只需精准匹配证据边界，真正的适用范围边界统一收归 `Limitations` 章节客观陈述。
   - **严禁把内部研发排障/查新审计口吻带入论文正文**：研发过程中的历史 Bug 修复记录、查新报告里的内部避嫌批注、后期补跑基线的内部流水账不得作为自辩文字写进论文叙事。
7. **专有名词三铁律：严禁瞎编自造、首次出现必简短解释、非专有名词严禁大写**：
   - **严禁自己瞎编专有名词（文献实证溯源）**：除本文提出的方法主名称（如 `\ours{}`）外，全文出现的任何专有名词、特定术语与缩略语，**必须是在其他已发表论文（`refs.bib` 引用文献或 Step 3 精读的 A 会范文）中真实出现过的既有学术名称**。严禁把本文的普通内部模块、流程步骤或实验划分包装生造成新专有名词（例如禁止自造 `Exact Byte Gate`、`Generational Archive Loop`、`Blind Knapsack Allocator`、`Selection Set` 等词；一律用平实准确的小写普通英文描述机制，如 `an exact byte-budget check`、`an archive of evaluated configurations`、`a proxy-based knapsack baseline`、`the selection traces`）。
   - **专有名词首次出现必须简短解释**：任何文献专有名词或领域缩略语在首次出现时，必须紧跟简短清晰的说明，采用 **括号 `(...)`**（如 `post-training quantization (PTQ, compressing frozen weights without gradient updates)`、`Tree-structured Parzen Estimator (TPE, a sequential Bayesian optimizer)`）或 **逗号插入语/同位语 `, ...,`**（如 `GPTQ, a second-order layer-wise weight quantizer,`）交代其核心含义。（注意：**插入语一律用逗号或括号，严禁用 `--` / `---` 破折号**。）
   - **只有真正的专有名词才可以大写**：行文句子内部（句首单词与符合模版规范的章节标题除外），**只有公认的真实专有名词**（正式模型/算法/基准名称如 `Qwen3`、`AWQ`、`MATH-500`，人名命名概念如 `Hessian`、`Pareto`、`Bayesian`、`Kullback-Leibler`，以及公认缩略语如 `LLM`、`KL`、`BF16`）才允许首字母或全字母大写。其余普通技术概念、组件指代、实验集合与指标名称（如 `mixed-precision quantization`、`layer-wise reconstruction error`、`held-out report traces`、`editor session`）**一律全部小写**。
8. **全程双重对照 ~5 篇 A 会范文原文与 `notes/exemplar_style_guide.md`**：
   - 写每一节时必须同步对照**本地缓存的范文原文全文**与 **`notes/exemplar_style_guide.md`**（严格落实各章篇幅占比、Intro 背景→问题的收束链、Related Work 按主题分段且段尾落边界、Method 先直觉再公式、第 7 节句间衔接抽象句式骨架，以及最后一节针对当前论文每一节的具体建议）；
   - 叙述语气保持自信、平实、准确、实证驱动；全面剔除 AI 腔高频套话（如 `delve`、`seamlessly`、`groundbreaking`、`pivotal`、`realm`、`tapestry`、`testament`、`underscores`、句首高频 `Notably,` / `Crucially,` 堆砌）。

---

## Step 7：自动化机械质检、编译与视觉终审

初稿完成后，必须运行本 Skill 配套的自动质检脚本并编译核验，全部通过后再交付用户：

1. **运行论文规范与事实溯源质检脚本**（[check_llm_paper.py](./scripts/check_llm_paper.py)）：
   ```bash
   python3 <skill-dir>/scripts/check_llm_paper.py \
     --paper <paper-dir> \
     --results <本地结果文件1> <本地结果文件2> ...
   ```
   逐项清零脚本报告的违规项：
   - 行文破折号（`--` / `---`）、分号/冒号超标句；
   - 残留斜体（`\emph` / `\textit`）与正文过度加粗（`\textbf`）；
   - 防御性表达（自证免责声明、预设质疑铺垫、结论后自我拆台）；
   - 疑似自造/未溯源句中大写词组（非文献专有名词乱大写）与首次出现未加 `(...)` 或逗号插入语解释的领域专有名词/缩写；
   - 连续同构起手句（连续 3 句同首词）与 AI 腔禁用词；
   - TikZ 图方块节点超标告警、非矢量位图引用（`.png`/`.jpg`）；
   - Appendix 篇幅/未引用孤立小节告警；
   - 缺失的 `.bib` 引用键、缺失的图片/`\input` 文件、以及在实验记录中查不到出处的孤立数字。
2. **LaTeX 完整编译与版面目视核查**：
   ```bash
   cd <paper-dir> && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
   ```
   - 确保 **0 LaTeX Error、0 Undefined Citation / Reference**，正文严格不超会议页数上限；
   - 将编译出的 PDF 关键页（含主图、Motivation 图、实验图表及双栏排版边界）转为预览图或直接用文件读取工具（`read_file` / `Read`）查看，确认无 Overfull `\hbox` 冲出栏宽、无孤行寡字、所有图片风格协调统一。
3. **向用户清晰汇报**：
   - 所用 LaTeX 模版、正文页数 + Appendix 页数、编译好的 PDF 路径；
   - 对标的 ~5 篇已录用 A 类会议论文清单及借鉴的叙事/图表要点；
   - 主图、Motivation 图（如有）与实验图表的设计说明及路径；
   - 质检脚本通过情况，以及因本地实验尚未跑完而保留 `\tbd{}` 的待填位置清单。

---

## 配套参考文件与工具索引

- **文风转换、句间过渡与 8 章节细化写作蓝图**：[references/prose_and_narrative_guide.md](./references/prose_and_narrative_guide.md)
- **科研主图、Motivation 图与实验图反方块化统一设计指南**：[references/figure_design_guide.md](./references/figure_design_guide.md)
- **全篇统一科研绘图 Python 样式模块**：[resources/paper_plot_style.py](./resources/paper_plot_style.py)
- **自动化文风、图表规范、附录体量与数字溯源质检脚本**：[scripts/check_llm_paper.py](./scripts/check_llm_paper.py)
