# LLM 顶会论文叙事架构与文风细则指南

本指南为 `llm-paper-writer` 的写作细节手册，包含 **八条文字规范的正反改写实例**、**5 篇 A 类顶会范文的拆解模板** 以及 **八个核心章节 + 极简附录的段落级叙事蓝图**。

---

## 一、八条文字书写规范：典型问题与高水平改写对照

### 1. 消除破折号（`--` / `---`）与多分号、多冒号
低质量草稿常依赖破折号插叙、分号堆叠并列分句、冒号强行解释，读起来破碎且带有明显机器拼接感。应改用从句、介词短语或分成有过渡的前后句。

- **反例（含 `---`、多分号、多冒号与 `\emph`）**：
  ```latex
  A central question is how far a model can improve \emph{without external help}: without a teacher or labels.
  Existing methods fall short for three reasons: proxy allocators rank configurations poorly; black-box search needs too many evaluations; and agentic methods rely on an \emph{outside} frontier model --- leaving the target model out of the loop.
  ```
- **正例（零破折号、零分号、零冒号、零斜体，句间自然过渡且句式有变化）**：
  ```latex
  A central question in self-improving language models is how far a frozen model can advance without relying on stronger teachers, external APIs, or labeled supervision.
  Existing compression paradigms leave the target model out of this decision.
  While analytical allocators optimize local layer-wise proxies, those additive estimates frequently misrank full-model degradation under tight memory budgets.
  Black-box search avoids proxy bias by querying the end metric directly, yet its sample complexity becomes prohibitive at tens of billions of parameters.
  Recent agentic approaches reduce search trials through code generation, but they still delegate every design choice to an external frontier model rather than the model being compressed.
  ```

### 2. 句间过渡（Given-to-New 已知接新知原则）
每句话的前半部分应锚定上一句已经建立的信息（Given），后半部分再推进新信息（New），使整段形成严密链条：

| 衔接关系 | 自然过渡起手方式（避免机械堆砌 ` First, Second, Moreover`） |
|---|---|
| 指代并深化上一句现象 | `This discrepancy arises because...` / `Under such a memory cap,...` / `That local approximation breaks down when...` |
| 从局限转向本文切入点 | `To decouple decision quality from external supervision, we...` / `Rather than summing isolated layer errors, our formulation...` |
| 从公式/机制过渡到实现或效果 | `Evaluating this objective across all candidate bit-widths would normally require...` / `In practice, caching layer-wise outputs reduces each trial to...` |
| 从主实验数字过渡到原因分析 | `The margin widens further as the byte budget tightens from 4-bit to 3-bit.` / `Inspecting the resulting bit-width allocations reveals why...` |

### 3. 句式多样化（打破主谓宾单调重复）
同一自然段（通常 4–6 句）内，主动组合以下 4 种句型结构：
1. **核心论断短句（10–16 词）**：用于段首立论或段尾收束（如 `Existing allocators leave the target model out of this decision.`）。
2. **让步/对比复合句**：用于公平评价前人工作并引出缺口（如 `Although Hessian-weighted proxies capture within-layer curvature, they ignore cross-layer error cancellation.`）。
3. **目的/方式前置句**：用于自然引出方法设计或控制变量实验（如 `To isolate the model's reasoning from raw search budget, we compare against four model-free optimizers under identical evaluation quotas.`）。
4. **定量实证陈述句**：主语交替使用实验设置、方法名或具体现象，避免连续以 `We`、`Table X`、`Figure Y` 开头（如 `Across three independent seeds at the 4-bit budget, \ours{} lowers held-out KL divergence by ... relative to uniform GPTQ (\cref{tab:main}).`）。

### 4. 严控加粗与零斜体检查清单
- **绝对禁用**：`\emph{...}`、`\textit{...}`、`{\it ...}`、`{\em ...}`。
- **常见误用替换**：
  - 想用斜体强调对比词（如 `its \emph{own} weights`）→ 直接去掉斜体，靠句意与词序本身形成对比（`its own weights rather than an external teacher's feedback`）。
  - 想用斜体标新概念（如 `we call this \emph{self-quantization}`）→ 直接用正体（`we study self-quantization without external assistance`）。
  - 想在句中加粗核心结论（如 `\textbf{Our method achieves SOTA}`）→ 改为平实正体定量陈述，只把数值表格里的最优数字用 `\textbf{...}` 标粗。

### 5. 严禁防御性表达（四类典型防御腔与顶会自信平实写法对照）
当作者把内部查新避嫌笔记、实验排障记录或对审稿人的担忧直接写进正文时，会产生强烈的“心虚感”，主动诱导审稿人抓把柄。顶会论文永远**正面陈述事实、自然归功前人、用精确边界代替自我拆台**：

| 防御性表达类型 | 反例（防御、心虚、自辩腔） | 正例（A 会自信、客观、正面陈述） |
|---|---|---|
| **① 免责声明式归功**<br>（生怕被说抢功而自我否定） | `MixQuant also finds that static sensitivities fail at low bits, so we do not claim this observation as ours. We inherit the KL objective from QDA; these are not our contributions.` | `Consistent with recent observations that static layer sensitivities degrade under tight bit budgets \citep{mixquant}, we score full-model candidates via self-generated trace KL \citep{qda} within an iterative self-quantization loop.` |
| **② 预设质疑/自我怀疑式铺垫**<br>（没等审稿人问先自己心虚） | `Because a positive result is easy to over-read, we use a pre-registered protocol. Q0* re-tunes damping to check that Q0 is not a weak reference.` | `We evaluate all methods on held-out trace sets under matched evaluation budgets, including a damping-tuned GPTQ baseline ($Q_0^\ast$) alongside uniform $Q_0$.` |
| **③ 刚下结论立刻自我拆台**<br>（在正文里反复给自己的证据泼冷水） | `This diagnoses where the knapsack loses; it does not by itself explain why the model wins or loses, and should be interpreted with caution.` | `This low rank correlation explains why additive proxy allocators misorder candidates at 3-bit budgets. We next examine how archive-guided program search navigates this non-additive landscape.` |
| **④ 把内部排障/补实验流水账搬上台面自辩** | `A defect in the size check of our first runs refused valid configs, so we fixed it. TPE was added after early results had been seen, so it is merely descriptive.` | 直接报告修复后最终干净、可复现的统一实验协议与全部搜索基线的同口径对比结果；不在正文里讲研发过程中的历史 Debug 故事。 |

### 6. 专有名词三铁律：严禁自造词、首次出现必解释、非专有名词严禁大写

LLM 写论文极易犯三种术语毛病：① 把普通模块或实验步骤首字母大写包装成“自造伪专有名词”；② 第一次抛出领域专有名词或缩写时不做任何解释；③ 在句子中间随意大写普通技术概念。必须严格按以下规范改写：

| 违规类型 | 反例（自造词 / 乱大写 / 首现无解释） | 正例（文献真实术语 + 首现括号/插入语解释 + 普通词全小写） |
|---|---|---|
| **① 自己瞎编专有名词 & 普通概念乱大写** | `Each Editor Session queries the Self-Measurement Table, passes the Exact Byte Gate, and updates the Generational Archive Loop on the Selection Set.` | `Each editor session queries precomputed weight-sensitivity tables, verifies candidates against the exact byte cap, and updates an archive of evaluated configurations on the selection traces.` |
| **② 真实专有名词首次出现缺少解释** | `We compare against GPTQ, AWQ, and TPE using KL on DAPO-Math.` | `We compare against GPTQ~\citep{gptq}, a second-order layer-wise weight quantizer, AWQ~\citep{awq} (activation-aware channel scaling that protects salient weights), and the Tree-structured Parzen Estimator (TPE, a sequential Bayesian hyperparameter optimizer)~\citep{optunatpe}, scoring candidates by Kullback-Leibler (KL) divergence from the full-precision output distribution.` |
| **③ 用破折号解释专有名词**（违背禁破折号铁律） | `We study PTQ --- compressing frozen weights without retraining --- at tight budgets.` | `We study post-training quantization (PTQ, compressing frozen weights without gradient updates) under fixed memory budgets.` 或 `We study post-training quantization (PTQ), which compresses frozen weights without gradient updates, under fixed memory budgets.` |

- **自检判准**：凡是你在句中写了一个首字母大写的词或全大写缩写，先问两个问题：
  1. **它在别的已发表论文（`refs.bib` 文献）里是公认专有名词吗？** 如果不是（只是你自己取的模块/集合/步骤名，除本文主方法名 `\ours{}` 外），**立刻改成普通小写机制描述**，绝不生造概念词。
  2. **这是它在本文中第一次出现吗？** 如果是，**立刻用 `(...)` 或 `, ...,` 补上半句简明准确的解释**。

### 7. 禁用 AI 高频空洞词汇表
写完后全文检索并剔除：
- 动词：`delve`, `underscore`, `harbor`, `foster`, `embark`, `unleash`, `revolutionize`, `streamline`
- 形容词/副词：`seamlessly`, `groundbreaking`, `pivotal`, `paramount`, `intricate`, `meticulously`, `holistic`, `realm`, `tapestry`, `testament`
- 句首口头禅堆砌：同一节中重复出现的 `Notably,`, `Crucially,`, `Importantly,`, `Remarkably,`, `Interestingly,`（用具体逻辑因果替代廉价副词感叹）。

---

## 二、5 篇已录用 A 类顶会范文深度风格笔记规范（`paper/notes/exemplar_style_guide.md`）

`paper/notes/exemplar_style_guide.md` 是连接“范文原文”与“本文逐节落笔”的核心桥梁，**目标体量约 200–300 行**（绝不能敷衍成空泛的几十行提纲）。必须基于 `pdftotext` 提取的 5 篇范文全文与原版 PDF 图表，按以下 **9 节标准结构** 完整撰写：

```markdown
# A 类顶会范文叙事与图表风格拆解（<项目/论文简称>，<目标会议> 投稿）

## 1. 范文清单（录用状态官方核验 + 本地全文路径）
| 键 | 论文标题与作者 | 录用会议 | 官方录用核验页面 | 本地全文（PDF / .txt 路径） | 与本文的具体关联（同子问题/同方法范式/同主线） |

## 2. 各章节篇幅占比与小节粒度
- 5 篇范文逐章页数与占正文百分比对比表（Intro / Related Work / Method / Experiments / Analysis & Ablation / Conclusion + Lim. / Appendix）
- 共性规律总结（各章段落数、是否用粗体 `\paragraph` run-in 标题替代三级标题、正文与附录的分工边界）
- 换算到本文目标会议页数上限（如 8 页或 9 页）的逐章精确页数预算

## 3. Introduction 怎样从背景收束到问题
- 5 篇逐篇拆解表：段数 | 从背景一步步收束到缺口/问题的具体逻辑链 | 首图/首表位置与内容 | 贡献的写法
- 可迁移规律提炼：如何把缺口落到一个**可检验的隐含假设 + 反例/可测事实**上；如何在进方法细节前写一段清晰的“形式化设定定义（给定什么、求什么）”；结果概览如何同时报增益与评估成本

## 4. Related Work 按主题分段与段尾边界收束
- 5 篇逐篇拆解表：摆放位置（第 2 节或结论前） | 主题/机理分段方式 | 每段结尾如何落到与本文的边界上
- 可迁移规律提炼：同机理 2–5 篇合流归纳共同假设（不逐篇写摘要）；**每段最后 1–2 句必须落在一个具体可检验属性的边界差异上**（谁做决策、反馈从哪来、是否迭代、预算是否固定）；对最接近工作先客观承认贡献再给可检验差异（零免责声明）

## 5. Method：先讲直觉再给公式，问题与符号如何定义
- 5 篇逐篇拆解表：直觉放在哪里 | 问题与符号定义方式 | 公式密度 | 伪代码/真实输入实例呈现方式
- 可迁移规律提炼：“需求 → 设计”映射；**每个公式前必有一句“为什么需要这个量”，公式后必紧跟一句“换句话说它衡量什么”并接具体例子或数字**；符号在首次出现句内定义

## 6. Experiments / Analysis / Ablation：表格引入与数字连回机制
- 设置交代顺序（模型 → 数据划分 → 基线机理与公平预算说明 → 指标协议 → 实现细节）
- 表格引入方式（按控制变量/等预算分组、表题直接写结论、主表保留成本/预算列）
- 数字如何连到机制（差距在哪一区间扩大及机理、离上界还有多远、收益小处的机制归因、问题驱动的 Analysis run-in 标题、同评估预算横轴的消融对比）

## 7. 句子之间怎么衔接的抽象句式骨架（12–15 条，方括号 `[...]` 占位，只学骨架不抄原句）
按场景分类提炼抽象英文过渡句式骨架，例如：
- 已知接新知段首承接：`This [refutation / observation] of [assumption] implies that [prior approaches] can be sub-optimal, which motivates [our direction].`
- 从流派归纳到隐含假设：`Such approaches score each [unit] in isolation and then [combine], implicitly assuming that [property].`
- 设定定义段：`More concretely, we are given [model], [constraint], and [option set], and seek [assignment] satisfying [constraint] while minimizing [metric].`
- 表格总起与主例展开：`[Table X] compares [method] with [baselines] grouped by [matched budget]. Using [primary setting] as our running example, we next examine whether this trend extends to [other regimes].`
- 带预算陈述增益：`At [matched size / evaluation quota], [method] lowers [metric] by [Δ] relative to [baseline] ([interval]), recovering [p%] of the gap to [upper bound].`
- 问题式受控消融：`Does [method] gain from [core mechanism], or merely from [trial count]? To isolate [factor], we hold [budget and backbone] fixed and replace [component] with [variant].`
- 段尾收束并引出下一问（不自我拆台）：`[Result] indicates that [mechanism-level conclusion]. We next examine [follow-up question].`

## 8. 范文配图手法（重点拆解 5 篇主图风格供用户选择）与文献真实专有名词白名单
- **8.1 五篇范文主图逐篇风格拆解**：版式布局（如左具象微观对象+右权衡曲线合图 / 含真实提示或程序的极简闭环 / 前后真实样本对照）、具体画了什么非方块对象、配色编码语义
- **8.2 动机图与实验图范式**：反例小表/相关性散点/预算曲线/层间热图/胜平负条
- **8.3 文献真实专有名词与首现解释白名单**：`Term / Acronym`（出处 `[Key]`）→ 标准大小写与本文首现括号/插入语解释草稿

## 9. 针对本文（<当前论文名称>）每一节的具体建议（逐节落地施工图）
结合 `evidence_ledger.md` 与项目现状，**逐节**写出可直接执行的段落设计与改造清单：
- `### Abstract`（3–5 条具体落地建议）
- `### Introduction`（5–6 条：具体用哪个反例收束、主图放什么、贡献怎么写）
- `### Related Work`（分哪几段、每段末尾落到本文哪条具体属性边界、是否配勾选对比表）
- `### Method`（哪几条需求映射哪几个小节、哪几个核心公式前后补什么直觉句）
- `### Experiments`（主表怎么分组、主例先讲哪个设置、保留哪些成本/预算列）
- `### Analysis`（用哪 3–4 个问题作 run-in 标题、各配哪张具象分析图）
- `### Ablation`（如何按同预算曲线/表格组织、第一句固定什么变量）
- `### Conclusion` 与 `### Limitations`（4–5 句收束结构与客观边界清单）
```

---

## 三、八个核心部分的段落级写作蓝图（动笔前必做“原文 + 风格笔记”双重核对）

> **每节动笔前硬门禁**：写下面任何一节之前，必须① 先读 `paper/notes/exemplar_style_guide.md` 第 9 节对该节的具体建议与第 7 节抽象衔接句式；② 再打开本地缓存的 1–2 篇最贴近 A 会范文的 `.txt` / `.tex` 原文对应章节重读一遍，校准真实顶会行文质感后再动笔。

### 1. Abstract（150–220 词，单段，全文最后定稿）
- **句 1（背景与核心问题）**：点明研究的大方向与具体未解矛盾。
- **句 2（现有瓶颈）**：具体指出主流做法在什么关键约束下失效及原因。
- **句 3–4（本文方法）**：引出方法名称与核心机制（讲清输入什么、依靠什么关键设计做出什么决策，避免堆砌未定义符号）。
- **句 5–6（实验设定与硬核结果）**：交代评测基准、模型规模与公平对比基线，给出最关键的 1–2 组真实定量提升（或未跑完时标 `\tbd{}`）。
- **句 7（深层发现/意义）**：用一句实证洞察收尾（如机制在紧预算下的规律或关键消融发现）。

### 2. Introduction（通常 5–6 段，约 1.0–1.5 页）
- **段 1：研究背景与核心问题**。从领域真实需求切入，界定本文关注的具体科学问题。
- **段 2：为什么该问题关键且棘手（可锚定 Motivation 图）**。结合具体场景或先导观察，说明现有假设在真实约束下的矛盾。
- **段 3：现有技术路线及其结构性缺口**。按 2–3 类代表路线归纳前人推进到了哪一步，并用机理分析说明为什么仍无法解决上述矛盾。
- **段 4：本文方法主线（锚定主图 Figure 1/2）**。用流畅连贯的语言走完方法核心闭环，让读者明白每个关键设计如何针对性化解前文缺口。
- **段 5：实验设计与主要发现概览**。交代如何通过严谨协议（如对齐预算、强基线、多维度任务）验证方法，并概括最核心的定量与分析结论。
- **段 6：本文贡献总结（3 条 `itemize`）**。分别对应问题设定/协议或理论洞察、核心方法机制、系统实验与机制发现，每条末尾用 `(\cref{sec:...})` 指明对应章节。

### 3. Related Work（通常 3–4 个主题段，约 0.6–0.9 页）
- 按与本文最相关的 **2–4 个技术维度** 分主题段（可用 `\paragraph{Topic Name.}` 引导）。
- **每段内部结构**：先综合概括该方向的代表性工作演进脉络（将同机理的 2–4 篇文献合流讨论，而非逐篇写单句摘要），最后 1–2 句清晰界定本文与该类工作在假设、反馈信号或适用边界上的实质区别。

### 4. Method（约 1.5–2.2 页）
- **4.1 Problem Formulation**：明确定义输入、输出、约束条件、目标函数与核心符号，解释目标函数选择的合理性。
- **4.2 Method Overview（锚定主图）**：用一段话串联各个模块的输入输出数据流，给读者建立全局地图，再进入子模块细节。
- **4.3–4.k 核心模块展开**：每个小节固定采用 **“子问题动机 → 形式化公式/算法 → 直观解释与复杂度/工程实现要点”** 三步法。所有出现在公式里的符号必须在紧邻上下文中明确定义。

### 5. Experiment and Analysis（约 2.0–2.5 页）
- **Experimental Setup**：交代底座模型、数据集与划分、评测指标、所有对比基线的角色与公平对齐预算（如相同评测次数、相同训练 token 数或相同 GPU 小时）、统计显著性/多种子报告口径。
- **Main Results**：围绕主结果表（Table 1/2），先概括整体胜负格局，再分层解读对不同类别基线的具体改进幅度及跨任务泛化表现，对平局或基线表现强的维度如实客观分析，绝不回避。
- **In-Depth Analysis**：围绕 1–3 个核心科学追问展开（例如：性能增益来自核心机制还是搜索/参数量？方法学到了什么内部模式/分布变化？随着预算收紧或规模变化呈现什么规律？失败案例出在哪里？），每个追问配一张高信息密度实验图支撑。

### 6. Ablation Study（约 0.5–0.8 页）
- 聚焦验证 **“方法的每一个关键组件是否都不可或缺”**：
  - 保持其余超参与总计算预算不变，逐项移除或替换核心模块、损失项、历史记忆/反馈信号或数据构造策略；
  - 结合精炼的消融表或对比图，逐项解读去掉某模块后哪项指标下降最明显，从而印证 Method 章节提出的机制假设。

### 7. Conclusion（1–2 段，约 0.25–0.35 页）
- 用凝练且不同于 Abstract 句式的语言总结全文：回顾研究切入点、核心技术机制与最关键的实证规律，并基于本文发现提出 1–2 个具体可落地的后续研究方向。

### 8. Limitations（1–2 段，位置遵从会议模版）
- 坦诚交代当前工作的客观边界：例如实验覆盖的模型家族/规模上限、校准或训练数据的领域分布假设、极端预算或特定硬件内核下的推理延迟未覆盖项、以及实验中观察到的方差或退化边界。语气客观专业，不自我贬损，也不写“我们的方法太好以至于……”的假局限。

---

## 四、Appendix 极简准入自检表

动笔写 Appendix 前逐条核对，任何一条答“否”则不放入初稿 Appendix：
1. 正文是否通过 `\cref{app:...}` 明确指向了这一小节？
2. 审稿人如果不看这一小节，是否会怀疑核心算法无法复现或关键数学/评测细节存疑？
3. 这一小节是否足够精炼（能用半页参数表讲清的绝不贴三页配置日志）？
