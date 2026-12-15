---
name: future-work-paper
description: >-
  把实验循环（future-work-experiment 实现和统计、post-method-ablation-experiment-design 判断和定稿）得到的全部结果写成论文，包括主实验、扩大范围的实验和消融：模板由用户选；Abstract、Introduction、Method、Experiment、Analysis、Conclusion 分章节写，写法参考发现这个 future work 时读过的同领域论文（research-wiki/ 里的全文）；主图和每个实验结果图表都先用 figure-designer 设计再画；每个数字追到 experiment_method/<fw-slug>/results.md，每条引用来自读过的论文；最后用检查脚本核对引用、图和数字并编译，再由多个审核人（Codex gpt-6.3-astra、Antigravity Gemini 4 Carbon、Claude Fable 5.2 中选定的成员，用 agent-panel）共同审核故事线和整篇草稿。产物放在 paper/<fw-slug>/。当用户说“根据实验结果写论文”“把这个 FW 写成文章”“写 paper 初稿”“按 Abstract/Introduction/Method… 写”，或作为 future-work-pipeline 的第四阶段时，都要使用本 skill。只写 Introduction 用 intro-drafter；润色已有稿子用 paper-polish；投稿前审稿用 pre-submission-reviewer。
argument-hint: "[fw-slug 或 experiment_method/<fw-slug>] [— root: 项目根目录] [— template: neurips|icml|iclr|acl|其他路径] [— reviewers: codex,agy,claude]"
---

# 实验结果 → 论文

对 **$ARGUMENTS** 执行：检查前置材料 → 用户选模板 → 定故事和 claim（审核组审核）→ 读参考论文的写法 → 分章节写 → 设计并画图表 → 建参考文献 → 机械检查 → 编译 → 审核组审稿 → 汇报。

论文正文用 English；过程笔记、汇报用中文。日期写绝对值。

这个阶段要防三种失败：

1. **数字或引用不真实。** 论文里每个数字都要能在 `results.md` 和它指向的运行文件里找到；每条引用都要是 `research-wiki/` 里全文读过的论文（用户要求：查看文献必须看全文，相关工作一定要看）。编不出来的就留标记，不编。要引用的相关工作找不到全文时，告诉用户，请用户提供，拿到并读完之前不引用。
2. **故事和证据脱节。** 先写 claim 清单，每条 claim 对应一个结果或一张图；没有证据的 claim 不写。
3. **写法不像这个领域的论文。** 参考同领域论文怎样组织章节、怎样写实验设置，但只学结构，不搬句子。

## 0. 前置条件与目录

| 参数 | 默认 | 说明 |
|---|---|---|
| fw | 必填 | `experiment_method/<fw-slug>/` 或 slug，和方法、实验阶段的目录名相同（`<domain-slug>__FW-NN-<slug>`、`<domain-slug>__IDEA-NN-<slug>`，或 idea / 项目模式下的 `<项目短名>__<idea 短名>`） |
| `— root:` | 当前工作目录 | 下面有 `research-wiki/`、`search/`、`experiment_method/`、`paper/` |
| `— template:` | 问用户 | 会议模板，见第 1 步 |
| `— reviewers:` | `codex,agy,claude` | 审核组成员，任选：`codex` = Codex gpt-6.3-astra（不可用时回退 gpt-6-astra）、`agy` = Antigravity gemini-4-carbon-high、`claude` = Claude Fable 5.2。用法见 `agent-panel` skill |

**开始前检查**，缺任何一项就停下，告诉用户缺什么，并建议先完成对应的阶段（方法和初步实验缺失时用 `pre-method-experiment-design`；实验没跑完用 `future-work-experiment`；没有判断、扩展、消融或审计时用 `post-method-ablation-experiment-design`）：

- `experiment_method/<fw-slug>/results.md` 和 `final_report.md` 存在，README 的阶段是“完成”，且完整性审计已完成（`discussion/audit/decisions.md` 有记录）
- 测试集定稿运行已按最终 claim 标准给出结论；扩展设置和消融的结果都在 `results.md` 里
- `03_method.md`、`02_experiment_plan.md`、`novelty/NOVELTY_REPORT.md`、`00_fw.md` 或 `00_idea.md` 都在

结果未达成功标准时，不写成“方法有效”的论文。问用户：停止，或者改写成如实报告负结果和分析的文章。

先读 `<root>` 的 `CLAUDE.md`：

- 它禁止新建一级目录而 `paper/` 不存在时，先问用户放在哪里。`paper/` 已存在但装的是别的东西（比如另一篇论文的材料）时，也先问用户是否在其中建 `<fw-slug>/` 子目录，不要直接写入。
- 项目对论文修改有审核规定的，按规定先给用户看再改。

```
<root>/paper/<fw-slug>/
├── README.md               # 状态、模板、章节进度、未解决项
├── outline.md              # 故事线与 claim → 证据对照
├── style_notes.md          # 参考论文的章节结构笔记
├── template/               # 会议模板原件（不改）
├── main.tex  refs.bib
├── sections/abstract.tex  01_introduction.tex  02_method.tex  03_experiments.tex  04_analysis.tex  05_conclusion.tex
├── figures/specs/<fig>.md  # figure-designer 的设计
├── figures/scripts/<fig>.py  figures/<fig>.pdf
├── tables/<tab>.tex        # 由脚本从结果文件生成
├── build/                  # 编译输出
└── discussion/outline/  discussion/draft/   # agent-panel 审核存档与 decisions.md
```

目录已存在时先读 `README.md`，从未完成的章节继续。

## 1. 选模板

没有 `— template:` 时，用 AskUserQuestion 问用户用哪个模板（选项如 NeurIPS、ICML、ICLR、ACL/ARR，用户也可以给一个本地路径）。这个决定归用户，不要替用户选。

拿到模板文件：

1. 先找本地已有的：`find ~/Desktop/Project ~/Documents -name "neurips_*.sty" -o -name "icml20*.sty" -o -name "iclr20*_conference.sty" -o -name "acl.sty" 2>/dev/null`，以及用户其他论文目录。找到的复制到 `template/`，记下来源路径。
2. 本地没有时，请用户给模板目录，或者征得用户同意后从会议官网下载（告诉用户要下载的文件名和网址）。

在 `README.md` 记下模板、版本、页数限制。

## 2. 故事线与 claim

写 `outline.md`：

1. **定位：** 这篇是解决一个已被指出的开放问题（FW 文档第 1、2 节：哪些论文的作者把它列为 future work；从 idea 出发时用 IDEA 文档第 2 节的“仍是开放问题”的证据，或 `00_idea.md`）。
2. **故事线：** 问题 → 为什么现在的方法解决不了（来源论文自述的障碍）→ 关键观察或思路 → 我们的方法 → 证据。
3. **claim 清单：** 每条 claim 写对应的证据：`results.md` 的哪张表、哪一行，或哪张图。证据只覆盖部分设置的，claim 的范围也相应缩小（比如“在 1.7B 和 4B 上”，而不是“across scales”）。
4. **贡献：** 2–3 条，每条对应 claim 清单里的条目。

**审核组审核故事线**（`agent-panel`，`--mode review`，成员用 `— reviewers`，讨论目录 `paper/<fw-slug>/discussion/outline/`，`--cwd <root>`）：动笔前先审，比写完再改便宜。第 1 轮主持人消息给出 `outline.md`、`results.md`、FW 文档、`03_method.md`、`novelty/NOVELTY_REPORT.md` 的路径，请每个审核人检查：每条 claim 是否被它指向的结果支持、范围是否超出证据；故事线里“现有方法解决不了”的说法是否忠于来源论文原文；贡献是否和最接近的工作拉开了可核对的差异；审稿人最可能质疑什么。第 2 轮交叉审核。按 `agent-panel` 的要求核对后写 `decisions.md`，采纳的修改写回 `outline.md`。

## 3. 参考同领域论文的写法

从 `research-wiki/` 里挑 2–3 篇和本文最接近、读过全文的论文（FW 的来源论文或近邻）。读它们的 `txt` 全文，写 `style_notes.md`：每个章节分几段、每段做什么；实验设置怎么交代（数据、模型、超参、评测）；主结果表和消融表长什么样；Analysis 回答哪些问题；图放在哪里。

只记结构和做法，不复制句子。

## 4. 分章节写

开始前先按第 6 步建好 `refs.bib`。然后按这个顺序写，每章写完做一次自查再写下一章：

| 顺序 | 章节 | 依据 |
|---|---|---|
| 1 | Method | `03_method.md`：问题设定、整体框架、各模块（每个模块说清回答哪个子问题）、与最接近工作的差异 |
| 2 | Experiment | `02_experiment_plan.md` 与 `results.md`：设置（每项沿用了哪些论文的做法，引用之）、baseline、主结果、消融 |
| 3 | Analysis | 分析实验和消融：为什么有效、什么时候失效、开销；回答 FW 文档（或 `00_idea.md`）里的问题。`final_report.md` 的消融表是消融小节的依据；迭代表里诊断出的失败原因和调整、“方法的边界”一节，是写“什么时候失效”和局限的材料 |
| 4 | Introduction | 用 Skill 调用 `intro-drafter`，输入 `outline.md`、FW 文档、前面写好的章节和 `refs.bib` 的键列表，并说明三条约束（覆盖它的默认做法）：只引用 `refs.bib` 里的论文，不另做检索；引用写成 `\cite{key}`，不用 `[1]` 编号，也不附 References 列表；需要更多文献时列出来交还给你，由你按 future-work-search 的“全文规则”取全文、全文读完、登记行号并入库后再加入（取不到全文的立即告诉用户，请用户提供）。相关工作在这里交代：来源论文怎样把这个问题列为 future work，最接近的工作做到了哪一步 |
| 5 | Conclusion | 结论、局限（如实写没跑的设置）、未来工作 |
| 6 | Abstract | 最后写，只用正文里已有的数字和 claim |

用户列的六个部分不含单独的 Related Work 章节，相关工作放在 Introduction 和 Method 的对比里。目标会议通常需要单独的 Related Work 时，在汇报里提出来，由用户决定是否加。

**每章自查：**

- 每个数字能在 `results.md` 里找到，并写出 seed 数或区间。没有结果的地方写 `\pending{...}`（在 `main.tex` 里定义成醒目的红色宏），不编数字。
- 每个 `\cite` 指向 `research-wiki/` 里全文读过的论文；对它的描述回到 `txt` 全文核对，不只依据笔记或摘要。
- 不写防御性的话：直接写观察到的数字和结论，只保留避免误读实验所必需的说明。不用破折号串句子，不用空洞的形容词（如 “groundbreaking”“seamlessly”“delve”）。
- claim 不超出证据：pilot 写成 pilot，单个 seed 写成单个 seed。

## 5. 图表

**每张图都先用 `figure-designer` 设计**（Skill 工具，每张图或每组同类图调用一次），把它给出的方案写进 `figures/specs/<fig>.md`，再按方案实现：

1. **主图**（Figure 1 或方法总览图）：输入 `outline.md` 的故事线和 `03_method.md` 的框架，问它该用哪种范式和布局。实现用 TikZ、draw.io（有参考图时可用 `drawio-reconstruction`）或 matplotlib，导出矢量 PDF。
2. **每个实验结果图表**：主结果、消融、分析各自调用一次，输入要传达的结论和数据形状。

实现要求：

- 结果图用 `figures/scripts/<fig>.py` 直接读 `runs/` 或 `results.md` 里的数据生成，不手抄数字。
- 表格用脚本生成 `tables/<tab>.tex`，同样从结果文件读数。
- 画完按 figure-designer 的 QC 清单检查：矢量格式、字号、色盲友好、坐标轴范围诚实、caption 能独立读懂。

## 6. 参考文献

`refs.bib` 只收全文读过的论文：`search/*/papers.tsv` 里 `read_level` 是 `full`。只读过摘要、或台账里是 `partial` 的论文不收。在写第 4 步之前先建好它，因为各章节和 intro-drafter 都只能引用其中的键。条目的标题、作者、年份用 `python3 .claude/skills/future-work-search/scripts/fw_lit.py meta --id <id>` 从 arxiv.org/abs 取，并写 `eprint = {<arXiv ID>}`；没有 arXiv 版本的论文写 `note = {wiki: ext-<slug>}`，和台账里的 key 一致，第 7 步的脚本靠这两个字段核对阅读记录。已正式发表的，按 PDF 首页或会议页面改 venue。不凭记忆写任何条目。

写作中发现必须引用、但还没全文读过的相关工作（比如审稿人一定会问的最近工作）：按 future-work-search 的“全文规则”取全文并读完、入库后再加进 `refs.bib`；取不到全文的，用 `fw_lit.py need` 登记，立即在对话里告诉用户并请用户提供，正文里先写 `\pending{cite: <title>}`。

## 7. 机械检查与编译

```bash
python3 <skill-dir>/scripts/check_paper.py --paper <root>/paper/<fw-slug> \
  --results <root>/experiment_method/<fw-slug>/results.md --root <root>
```

它检查：引用键是否都在 `.bib` 里、被引用的每篇论文是否在某个 `search/*/papers.tsv` 里记为全文读过（`--root`）、图和 `\input` 文件是否存在、正文里的小数和百分数能否在结果文件里找到（允许四舍五入和小数→百分数）、是否残留 TODO / `\pending` / `??`。“cited papers not read in full” 里的每一条：读完全文后再引用，取不到全文就请用户提供，或者删掉这条引用。脚本列出的每个对不上的数字都要逐个追到来源：确实来自结果文件就把那个文件也传给 `--results`，否则改正。

编译到单独的输出目录，避免和编辑器或 `latexmk -pvc` 冲突：

```bash
cd <root>/paper/<fw-slug> && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex
```

修完所有错误和未定义引用；对照页数限制。

## 8. 审核组审稿

机械检查通过、编译成功后，把草稿交给审核组共同审核（`agent-panel`，`--mode review`，讨论目录 `paper/<fw-slug>/discussion/draft/`，`--cwd <root>`）：

- 第 1 轮主持人消息给出 `main.tex`、`sections/`、`outline.md`、`results.md` 和 `check_paper.py` 的输出（成员读 `.tex` 源文件），请每个审核人按审稿人的标准检查：claim 是否超出证据（逐条对 `results.md`）；对引用论文的描述是否忠于 `research-wiki/txt/` 原文；实验设置是否交代到可复现；有没有缺的 baseline 或消融；相关工作是否漏了审稿人一定会问的论文；写法上的 MAJOR 问题（逻辑跳跃、术语不一致）。按 CRITICAL / MAJOR / MINOR 分级。
- 第 2 轮交叉审核，得到合并的问题清单。
- 按 `agent-panel` 的要求核对后写 `decisions.md`。核对属实的问题改正文；涉及数字的回到 `results.md` 和运行文件核对；审核人提到、还没全文读过的论文，按 future-work-search 的“全文规则”读完再决定是否引用（取不到的请用户提供）。改完重新运行 `check_paper.py` 并编译。
- 需要新实验才能解决的问题不在这里补数字：列进汇报，交给用户决定是否回到实验循环，由 `post-method-ablation-experiment-design` 设计补充实验、`future-work-experiment` 跑。

## 9. 汇报

在回复里告诉用户：

1. 用的模板、页数（正文 / 附录）、PDF 路径
2. 每章的要点和主要 claim，以及每条 claim 的证据
3. 图表清单：每张图的 figure-designer 方案和文件路径
4. 检查结果：对不上的数字、残留的 `\pending`、缺的引用、没读全文的引用
5. 还在等用户提供全文的相关工作（`fw_lit.py need` 的表），以及它们卡住了哪些段落
6. 审核组：成员及实际模型、故事线审核和草稿审稿的主要问题、已修复的、未解决的分歧和需要新实验才能解决的问题
7. 还需要用户决定的事（比如是否加 Related Work、某个 claim 是否保留、是否补实验）

建议下一步用 `pre-submission-reviewer` 做投稿前审查。

## 被 future-work-pipeline 调用时

模板和审核组成员用 pipeline 第 0 步记录的选择，不再问用户。完成后把 PDF 路径和检查结果写回 pipeline 的状态文件（pipeline 传入的 `— pipeline-file`；旧运行是 `<root>/PIPELINE.md`）。
