---
name: future-work-pipeline
description: >-
  把“找 future work 或验证 idea → 设计方法和最关键的初步实验、查新 → 实验循环（按设计实现、跑、统计结果；再根据结果判断是调整方法，还是方法已经 work、扩大实验范围并做消融）→ 根据全部实验结果和消融写论文”整条流程自动跑完：依次调用 future-work-search、pre-method-experiment-design，然后在 future-work-experiment 和 post-method-ablation-experiment-design 之间循环，直到方法定稿、测试集运行和完整性审计完成，最后调用 future-work-paper。开头一次性问清模板、算力和下载预算、讨论组 / 审核组成员（Codex gpt-6.3-astra、Antigravity Gemini 4 Carbon、Claude Fable 5.2 可多选，所有讨论和审核都由多个成员共同进行，用 agent-panel），之后只在超出预算的 GPU 启动或下载、idea 新颖性不够、结果未达标、相关工作找不到全文需要用户提供这类必须由用户决定的地方停下；检索时 Codex 协同找文章；候选从论文本身的局限出发（我们读出的、作者承认的、未解释的现象），讨论组按发现角度提 idea，作者写的 future work 只作参考，也可以直接给一个 idea 先做验证；所有查看的文献都读全文；所有读过的论文放进 research-wiki/ 复用，搜索阶段放 search/，方法设计和实验循环放 experiment_method/，写作阶段放 paper/，状态和每轮实验记在 pipelines/<domain-slug>.md（每条线一份，同一项目可以并行跑几条线），中断后能接着跑。当用户说“自动跑完整个 future work 流程”“从找 future work 到写论文一条龙”“future work pipeline”“全自动做这个方向”“从这个 idea 一路做到论文”“接着跑 pipeline”，或给出一个 domain / idea 并希望一路做到论文时，都要使用本 skill。只想做其中一个阶段时，直接用对应的单个 skill。
argument-hint: "[domain] [— idea: idea 文件或一段文字] [— root: 项目根目录] [— months: 12] [— reviewers: codex,agy,claude] [— template: …] [— fw: FW-NN] [— max-iters: 3] [— resume]"
---

# Future Work Pipeline

对 **$ARGUMENTS** 执行：设置 → 阶段 1 找 future work（或验证 idea）→ 选 FW → 阶段 2 设计方法和初步实验、查新 → 阶段 3 实验循环（实现与统计 ↔ 判断与下一步设计）→ 阶段 4 写论文 → 汇报。

中文写作，日期写绝对值。

这个 skill 负责串联和决策，具体做法都在五个阶段 skill 里，执行到哪个阶段就用 Skill 工具调用哪个，并遵守它的全部规则（尤其是全文阅读、数字可追溯、成功标准事先写死、GPU 审批）。自动化的意思是：用户在开头把该定的定下来，之后不用守着；它不意味着跳过任何检查。

```
阶段 1  future-work-search ── 找 future work 并选一个 FW；或验证用户给的 idea
阶段 2  pre-method-experiment-design ── 方法 + 最关键的初步实验（iter-00）+ 查新
阶段 3  ┌→ future-work-experiment ── 按“当前待跑的设计”实现、跑、统计结果
        └─ post-method-ablation-experiment-design ── 判断：调整方法 / 扩大范围与消融 / 定稿 / 停止，写下一步设计
           （循环到定稿运行跑完、完整性审计完成）
阶段 4  future-work-paper ── 用全部结果（主实验、扩展、消融）写论文
```

**全文阅读（用户的硬性要求）：** 查看文献必须看全文，跟我们相关的工作一定要看；相关工作找不到全文时告诉用户，由用户提供。具体做法见 future-work-search 的“全文规则”，各阶段共用：找全文的顺序、`fw_lit.py need` 登记、`fw_lit.py ingest` 导入用户给的文件。自动化不能成为拿摘要顶替全文的理由。

## 目录

```
<root>/
├── pipelines/<domain-slug>.md   # PIPELINE 文件：设置、各阶段进度、实验轮次、决定记录、尝试过的 FW（每条线一份）
├── research-wiki/               # 共享论文库：papers/ pdf/ txt/，各阶段和以后的运行都复用
├── search/<domain-slug>/        # 阶段 1：台账、笔记、future_work/FW-NN-*.md 或 ideas/IDEA-NN-*.md
├── experiment_method/<slug>/    # 阶段 2：方法、初步实验、查新；阶段 3：代码、运行、结果、每轮判断和下一步设计、审计、final_report.md
└── paper/<slug>/                # 阶段 4：LaTeX、图表、PDF
```

**PIPELINE 文件**：每条线一份，`<root>/pipelines/<domain-slug>.md`（验证 idea 时用 idea 推断的 domain-slug）。同一个 root 可以同时跑几条线，各写各的 PIPELINE 文件，`research-wiki/` 和本地文献库共用（并行时的去重见 future-work-search 的“全文规则”）。2026-12-05 之前开始的运行把状态写在 `<root>/PIPELINE.md`，继续用它，不要搬。调用各阶段 skill 时把 PIPELINE 文件路径传给它（`— pipeline-file: <路径>`），阶段 skill 里说的“pipeline 的状态文件”就是它。

`research-wiki/` 的复用规则：任何阶段在读一篇论文之前，先用 `lit_store.py check` 查库；下载和抽取文本用 `fw_lit.py fetch --wiki <root>/research-wiki`，已有的文件直接复用；换 domain 再跑时，用 `fw_lit.py adopt` 继承已经全文读过的论文。每篇读完的论文都按 `literature-intake` 入库。

## 0. 设置（唯一一次集中提问）

1. **定 root。** 默认当前工作目录。读它的 `CLAUDE.md`：如果禁止新建一级目录，而 `research-wiki/`、`search/`、`experiment_method/`、`paper/` 中有不存在的，先问用户 root 放在哪里（比如新建一个项目目录），得到答复前不要建目录。已有同名目录但用途不同（比如 `paper/` 里是别的论文）时，也要先问。
2. **续跑。** `pipelines/` 下（或旧的 `<root>/PIPELINE.md`）已有这个 domain / idea 的 PIPELINE 文件，或带了 `— resume` 时，读它，从第一个未完成的阶段继续，跳过下面的提问（设置已记录）。带了 `— resume` 但有好几个 PIPELINE 文件、参数里没说是哪条线时，列出来问用户。阶段 3 按实验轮次表续跑：最近一轮的设计还没有 `run_report.md` → 调用 `future-work-experiment`；已有 `run_report.md`、还没有下一轮的判断 → 调用 `post-method-ablation-experiment-design`。
3. **一次问清**（用 AskUserQuestion，一次最多 4 个问题；参数里已经给了的不问）：
   - 论文模板：NeurIPS / ICML / ICLR / ACL（ARR），或用户给路径
   - GPU 启动与下载：每次启动前问我；或者在预算内直接启动，并允许下载来源论文的官方代码、所用数据集和模型权重（请用户在备注里写机器、GPU 编号、GPU 小时上限、下载总量上限）
   - 讨论组 / 审核组成员（`multiSelect: true`，建议全选）：Codex gpt-6.3-astra（账号不可用时自动回退 gpt-6-astra）、Antigravity Gemini 4 Carbon（gemini-4-carbon-high）、Claude Fable 5.2（独立 `claude -p` 进程）。所有阶段的讨论、审核都由选中的成员共同进行（`agent-panel`），包括阶段 3 每轮的判断、诊断和完整性审计。阶段 3 的实现审查例外：由 future-work-experiment 交给一个审查人（Codex gpt-6.2-sol，用不了时 agy gemini-4-neon），不用这里选的成员
   - 算力情况：项目 `CLAUDE.md` 已写清服务器和规则时，把读到的内容写成选项请用户确认；没写时请用户填写
4. 检查选中成员是否可用，结果写进 PIPELINE 文件：选了 Claude 就运行 `claude auth status`，未登录时请用户在终端运行 `claude` 完成 `/login`（不替用户输入凭据），用户暂时不登录就记下“Claude 成员通过 Agent 子代理参加”；选了 Codex 时注明 gpt-6.3-astra 不可用会自动回退。可以用一个两行的小问题跑一轮 `agent-panel` 冒烟测试，确认每个成员都能返回。
5. 写 PIPELINE 文件：

   ```markdown
   # Future Work Pipeline：<domain 或 idea 一句话>
   root：…　创建：YYYY-MM-DD　最近更新：YYYY-MM-DD HH:MM

   ## 设置
   | 项 | 值 | 来源 |
   |---|---|---|
   | 起点 | 找 future work（domain）/ 验证 idea（原文或文件路径） | 用户 |
   | 检索窗口 | arXiv 近 12 个月（YYYY-MM-DD 起）；顶会近 12 个月（YYYY-MM-DD 起）：ICML、ICLR、NeurIPS、ACL、NAACL、EMNLP、ICCV、CVPR、AAAI、IJCAI（验证 idea 时默认各 24 个月） | 默认 |
   | 论文模板 | … | 用户 YYYY-MM-DD |
   | 讨论组 / 审核组 | codex,agy,claude（实际模型、Codex 是否回退、Claude 是 CLI 还是 Agent） | 用户 YYYY-MM-DD |
   | Codex 协同检索 | on | 默认 |
   | 算力 | 机器、GPU、上限 | 用户 / CLAUDE.md |
   | GPU 审批 | 预算内预先同意 / 每次询问 | 用户 |
   | 方法调整轮数上限 | 3（`— max-iters`；退回修复、加 seed、扩展、消融、定稿运行不计入） | 默认 |

   ## 阶段
   | 阶段 | 状态 | 产物 | 更新时间 |
   |---|---|---|---|
   | 0 设置 | done | | |
   | 1 future-work-search | pending | | |
   | 选 FW | pending | | |
   | 2 pre-method-experiment-design | pending | | |
   | 3 实验循环（future-work-experiment ↔ post-method-ablation-experiment-design） | pending | | |
   | 4 future-work-paper | pending | | |

   ## 实验轮次
   | 轮次 | 设计文件 | 类型（初步 / 修复 / 加 seed / 诊断 / 调整 / 扩展 / 消融 / 测试集定稿） | 阶段（A 验证 / B 扩展与消融 / C 定稿） | 实验状态 | post-method 的判断与理由 | GPU 小时 | 更新时间 |
   |---|---|---|---|---|---|---|---|

   ## 尝试过的 FW
   | FW | 结果 | 原因 |
   |---|---|---|

   ## 等用户提供全文的相关工作
   | key | 标题 | 卡住了什么 | 请求日期 | 状态 |
   |---|---|---|---|---|

   ## 决定记录（只追加）
   ```

6. `research-wiki/` 不存在时初始化：`python3 ~/aris_repo/tools/research_wiki.py init <root>/research-wiki`。

## 1. 阶段 1：找 future work，或验证 idea

**找 future work**（默认）：用 Skill 工具调用 `future-work-search`，参数：domain、`— root: <root>`、窗口、`— venues: all`、`— venue-months: 12`、`— reviewers: <第 0 步的成员>`、`— cosearch: on`、`— pipeline-file: <PIPELINE 文件路径>`，以及算力信息（用于判断可行性）。

完成条件：至少一个 FW 文档，审核组的审核已完成（最多 3 轮），并且 `fw_lit.py verify --final` 对所有 FW 文档通过（引用的论文都读过全文，文档有完整的相关文章记录和审核记录）。一个都没有时停止，把阶段 1 的汇报（覆盖范围、淘汰原因）告诉用户，问是否换一个更宽的 domain。

有 FW 因为相关工作缺全文而“待定”时（verify 对它 FAIL）：把 `fw_lit.py need --dir <root>/search/<domain-slug> --ask` 打印的、还没问过的 blocking 请求在一条消息里告诉用户（deferred 的线索不问）、写进 PIPELINE 文件，请用户提供。已定稿的 FW 中有排名靠前且可行的，可以先选它进入阶段 2；用户提供全文、待定的 FW 定稿后重新排序，如果它排到当前 FW 前面，告诉用户，由用户决定是否切换。没有定稿的 FW 时，等用户提供后再继续。

**验证 idea**（给了 `— idea:`）：调用 `future-work-search` 的 idea 验证模式，参数：`— idea: <原文或路径>`、domain（如有）、`— root`、`— reviewers`、`— cosearch: on`。完成条件：IDEA 文档的审核完成（最多 3 轮），`verify --final` 通过。按结论分支：

| IDEA 结论 | 处理 |
|---|---|
| 新颖性“足够” | 跳过“选 FW”，用这份 IDEA 文档进入阶段 2 |
| 新颖性“勉强” | 把缺什么和加强建议告诉用户，记进决定记录，继续进入阶段 2；pre-method 设计方法时要回应加强建议 |
| 新颖性“不够”，或核心 claim 已被做过 | 停下，把最接近的工作和加强建议告诉用户，问：按某条建议修改 idea 再验证、换成找 future work，还是结束 |
| 待定（等全文） | 把待提供的论文告诉用户、写进 PIPELINE 文件，等用户提供后再定 |

## 2. 选 FW

验证 idea 时跳过本步，slug 是 `<domain-slug>__IDEA-NN-<slug>`。

选中的 FW 在后面三个阶段用 **fw-slug = `<domain-slug>__FW-NN-<slug>`** 作为目录名（`experiment_method/<fw-slug>/`、`paper/<fw-slug>/`）。

参数里给了 `— fw:`（FW 编号、fw-slug 或 FW 文档路径）就用它。否则按 `search/<domain-slug>/future_work/README.md` 的排序，依次考虑：

1. 状态：未解决优先于部分解决；审核组质疑“未解决”且没有消除的往后排
2. 证据：`gaps.json` 的分（Demand − Coverage）高的优先；同类里局限来自的独立论文和团队越多越好，作者也承认的局限比只有我们推断的可信；作者 future work 也提到的（`L+FW`）同等条件下优先，但要考虑同期竞争
3. 可行性：数据、代码、模型是否公开，估计的 GPU 小时是否在预算内（超出预算的不选）
4. 价值：解决后谁会在意

选第一名，把选择和理由写进 PIPELINE 文件的决定记录，在对话里用一两句话告诉用户，然后继续，不必等回复。

## 3. 阶段 2：方法与初步实验、查新

用 Skill 工具调用 `pre-method-experiment-design`，参数：FW 或 IDEA 文档路径、`— root`、`— reviewers`、`— budget`。它设计方法、最关键的初步实验（pilot、baseline 复现、核心对比、机制检查）、两级成功标准和后续计划概要，然后查新。

按它的结果分支：

| 情况 | 处理 |
|---|---|
| 查新两轮修改后仍为 ABANDON | 在“尝试过的 FW”记一行（撞上的论文），回到第 2 步选下一个 FW。最多尝试 3 个 FW，都不行就停止并汇报。从 idea 出发时停下问用户 |
| 讨论组 / 审核组成功作答的成员少于两个（登录失效、额度、超时） | 停下，告诉用户哪个成员失败及原因；用户修好后用 `panel.py round --only <成员>` 重跑，或由用户决定只用剩下的成员继续，记进决定记录 |
| 相关工作找不到全文（包括查新“待定”） | 停下，把待提供的论文告诉用户并写进 PIPELINE 文件，有 PushNotification 时发通知；用户提供后导入、全文读完，再从停下的地方继续。用户确认拿不到时，记进决定记录，按阶段 skill 的规定继续 |
| 初步实验或后续计划估计的 GPU 小时超出预算 | 停下问用户：提高预算、缩小方案，还是换一个 FW |
| 查新通过（PROCEED，或 PROCEED WITH CAUTION 且已修改） | 在实验轮次表写第一行（iter-00，初步，阶段 A），进入阶段 3 |

## 4. 阶段 3：实验循环

重复下面两步，直到 post-method 给出“完成”或需要用户决定：

1. **实现、跑、统计：** 用 Skill 工具调用 `future-work-experiment`，参数：slug、`— root`、`— budget`、`— pipeline-file`（实现审查人由它自己定，不传 `— reviewers`），GPU 审批为预先同意时加 `— gpu-approved`。它实现 README 里“当前待跑的设计”（第一轮是 `02_experiment_plan.md`），跑完写 `results.md` 和本轮 `run_report.md`。在实验轮次表里把本轮改成“实验完成”，填 GPU 小时。
2. **判断、设计下一步：** 用 Skill 工具调用 `post-method-ablation-experiment-design`，参数：slug、`— root`、`— reviewers`、`— budget`、`— max-iters`。它对照预期和成功标准、判断打没打过 baseline，和审核组一起决定走哪条路，并写出下一步实验设计。在实验轮次表里填它的判断和理由，新一轮写一行。

按 post-method 的决定分支：

| post-method 的决定 | 处理 |
|---|---|
| 退回修复 / 加 seed / 诊断实验 / 调整方法后验证（阶段 A） | 决定记录写一行：第几轮、判断、原因（调整的写诊断出的原因和出处）、下一步设计文件；回到第 1 步，不必等用户 |
| 方法已经 work，进入阶段 B：扩大范围与消融 | 决定记录写明阶段 A 通过的依据（成功标准的哪几条、打过 baseline 的数字和来源文件）；回到第 1 步，不必等用户 |
| 阶段 B 中又需要调整方法 | 同第一行；调整后在验证集上重新确认阶段 A 标准 |
| 方法定稿，进入阶段 C：测试集定稿运行 | 决定记录写定稿的方法版本（`03_method.md` 修改记录行、代码 commit）；回到第 1 步 |
| 完成：定稿运行跑完、按最终 claim 标准判断、完整性审计完成 | 把 `final_report.md` 路径和最终结论写进 PIPELINE 文件，进入阶段 4 |
| 调整改变了方法的核心思路 | post-method 先按 pre-method 第 5 步重新查新；ABANDON 时按阶段 2 的 ABANDON 处理 |
| 核心思路被推翻，退回重新设计 | 回到阶段 2，调用 `pre-method-experiment-design` 重新设计（它会读之前的失败原因、重新查新），记进决定记录；同一个 FW 最多重新设计一次，再失败按“停止”处理 |
| 停止：用完调整轮数或预算仍未达到阶段 A 标准；审核组和主持人都判断方向不成立；或测试集结果没达到最终 claim 标准 | 停下，把负结果、各轮诊断出的原因和证据告诉用户，问：结束；换下一个 FW；或者写一篇如实报告负结果和分析的文章。不要换指标或改标准来凑 |
| GPU 审批是“每次询问”，或下一步设计超出预算，或要下载预先同意范围以外的代码、数据、权重，或项目模式下要改项目原有代码 | 停下问用户；得到同意后继续 |
| GPU 作业要跑很久 | 在 PIPELINE 文件里记下作业 ID、日志路径、预计完成时间，告诉用户，结束本轮。用户回来后说“接着跑 pipeline”，或用 `/loop /future-work-pipeline — resume` 定期续跑，都从 PIPELINE 文件 接着做 |
| 讨论组 / 审核组成功作答的成员少于两个、相关工作缺全文、设计缺项需要退回设计方 | 同阶段 2 的处理；设计缺项时调用写这份设计的 skill 补齐 |

## 5. 阶段 4：写论文

用 Skill 工具调用 `future-work-paper`，参数：slug、`— root`、`— template: <第 0 步的选择>`、`— reviewers`。它不会再问模板。论文用阶段 3 的全部结果：`results.md`、`final_report.md` 里的主对比、扩展设置和消融表，以及迭代表里诊断出的方法边界（写进 Analysis 和局限）。

审稿时发现需要新实验才能解决的问题：停下问用户是否回到阶段 3，由 `post-method-ablation-experiment-design` 设计补充实验，再由 `future-work-experiment` 跑。

## 6. 每个阶段结束时

- 更新 PIPELINE 文件：阶段状态、产物路径、关键数字、实验轮次表、决定记录。上下文被压缩或会话中断后，只靠这个文件和 `experiment_method/<slug>/README.md` 就能接着做，所以要写得让一个没看过对话的人能接手。
- 在对话里用几句话告诉用户这个阶段（或这一轮实验）的结论。
- 用户可能不在电脑前：阶段完成、进入阶段 B 或 C、或需要用户决定时，如果有 PushNotification 工具，发一条简短通知。

## 7. 最后汇报

在回复里告诉用户：

1. 找到的 future work / idea 列表（标明来源类型 L / L+FW 和局限来自哪几篇论文）和选中的那个，以及理由；从 idea 出发时写 idea 验证的结论（是否已被做过、新颖性、加强建议）
2. 方法要点、初步实验、两级成功标准、查新结论
3. 实验循环：
   - 实验轮次表（每轮的设计、类型、阶段、post-method 的判断）
   - 阶段 A 何时、凭什么通过（打过 baseline 的数字和来源文件）
   - 阶段 B 的扩展设置结果和消融结果，方法在哪些设置下不 work
   - 阶段 C 的测试集结果对照最终 claim 标准，完整性审计结论
   - 调整方法的迭代表（每轮不如预期的现象、诊断出的原因、调整及出处、结果）
4. 讨论组和审核组：成员及实际模型，各阶段讨论 / 审核 / 判断 / 诊断 / 审计的主要共识（实现审查单独写：审查人和实际模型、几轮、修了什么、未解决的意见）、推翻了什么、仍未解决的分歧，缺席的成员
5. 论文：模板、PDF 路径、检查脚本的结果、审核组审稿结果、还没解决的项
6. 尝试过但放弃的 FW 及原因；重新设计过的方法及原因
7. 用了多少 GPU 小时（各轮分别多少）；Codex 协同检索找到多少篇其他来源没有的论文；Zotero、Obsidian 入库是否有失败，阶段 1 的 Obsidian 运行总结笔记路径（`fw_lit.py overview` 写的；选定的 FW 状态后来变了就先重跑一次）；全文读了多少篇，还有哪些相关工作在等用户提供全文、哪些用户确认拿不到
8. 所有产物的位置：PIPELINE 文件、`search/`、`experiment_method/`、`paper/`、`research-wiki/`

如实区分已验证的结论和还没验证的部分。
