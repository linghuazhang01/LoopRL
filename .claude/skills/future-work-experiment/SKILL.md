---
name: future-work-experiment
description: >-
  按设计好的方法和实验设计实现并跑实验、统计结果，不判断方法好坏、不改设计：读 experiment_method/<slug>/ 里“当前待跑的设计”（第一轮是 pre-method-experiment-design 写的 02_experiment_plan.md，之后是 post-method-ablation-experiment-design 写的 iterations/iter-NN/next_experiments.md，包括修复请求、调整后的方法、诊断实验、扩大范围的实验、消融和定稿后的测试集运行），申请算力，实现（优先在官方代码或项目原有代码上改，消融做成配置开关），冒烟测试，把设计的 baseline 实现清单里每个 baseline 都实现出来（官方代码、参考实现或按论文全文重写）、按对等的调参预算调参、复现论文报告的数字，第一轮和新增模块或 baseline 时由一个审查人审查实现（Codex gpt-6.2-sol；Codex 用不了时换 Antigravity gemini-4-neon），审查、修复、复查，直到没有未解决的 CRITICAL / MAJOR，按设计的顺序跑，每个运行一个目录；然后统计结果：均值 ± 标准差或置信区间，每个数字追到运行目录，做合理性检查（评测脚本与官方一致、baseline 复现差距、泄漏、收敛、seed 间方差），导出验证集预测和训练曲线供错误分析，写 results.md 和本轮的 run_report.md，交给 post-method-ablation-experiment-design 判断。GPU 作业可以由本会话启动，也可以由用户在服务器上执行；可以直接在当前项目的代码和运行目录上做。当用户说“开始做实验”“实现这个实验设计”“跑这一轮实验”“把下一步实验跑了”“统计一下实验结果”，或作为 future-work-pipeline 中每一轮的实现阶段时，都要使用本 skill。设计方法和初步实验用 pre-method-experiment-design；根据结果判断、调整方法、设计扩展和消融用 post-method-ablation-experiment-design；写论文用 future-work-paper。
argument-hint: "[slug 或 experiment_method/<slug>] [— design: 设计文件] [— code: 代码目录] [— root: 项目根目录] [— reviewer: codex|agy] [— budget: 资源与 GPU 小时上限] [— gpu-approved]"
---


# 按设计实现实验 → 跑 → 统计结果

对 **$ARGUMENTS** 执行：找到当前待跑的设计 → 资源与审批 → 实现、冒烟测试、实现审查 → 按设计的顺序跑 → 统计结果与合理性检查 → 写本轮 `run_report.md`，交给 `post-method-ablation-experiment-design`。

中文写作，专业术语保留 English，日期写绝对值。

**在整个流程里的位置：**

```
pre-method-experiment-design（方法 + 初步实验）
  → future-work-experiment（本 skill：实现、跑、统计结果）
  → post-method-ablation-experiment-design（判断；调整方法，或扩大范围、设计消融；写下一步设计）
  → 本 skill → post-method → … → future-work-paper
```

本 skill 只负责照设计做出来、跑出来、统计清楚。判断结果好坏、决定调方法还是扩大实验、设计消融，都是 post-method 的事；设计写错了或做不出来时退回设计方，不自己改。

这个阶段要防五种失败：

1. **把 bug 当成方法不行（或方法很好）。** 实现错、评测脚本和官方不一致、数据泄漏、训练没收敛，都会让结果看起来像方法不行，或者好得不真实。所以跑之前先冒烟测试、复现 baseline、审查实现，跑之后做合理性检查；查出来的实现问题在本 skill 里修好重跑，不交给 post-method 当成方法问题诊断。
2. **悄悄偏离设计。** 换了超参、少跑了 seed、换了评测子集、改了方法细节，post-method 拿结果和预期对照时就对不上。设计里写的每一项都照做。工程上必须改的（比如显存不够，改小 batch、加梯度累积、保持等效 batch）写进 `run_report.md` 的“偏离设计”一节；会影响方法或结论的改动（换模型、改损失、删实验、换数据）停下来，退回设计方。
3. **挑结果。** 只报好的 seed、只报某个检查点、删掉失败的运行。所有运行都留目录、都进统计；选检查点的规则按设计，设计没写就事先写明（最后一个，或验证集最优）。
4. **结果追不到来源。** 每个数字都要能追到一个运行目录里的日志或指标文件。没跑出来的数字不写。
5. **偷看测试集。** 只有设计里明确标为“测试集（定稿）”的运行才在测试集上评测。其他时候测试集的结果文件（包括运行时自动打分写出来的）不读、不报。

## 0. 输入、前置与目录

| 参数 | 默认 | 说明 |
|---|---|---|
| slug | 必填 | `experiment_method/<slug>/` 或 slug，和 pre-method、post-method 用的目录相同 |
| `— design:` | README 里的“当前待跑的设计” | 要实现的设计文件。README 没写时：没有 `iterations/iter-00/run_report.md` 就是 `02_experiment_plan.md`（iter-00），否则是最新的、还没有 `run_report.md` 的 `iterations/iter-NN/next_experiments.md` |
| `— code:` | 项目规则或 `<fw-dir>/code/` | 代码目录。项目已有代码时在它上面改 |
| `— root:` | 当前工作目录 | 下面有 `research-wiki/`、`search/`、`experiment_method/` |
| `— reviewer:` | `codex` | 实现审查人，只用一个：`codex` = Codex `gpt-6.2-sol`（ask-codex）；`agy` = Antigravity `gemini-4-neon-high`（ask-antigravity）。默认 `agy`（或独立的 `codex` `gpt-6.2-sol` 子进程），调用失败时自动换另一个（见第 2 步“实现审查”）。不用 agent-panel，不用其他模型 |
| `— budget:` | 读项目规则，没有就问 | 可用机器、GPU 编号、GPU 小时上限 |
| `— gpu-approved` | 否 | 用户已预先同意在预算内启动 GPU 作业和下载（pipeline 第 0 步会收集） |

**开始前检查**，缺任何一项就停下，告诉用户缺什么、该由哪个 skill 补：

- 设计文件里每个实验都有配置、seed 数、用哪个划分、GPU 小时、事先写下的预期结果。缺了 → 退回写这份设计的 skill（iter-00 是 `pre-method-experiment-design`，之后是 `post-method-ablation-experiment-design`），不自己补预期
- `03_method.md`：要实现的方法；新模块和消融的实现方式写在 post-method 的 `adjustment.md` 或 `expansion_ablation.md` 里
- iter-00：`novelty/NOVELTY_REPORT.md` 结论是 PROCEED，或 PROCEED WITH CAUTION 且已修改；项目模式下 README 里记了“未查新”也可以
- baseline 实现清单（iter-00 在 `02_experiment_plan.md`；之后新加的 baseline 在 post-method 的 `expansion_ablation.md`）：每个 baseline 的实现来源、配置、调参预算、复现目标。缺了 → 退回写设计的 skill
- `01_evidence.md`：baseline 复现要对照的论文数字

本 skill 在 `<fw-dir>`（`<root>/experiment_method/<slug>/`）里写：

```
<fw-dir>/
├── 05_compute.md                 # 资源、项目规则、执行方式、审批记录
├── code/                         # 实现（项目规则另有规定、或项目已有代码时写明实际路径）
├── runs/<run-id>/                # config、command.sh、代码版本、环境、完整日志、metrics.json、训练曲线、验证集预测
├── results.md                    # 结果表，每轮一节，每个数字后面跟来源文件
├── iterations/iter-NN/run_report.md   # 本轮实现和运行的报告（iter-00 对应 02_experiment_plan.md）
└── discussion/impl-NN/           # 实现审查的存档：codex/ 或 agy/（每轮的消息、回复、meta），review.md（逐条处理记录）
```

`run-id` 带上轮次，例如 `iter0-pilot-s1`、`iter2-abl-noM-s3`。项目模式下，代码和已有运行目录可以就是项目原有的（包括服务器上的），在 `README.md` 写明路径，不复制；新的运行按项目规定的位置放，没有规定时放 `<fw-dir>/runs/`。

先读 `<root>` 的 `CLAUDE.md`（和 `AGENTS.md`，如有）：项目对代码位置、服务器账号、环境、启动前检查、作业管理有规定的，一律按项目规定，并在 `05_compute.md` 里写明依据。项目没有 `CLAUDE.md` 时，规则从 runbook、README 等项目文档里找。目录里已有本轮的产物时先读 `README.md` 和本轮的 `run_report.md`（如有），从没跑完的实验继续。

## 1. 资源与审批

写或更新 `05_compute.md`：可用机器和 GPU、环境、项目规定的启动流程（账号、启动前检查等，按 `CLAUDE.md` 原样执行）、本轮设计估计的 GPU 小时、累计用量。

**执行方式**写清 GPU 作业和服务器命令由谁执行：

- **本会话直接启动：** 按项目规定的方式和启动前检查。
- **由用户执行**（本会话不能登录服务器，或项目规定由用户执行）：每条命令写成可以直接复制运行的形式，注明在哪台机器、几张卡、预计 GPU 小时、产出路径。用户把结果文件发回后再继续。用户自己运行就等于批准；交出命令之前仍要写清每条命令做什么。

**第一次启动 GPU 作业之前**（以及之后超出已批准范围时），向用户确认一份清单：

- 要下载的东西：每个代码仓库（网址）、数据集、模型权重，写明来源和大小
- 要运行的外部代码（来自哪个仓库、哪个 commit）
- 跑什么、在哪台机器的哪几张卡、命令、预计 GPU 小时、产出位置

只有用户已经预先同意了这份预算和下载范围（`— gpu-approved` 或 pipeline 第 0 步的记录），且本轮设计没有超出时，才可以不再询问；超出预算、要换机器、或要下载清单外的东西时重新确认。审批记录写进 `05_compute.md`。

## 2. 实现与冒烟测试

- **在官方代码或项目代码上改。** 来源论文有官方代码时优先在它基础上改：只用论文里链接的官方仓库，在第 1 步获得同意后再克隆，先读代码再运行，记录 commit。项目已有代码时在项目代码上改，按项目的规则（分支、测试、启动前检查），每次改动记 git commit。改动项目代码超出设计写明的范围时，先问用户。
- **设计项 → 配置。** 设计里的每个实验对应一份配置。消融做成配置开关（开关名和代码位置按 `expansion_ablation.md`；没写的由你定，写进 run_report），新 benchmark 做成数据配置，不复制一份代码去改。在 run_report 里列“设计项 → 配置 → run-id”的对照表。
- **冒烟测试。** 先用小数据、小模型在 CPU 或单卡上跑通；确认指标计算和官方评测脚本一致（同一批预测，两者给出相同的分数）；关键模块写最小的单元测试（loss 的符号和归一化、mask、采样逻辑）；每个消融开关测一次，确认它只改了设计说的那一处（单元测试或比较开关前后的计算图、diff）；在一个小 batch 上确认方法能把训练 loss 压下去。
- **验证集。** 按设计里的划分；数据集自带验证集就用它。设计没写划分时，从训练集按固定 seed 划一部分出来，写进 run_report，并在交接时提醒 post-method 补进 `02_experiment_plan.md`。
- **实现并复现 baseline。** iter-00（以及设计里加了新 baseline 时），实现清单里的**每个** baseline 都要实现，和我们的方法共用同一套数据加载、划分、评测脚本和日志格式，只有方法本身不同：
  - **官方代码：** 在第 1 步获得同意后克隆论文链接的仓库，记 commit 和许可证；先读代码，再把它接到我们的数据和评测上。接入时改动的地方逐条记下（只改接口，不改算法）。
  - **参考实现：** 用清单写的库和版本；和论文实现已知的差别写进 run_report。
  - **按论文全文重写：** 按清单列的章节、公式、伪代码、超参表的 `txt` 行号实现，代码注释写对应的行号；清单里列出的“论文没写清的细节”按清单的定法实现，清单没列、实现时才发现的细节，写进 run_report 的“偏离设计”一节，影响结论的退回设计方。关键部分写单元测试（loss、更新规则、采样）。
  - **调参：** 按清单的调参预算调（搜哪些超参、几组、几个 seed），只看验证集，调参记录写进 run_report，和我们的方法的调参记录放在一起，方便对照是否对等。
  - **复现检查：** 先在清单写的复现设置上跑，把复现的数字和论文报告的数字并列写进 `results.md`。差距超过清单写的可接受范围时，先查清原因（评测协议、超参、数据版本、实现细节），解决或写明它对结论的影响之后，再拿它和我们的方法对比。复现不了的 baseline 不能悄悄去掉，写进 run_report，交给 post-method 判断。
  - 项目已有 baseline 运行时直接用，不重跑，在 run_report 写明它得到的调参预算；预算不对等的，按清单补调。
- **实现审查（一个审查人）。** iter-00，以及本轮新增了模块、baseline、消融开关或数据集时做；只改超参、加 seed 的轮次不需要。审查人只用一个，不组 panel：
  - **审查人：** 默认用独立进程审查：可选 Codex `gpt-6.2-sol`（`--fallback-model none`）或 Antigravity `gemini-4-neon-high`（跨模型独立审查，避免同模型自审）。其中一个失败（账号不支持、额度、超时，重试一次仍失败）时换另一个，在 run_report 里写明换人的原因。两个都失败就停下告诉用户，不跳过审查，也不换成其他模型。审查人只读，不改文件。
  - **第 1 轮：** 消息里给出设计文件、`03_method.md`、关键代码的 diff 路径（或 commit 范围）和单元测试，请审查人逐项检查：代码是否实现了设计（loss、mask、采样、归一化）；评测是否和官方一致；有没有训练和评测之间的泄漏；每个消融开关是否只去掉了它该去掉的部分；每个 baseline 的配置和调参预算是否和设计一致；按论文重写的 baseline 是否忠于论文（对照清单里的 `txt` 行号）；接入官方代码时有没有改到算法本身。要求按 CRITICAL / MAJOR / MINOR 列问题，每条附 `文件:行号`、理由和修改建议。
  - **核对与修复：** 每条意见都回代码核对，不因为是审查人说的就照改。属实的修好、记 commit、重跑相关单元测试和冒烟测试；不成立的写明理由（附 `文件:行号`）。
  - **复查（同一个对话续问，最多再 2 轮）：** 把修改的 commit 和不采纳的理由发回去，请它确认每条是否已解决、修复有没有引入新问题。没有未解决的 CRITICAL / MAJOR 就结束。3 轮后仍有分歧：MAJOR 和 MINOR 写进 run_report 的“未解决的审查意见”，可以开跑；有未解决的 CRITICAL 就不启动实验，告诉用户。
  - **存档：** `<fw-dir>/discussion/impl-NN/` 下是审查人的消息、回复和 meta（含实际模型）；`review.md` 每条意见一行：

    | # | 问题（严重度） | 核对结果（文件:行号） | 处理：修复（commit）/ 不采纳（理由）/ 未解决 | 复查结论 |
    |---|---|---|---|---|

  ```bash
  REV=<fw-dir>/discussion/impl-NN
  # Codex gpt-6.2-sol（默认）；一轮几分钟到十几分钟，用 Bash 后台运行，完成通知到了再继续
  python3 .claude/skills/ask-codex/scripts/codex_exec.py start --prompt-file $REV/round-01-msg.md --cwd <root> --dir $REV/codex --model gpt-6.2-sol --fallback-model none --effort high
  python3 .claude/skills/ask-codex/scripts/codex_exec.py reply --dir $REV/codex --prompt-file $REV/round-02-msg.md
  # 也可跨模型用 Antigravity gemini-4-neon-high 独立审查：
  python3 .claude/skills/ask-antigravity/scripts/agy_exec.py start --prompt-file $REV/round-01-msg.md --cwd <root> --dir $REV/agy --model gemini-4-neon-high
  python3 .claude/skills/ask-antigravity/scripts/agy_exec.py reply --dir $REV/agy --prompt-file $REV/round-02-msg.md
  ```

## 3. 运行

**顺序：** 按设计写的顺序；设计没写顺序时 pilot → 核心对比 → 其余。设计里写了“满足 X 才继续”的，按字面条件执行：条件不满足就停下，把已有结果交给 post-method，不铺开后面的实验。这只是执行设计里写好的条件，不是你来判断方法。

**每个运行一个目录** `runs/<run-id>/`：`config`、`command.sh`、代码版本（git commit 或文件哈希）、环境信息、完整日志、`metrics.json`，以及训练曲线（按任务记录 loss、reward、KL、输出长度、梯度范数等）和验证集上的逐样本预测（post-method 做错误分析要用）。

长作业用后台运行（项目规定的 tmux / nohup 方式），用 Monitor 或后台命令等待，不要高频轮询。作业超过本轮能等的时间时，在 `README.md` 记下作业 ID、日志路径和预计完成时间，告诉用户，结束本轮；回来后从 README 接着做。

**失败时**写清现象、原因和修复，不删失败的运行目录：失败的运行也是证据。

## 4. 统计结果

**4.1 `results.md`**，每轮一节（`## iter-NN`），设计里的每个实验一张表：

- 每个数字后面跟来源文件路径，比如 `42.3 ± 0.6（runs/iter0-main-s{1,2,3}/metrics.json）`
- 均值 ± 标准差（或设计指定的置信区间、配对检验），写明 seed 数
- 复现的 baseline 与论文报告的数字并列
- 标明每个数字来自验证集还是测试集（定稿）
- 设计里有、但没跑或没跑完的实验，写原因
- 表格用脚本从 `metrics.json` 生成，不手抄数字

**不在这里判断**达标与否、是否符合预期、方法好不好：这些写在 post-method 的 `expectations.md` 和 `judgment.md` 里。

**4.2 合理性检查**，写进 run_report，每项写通过 / 没通过和证据：

| 检查 | 怎么查 |
|---|---|
| 评测一致 | 和官方评测脚本对同一批预测打分，结果相同 |
| baseline 复现 | 和论文报告的数字差多少，是否在 seed 间波动之内 |
| 泄漏 | 训练、验证、测试数据是否有重叠；预处理是否用到了评测数据 |
| 收敛 | 训练曲线末段是否已经平稳；没平稳的标出来 |
| seed 间方差 | 各配置的标准差；某个 seed 明显离群时查原因，不删 |
| 异常行为 | NaN、崩溃、输出长度失控、reward hacking 的迹象 |
| 和设计一致 | 每个设计项都按配置跑了；偏离写进“偏离设计”一节 |

查出的实现问题在本 skill 里修好、重跑，run_report 里记一行（问题、修复、重跑的 run-id）；解决不了的写进“未解决的合理性问题”，交给 post-method。

**4.3 导出分析材料**，写明路径：验证集逐样本预测（我们的方法和各 baseline）、训练曲线、数据集自带类别或难度分组上的分项结果。post-method 诊断时直接用这些，不用重跑。

## 5. 写 run_report 并交接

写 `iterations/iter-NN/run_report.md`：

1. 实现的设计文件和轮次
2. 设计项 → 配置 → run-id → 状态（完成 / 失败 / 没跑及原因）
3. 实现改动：改了哪些代码（commit）、新模块和消融开关在哪里、实现审查的结论（如有）：审查人和实际模型（Codex gpt-6.2-sol）、几轮、修了哪些问题、未解决的审查意见
4. baseline：每个 baseline 一行，写实现来源（仓库和 commit / 库和版本 / 按论文重写的代码位置）、接入时的改动、实际用掉的调参预算、复现的数字和论文报告的数字、是否在可接受差距内；复现不了的写原因
5. 偏离设计：每项偏离、原因、可能的影响
6. 合理性检查表；已修复的问题；未解决的合理性问题
7. 分析材料的路径
8. 本轮 GPU 小时、累计用量、还剩多少预算

更新 `README.md`：实验轮次表里本轮改成“实验完成”，填 GPU 小时；当前待跑的设计改成“无（等 post-method 判断）”。

在回复里简短告诉用户：跑了什么、主要数字（带来源文件）、合理性检查的结果、偏离和未解决的问题、用了多少 GPU 小时。下一步：交给 `post-method-ablation-experiment-design`（参数：slug）判断结果、决定调整方法还是扩大范围和消融。不要在这里说方法 work 或不 work。

## 被 future-work-pipeline 调用时

使用 pipeline 记录的 root、预算和 GPU 审批。实现审查不用 pipeline 的讨论组 / 审核组，按第 2 步只交给一个审查人（只用 Codex gpt-6.2-sol，用不了时停下问用户）。本轮跑完后把 run_report 路径和本轮 GPU 小时写进 pipeline 的状态文件（pipeline 传入的 `— pipeline-file`；旧运行是 `<root>/PIPELINE.md`） 的实验轮次表，由 pipeline 调用 post-method。超出预算的 GPU 启动或下载、设计缺项需要退回、长作业要等待时，照样立即告诉用户并写进 pipeline 的状态文件。
