---
name: agent-panel
description: 让多个不同模型组成讨论组或审核组，共同讨论、共同审核同一份材料：成员可从 Codex（gpt-6.3-astra，不可用时回退 gpt-6-astra）、Antigravity（agy，Gemini 4 Carbon）、Claude（Fable 5.2，独立进程）中任选，并行作答；第 1 轮各自独立回答，第 2 轮起每个成员看到其他成员的回答后逐条同意、反驳或修正，主持人（当前 Claude 会话）到原文核对后写决定记录。所有轮次都存档，失败的成员不会被编造意见。当用户说“多个 agent 一起讨论”“多个审核人共同审核”“让 Codex、Gemini、Claude 一起看看”“组个 panel 审一下”“多模型交叉审稿”，或某个 skill 的讨论、审核步骤要求多个审核人时使用。只问一个模型时直接用 ask-codex、ask-antigravity 或 ask-claude。
---

# Agent Panel：多模型共同讨论、共同审核

`scripts/panel.py` 把三个只读审稿人组织成一个组：

| 成员 | 后端 skill | 默认模型 | 备注 |
|---|---|---|---|
| `codex` | ask-codex | `gpt-6.3-astra`，effort high | 账号用不了时自动回退 `gpt-6-astra`，panel 文件里标明；`--search` 时可上网 |
| `agy` | ask-antigravity | `gemini-4-carbon-high` | 自带只读 agent，可读文件、搜网页 |
| `claude` | ask-claude | `claude-fable-5-2`，effort high | 独立的 `claude -p` 进程，需要 CLI 已登录；没登录时见“Claude 成员的替代办法” |

每个成员在自己的持久对话里作答（第 2 轮起是续聊，上下文还在），三个成员并行跑。

## 协议

**主持人**是当前 Claude 会话。主持人也是讨论的一方：它把自己的草稿、立场和最不确定的地方写进每轮的主持人消息，让成员针对它讨论；但主持人不能替任何成员发言。

| 轮次 | 讨论（`--mode discuss`） | 审核（`--mode review`） |
|---|---|---|
| 第 1 轮 | 每个成员独立给出分析和建议，看不到别人的回答 | 每个成员独立审核，按 CRITICAL / MAJOR / MINOR 列问题，附依据和修改建议 |
| 第 2 轮 | 每个成员看到其他成员第 1 轮的回答，逐条同意 / 反驳（附依据），说明是否修改立场，列出仍然影响决定的分歧，给出当前建议 | 每个成员逐条核对其他审核人的问题：确认 / 反驳 / 无法判断（附依据），补充遗漏，给出合并后的问题清单（注明谁提出、谁确认、谁反驳） |
| 第 3 轮（可选） | 只在还有会影响决定的分歧时开，主持人消息里点名这些分歧和已经核对过的证据 | 同左 |

默认两轮，最多三轮；调用方 skill 可以规定固定轮数（例如 future-work-search 审核 FW 结论时固定 3 轮，第 2、3 轮之间主持人先核对审核人举出的论文）。不要为了达成一致而继续开轮次，也不要让步：分歧如实记成“未解决”。

`panel.py` 自动在第 2 轮起的消息里附上其他成员上一轮的完整回答和对应模式的要求；主持人消息里只需要写本轮的新内容（例如主持人对第 1 轮意见的回应、新核对到的证据、要聚焦的问题）。

## 怎么调用

一轮要几分钟到二十多分钟（取决于最慢的成员）。用 Bash 的后台运行，完成通知到了再继续，不要轮询。

```bash
PANEL=.claude/skills/agent-panel/scripts/panel.py
# 第 1 轮：组建 panel（成员、cwd、模型只在第 1 轮设定，记录在 panel.json）
python3 $PANEL round --dir <讨论目录> --cwd <成员可读的根目录> --members codex,agy,claude --mode discuss --prompt-file <主持人消息>
# 第 2 轮：交叉讨论 / 交叉审核
python3 $PANEL round --dir <讨论目录> --prompt-file <主持人第 2 轮消息>
# 某个成员失败后（比如登录后）只重跑它
python3 $PANEL round --dir <讨论目录> --only claude
# 查看各轮状态
python3 $PANEL status --dir <讨论目录>
```

可选参数：`--search`（第 1 轮设定，给 Codex 开网页搜索）、`--timeout`（每个成员每轮秒数，默认 1500）、`--codex-model`、`--codex-effort`、`--agy-model`、`--claude-model`、`--claude-effort`。

输出最后一行 JSON：`round`、`mode`、各成员 `statuses`、`panel_file`。退出码 0 = 全部成功，2 = 部分成功或有成员待登记，1 = 全部失败。

## 存档

```
<讨论目录>/
├── panel.json                 # 成员、模型、cwd、每轮每个成员的状态 / 实际模型 / 回退 / 对话 id
├── round-NN-moderator.md      # 主持人消息
├── round-NN-panel.md          # 本轮所有成员的回答并排放（失败的只写原因）
├── outbox/round-NN-<member>.md   # 每个成员实际收到的完整消息
├── codex/  agy/  claude/      # 各成员脚本的 round-MM-prompt / response / meta / events
└── decisions.md               # 主持人写：逐条决定（见下）
```

## 每轮之后主持人要做的事

1. 读 `round-NN-panel.md`。
2. **核对，不按票数定对错。** 成员引用的文件行号、数字、论文，回到原文核对；成员提到、我们还没全文读过的论文只是线索：先按所在 skill 的全文规则取全文读完（取不到就请用户提供），再判断它对结论的影响。多数成员同意不等于正确，一个成员有可核对的证据也可以推翻多数。
3. 写 `decisions.md`，每条意见一行：

   | # | 意见（谁提出） | 其他成员的态度 | 核对结果（文件:行号 / URL） | 决定：采纳 / 不采纳 / 未解决 | 依据 |
   |---|---|---|---|---|---|

   最后写：共识、主持人的最终决定、仍未解决的分歧以及解决它需要什么证据。
4. 在对话里用几句话告诉用户：本轮讨论什么、各成员的主要意见、哪里一致哪里有分歧、你的决定和下一步。发出新一轮之前也说一句要讨论什么。

## 成员失败时

- 失败成员在 panel 文件里只有失败原因。**不要编写它的意见，也不要用别的模型冒充它。**
- 至少两个成员成功时可以继续，在 `decisions.md` 和汇报里写明谁缺席、为什么。只剩一个或零个成员成功时，先排查（登录、额度、超时），用 `--only` 重跑；仍不行就告诉用户，由用户决定是否只用剩下的成员继续。
- Codex 发生模型回退时，汇报里写明实际回答的模型。

## Claude 成员的替代办法（CLI 未登录时）

`claude auth status` 显示未登录时，先请用户在终端运行 `claude` 完成 `/login`（不要替用户输入凭据）。用户暂时不方便时：

1. 本轮用 `--defer claude` 运行：panel 照常调用其他成员，把 Claude 成员要收到的完整消息写到 `claude/round-MM-prompt.md`。
2. 用 Agent 工具起子代理（`model: "fable"`），提示：你是这个多模型审核组的 Claude 成员，只读，读 `<讨论目录>/claude/round-MM-prompt.md` 和其中引用的文件，只用 `<cwd>` 内的材料，最后一条消息就是你的完整回复。第 2 轮起用 SendMessage 发给同一个 agent。
3. 把回复原样存成文件，登记：`python3 $PANEL record --dir <讨论目录> --member claude --response-file <文件> --via "Agent model=fable" --agent-id <id>`。它会重新生成本轮的 panel 文件。
4. 汇报里写明 Claude 成员是通过 Agent 子代理参加的（它和主持人同属一个会话环境，独立性弱于 CLI 进程）。

## 在其他 skill 里怎么用

调用方 skill 传入成员列表（例如 `— reviewers: codex,agy,claude`），在需要讨论的步骤用 `--mode discuss`，在需要审核的步骤用 `--mode review`，讨论目录放在该 skill 的产物目录下（如 `experiment_method/<fw-slug>/discussion/<topic>/`）。`--cwd` 设成项目根目录，消息里的文件路径都写成相对它的路径。
