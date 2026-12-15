---
name: ask-antigravity
description: 通过 Antigravity CLI（agy，默认 Gemini 4 Carbon High）拿一个只读的第二意见或审稿意见，并能接着同一个对话继续问。对应 ARIS 里的 codex / codex-reply：start 开新对话，reply 按对话 id 续聊并沿用原来的模型和工作目录。当用户说“问问 Antigravity / Gemini”“让 Gemini 审一下”“用 agy 看看”“换 Antigravity 当 reviewer”“跨模型审稿用 Gemini”“把 Codex 换成 Antigravity”，“agy 的 carbon 当审核人”，或者某个流程需要一个非 Claude、非 Codex 的独立审稿人时使用。多个模型一起讨论或审核用 agent-panel；Codex 用 ask-codex；独立的 Claude 审稿人用 ask-claude。不用于配置 Antigravity 本身、登录或排查 agy 安装问题。
---

# Ask Antigravity

用 `scripts/agy_exec.py` 调本机已登录的 `agy`，让 Gemini 以只读方式读材料、给出意见。它和 `ask-codex`、`ask-claude` 用同一套命令和存档格式，`agent-panel` 把三者并行组织成讨论组。它和 ARIS 的 `mcp__codex__codex` 一一对应：

| codex-exec（ARIS） | 本 skill |
|---|---|
| `codex` 工具 | `agy_exec.py start` |
| `codex-reply` + `threadId` | `agy_exec.py reply --conversation <id>` |
| `model` + `config.model_reasoning_effort` | `--model`，agy 的模型 id 里已经带了推理强度，例如 `gemini-4-carbon-high`、`gemini-4-neon-xhigh`；用 `agy models` 查看全部 |
| `sandbox: read-only` | 固定只读，见下文；不提供写权限 |
| `cwd` | `--cwd`，也是 Antigravity 的工作区 |
| 返回 `{threadId, content}` | 第一行 JSON（含 `conversation_id`、`model`），空一行后是回复正文 |
| 续聊沿用建线程时的 model / config / sandbox / cwd | 续聊沿用 start 时的 model 和 cwd，记录在 `~/.gemini/state/agy-exec/threads/<id>.json` |

## 怎么调用

一轮通常要几十秒到十几分钟。用 Bash 的后台运行，完成通知到了再继续。

开新对话：

```bash
python3 .claude/skills/ask-antigravity/scripts/agy_exec.py start --prompt-file <消息文件> --cwd <它可以读的目录> [--model gemini-4-carbon-high] [--dir <记录目录>]
```

接着同一个对话问：

```bash
python3 .claude/skills/ask-antigravity/scripts/agy_exec.py reply --conversation <conversation_id> --prompt-file <消息文件>
```

`reply` 不接受 `--model` 和 `--cwd`，自动沿用 start 时的设置。给了 `--dir` 时可以省掉 `--conversation`，脚本会接着这个目录里最近一轮成功的对话。短问题可以用 `--prompt "..."` 代替 `--prompt-file`。默认每轮限时 1500 秒，用 `--timeout` 调整。

### 多轮讨论的记录（`--dir`）

和各 skill 里的 `ask_codex.py` 一样，每轮保存：

- `round-NN-prompt.md`：这一轮发出的消息
- `round-NN-response.md`：只在成功时写；失败的轮次没有这个文件，所以缺失的回复不会被当成真的
- `round-NN-meta.json`：conversation id、实际运行的模型、cwd、token 用量、状态和错误
- `round-NN-events.jsonl`：agy 的完整事件流，用来核对它读了哪些文件

同一轮重试时，失败那次的文件会改名为 `round-NN-failed-<时间>-*` 保留。

和 `ask_codex.py` 不同，这里不需要把之前几轮拼进消息：`reply` 用的是 agy 自己保存的对话，上下文还在。

## 只读是怎么保证的

`agy` 的默认模式在无头运行时会直接写文件、执行命令，不会先问，所以脚本加了两层限制：

1. 用隐藏的自定义 agent `claude-readonly-reviewer` 运行，它只有 `read_file` 和 `search_web` 两个工具，不继承 MCP 服务器。agent 定义在 `assets/claude-readonly-reviewer.md`；`agy --agent` 只认名字不认路径，所以脚本每次运行前会检查 `~/.gemini/config/agents/` 里的副本，缺失或内容不同时自动覆盖。
2. 再用 `--settings` 加 deny 规则：`write_file(*)`、`command(*)`、`mcp(*)`、`execute_url(*)`。

另外传了 `--disable-slash-commands`，消息里以 `/` 开头的内容不会被展开成命令或 skill。

只读只限制“写”，不限制“读”：它能读本机其他文件，也能上网搜索。如果只想让它用某个目录里的材料，要在消息里写明。

## 模型

- 默认 `gemini-4-carbon-high`（用户 2026-12-03 指定审核用 carbon）。Carbon 只有 low / medium / high 三档；要 xhigh 推理可以换 `gemini-4-neon-xhigh` 或 `gemini-4-hydrogen-xhigh`。2026-12-03 实测 `gemini-4-carbon-high` 和 `gemini-4-carbon-low` 都能正常返回。
- 脚本按 agy 返回的 `init.model` 核对实际运行的模型：不是 Gemini 系，或者和请求的不一致，就当这一轮失败。agy 也提供 Claude 模型，但用 Claude 模型审 Claude 的工作就不算跨模型审稿了。

## 写消息

- 消息要自成一体：它看不到我们的对话，背景、要回答的问题、希望的输出格式都要写进去。
- 引用材料时给出相对 `--cwd` 的路径，例如 `research-wiki/txt/<id>.txt`，让它自己去读原文，不要只贴摘要。
- 要求它引用文件时写路径和行号，引用网页时给 URL，没读到的内容要标明。

## 收到回复之后

- 先到原文核对它引用的内容，再决定采纳与否。
- 退出码不是 0，或者第一行 JSON 里 `status` 不是 `ok`，就说明这一轮没有发生：如实报告错误，不要编写 Antigravity 的意见，也不要用 Claude 子代理冒充。

## 常见错误

| 现象 | 处理 |
|---|---|
| `agy not found` | 安装 Antigravity CLI，或设置 `AGY_BIN` |
| 登录或额度相关错误 | 请用户在终端里运行一次 `agy` 完成登录，或检查额度；不要替用户输入凭据 |
| `conversation "<id>" not found` | 对话已被删除（例如 `agy conversations clean`），用 `start` 重新开始 |
| `no saved model/cwd for conversation` | 这个对话不是本脚本开的，用 `start` 新开 |
| `refusing to return it` | 实际模型不是请求的 Gemini 模型，检查 `--model` 拼写或 agy 的模型设置 |

## 把研究 skill 同步到 Antigravity

future-work 系列（search、method、experiment、paper、pipeline）、agent-panel、ask-codex、ask-claude、ask-antigravity，以及它们调用的 literature-intake、novelty-check、intro-drafter、figure-designer，也装在 Antigravity 里（`~/.gemini/config/skills/`）。Claude Code 这边的版本是源头；改完任何一个之后运行：

```bash
python3 .claude/skills/ask-antigravity/scripts/sync_skills_to_agy.py
```

脚本会重新生成 Antigravity 版本：改写路径、替换 `$ARGUMENTS`，在每个 SKILL.md 开头加上角色对应说明（主持人 = Antigravity 会话 gemini-4-neon，代替 Claude Opus 5.5；默认审核组和 Claude Code 版相同：Codex gpt-6.3-astra、gemini-4-carbon-high、Claude Fable 5.2），并给 agent-panel 写 `panel_defaults.json`。不是脚本建的同名目录不会被覆盖（要覆盖加 `--force`）；`--only a,b` 只同步部分 skill，`--dry-run` 先看会改什么。
