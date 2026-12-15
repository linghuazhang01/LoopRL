---
name: ask-claude
description: 起一个独立的 Claude Code 进程（claude -p，默认 Claude Fable 5.2）当只读审稿人或讨论对象，拿第二意见，并能按 session id 接着同一个对话继续问，每轮存档。它看不到当前对话，所以是独立意见。当用户说“让 Fable 审一下”“问问另一个 Claude”“Claude fable 5.2 当 reviewer”“用 Claude 做第三个审核人”，或某个流程需要一个和当前会话无关的 Claude 审稿人时使用。多个模型一起讨论或审核用 agent-panel；Codex 用 ask-codex；Gemini 用 ask-antigravity。
---

# Ask Claude

用 `scripts/claude_exec.py` 起一个新的 `claude -p` 进程当审稿人。它是一个全新的会话：没看过我们的对话、没有我们的推理过程，只能读我们指给它的文件，所以给出的是独立意见。和 `ask-codex`、`ask-antigravity` 用同一套命令和存档格式。

| 需求 | 用法 |
|---|---|
| 开新对话 | `claude_exec.py start`（脚本生成 `--session-id`） |
| 接着问 | `claude_exec.py reply --conversation <session_id>`，或给 `--dir` 自动接最近一轮成功的对话（`claude --resume`） |
| 模型与推理强度 | `--model`（默认 `claude-fable-5-2`，也可写别名 `fable`）、`--effort`（默认 `high`） |
| 只读 | `--tools Read,Grep,Glob,WebSearch,WebFetch` + `--permission-mode dontAsk`（其他工具一律拒绝）+ `--strict-mcp-config`（不加载 MCP）+ `--disable-slash-commands`（不加载 skill） |
| 审稿人规则 | `assets/reviewer-system-prompt.md`，用 `--append-system-prompt` 传入 |

## 前提：claude CLI 要登录

子进程用的是命令行 `claude` 自己的登录状态，和桌面 app 的登录是分开的。先检查：

```bash
claude auth status
```

`"loggedIn": false` 时，请用户在终端里运行 `claude` 并完成 `/login`（或运行 `claude setup-token` 生成长期 token）。不要替用户输入任何凭据。2026-12-03 检查时本机 CLI 的 OAuth 已过期，需要用户登录一次。

**没登录时的替代办法：** 用 Agent 工具起子代理（`model: "fable"`），提示里写明它是只读审稿人、只用指定目录里的材料、最后一条消息就是完整回复；第 2 轮用 SendMessage 发给同一个 agent。在 agent-panel 里用 `--defer claude` + `panel.py record` 把回复登记进同一套存档，meta 里写 `via: "Agent model=fable"`。注意：Agent 子代理继承了当前会话的部分环境，独立性比 CLI 进程弱，汇报里要写明用的是哪种方式。

## 怎么调用

一轮通常要一到十几分钟。用 Bash 的后台运行，完成通知到了再继续。

```bash
python3 .claude/skills/ask-claude/scripts/claude_exec.py start --prompt-file <消息文件> --cwd <它可以读的目录> [--dir <存档目录>] [--model claude-fable-5-2] [--effort high]
python3 .claude/skills/ask-claude/scripts/claude_exec.py reply --dir <存档目录> --prompt-file <消息文件>
```

`reply` 沿用 start 时的模型、推理强度和工作目录（记录在 `~/.local/state/ask-claude/threads/<id>.json`）。默认每轮限时 1500 秒。

输出：第一行 JSON（`status`、`conversation_id`、`model`、`response_file`），空一行后是回复正文。

## 存档（`--dir`）

每轮保存 `round-NN-prompt.md`、`round-NN-response.md`（只在成功时写）、`round-NN-meta.json`（session id、请求和实际运行的模型、token 用量和费用、它调用过的工具及读过的文件、状态和错误）、`round-NN-events.jsonl`（完整 stream-json 事件流）。失败的重试改名保留。

脚本按子进程 init 事件里的 `model` 核对实际模型，和请求的不一致就当这一轮失败。

## 写消息与收到回复之后

和 ask-codex 相同：消息自成一体；引用材料给相对 `--cwd` 的路径；要求它写路径和行号、URL；收到回复先到原文核对；`status` 不是 `ok` 就是这一轮没有发生，不要编写它的意见。

## 常见错误

| 现象 | 处理 |
|---|---|
| `claude CLI is not logged in` | 请用户运行 `claude` 完成 `/login`；或改用上面的 Agent 替代办法 |
| `refusing to return it` | 实际模型和请求的不一致，检查 `--model` 拼写 |
| `no saved settings for session` | 这个 session 不是本脚本开的，用 `start` 新开 |
| 回复里出现插件或 hook 的输出 | 用户装的 SessionStart hook 会照常运行，不影响只读限制 |
