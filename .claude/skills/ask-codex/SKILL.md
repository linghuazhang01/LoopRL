---
name: ask-codex
description: 通过本机已登录的 Codex CLI（codex exec，默认 gpt-6.3-astra，账号用不了时自动回退 gpt-6-astra 并记录）拿一个只读的第二意见、审稿意见，或让它开网页搜索协同找文献；能按 thread id 接着同一个对话继续问，每轮的提问、回复和元数据都存档。当用户说“问问 Codex”“让 Codex / astra 审一下”“和 Codex 讨论”“让 Codex 一起搜文章”“codex 的 astra 当 reviewer”，或某个流程需要一个非 Claude 的独立审稿人、需要 Codex 协同检索时使用。多个模型一起讨论或审核用 agent-panel；Gemini 用 ask-antigravity；独立的 Claude 审稿人用 ask-claude。
---

# Ask Codex

用 `scripts/codex_exec.py` 调本机已登录的 `codex`，以只读方式读材料、给意见；加 `--search` 时它还能上网检索。和 `ask-antigravity`、`ask-claude` 用同一套命令和存档格式，`agent-panel` 把三者并行组织成讨论组。

| 需求 | 用法 |
|---|---|
| 开新对话 | `codex_exec.py start` |
| 接着问 | `codex_exec.py reply --conversation <thread_id>`，或给 `--dir` 自动接最近一轮成功的对话 |
| 模型与推理强度 | `--model`（默认 `gpt-6.3-astra`）、`--effort`（默认 `high`，可选 low/medium/high/xhigh/max） |
| 账号用不了请求的模型 | 自动用 `--fallback-model`（默认 `gpt-6-astra`）重试一次，第一行 JSON 和 meta 里有 `fallback_from`；被拒的模型记在 `~/.local/state/ask-codex/unavailable_models.json`，12 小时内直接用回退模型、过期后再试原模型；`--fallback-model none` 则直接失败 |
| 网页搜索 | `--search`（Codex 自带的 live web search，搜过的 query 记在 meta 的 `web_searches`） |
| 结构化输出 | `--output-schema <schema.json>`，最后一条回复按 JSON Schema 返回 |
| 只读 | start 用 `--sandbox read-only`，reply 用 `-c sandbox_mode="read-only"`，不提供写权限 |
| 速度 | 默认 `--ignore-user-config --enable respect_system_proxy`：不加载 `~/.codex/config.toml` 里的 MCP 服务器、插件和 notify hook（它们让每次调用慢好几分钟，且对只读审稿没用），保留代理设置。要用用户配置时加 `--use-user-config` |

## 怎么调用

Codex 的响应时间波动很大（2026-12-03 实测同样的小问题 30 秒到 9 分钟），一轮常要几分钟到十几分钟。用 Bash 的后台运行，完成通知到了再继续，不要轮询。

```bash
python3 .claude/skills/ask-codex/scripts/codex_exec.py start --prompt-file <消息文件> --cwd <它可以读的目录> [--dir <存档目录>] [--search] [--effort high]
python3 .claude/skills/ask-codex/scripts/codex_exec.py reply --dir <存档目录> --prompt-file <消息文件>
```

`reply` 沿用 start 时的模型（回退后就是回退的模型）、推理强度、搜索设置和工作目录，这些记录在 `~/.local/state/ask-codex/threads/<id>.json`。短问题可以用 `--prompt "..."`。默认每轮限时 1500 秒，用 `--timeout` 调整。

输出：第一行 JSON（`status`、`conversation_id`、`model`、`fallback_from`、`response_file`），空一行后是回复正文。

## 存档（`--dir`）

每轮保存 `round-NN-prompt.md`、`round-NN-response.md`（只在成功时写）、`round-NN-meta.json`（thread id、请求和实际运行的模型、回退原因、网页搜索记录、状态和错误）、`round-NN-events.jsonl`（完整事件流）。同一轮重试时，失败那次的文件改名为 `round-NN-failed-<时间>-*` 保留。

和旧的各 skill 自带的 `ask_codex.py` 不同，这里不再把之前几轮拼进消息：`reply` 用 `codex exec resume` 接着 Codex 自己保存的对话，上下文还在。

## 写消息

- 消息要自成一体：它看不到我们的对话，背景、要回答的问题、希望的输出格式都写进去。
- 引用材料给相对 `--cwd` 的路径（例如 `research-wiki/txt/<id>.txt`），让它读原文；要求它引用文件时写路径和行号，引用网页给 URL，没读到的要标明。
- 协同检索时说清时间范围、要找什么、怎样返回（`fw_lit.py cosearch` 已经把这些写好了）。

## 收到回复之后

- 先到原文核对它引用的内容，再决定采纳与否。它给出的 arXiv ID 要先在 arxiv.org 上核对存在且标题一致（`fw_lit.py cosearch` 自动做），它提到、我们还没全文读过的论文只是线索。
- 退出码不是 0，或第一行 JSON 的 `status` 不是 `ok`，就是这一轮没有发生：如实报告错误，不要编写 Codex 的意见，也不要用 Claude 子代理冒充。
- 发生了回退（`fallback_from` 不为空）时，在汇报里写明实际是哪个模型回答的。

## 其他调用 Codex 的方式

本机还有 `mcp__codex__codex` / `mcp__codex__codex-reply`（Codex MCP）和 `mcp__codex-cli-bridge__ask_codex`（单轮、最长 600 秒、不留存档）。需要存档、续聊、网页搜索或结构化输出时用本 skill；novelty-check 一类原本写死 Codex MCP 的流程照常可用。

## 常见错误

| 现象 | 处理 |
|---|---|
| `codex not found` | 安装 Codex CLI，或设置 `CODEX_BIN` |
| `gpt-6.3-astra is not supported when using Codex with a ChatGPT account` | 多半是 Codex CLI 版本太旧：2026-12-13 实测 0.173.0 被拒、升级到 0.177.4 后可用。先升级 Codex CLI，再删掉 `~/.local/state/ask-codex/unavailable_models.json` 里这个模型的条目（否则 12 小时内仍直接用回退模型）；升级后仍被拒才是账号目录里没有这个模型，脚本会回退到 `gpt-6-astra` |
| 登录或额度错误 | 请用户在终端运行 `codex login` 或检查额度；不要替用户输入凭据 |
| `no saved settings for thread` | 这个 thread 不是本脚本开的，用 `start` 新开 |
| events 里大量 `Ignoring malformed agent role definition` | `~/.codex/agents/` 里的自定义角色缺 `developer_instructions`，只是警告，不影响结果 |
