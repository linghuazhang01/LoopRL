# LoopRL：给所有代码 agent 的硬性规则

本文件适用于在本仓库工作的所有 agent（Claude、Codex 等）。`CLAUDE.md` 写配置对照组、KL、
分支等细节；两者冲突时以本文件为准。下面四条规则没有例外，除非用户在对话里明确要求改变。

规则 1、2、4 由 launcher 强制执行，对人和 agent 都一样：`rltt_baseline.launch` 在启动 Ray 之前
检查训练文件（SHA256、行数）、seed 和 wandb 设置，任一项不符就拒绝训练，并一次列出所有问题；
没有跳过检查的开关。dry-run 只报告，输出里的 `train_file_check` 和 `policy_violations` 就是检查结果，
`policy_violations` 必须为空才能启动。规则对应的固定值在 `rltt_baseline/config.py` 的
`REQUIRED_TRAIN_SHA256`、`REQUIRED_TRAIN_ROWS`（2.6B：`REQUIRED_TRAIN_SHA256_2P6B`、`REQUIRED_TRAIN_ROWS_2P6B`）、
`REQUIRED_SEED`、`REQUIRED_WANDB`。

## 1. 训练数据：1.4B 用 14,684 条合并过滤训练集，2.6B 用其中答对 1/4、2/4 的 8,417 条

- 所有 1.4B 训练（GRPO、RLTT、PLC 及其他方法，正式实验和消融；唯一例外是下面的 RLTT 论文设置）都用同一份数据：
  **14,684 条合并过滤训练集**；2.6B 用它的子集（见下面“2.6B 的例外”）。它由 12K 批次过滤出的 2,865 条和 rest45K 批次过滤出的
  11,819 条合并而成。

  | 项 | 值 |
  |---|---|
  | HF 数据仓库（私有） | `icemoon28/LoopRL-DeepMath-14684` |
  | 固定 revision | `6e0be984159c007d0abd3d717a55617774390907` |
  | 文件 | `data/train.parquet`，split `train` |
  | 条数 | 14,684 |
  | Parquet SHA256 | `353b572a7c3a492b1e50d87e4d5195a461950018331c12258ff704d60c480b41` |

- `LOOPRL_TRAIN_FILE` 必须指向这份文件。下载与校验命令见 README“过滤后的训练集”一节。
- **2.6B 的例外（用户 2026-12-18）**：2.6B 的训练（`model.num_hidden_layers: 48` 的所有配置）改用上面这份
  14,684 条里初始模型答对 1/4 或 2/4 的 **8,417 条**（更难；去掉了 3/4 的 6,267 条）。1.4B 不变。

  | 项 | 值 |
  |---|---|
  | 文件 | 本仓库 `data/deepmath14684_passes1to2_8417/train.parquet`（行号和生成方法见同目录 `manifest.json`、`README.md`） |
  | 条数 | 8,417（1/4：3,896；2/4：4,521） |
  | Parquet SHA256 | `ba783e1d003a666941d25636cec4d71ba7bda73ad9afde8d8d4ed4692e417b51` |
  | 环境变量 | `LOOPRL_TRAIN_FILE_2P6B`（2.6B 配置的 `args.train_file`） |

  launcher 按 `model.num_hidden_layers` 选要求的文件：48 层要求 8,417 条这份，其余要求 14,684 条那份（例外见下一条）；
  拿错了文件就拒绝启动。dry-run 的 `train_file_required` 写出这次要求的是哪一份。
- **RLTT 论文设置的例外（用户 2026-12-26）**：`configs/rltt_paper_1p4b_8gpu.yaml`（1.4B，生成上限 2,048）也用上面这份
  8,417 条，`args.train_file` 读 `LOOPRL_TRAIN_FILE_2P6B`。launcher 只对“方法是 RLTT 且 `max_completion_length` 为
  2,048”放行；其余 1.4B 训练（包括对照组里生成 16,384 的 RLTT）仍用 14,684 条。
- **启动训练前必须核对**：文件的 SHA256 等于对应的值，行数为 14,684（1.4B）或 8,417（2.6B 和 RLTT 论文设置）。
  任一项不符就不启动，先告诉用户。
- 2026-12-18 之前跑过的 2.6B run 用的是 14,684 条，和之后的 2.6B run 不是同一个训练集，不能放在一起比较。
- 不要用下面这些数据训练：仓库里的 2,865 条分量
  （`data/deepmath_level6_filter12k_passes1to3_no_yesno_01_truefalse/`）、未过滤的 57,046 题
  `deepmath_level6.parquet`、5,234 题或 3,006 题的中间版本、MATH 训练集。

## 2. 训练 seed 必须是 42

- 所有配置都写 `args.seed: 42`，`verl_overrides.data.seed: ${args.seed}` 让数据打乱也用 42。
- 不要在命令行覆盖 `args.seed` 或 `verl_overrides.data.seed`，也不要为了"多 seed"另开运行。
- 评估和诊断脚本的 seed 也用默认的 42，不要传别的值。
- 新写任何带随机性的脚本，`--seed` 默认值写 42。

## 3. 每次启动训练前，必须把全部配置参数告诉用户

适用于每一次训练启动，包括 smoke run、消融和重跑。顺序如下：

1. 用和正式启动**完全相同**的环境变量和命令行覆盖，先跑 dry-run：

   ```bash
   python -m rltt_baseline.launch --config <配置文件> --dry-run [与启动时相同的覆盖]
   ```

   dry-run 不启动 Ray，只打印解析后的完整配置（JSON）。`scripts/run_train.sh` 内部也会跑一次，
   但会丢弃输出，所以要单独跑。

2. 把下面这些内容完整告诉用户，再启动训练：
   - **代码**：`git rev-parse HEAD`、分支名（必须是 `main`）、工作区是否干净。
   - **配置文件**和全部**命令行覆盖**（`cli_overrides`）。
   - **环境变量**的实际值：`LOOPRL_TRAIN_FILE`（2.6B 和 RLTT 论文设置是 `LOOPRL_TRAIN_FILE_2P6B`）、`LOOPRL_MODEL_DIR`、`LOOPRL_OURO_DIR`、
     `LOOPRL_MATH500_JSONL`、`LOOPRL_OUTPUT_DIR`。
   - **数据核对结果**：dry-run 输出的 `train_file_check`（SHA256、行数）、`train_file_required`（这个规模要求的那一份），以及 `policy_violations`
     （必须为空）。
   - **全部参数**：dry-run 输出中的 `vendor_args`（原作脚本的全部参数，包括配置没写、取默认值的）、
     `verl_overrides`（含 `max_num_batched_tokens`、KL、mini-batch、betas、审计设置）、
     `config.plc`、`config.rollout`、`config.audit`、`config.wandb`、`env`、`reference_policy`。
     按类别整理成表格，不能只给摘要或只列改动过的项。
   - **wandb**：mode（必须是 `online`）、项目名、run 名，以及 dry-run 输出里的 `wandb_api_key`
     （必须是 `found`）和 `env_file.loaded_keys`。只报告密钥“已找到”，不报告密钥本身（规则 4）。
   - **与对照组的差异**：这次运行和同组其他方法的配置相比，除方法本身外是否还有差异；
     有差异必须逐项指出。

3. 发现违反规则 1、2 或 4，或者有用户没要求的共享参数差异时，不启动，先告诉用户。

4. 启动后告诉用户输出目录，以及 `<output_dir>/rltt_baseline_resolved.json` 的位置；这份文件
   记录了本次运行实际使用的全部参数。

## 4. wandb 必须 online，密钥只从 env.local 取

- 所有配置都写 `wandb.enabled: true`、`wandb.mode: online`、`wandb.project: looprl-ouro`。
  不要改成 `offline` 或 `disabled`，命令行也不要覆盖 `wandb.mode`。
- `WANDB_API_KEY` 放在训练机器本地的 `env.local`（仓库根目录；或用 `LOOPRL_ENV_FILE` 指定路径），
  格式见 `env.local.example`。launcher 启动时按 `KEY=VALUE` 逐行读取（不当 shell 执行），
  不覆盖已经设置的环境变量。
- `env.local` 已加入 `.gitignore`。**不要提交它，不要把密钥写进任何被跟踪的文件、配置、命令行、
  日志或给用户的回复里**；需要说明时只说“已找到 / 缺失”。
- `wandb.mode` 为 online 而找不到 `WANDB_API_KEY` 时，launcher 在启动 Ray 之前报错退出。遇到这种情况
  不要改成 offline 绕过，告诉用户在训练机器上补好 `env.local`。
- 训练节点必须能访问 wandb（api.wandb.ai）。不能联网时先告诉用户，不要自行改成 offline。
