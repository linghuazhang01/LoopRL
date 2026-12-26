# LoopRL

在 looped language model（Ouro）上做 RL 的实验代码。目前包含两个 baseline 和一个诊断工具：

- **GRPO baseline**：标准 verl GRPO，即 RLTT 论文中的 GRPO 对照（`trainer: grpo`）。
- **RLTT baseline**：Williams & Tureci, *Prioritize the Process, Not Just the Outcome: Rewarding
  Latent Thought Trajectories Improves Reasoning in Looped Language Models*, arXiv 2602.10520
  （`trainer: rltt`）。
- **逐轮梯度探测**（`rltt_baseline/diagnostics/`）：把 Ouro 四次循环共用参数的梯度拆成每一轮的贡献，
  统计范数、轮间余弦、抵消比和噪声基线。

原作代码（[jonwill8/RLTT](https://github.com/jonwill8/RLTT)）以 git submodule 的形式固定在
commit `06189850`，不做任何修改。本仓库只补上原作缺少的部分和我们需要的功能。

> 状态（2026-10-23）：CPU 单元测试和 tiny 随机模型测试通过；在 3×H200 上，RLTT 与 GRPO 各跑通
> 2 步 smoke run（GRPO 含 checkpoint 与 `hf_model` 保存，保存的模型可直接加载）；环境、数据、
> 模型三个准备脚本在服务器上从零跑通。逐轮梯度探测尚未在真实模型上运行。
> 2026-10-24 训练数据改为 SAPD 的 DeepMath 数据、prompt 2,048 / 生成 16,384 之后，只做了 CPU 测试和数据脚本实跑，
> GPU smoke run 尚未在新设置下运行。所有数字都不是实验结论。

## 本仓库补充了什么

| 模块 | 作用 |
|---|---|
| `rltt_baseline/ouro_rltt/` | 原作训练时加载 `Ouro-*-Thinking-RLTT` 模型，要求 forward 返回逐轮 log-prob、熵和 `exit_pdf`，但原仓库没有提供这份模型代码。这里按原作 actor 的调用接口重新实现 |
| `rltt_baseline/prepare_model.py`、`fetch_model.py` | 下载固定 revision 的 Ouro-2.6B-Thinking（或 `--model 1.4B` 时的 Ouro-1.4B-Thinking）并核对 SHA256，再生成训练用模型目录：权重软链接，官方 `modeling_ouro.py` 改名为 `modeling_ouro_base.py` 并加 transformers 4.57 兼容修改 |
| `rltt_baseline/prepare_data.py`、`prepare_math_train.py`、`verl_data.py` | 下载 SAPD 数学训练集（DeepMath-103K 难度 ≥ 6，57,046 题，核对 SHA256）、MATH 训练集（7,500 题）和 MATH-500；`train_file` 为 verl 格式 parquet 时原样使用其中的 prompt |
| `rltt_baseline/config.py`、`launch.py` | YAML 配置（`trainer: rltt / grpo`），支持命令行 dot-list 覆盖；`verl_overrides` 可以改任意 verl 配置 |
| `rltt_baseline/decode_last.py`、`vllm_decode_last.py` | 可选的 rollout KV 布局 `decode_last`（`rollout.kv_layout`，默认关闭）：prompt 保留每一轮的 KV，生成的 token 只保留最后一轮的 KV。只改变 vLLM rollout，训练 forward 不变 |
| `rltt_baseline/metrics.py` | driver 端的推理 RL 指标（训练正确率、组内全对/全错/混合比例、截断率、正确与错误回答长度等） |
| `rltt_baseline/workers.py` | RLTT 训练时额外记录逐轮熵、期望退出轮次和总 loss，原作的 loss 计算不变 |
| `rltt_baseline/plc.py`、`plc_workers.py` | PLC（`plc.enabled`，默认关闭）：最后一轮做 GRPO，前几轮用截断重要性比率的 off-policy PPO 代理目标加指向最后一轮的正向 KL 信赖域；λ=0 退回 GRPO |
| `rltt_baseline/loop_audit.py` | 逐轮分布审计（`audit.loop_distribution`，所有配置都打开）：每个生成 token 上各轮分布的 KL、熵和 top-k，按步写入 `audit/` |
| `rltt_baseline/advantage_audit.py` | 逐 token 的 advantage 审计（`audit.advantage_tokens`，所有配置都打开）：每个回答 token 的 GRPO advantage、老师与学生 log-prob、R 和 rl_coef·A + kd_coef·R，driver 按步写入 `advantage_audit/` |
| `rltt_baseline/loss_agg.py`、`grpo_workers.py` | loss 聚合方式（`loss_agg` 段）：Dr. GRPO 常数归一化、按题组内 token 平均；结果与 micro-batch 怎么切无关。GRPO 由 `grpo_workers.py` 的 `RowAggPPOActor` 实现，PLC 由 `plc_workers.py` 实现；`grpo_workers.py` 同时挂逐轮分布审计 |
| `rltt_baseline/diagnostics/` | 逐轮梯度探测：rollout 生成（`rollouts.py`）与探测（`probe.py`），GRPO loss 与 verl 0.6.1 逐项一致 |
| `b300.environment.yaml`、`configs/b300.requirements.txt`、`scripts/setup_env.sh` | 历史 B300 环境目标；新迁移目标见 `b200_environment.yaml` |

对官方 Ouro 代码的兼容改动包括 mask/cache 签名桥接，以及 decorator 适配：transformers 4.57 把 `check_model_inputs` 改成了 decorator
factory，官方 `modeling_ouro.py` 直接加载会报 `wrapped_fn() got an unexpected keyword argument`。
`prepare_model` 在生成的 `modeling_ouro_base.py` 中加了一个兼容 wrapper，同时支持新旧两种接口。

## 目录

```
rltt_baseline/              适配代码（Python 包）：原作脚本、verl 0.9.1 引擎 / worker / launcher、PLC、EP-GRPO
code/looprl_method/         合并论文的方法（Python 包）：OPD 老师与 loss（opd）、刷新锚（refresh）、锚目录写入（anchor）；
                            rltt_baseline 的 verl 集成调用它，导入 rltt_baseline 时把 code/ 加进 sys.path
configs/grpo_baseline_8gpu.yaml  GRPO 8 卡训练配置（Ouro-2.6B-Thinking）
configs/grpo_baseline_1p4b_8gpu.yaml  GRPO 8 卡训练配置（Ouro-1.4B-Thinking，生成 16K，每步更新一次）
configs/rltt_baseline.yaml  RLTT 论文 Table 6 口径的配置（Ouro-2.6B-Thinking，与 grpo_baseline_8gpu 对齐）
configs/rltt_baseline_1p4b_8gpu.yaml  RLTT 8 卡训练配置（Ouro-1.4B-Thinking，与 GRPO 1.4B / PLC 配置对齐）
configs/plc_grpo_loopaux_1p4b_8gpu.yaml  PLC：GRPO + 中间轮 off-policy 辅助项（截断重要性权重 + 正向 KL 信赖域、无 gate），1.4B
configs/plc_grpo_loopaux_nokl_1p4b_8gpu.yaml  同上但去掉正向 KL 项（`plc.kl_coef=0`），1.4B
configs/plc_grpo_loopkd_1p4b_8gpu.yaml  PLC：GRPO + 前几轮向 stop-gradient 第 4 轮做全词表蒸馏（`plc.loop_loss: kd`），1.4B
configs/plc_grpo_loopkd_rev_1p4b_8gpu.yaml  同上但用 reverse KL（`plc.kd_divergence: reverse`，OPD / LoopOPD 的方向），1.4B
configs/plc_grpo_loopaux_nocap_refkl_1p4b_8gpu.yaml  PLC：精确比率（无上界）+ 初始模型锚定项（k3，0.1），去掉 k1，1.4B
b200_environment.yaml     B200 迁移目标环境定义
configs/b200.requirements.txt  对应 pip 依赖
configs/rltt_env.lock.txt   历史 H200 环境快照，仅用于旧实验复现
scripts/                    setup_env / prepare_data / prepare_model / run_train / smoke_grpo
scripts/deepmath_filter_portable/  训练集数据过滤的便携采样脚本（见下文“数据过滤采样”）
scripts/deepmath_filter_results/   过滤采样的判分与训练子集导出（见该目录的 README）
data/deepmath_level6_filter12k_passes1to3_no_yesno_01_truefalse/  过滤后的训练集，2,865 题（见下文“过滤后的训练集”）
scripts/deepmath_filter_a100/      12K 过滤采样 A100 分担时的脚本，只作记录（见该目录的 README）
tests/                      单元测试与 tiny 模型集成测试
third_party/RLTT            原作仓库（submodule，固定 commit）
third_party/ouro_source     官方 Ouro modeling 文件（Apache-2.0，见该目录 README）
```

## 使用

在本仓库工作的 agent 须遵守 `AGENTS.md`：1.4B 只用 14,684 条训练集、2.6B（和 RLTT 论文设置）只用其中答对 1/4、2/4 的 8,417 条、训练 seed 固定 42、wandb online、每次启动训练前报告全部参数。
其中数据、seed 和 wandb 三条由 launcher 强制检查：训练文件的 SHA256 或行数不对、`args.seed` /
`data.seed` 不是 42、wandb 不是 online 或项目不是 `looprl-ouro`，都会在启动 Ray 之前拒绝训练
（dry-run 的 `policy_violations` 列出这些问题）。

```bash
git clone --recurse-submodules https://github.com/linghuazhang01/LoopRL.git
cd LoopRL
W=/path/to/workdir        # venv、数据、模型、输出都放这里
```

> 新迁移目标为 `b200_environment.yaml`：verl 0.9.1、vLLM 0.24.0、
> Transformers 5.9.0、PyTorch 2.11.0（cu130）。对应依赖在
> `configs/b200.requirements.txt`。旧 B300 文件保留为历史目标。
> 新版本通过 `verl09_launcher` / `verl09_workers` / `verl09_engine` / `verl09_losses`
> 进入原生异步 rollout 与 FSDP 路径；旧 0.6.1 入口仍保留。尚未完成目标环境导入及
> 分布式运行验证，安装依赖不代表训练可用。
> FlashAttention 的训练扩展需匹配 torch 2.11/CUDA 13 ABI，不能复用旧 torch 2.9 wheel。

1. **环境**（需要 [uv](https://docs.astral.sh/uv/)；用 uv 管理的 CPython 3.12，自带 Triton 需要的 `Python.h`）：
   ```bash
   bash scripts/setup_env.sh $W/.venv          # cu130：驱动 >= 580（B200；H800 驱动够新时也用它）
   # bash scripts/setup_env.sh $W/.venv cu129  # H800 且驱动 < 580：同版本的 CUDA 12.9 构建
   export LOOPRL_VENV=$W/.venv
   ```
   flash-attn 2.8.3 没有 torch 2.11 的 wheel，脚本在第二步对已装好的 torch 源码编译（需要
   `$CUDA_HOME/bin/nvcc` 与 torch 同一个 CUDA 大版本），见下文“8×H800”一节。
2. **数据**（当前实验用 14,684 条合并过滤训练集，按下文“过滤后的训练集”下载并校验；
   以下脚本准备上游源数据和 MATH-500，不会生成这份合并过滤集）：
   ```bash
   bash scripts/prepare_data.sh $W/data      # 默认：SAPD 数据 + MATH-500，结束时打印 export 行
   # 另加 RLTT 论文的 MATH 训练集：--datasets deepmath_level6,math500,math_train
   ```
3. **模型**（下载 `ByteDance/Ouro-2.6B-Thinking` @ `f1edd81e` 并核对 SHA256，生成训练用目录；
   已有官方目录时加 `--source <dir>` 跳过下载）：
   ```bash
   bash scripts/prepare_model.sh $W/models
   bash scripts/prepare_model.sh $W/models --model 1.4B   # Ouro-1.4B-Thinking @ 3aaa2224
   ```
4. **路径变量**：
   ```bash
   export LOOPRL_MODEL_DIR=$W/models/Ouro-2.6B-Thinking-RLTT
   export LOOPRL_OURO_DIR=$W/models/Ouro-2.6B-Thinking        # 只有 RLTT 配置用到
   export LOOPRL_TRAIN_FILE=$W/data/deepmath_14684/data/train.parquet  # 1.4B，按下文从 HF 下载
   export LOOPRL_TRAIN_FILE_2P6B=$PWD/data/deepmath14684_passes1to2_8417/train.parquet  # 2.6B，仓库内
   export LOOPRL_MATH500_JSONL=$W/data/math500.jsonl
   export LOOPRL_OUTPUT_DIR=$W/outputs/grpo_run1
   ```
5. **smoke run**（任意 ≥ 2 张卡，2 步、512 tokens，只验证流程）：
   ```bash
   CUDA_VISIBLE_DEVICES=0,1 bash scripts/smoke_grpo.sh
   ```
6. **训练**（8 卡 GRPO；RLTT 用 `configs/rltt_baseline.yaml`（2.6B）或 `configs/rltt_baseline_1p4b_8gpu.yaml`（1.4B））：
   ```bash
   bash scripts/run_train.sh configs/grpo_baseline_8gpu.yaml
   bash scripts/run_train.sh configs/grpo_baseline_8gpu.yaml args.max_steps=100 wandb.run_name=try1
   # 1.4B：LOOPRL_MODEL_DIR=$W/models/Ouro-1.4B-Thinking-RLTT，另设一个 LOOPRL_OUTPUT_DIR
   bash scripts/run_train.sh configs/grpo_baseline_1p4b_8gpu.yaml
   ```
   在 Slurm 集群上必须在 allocation 内运行；脚本检测到 `sbatch` 而没有 `SLURM_JOB_ID` 时会拒绝。

### 配置对照组

配置按对照组组织，组内文件除方法本身（`trainer`、loss、`plc` 段、`loss_agg` 段、wandb 命名）外每个参数都必须相同，
这样三种方法可以直接对比：

| 组 | GRPO | RLTT | PLC |
|---|---|---|---|
| 1.4B，8 卡，每步一次更新 | `grpo_baseline_1p4b_8gpu.yaml` | `rltt_baseline_1p4b_8gpu.yaml` | `plc_grpo_loopaux_1p4b_8gpu.yaml` |
| 2.6B，8 卡，每步一次更新 | `grpo_baseline_8gpu.yaml` | `rltt_baseline.yaml` | —（暂无） |
| 1.4B 消融：PLC 去掉 KL 项 | — | — | `plc_grpo_loopaux_nokl_1p4b_8gpu.yaml` |
| 1.4B：PLC 前几轮改为跨轮蒸馏 | — | — | `plc_grpo_loopkd_1p4b_8gpu.yaml` |
| 1.4B：同上，reverse KL | — | — | `plc_grpo_loopkd_rev_1p4b_8gpu.yaml` |
| 1.4B：PLC 精确比率 + 初始模型锚定项 | — | — | `plc_grpo_loopaux_nocap_refkl_1p4b_8gpu.yaml` |

测试 `test_matched_configs_share_all_non_method_settings` 检查这一点（允许不同的键和改配置的规则见
`CLAUDE.md`）。改一个共享超参要改整组文件；临时实验用命令行覆盖，不要另存配置。

随机种子全部锁定 42：`args.seed: 42`，且 `verl_overrides.data.seed: ${args.seed}`（verl 0.6.1 的 dataloader
打乱种子默认为空，不从 `args.seed` 派生）；vLLM 引擎 seed 在 verl 0.6.1 不可配置（固定 0，各方法相同）。
诊断脚本 `rltt_baseline.diagnostics.rollouts` / `probe` 和原作评估脚本的默认 seed 也都是 42。

### loss 聚合（`loss_agg` 段，2026-11-14 起按方法设置）

verl 0.6.1 的 `token-mean` 在每个 micro-batch 内部按 token 平均，再乘 `该块条数 / mini-batch 条数`；
开着动态 batch 时 micro-batch 按 token 数切分，同一个 token 的权重因此取决于和谁分在一块。
`loss_agg` 段换成与切分无关的聚合：每条回答 i 有一个只取决于它自己的除数 `d_i`（每个 micro-batch
从自己的 `response_mask` 算出），一个 B 条的 micro-batch 贡献 `(1/B)·Σ_i S_i / d_i`（`S_i` 为该条回答所有 token 的 loss 之和），
乘上 verl 的 `B/N` 并经 FSDP 跨卡平均后，整步的 loss 就是 `Σ_i S_i / d_i / (总条数)`：

| `mode` | `d_i` | 整步 loss | 使用者 |
|---|---|---|---|
| `token-mean`（默认） | — | verl 原样，micro-batch 内 token 平均 | RLTT（原作 loss 写死在 `third_party`，不能改） |
| `drgrpo` | `norm_len`（M） | `Σ_i S_i / (总条数 · M)`，Dr. GRPO | 所有 PLC 配置，`norm_len: 16384` |
| `seq-mean-token-mean` | 该回答自己的长度 `L_i` | `Σ_i (S_i / L_i) / 总条数`，每条回答先按自己的 token 平均，再对回答平均（原始 GRPO） | 两份 GRPO 配置 |
| `global-token-mean` | `T / G`（T：这次更新所有卡的回答 token 总数，G：条数） | `Σ_i S_i / T`，每个 token 权重 1/T | 所有纯 OPD 配置（用户 2026-12-20；只在 verl 0.9.1 路径，要求每步一次更新） |

`seq-mean-token-mean` 就是 DeepSeekMath 里 GRPO 的 `1/G Σ_i 1/|o_i| Σ_t`；Dr. GRPO 指出它有长度偏差
（长的错误回答每个 token 受的惩罚更小）。GRPO 不直接用 verl 的同名 `loss_agg_mode`，是因为 driver 的
`actor/entropy` 指标也读它，GRPO 的熵指标会和其他方法口径不同。verl 自己的
`loss_agg_mode` 保持 `token-mean`（driver 的 `actor/entropy` 指标用它），launcher 拒绝改成别的值。
记录的 `actor/entropy_loss`、`actor/kl_loss` 仍是 token 平均；`actor/pg_loss`、`actor/total_loss`
按新的聚合计算，数值量级与以前不同（`drgrpo` 约小 `平均长度/16384` 倍）。新指标
`loss_agg/row_div_mean` 是每个 micro-batch 的平均除数。`tests/test_loss_agg.py` 模拟 verl 的切分和
跨卡平均，检查两种模式的每 token 梯度与闭式解一致、与切分无关。

`global-token-mean` 的除数取决于整个 mini-batch，不能从 micro-batch 自己的 mask 算：T 用 verl 0.9.1
`FSDPEngine.forward_backward_batch` 在切 micro-batch 之前跨卡 all-reduce 的 `batch_num_tokens`（`loss_mask` 的和，
`loss_mask` 就是 `response_mask`），G 用 `global_batch_size`。一个 micro-batch 反传 `dp · Σ_{该块} S_i / T`（与 verl 自己的
`sum / batch_num_tokens * dp_size` 相同），各块相加、FSDP 跨卡平均后正好是 `Σ_i S_i / T`。纯 OPD 和 GRPO + OPD 的
各项共用这个除数。verl 0.6.1 的 worker 没有全局 token 数，launcher 拒绝在 verl 0.6.1 上启动；每步不止一次更新时
dry-run 就拒绝。缺 `batch_num_tokens` 时 loss 直接报错。

### GRPO 8 卡配置要点（`configs/grpo_baseline_8gpu.yaml`）

数据与长度按 SAPD，优化超参数按 RLTT 论文 Table 6（论文中 GRPO 与 RLTT 共用同一套设置），
只有梯度累积改为 1；与 `configs/rltt_baseline.yaml` 一致：

- 模型 Ouro-2.6B-Thinking 全参数，4 次循环。
- 上游数据：SAPD 的数学训练集，即 G-OPD 发布的 DeepMath-103K 难度 ≥ 6 子集（57,046 题，
  `icemoon28/MOPD-Training-Data` 中的 `DeepMath-103K/train_filtered_level6.parquet`）。
  1.4B 使用下文的 **14,684 条合并过滤训练集**，各方法都用同一个 `LOOPRL_TRAIN_FILE` 指向它；
  2.6B 使用其中答对 1/4、2/4 的 **8,417 条**（用户 2026-12-18，`LOOPRL_TRAIN_FILE_2P6B`，见下文）。
  prompt 用文件自带的：题目后接 “Please reason step by step, and put your final answer within
  \boxed{}.”，单条 user 消息，再套 Ouro 的 chat template。奖励沿用 RLTT：取最后一个 `\boxed{}`，
  用 `math_verify` 判断与标准答案是否等价，0/1。
- prompt 上限 2,048 tokens（按 Ouro chat template，最长的题 743 tokens，没有被过滤的），
  生成上限 16,384 tokens；每卡 token 上限 32,768（须 ≥ 2,048 + 16,384）。
  vLLM 每步 token 预算 `max_num_batched_tokens` 也是 32,768：verl 默认 8,192 小于
  `max_model_len` 18,432，开着 chunked prefill 时 vLLM 会拒绝启动，launcher 在 dry-run 阶段就会报错。
  同一处还显式写出 `top_p` 1.0、`top_k` -1、`do_sample` true、`ignore_eos` false、`max_num_seqs` 1024、
  `dtype` bfloat16，取值与 verl 默认值相同，所有配置一致。
- 1.4B 每步 64 题 × 8 条 = 512 条 rollout，2.6B 每步 32 题 × 8 条 = 256 条（用户 2026-12-12），temperature 1.0；
  梯度累积 1，即每步做一次优化器更新（mini-batch = 该规模的每步题数），共 100 步 = 100 次更新
  （论文：每步 32 题、累积 2、140 步）。
- AdamW8bit，lr 1e-6（constant，前 10% 步 warmup），betas (0.9, 0.99)，weight decay 0.1，
  梯度裁剪 0.1；KL 关闭（`beta: 0`、`use_kl_loss: false`、`kl_loss_coef: 0`，所有配置相同）；
  clip 0.2；loss 每条回答先按自己的 token 平均、再对回答平均，即原始 GRPO（`loss_agg.mode:
  seq-mean-token-mean`，2026-11-14 起；之前是 verl 的 micro-batch 内 token-mean）。
- 每步存 checkpoint（`save_steps: 1`，用户 2026-11-07 要求；含 `hf_model`，供逐轮梯度探测）。
  内容是 model + optimizer + extra + hf_model，verl 默认全部保留，100 步就是 100 份；粗估每份 1.4B 约 20 GB、
  2.6B 约 40 GB（未实测），要留足磁盘，或整组一起加 `verl_overrides.trainer.max_actor_ckpt_to_keep`。
  训练中不做验证（论文如此），
  需要时加 `args.no_validation=false`（MATH-500，用 RLTT prompt）。
- 显存：Ouro 每次循环有独立的 KV cache（48 层 × 4 次 = 192 层），每 token 约 1.57 MB。
  按此估算，vLLM 占 50% 显存时每张 H200 约能放 4 万 tokens 的 KV，即同时约 2 条满长度序列，
  长回答多时 rollout 会很慢（实际数值以 vLLM 日志为准）。

原作 `grpo_train.py` 与论文有四处不一致，配置里用 `verl_overrides` 改正：

| 项 | 原作脚本 | 本配置 |
|---|---|---|
| 每步题数 | `data.train_batch_size = 题数 × 8`，verl 当作题数（512 题） | 64 题 |
| 梯度裁剪 | `max_grad_norm` 只传给未启用的 critic，actor 用 verl 默认 1.0 | 0.1 |
| Adam betas | (0.9, 0.999)（RLTT 脚本相同） | (0.9, 0.99) |
| KL | 加在 reward 上；组内奖励全同时，KL 噪声会给这组产生非零 advantage | 不进 reward；KL loss 也关闭（见 `CLAUDE.md`） |

KL 一律不放进 reward：最终 verl 配置的 `algorithm.use_kl_in_reward` 为 true 时，launcher 拒绝启动
（GRPO 原作默认就是 true，所以配置里必须显式写 `false`）。

原作 GRPO 脚本总会注册参考模型，verl 0.6.1 只要注册就会加载它并每步多做一次前向。KL loss 也关闭时，
launcher 在构造 trainer 前去掉这个角色，GRPO 就和 RLTT / PLC 一样不加载参考模型；dry-run 输出和
`rltt_baseline_resolved.json` 的 `reference_policy` 字段写明是否去掉。重新打开 KL loss 时参考模型照常加载。

`configs/rltt_baseline.yaml` 同样改正了每步题数和 betas（RLTT 脚本本身已有梯度裁剪 0.1）。
warmup 长度按步数算（100 × 10% = 10），verl 的学习率调度器每次更新前进一次；梯度累积 1 时步数等于
更新次数，warmup 就是前 14 次更新（10%）。若以后改回累积 2，warmup 会占到更新数的 20%。
- 原作 `grpo_train.py` 会**原地修改**模型目录里的 `modeling_ouro.py`。launcher 只接受
  `prepare_model` 生成的目录，拒绝官方目录，避免改动共享的模型文件。

### GRPO 1.4B 8 卡配置（`configs/grpo_baseline_1p4b_8gpu.yaml`）

与 2.6B 配置只差模型（Ouro-1.4B-Thinking）和每步题数（1.4B 64 题、2.6B 32 题，mini-batch 跟着变；用户 2026-12-12），
其余（数据、prompt 2,048 / 生成 16,384、每题 8 条、梯度累积 1、100 步 = 100 次更新、优化器、KL、
checkpoint、显存参数）都相同，测试 `test_grpo_1p4b_config_matches_2p6b_except_model` 检查这一点。
1.4B 每次更新用 512 条 rollout，GRPO 只跑 1 个 epoch；warmup 10% 即前 10 次更新。
测试 `test_mini_batch_is_one_accumulated_update` 检查每份配置的 mini-batch 都等于“每步题数 × 累积步数”。

- 模型 `ByteDance/Ouro-1.4B-Thinking` @ `3aaa2224`，`prepare_model.sh --model 1.4B` 下载并核对
  `model.safetensors`、`modeling_ouro.py`、`configuration_ouro.py`、`config.json` 的 SHA256。
  它的 `modeling_ouro.py` 与 2.6B 只差空白；`configuration_ouro.py` 少一行 `self.pad_token_id = 2`，
  这行在 2.6B 中也会被 `PretrainedConfig.__init__` 覆盖，所以两者代码行为相同。chat template 相同。
- 24 层 × 4 次循环，每 token 的 KV 约 0.79 MB，是 2.6B 的一半；同样 50% 显存时 vLLM 能放的序列约多一倍。
- 两份配置都从 `LOOPRL_MODEL_DIR` 读模型。1.4B 配置写了 `model.num_hidden_layers: 24`，
  launcher 训练前核对模型目录的 `config.json`，指向 2.6B 目录（48 层）时拒绝启动。
- wandb 实验名由 verl 按模型目录名生成（`GRPO-Ouro-1.4B-Thinking-RLTT`），tag 为 `ouro-1.4b-thinking`。

### 数据过滤采样（`scripts/deepmath_filter_portable/`）

GRPO 数据过滤：用 Ouro-1.4B-Thinking 在 D4 上对训练集每题采 4 次，过滤依据是 4 次中答对几次。这里是其中 `rest45k` 批次的便携采样脚本，覆盖随机 12,000 题以外的全部 45,046 题，共 180,184 条样本。脚本只依赖 vLLM，不依赖 `rltt_baseline`，可以单独拷到别的机器上。

仓库不含 `rest45k` 的题目文件。先用 CPU 从训练 parquet 生成，需要 numpy、pandas、pyarrow：

```bash
python scripts/prepare_deepmath_level6_sample.py --source "$LOOPRL_TRAIN_FILE" \
    --n 12000 --seed 20261028 --out /tmp/deepmath_filter12k
python scripts/prepare_deepmath_level6_sample.py --source "$LOOPRL_TRAIN_FILE" --rest \
    --out scripts/deepmath_filter_portable/data \
    --exclude /tmp/deepmath_filter12k/sample12000.jsonl
```

`sample.py` 启动时核对题目文件的 SHA256（`d942f80b…a052`），不一致会拒绝运行。之后在 `scripts/deepmath_filter_portable/` 目录下按该目录的 README 操作，开始前先跑 `--smoke`。

### 过滤后的训练集

当前实验使用 **14,684 条**的合并过滤版本，HF 私有数据仓库为
[`icemoon28/LoopRL-DeepMath-14684`](https://huggingface.co/datasets/icemoon28/LoopRL-DeepMath-14684)。
它由 12K 批次筛选出的 2,865 条与 rest45K 批次筛选出的 11,819 条合并，保持原有行序和内容。
两批次的过滤、判分口径及已知例外记录在仓库的 `source_manifest.json`；完整文件清单和校验值见
`manifest.json`、`SHA256SUMS`。

- split：`train`；HF 文件：`data/train.parquet`；条数：`14,684`；大小：`2,023,592` 字节。
- schema：`data_source`、`prompt`、`ability`、`reward_model`、`extra_info`，与现有 verl 训练入口兼容。
- Parquet SHA256：`353b572a7c3a492b1e50d87e4d5195a461950018331c12258ff704d60c480b41`。
- 固定数据 revision：`6e0be984159c007d0abd3d717a55617774390907`。

早期运行读的是集群共享存储上的同一份文件，HF 上的是它的逐字节副本，SHA256 相同。

数据仓库为 **Private**，下载账号须有访问权限。先在已有 `huggingface_hub` 环境中执行
`hf auth login`，或使用已安全配置的 `HF_TOKEN`。以下命令沿用上文的工作目录 `W`；在训练集群上，
`W` 放在集群的共享存储里，在本机就用本机目录。

```bash
export LOOPRL_DATA_DIR=$W/data/deepmath_14684
hf download icemoon28/LoopRL-DeepMath-14684 \
    --repo-type dataset \
    --revision 6e0be984159c007d0abd3d717a55617774390907 \
    --local-dir "$LOOPRL_DATA_DIR"

(cd "$LOOPRL_DATA_DIR" && sha256sum -c SHA256SUMS)
export LOOPRL_TRAIN_FILE="$LOOPRL_DATA_DIR/data/train.parquet"

python - "$LOOPRL_TRAIN_FILE" <<'PY'
import sys
import pyarrow.parquet as pq

rows = pq.ParquetFile(sys.argv[1]).metadata.num_rows
assert rows == 14684, rows
print(f"Verified {rows} training rows")
PY
```

macOS 可将校验命令替换为 `shasum -a 256 -c SHA256SUMS`。下载并校验后，训练入口通过
`LOOPRL_TRAIN_FILE` 读取这份文件，三种方法使用相同路径。

#### 2.6B 的训练集：答对 1/4、2/4 的 8,417 条（用户 2026-12-18）

`data/deepmath14684_passes1to2_8417/train.parquet` 是 14,684 条里初始模型（Ouro-1.4B-Thinking，每题 4 条）答对 1 或 2 条的题，
去掉了答对 3 条的 6,267 题。行内容和 schema 与原文件逐字相同、保持原顺序，SHA256
`ba783e1d003a666941d25636cec4d71ba7bda73ad9afde8d8d4ed4692e417b51`。所有 2.6B 配置的 `args.train_file` 读
`LOOPRL_TRAIN_FILE_2P6B`，launcher 按 `model.num_hidden_layers` 检查：48 层要求这份，其余要求 14,684 条那份（例外：`rltt_paper_1p4b_8gpu.yaml` 也要求这份，用户 2026-12-26）。

```bash
export LOOPRL_TRAIN_FILE_2P6B=$PWD/data/deepmath14684_passes1to2_8417/train.parquet
```

构成和注意事项（一部分 1/4、2/4 是 16K 截断造成的；两批判分器不同）见该目录的 README。

#### 仓库内的 12K 过滤分量（2,865 条）

`data/deepmath_level6_filter12k_passes1to3_no_yesno_01_truefalse/` 是 12,000 题过滤后留下的 2,865 题，parquet 与原训练集同 schema，可以直接用于训练：

```bash
export LOOPRL_TRAIN_FILE=$PWD/data/deepmath_level6_filter12k_passes1to3_no_yesno_01_truefalse/train_filtered_level6_passes1to3_no_yesno_01_truefalse.parquet
```

这份 2,865 条数据已纳入上述合并训练集。单独使用时，100 步 × 64 题需要 6,400 题，
它只够约 44 步不重复。规则和构成见该目录的 README。

### PLC（`configs/plc_grpo_loopaux_1p4b_8gpu.yaml`）

`plc.enabled: true` 时 launcher 用 `PLCActorRolloutRefWorker` 代替原作的 RLTT worker（仍是 `trainer: rltt`，
仍需 `use_rltt_model: true` 的逐轮模型目录）。2026-11-13 起这是唯一的 PLC 逻辑（旧的 posterior 权重、
gate 损失、softmax(logp) / RLTT-progressive 权重、组基线和 IS 修正连同配置一起删除）。
记号：`ℓ[j,t] = log P^(t)(y_j)` 为采样 token 在第 t 轮的 log-prob。

vLLM 从最后一轮 T 采样，所以最后一轮是前几轮的行为策略。最后一轮照常做 GRPO；前几轮用截断比率加权的
PPO 代理目标学习，再加指向最后一轮的正向 KL 信赖域：

- **损失**：`-agg_j[PPO^(T)(Â)] + λ·Σ_{t<T} α_t·( -agg_j[ρ̄[j,t]·PPO^(t)(Â)] + kl_coef·agg_j[k1[j,t]] )`，
  `ρ̄[j,t] = min(trunc_cap, P_old^(t)(y_j)/P_old^(T)(y_j))`（只截上限，不回传梯度），
  `k1[j,t] = log P_old^(T)(y_j) − log P^(t)(y_j)`（最后一轮自己样本上 `KL(P^(T)‖P^(t))` 的无偏估计，
  梯度就是第 t 轮在 rollout token 上的交叉熵），`α_t = 1/(T−1)`。`agg` 由 `loss_agg` 段决定：
  2026-11-14 起所有 PLC 配置用 Dr. GRPO（`mode: drgrpo`，`norm_len: 16384`），每一项都是
  `Σ token / (条数 · 16384)`；不写 `loss_agg` 时是 verl 的 micro-batch 内 token-mean。每轮一个 PPO ratio `exp(ℓ_new − ℓ_old)`，clip 用 verl 的 `clip_ratio` / 双重 clip。
  最后一轮那一项就是 GRPO，λ=0 且 `loss_agg` 为 token-mean 时与 verl GRPO 的 loss 逐位相等
  （`test_lam0_is_verl_grpo_on_the_final_loop`）；用 Dr. GRPO 聚合时，λ=0 是"Dr. GRPO 聚合的 GRPO"，
  与 GRPO 配置（按题组内 token 平均）不同。
  每步一次更新时，第 t 轮每个 token 的梯度系数是 `−(λ/N)·α_t·(ρ̄·Â + kl_coef)`
  （`test_trust_region_gradient_is_rho_a_plus_kl_coef_per_token`）。熵项和 KL（`low_var_kl`）只加在最后一轮，
  与原作相同；对照组配置里 KL 关闭，熵系数为 0。gate 不进入 loss。
- **`plc` 段**：`weight_mode`（`is_trunc`，或 `early_prior` 即 ρ̄=1）、`lam`（0.1）、`trunc_cap`（1.0）、
  `kl_coef`（0.2）、`log_weight_stats`；可选的初始模型锚定项 `init_kl_coef`（0 = 关）、`init_kl_form`
  （`k3_reverse`）、`init_kl_log_ratio_cap`（3），见下一条。
- **初始模型锚定项（可选，默认关闭）**：`init_kl_coef > 0` 时 loss 再加
  `λ·init_kl_coef·agg_j[Σ_{t<T} α_t·pen(d[j,t])]`，`d = log P^(t)(y_j) − log P_init^(t)(y_j)`，
  `P_init` 是冻结的初始模型（与 actor 同一个 `model.path`，verl 参考模型的构建方式：fp32 主权重、
  同样的 bf16 混合精度、参数 offload 到 CPU；`compute_log_prob` 时在同一批 micro-batch 上无梯度前向一次，
  结果放进批次的 `init_log_probs_loops` `[B,L,T]`）。`pen` 由 `init_kl_form` 选：
  `k3` = e^{−d}+d−1（r = P_init/P_new；|d| 较小时与 verl `low_var_kl` 相同，verl 在值 ≥ 10 处截断、梯度为 0，这里改为在 cap 处线性延伸；对被抬高的 token 回复力 ≤ 1）、
  `k3_reverse` = e^{d}−d−1（r = P_new/P_init；对被抬高的 token 回复力无上限，即最后一轮样本推动的方向）、
  `k2` = d²/2（两个方向对称）。三者在 d = 0 处值和梯度都为 0，锚点是第 t 轮自己的初始分布；
  |d| 超过 `init_kl_log_ratio_cap` 后惩罚按该处斜率线性延伸，梯度有界且不会被截成 0。
  采样 token 上的 k1 不能当锚：`log P_init` 没有梯度，它的梯度和指向最后一轮的 k1 完全相同。
  指标：`plc/init_term_mean`、`plc/init_pen/loop_<t>`、`plc/init_log_ratio/loop_<t>`、
  `plc/init_beyond_cap_frac/loop_<t>`（`loop_4` 只是监控，权重为 0）。锚定项乘 λ，实际强度是
  `λ·init_kl_coef`；`plc.lam=0` 时设 `init_kl_coef > 0` 会被拒绝（否则加载冻结模型却没有梯度）。
- **指标**（逐轮的量每轮一个键，`/loop_<t>` 即第 t 轮；verl 的 `reduce_metrics` 对每个键的列表取均值，
  所以不能把一个逐轮列表放在同一个键里，见 `plc.flatten_loop_metrics`）：
  `plc/clipfrac/loop_<t>`、`plc/ratio_mean/loop_<t>`、`plc/loop_term_mean`、`plc/final_term_mean`、
  `plc/kl_k1/loop_<t>`（loss 用的单样本估计）、`plc/kl_k3/loop_<t>`（≥0，低方差，只用于监控）、
  `plc/kl_term_mean`、`plc/w_mean/loop_<t>`，前几轮（t = 1..3）的 `plc/xloop_rho_bar_mean/loop_<t>`、
  `plc/xloop_capped_frac/loop_<t>`、`plc/xloop_rho_lt_0.1_frac/loop_<t>`、`plc/xloop_pg_weight_abs_mean/loop_<t>`
  （与 `kl_coef` 比大小），相邻轮之间的 `plc/delta_mean/loop_<t>_to_<t+1>`、`plc/delta_neg_frac/loop_<t>_to_<t+1>`；
  原有的 `rltt/loop_<t>_entropy`、`actor/*` 照旧。2026-11-13 之前的 run 里这些逐轮指标名是 `plc/*_per_loop`，
  wandb 上只有把各轮平均后的一个数；要看各轮，用审计 npz 的 `sampled_log_prob` 离线重算
  （k1⁽ᵗ⁾ = ℓ⁽⁴⁾ − ℓ⁽ᵗ⁾）。完整词表上的精确 KL 没有实现，监控用审计里已有的
  `loop_audit/kl/4_t`（精确的 `KL(P^(4)‖P^(t))`）。
- **批次里新增的张量**：`old_log_probs_loops` `[B,L,T]`；`old_log_probs` 就是它的最后一轮。
  锚定项打开时还有 `init_log_probs_loops` `[B,L,T]`。

消融用命令行覆盖：`plc.kl_coef=0.05 / 1.0`（信赖域大小）、`plc.kl_coef=0`（只有代理目标）、
`plc.trunc_cap=2`、`plc.weight_mode=early_prior`（不乘比率）、`plc.lam=0`（PLC 代码路径上的 GRPO）、
`plc.kl_coef=0 plc.init_kl_coef=0.05 [plc.init_kl_form=k3|k3_reverse|k2]`（用初始模型锚定项替换
指向最后一轮的 KL；每步多一次冻结模型前向，耗时不能直接和 GRPO / RLTT 比）。去掉 KL 项的消融另存为 `configs/plc_grpo_loopaux_nokl_1p4b_8gpu.yaml`（用户 2026-11-12 要求）。
状态：只有 CPU 单元测试和 tiny 随机模型测试（`tests/test_plc.py`、`test_rltt_baseline_modeling.py`），
没有在真实权重或 GPU 上运行过。

#### 前几轮改为跨轮蒸馏（`plc.loop_loss: kd`，`configs/plc_grpo_loopkd_1p4b_8gpu.yaml`）

- **损失**：`-agg_j[PPO^(T)(Â)] + λ·Σ_{t<T} α_t·agg_j[D_j^(t)]`，α_t = 1/3 固定，不用 advantage、不乘比率、
  没有 k1。`D_j^(t)` 是第 j 个回答位置 `s_j = (x, y_<j)` 上的全词表 KL：`kd_divergence: forward` 为
  `KL(sg P^(T)(·|s_j) ‖ P^(t)(·|s_j))`，`reverse` 为 `KL(P^(t) ‖ sg P^(T))`。rollout 就是第 4 轮采样的那一批，
  不额外生成。教师是当前第 4 轮（含 `lm_head`）的 stop-gradient，每步一次更新时就是旧策略。
- **梯度**：第 t 轮 logits 上 forward 为 `(λ/N)·α_t·(P^(t) − P^(T))`，reverse 为
  `(λ/N)·α_t·P^(t)⊙(log P^(t) − log P^(T) − D)`；不经过 gate。forward 是 k1 信赖域梯度 `P^(t) − e_y`
  在 `y ~ P^(T)` 下的精确期望。不动点是 `P^(t) = P^(T)`，所以前几轮的熵按设计会靠近第 4 轮；判断漂移看
  `entropy_gap < 0`（比教师还尖）的比例、第 4 轮自己的熵，以及答对 / 答错回答之间的差别。
- **实现**：模型 forward 的 `return_loop_kd`（`rltt_per_loop.per_loop_kd`）只在回答窗口上分块计算，每块都做
  checkpoint（反向时重算 logits，否则每个位置要留 T 份词表大小的张量）。**`LOOPRL_MODEL_DIR` 要用
  `prepare_model` 重建**；旧目录会在 actor 初始化时报错。
- **指标**（每步，`plc/kd_<name>/loop_t`，t = 1..3）：`kl_forward`、`kl_reverse`、`entropy_gap`
  （H(P^(t)) − H(P^(T))）、`below_teacher_frac`、`top1_agree`、`teacher_top1_prob`（P^(t) 在教师 top-1 上的概率）、
  `entropy_push`（只看蒸馏梯度时第 t 轮熵的一阶变化，负 = 降熵），以及 `plc/kd_loss/loop_t`、`plc/kd_term_mean`。
  梯度裁剪 0.1 是对总梯度，蒸馏项太大会压小 GRPO 那部分，要看 `actor/grad_norm`。
- **消融**：`plc.kd_divergence=reverse`、`plc.lam=1.0`、`plc.lam=0`（GRPO）。可以叠加 `plc.init_kl_coef`。

### 配置与覆盖

配置文件的顶层键：`trainer`（`rltt` / `grpo`）、`args`（与所选原作脚本的 argparse 参数同名，
未列出的用原作默认值；拼错的键或类型不符会直接报错）、`wandb`、`verl_overrides`、`env`、
`rollout`（`kv_layout: full | decode_last`，见下节）、`model`、`audit`、`plc`（见上节）。
命令行覆盖示例：`args.learning_rate=2e-6 verl_overrides.trainer.save_freq=20 wandb.run_name=try1`。
解析后的完整配置会保存到 `<output_dir>/rltt_baseline_config.yaml`。

### 8×H800（Hopper sm_90，80 GB）

代码本身不依赖 GPU 型号：所有固定版本的包都带 sm_90 内核，launcher 和训练路径里没有架构、fp8
或 FlashInfer 的假设；vLLM 0.24.0 在 Hopper 上默认用 FLASH_ATTN（FlashAttention-3），decode_last
支持这个后端。需要处理的是驱动、两个依赖和显存。

**环境。** 先在节点上看驱动：`nvidia-smi --query-gpu=name,driver_version --format=csv`。

| 驱动 | 用法 |
|---|---|
| ≥ 580 | `bash scripts/setup_env.sh $W/.venv`（cu130，与 B200 完全相同的栈，首选） |
| R535 / R570 数据中心驱动 | 装 `cuda-compat-13-0`，`LD_LIBRARY_PATH` 加 `/usr/local/cuda-13.0/compat` 后同上（脚本据此放行驱动检查；训练时也要保留这个路径），或用 cu129 |
| < 580 且不能装 compat 包 | `bash scripts/setup_env.sh $W/.venv cu129`（`configs/h800_cu129.requirements.txt`：torch 2.11.0+cu129、vLLM 0.24.0+cu129，其余版本相同；原生需驱动 ≥ 575.57，525–574 走 CUDA 小版本兼容） |

- flash-attn 2.8.3 必须编译：verl 0.9.1 的训练前向默认 `attn_implementation=flash_attention_2`，
  且 launcher 设了 HF 离线，transformers 无法下载替代内核。`setup_env.sh` 先装其余依赖，再用
  `--no-build-isolation --no-cache` 对已装 torch 编译 flash-attn（`FLASH_ATTN_CUDA_ARCHS` 默认
  `90;100`，nvcc ≥ 12.8 时一次编译 H800 和 B200 都能用，更旧的 nvcc 12.x 只编 `90`；`MAX_JOBS`
  不设时由 flash-attn 按内存决定，每个并行任务约 9 GB 内存）。编译过的 wheel 可以用
  `FLASH_ATTN_WHEEL=<wheel>` 复用，但只能用于同一个 torch 构建（cu129 的 wheel 不能装进 cu130 环境）。
  在不训练的机器上建环境时，`LOOPRL_IGNORE_DRIVER=1` 跳过驱动检查。这一点 B200 也一样，旧脚本一步安装会在 flash-attn 的
  `import torch` 处失败。
- `bitsandbytes==0.49.0` 已加入两份依赖：原作配置的优化器是 `AdamW8bit`
  （`optimizer_impl: bitsandbytes.optim`），verl 0.9.1 构建优化器时导入它；版本与 H200 锁文件相同。

**显存：`--hardware h800`。** 配置是按 180 GB 的 B200 调的，80 GB 上按现有设置会 OOM
（估算，尚未在 H800 上实测）：原作脚本写死 `free_cache_engine: false`，vLLM 在训练阶段一直占着
`vllm_gpu_memory_utilization` 0.5；每轮 fp32 logits 留给反向（每个 padded token 768 KiB）；
remove-padding 关闭时 32768 token 的动态 micro-batch 会 pad 到约 5–8 万 token。
`python -m rltt_baseline.launch --hardware h800 ...`（`run_train.sh` 里用环境变量
`LOOPRL_HARDWARE=h800`）在命令行覆盖之前加入 `rltt_baseline/hardware.py` 的六项：

| 覆盖 | 作用 |
|---|---|
| `verl_overrides.actor_rollout_ref.rollout.free_cache_engine=true` | 生成后 vLLM 休眠，权重同步时唤醒 |
| `verl_overrides.actor_rollout_ref.model.override_config.rltt_logprob_checkpoint=true` | 逐轮 log-prob 分块在反向时精确重算（等于 `prepare_model --checkpoint-chunks`，不换模型目录） |
| `args.ppo_max_token_len=18432`、`args.log_prob_max_token_len=18432` | micro-batch token 上限降到一条最长序列（2048 + 16384） |
| `args.vllm_gpu_memory_utilization=0.85` | vLLM 训练时不再占显存，rollout 可以多用；0.5 时 2.6B 每卡只放得下约一条满长序列。用户 2026-12-18 从 0.7 改成 0.85（H800 上尽量用满显存），没在 H800 上跑过；每卡放一份不分片 float32 老师的 OPD `full` / `topk` 配置（1.4B 约 5.6 GB、2.6B 约 10.6 GB）最紧。yaml 仍写 0.5：默认 profile 下 vLLM 训练时不休眠，调高会挤掉 actor 的显存 |
| `verl_overrides.actor_rollout_ref.actor.fsdp_config.param_offload=true` | 用户 2026-12-21：actor 的 FSDP 参数在自己的前向 / 反向之外放 CPU；OPD `full` / `topk` 的不分片 float32 老师也随之放 CPU，只在 `update_actor` 时搬上 GPU（`verl09_workers._opd_teacher_rest_device`）。没有这一项时老师在 rollout 期间也占着 GPU（2.6B 约 10.6 GB），加上 0.85 的 vLLM 份额，估算 2.6B 全词表配置放不下 80 GB。计算不变，代价是每步的 CPU↔GPU 拷贝（actor 分片约 1.3 GB；全词表 / top-k 老师 2.6B 约 10.6 GB），没测过耗时。优化器状态留在 GPU：原作是 8-bit AdamW（bitsandbytes），2.6B 每卡约 0.65 GB，verl 的 optimizer offload 没有在 bitsandbytes 状态上验证过 |

- 这六项不改训练目标：GRPO、PLC、extrap、OPD 及合并论文配置族的 loss 都是逐回答
  归一化（`loss_agg`），与 micro-batch 切分无关。**例外是原作 RLTT loss**（`rltt_baseline*.yaml`）：
  它在每个 micro-batch 内按 token 平均，token 上限变了等于改了 token 权重。按 micro-batch 平均的
  诊断指标（`rltt/loop_*_entropy`、`opd/*`、`plc/*_per_loop`）也会随切分变化，不能和 token 上限
  32768 的 run 直接比；`loss/*` 和 `actor/entropy` 不受影响。dry-run 的 `hardware.notes` 按实际
  生效的 token 上限给出这两条提示（命令行把上限改回 32768 时不再提示）。
- 它们属于共享设置：同一对照组的所有 run 要用同一个 profile，实验记录写明 profile 名。
  dry-run 和 `rltt_baseline_resolved.json` 的 `hardware` 段列出 profile、六项覆盖和
  `nvidia-smi` 看到的 GPU（型号、驱动、显存）；它们不出现在 `cli_overrides` 里。
  命令行显式给出的同名覆盖优先于 profile。
- `LOOPRL_HARDWARE` 也可以写在 `env.local` 里。在小于 100 GB 的 GPU 上不加 profile 启动时，
  launcher 打印警告（dry-run 的 `hardware.warnings` 也会列出）。
- 硬件可比性：H800 的 rollout 用 FA3，B200 用 FlashInfer，GEMM 内核也不同，两种机器上的 run
  在数值上不逐位一致（温度 1 的采样本来也不逐位复现）。一个对照组（包括复用的参考 run，如
  `tpw90n1q`）最好放在同一种 GPU 上；跨机器比较要在实验记录里写明。cu129 与 cu130 的
  cuBLAS / cuDNN 版本也不同。
- 正式实验前，每个方法族（GRPO、k2 刷新锚、OPD 全词表、PLC kd、extrap）先跑 `args.max_steps=2`
  的 smoke run，确认显存峰值和 vLLM 休眠/唤醒后的 rollout 正常（自定义的 LoopCD vLLM 架构尚未在
  休眠模式下验证）。如果休眠模式出问题：去掉 `free_cache_engine=true`、把利用率留在 0.5，
  改为每个 micro-batch 一条序列（`args.forward_batch_size=1`、
  `verl_overrides.actor_rollout_ref.actor.use_dynamic_bsz=false`、
  `verl_overrides.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false`、
  `verl_overrides.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1`；GRPO 配置另加
  `verl_overrides.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1`），会慢很多。
- 评测：`scripts/eval_2p6b.sh` 的解释器用 `LOOPRL_EVAL_PYTHON` 指定，cu129 环境设
  `LOOPRL_EVAL_CUDA_BUILD=cu129`（版本按构建精确检查并打印 GPU 信息；cu129 下默认不设
  `TRITON_PTXAS_PATH`，用 Triton 自带的 ptxas，因为 CUDA 13 的 ptxas 生成的代码需要驱动 ≥ 580）。评测协议的
  `gpu_memory_utilization` 0.85 不变，80 GB 上 KV 放不下全部并发时 vLLM 会重算抢占，只影响速度。

### 只改实现的提速（2026-12-11）

下面六项只改实现：loss、梯度、采样、日志指标的数值、checkpoint 内容和续训行为都不变，也不动任何配置键。
依据是速度审计（run `tpw90n1q` 每步 868 s：生成 558 s、update_actor 157 s、old_log_prob 115 s、
保存 checkpoint 约 20–27 s、计时器外 driver 约 25 s）。各项收益都是估算，要用 smoke run 的
`timing_s/*` 和 wandb 的步间隔确认。

| 改动 | 位置 | 预计每步节省 |
|---|---|---|
| driver 端 `reasoning/*` 在 actor 更新时、逐轮审计汇总在更新后（与保存 checkpoint、权重同步并行）放到后台线程；`compute_data_metrics` 只取结果 | `metrics.py`、`verl09_launcher.LoopRLTrainer._update_actor` | 18–22 s |
| checkpoint 里 rank 0 的 `huggingface/` 权重导出放到后台线程；下一次保存前、`fit` 结束后等它写完（续训只读分片的 model / optim / extra，不读 `huggingface/`） | `engine_utils.deferred_hf_export`、`OuroFSDPEngine.save_checkpoint` | 写盘那部分，估计 12–20 s |
| 逐轮审计分片在后台压缩写盘，worker 在 `update_actor` 返回前等它写完 | `verl09_audit.NativeLoopAudit`、`verl09_workers.update_actor` | 5–8 s |
| 只读最后一轮的 loss（GRPO、OPD）训练前向时第 1–3 轮在 `no_grad` 下算（extrap 全部轮都是），并且分块重算路径每块只调一次 `lm_head` | `rltt_per_loop.per_loop_token_stats(grad_loops)`、`verl09_engine` | B200 几秒并空出约 19 GB 峰值显存；H800 5–10 s |
| 冻结 / 刷新 OPD 老师引擎只算 LoopCD log-prob，不再算用不到的逐轮 log-prob 和熵 | `verl09_engine` | 2–6 s |
| 刷新锚：锚目录照常同步写（续训用），老师引擎直接拷入 actor 的本地分片，不再销毁重建、从磁盘读回；两边布局不一致时自动退回重建 | `anchor.copy_engine_weights`、`verl09_workers.refresh_opd_anchor` | 每次刷新 40–100 s |

- 第 4 项需要**用 `prepare_model` 重建 `LOOPRL_MODEL_DIR`**（模型目录里的 `rltt_per_loop.py` /
  `modeling_ouro.py` 是拷贝）。旧目录照常能跑，只是没有这项提速，启动时会警告一次。重建后
  计算与旧目录相同，但按惯例实验记录里写明用的是哪个模型目录。
- PLC 和原作 RLTT 的 loss 要对每一轮求导，第 4 项对它们不生效。
- 后台写失败会在下一次保存或 `fit` 结束时报错停止，和同步写失败一样；后台的审计写失败照旧写
  `error_rank*.txt`，不停训练。`fit` 出错退出时只等 rank 0 的导出，最多 600 s（其他卡可能卡在失败那一步的集合通信里，不能等它们），然后照常抛出原来的错误。训练进行中，最新那个 checkpoint
  的 `huggingface/` 可能还没写完：导出写完后会在目录里放 `LOOPRL_EXPORT_COMPLETE`（只多这一个文件，
  权重文件不变），读它（评测、探针）前先看这个文件在不在；没有就说明导出没写完或被崩溃打断，
  可以用分片 checkpoint 重新导出。
- 刷新锚的分片拷贝写进每个 FSDP 句柄的 `_local_shard`，再释放老师上次前向留下的已聚合参数
  （FSDP1 在无梯度前向后不释放根单元，verl 的 eval 上下文只在 `fsdp_size > 1` 时 reshard），
  所以下一次前向用的就是新锚；两卡 gloo 测试检查它与从新权重重建的老师输出逐位相同。
- 测试：`tests/test_speedups.py`（数值与梯度逐位相同、autocast 下 `lm_head` 梯度不丢、`lm_head`
  调用次数、后台写的等待与报错和完成标记、driver 指标与同步计算相同、两卡 FSDP1 上的分片拷贝和布局检查）。GPU 端（FSDP 分片拷贝、verl 调度、后台导出）
  只能在训练环境验证。

### decode_last rollout（可选，默认关闭）

`rollout.kv_layout=decode_last` 让 rollout 采用 Ouro 论文 §5.4.2 的 “last-step reuse”：
prefill 时 prompt 的每一轮各有自己的 KV；decode 时生成的 token 跑满 4 轮，第 u 轮读 prompt 的第 u 轮 KV、
之前生成 token 的最后一轮 KV 和自己的第 u 轮 KV，算完最后一轮后只保留最后一轮的 KV。
默认 `full` 与原版 vLLM 完全相同；关闭只需不设或设回 `full`。

```bash
python -m rltt_baseline.launch --config configs/grpo_baseline_8gpu.yaml rollout.kv_layout=decode_last
```

打开后 launcher 自动加入以下 verl 设置（不要再手动设置冲突项，launcher 会拒绝）：
- `actor_rollout_ref.model.external_lib` 加入 `rltt_baseline.vllm_decode_last`：worker 建 vLLM 引擎前
  import 它，注册 `OuroDecodeLastKVForCausalLM` 并给 `GPUModelRunner._prepare_inputs` 加一个钩子；
- `rollout.engine_kwargs.vllm`：`hf_overrides.architectures` 选这个模型类；
  `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}`（不用 torch.compile，纯 decode
  批次用 CUDA graph）。因此不能同时设置 `rollout.cudagraph_capture_sizes`；
- `rollout.calculate_log_probs=true`：verl 记录 rollout 与训练 log-prob 的差异
  （`training/rollout_probs_diff_*`、`rollout_corr/*`），loss 不变（`rollout_correction.rollout_is` 默认为空）。
  可用 `rollout.log_probs=false` 关掉。

注意：
- **只改 rollout。** 训练时 actor 重算 log-prob 仍用完整的逐轮 KV（teacher forcing 无法并行实现
  decode_last），所以 rollout 分布和训练策略略有不一致，属于 off-policy。差异见上面的指标；
  需要校正时可设 `verl_overrides.algorithm.rollout_correction.rollout_is=token`（GRPO 路径；RLTT 原作 loss
  未接入 IS 权重）。
- **不省显存。** 仍保留每一轮的 KV cache，只改变计算语义。
- 哪些 token 是“生成的”按位置判断（位置 ≥ prompt 长度），在 prefix caching（同一题的 n 个样本共享 prompt
  块）、chunked prefill 下都精确。被抢占的请求重算时，已生成的 token 在同一次 prefill 里互相读的是第 u 轮
  KV，算完后才换成最后一轮 KV，和逐 token 生成略有差别。
- 支持 TRITON_ATTN 与 FLASH_ATTN 后端、bf16/fp16 KV cache；其他后端或 fp8 KV 会直接报错。
- 实验依据：RecurrentTransformer 项目 `plan/20261024_ouro_last_loop_kv/`（Ouro-2.6B-Thinking 上
  decode_last 与完整 KV 的配对对比）。

### wandb

日志通过 verl 0.6.1 的 `Tracking` 写入 wandb。所有配置都是 `wandb.mode: online`，项目 `looprl-ouro`
（`AGENTS.md` 规则 4）。`WANDB_API_KEY` 放在训练机器本地的 `env.local`（仓库根目录，已 gitignore；
或用 `LOOPRL_ENV_FILE` 指定路径），格式见 `env.local.example`：

```bash
cp env.local.example env.local   # 然后填入 WANDB_API_KEY=...；不要提交这个文件
```

launcher 启动时读取它（不覆盖已设置的环境变量），dry-run 输出只写 `wandb_api_key: found / missing`
和读到的变量名，不写值。online 而缺少密钥时，launcher 在启动 Ray 之前报错。训练节点需要能访问 wandb。

### 训练指标

verl 自带：`critic/score/mean`（平均奖励）、`response_length/*`（含 `clip_ratio`）、
`actor/pg_loss`、`actor/kl_loss`、`actor/grad_norm`、`actor/lr`、`actor/entropy`（最后一轮）、
时间与吞吐。本仓库新增（两种 trainer 都有）：

- `reasoning/accuracy`（训练正确率）、`reasoning/pass_at_group`、
  `reasoning/group_{all_correct,all_wrong,mixed}_ratio`、`reasoning/group_acc_std_mean`；
- `reasoning/truncation_rate`、`reasoning/truncated_accuracy`、
  `reasoning/response_length/{correct,wrong}_mean`、`reasoning/answer_rate`（有 `\boxed{}`）、
  `reasoning/nonzero_adv_token_ratio`、`reasoning/accuracy/level_<k>`。

RLTT 另有原作的 `rltt/loop_<t>_log_prob`、各轮退出概率，以及本仓库新增的
`rltt/loop_<t>_entropy`、`rltt/expected_exit_step`、`actor/total_loss`。

**实际优化的 loss：`loss/*`**（GRPO、RLTT、PLC 都有，2026-11-14 起）。verl 的 `actor/pg_loss` 不是
实际的 loss：每个 micro-batch 记一个数，verl 对所有 micro-batch 和卡取平均；verl 的 actor 记的是
`pg_loss × B/N`，所以等于真实 loss 除以 micro-batch 个数，PLC 记的是各块未缩放值的简单平均。
`loss/<项>` 在每张卡上把每个 micro-batch 的该项乘上 backward 前的缩放 `B/N` 再求和（每卡每次更新一个数），
verl 再对 8 张卡取平均，正好是这次更新优化的目标函数（FSDP 也是对各卡梯度取平均）：

| 键 | 含义 |
|---|---|
| `loss/total` | backward 的 loss，各项之和 |
| `loss/pg` | 最后一轮的 GRPO / PPO 项（RLTT 是原作的逐轮加权 REINFORCE 项） |
| `loss/kd`、`loss/loop`、`loss/k1`、`loss/init_anchor` | PLC 的前几轮各项（只记配置里打开的项），已乘 `lam` 等系数 |
| `loss/entropy`、`loss/kl` | 熵奖励和 KL 项，系数不为 0 时才记 |

读数注意：每步只做一次更新，比率等于 1，策略梯度项的**数值**是 `−Σ w_i·A_i` 这类加权 advantage 和，
不反映训练进度（梯度才有用）。GRPO 用逐条回答平均时 `loss/pg = −mean(A_i)`，组内标准化后恒约为 0；
PLC 用 Dr. GRPO 时 `loss/pg = −Σ_i A_i·L_i / (N·16384)`，反映 advantage 与回答长度的相关性；
`loss/kd` 是实际的跨轮 KL，有直接含义。

### 逐轮分布审计

采样只用最后一轮，但每一轮 t 都有自己的下一 token 分布
`P^(t) = softmax(lm_head(h_t) / temperature)`。打开审计后，每个审计步对每个生成 token
记录各轮分布的差异，GRPO、RLTT 和 PLC 都支持。所有配置都打开了审计，它是共享键，组内必须一致：

```yaml
audit:
  loop_distribution:
    enabled: true
    every_n_steps: 1    # 审计第 1、1+n、1+2n... 步
    top_k: 5
    save_tokens: true   # false 时不留逐 token 数组，只留 summary.json 和 responses.jsonl
    chunk_tokens: 512   # 每次 lm_head 处理的 token 数；显存不够时调小
    loop_weights: true  # 另记每个 token 的逐轮权重：exit_pdf，PLC 运行还有 plc_weight
```

`loop_weights` 打开时，每个 token 另记两组逐轮权重（各为 (n, T)，每 token 16 字节）：

- `exit_pdf`：exit gate 给出的各轮退出概率 `q_t = λ_t ∏_{s<t}(1 − λ_s)`，最后一轮取剩余部分。
  三种方法都记；它也是 RLTT（`loop_weighting: exit_pdf`）loss 用的逐轮权重。
- `plc_weight`：PLC 前几轮的权重 `α_t·min(trunc_cap, ρ_t)`（最后一轮为 0），用 PLC actor 在同一次
  `compute_log_prob` 里算出的逐轮 log-prob 求得，等于这一步 `update_policy` 实际使用的权重。
  只在 PLC 运行（`plc.enabled`）里有。

每一轮上采样 token 的概率就是已有的 `exp(sampled_log_prob)`，不另存。这个开关只控制上面两组新增数组，
关掉后审计与之前完全相同。

跨轮蒸馏的诊断（所有方法都记录，可直接比较；最后一轮是教师）：

- `teacher_topk_probs` (n, T, k)：第 t 轮在第 4 轮 top-k 词上的概率，求和就是第 t 轮放在教师候选上的质量；
- `kd_entropy_push_forward` / `kd_entropy_push_reverse` (n, T)：向第 4 轮走一步蒸馏时第 t 轮熵的一阶变化
  （负 = 降熵，最后一轮为 0）；forward 那个也是 PLC k1 信赖域的期望推力。
- summary 另有 `entropy_gap/loop_t`（H(P^(t)) − H(P^(4))）、`below_teacher/loop_t`（比第 4 轮还尖的 token
  比例）、`teacher_top1_prob/loop_t`、`teacher_topk_mass/loop_t`，并在 `metrics_by_correct` 里把熵、KL、
  `entropy_gap`、推力、`xloop_log_rho` 按答对 / 答错分开统计（wandb：`loop_audit/{correct,wrong}/<name>/mean`）。
  和 advantage 有关的漂移会表现为两组之间的系统差异。压缩前每个 token 多约 112 字节（top_k 5 时 80 + 32；不受 `loop_weights` 控制），下面的 220 字节估计因此变为约 330 字节。

审计不加前向：它挂在训练本来就要做的 `compute_log_prob` 那次前向上，读出各轮隐状态再算
`lm_head`，所以不改变 loss 和梯度，只多花 `lm_head` 的计算和磁盘。逐 token 数组压缩前约每 token
220 字节：每步 512 条回答，平均每条 6K token 时约 680 MB/步，100 步约 68 GB/次运行（满长 16K 时约
2.5 倍）。磁盘不够时可以整组一起改 `save_tokens: false`（只留汇总）或调大 `every_n_steps`。

命令行写 `audit.loop_distribution.enabled=false` 可以临时关掉；关闭时不装 hook，GRPO 仍用原作的
worker。之前的 `*_loop_audit.yaml` 诊断变体在审计全部打开后与基线配置相同，已删除。

输出在 `<output_dir>/audit/step_<step>/`：

| 文件 | 内容 |
|---|---|
| `summary.json` | 全步所有 token 汇总的 mean、p5、p95，以及 token 数、回答数、错误记录 |
| `responses.jsonl` | 每条回答一行：`uid`、`rank`、`index`、长度、reward、是否答对、是否截断，以及该回答的 mean、p5、p95 |
| `tokens_rank<r>.npz` | 逐 token 数组：`kl` (n, T, T)、`entropy`、`sampled_log_prob` (n, T)、`topk_ids`、`topk_probs` (n, T, k)、`sampled_token`；`loop_weights` 打开时还有 `exit_pdf`、`plc_weight` (n, T) |

| 指标 | 含义 |
|---|---|
| `kl/<t>_<s>` | KL(P^(t) \|\| P^(s))，单位 nat；所有有序轮次对，共 12 项 |
| `entropy/loop_<t>` | 第 t 轮分布的熵 |
| `sampled_log_prob/loop_<t>` | 实际采样的 token 在第 t 轮的 log-prob |
| `top1_prob/loop_<t>`、`topk_mass/loop_<t>` | 第 t 轮最大概率、前 k 个 token 的概率和 |
| `top1_agree/<t>_<s>`、`topk_overlap/<t>_<s>` | 两轮 top-1 是否相同、top-k 集合的重合比例 |
| `exit_pdf/loop_<t>`、`exit_pdf/expected_loop` | `loop_weights`：第 t 轮的退出概率、期望退出轮次 `Σ_t t·q_t` |
| `plc_weight/loop_<t>`、`plc_weight/expected_loop` | `loop_weights`，PLC 运行：第 t 轮的 PLC 权重、`Σ_t t·w_t` |

同样的统计也写入 wandb：`loop_audit/<指标>/<mean|p5|p95>`。读取某条回答的逐 token 结果
（`rank`、`index` 来自 `responses.jsonl`）：

```python
from transformers import AutoTokenizer
from rltt_baseline.loop_audit import read_response

tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
token = read_response("<output_dir>/audit/step_000001", rank=0, index=3, tokenizer=tokenizer)
token["kl"][17, 0, 3]              # 第 18 个 token 上的 KL(P^(1) || P^(4))
token["topk_tokens"][17][0]        # 第 18 个 token 上第 1 轮的 top-5 token
token["topk_probs"][17, 0]         # 对应的概率
```

- **不增加前向。** 审计读取 `compute_log_prob` 那次前向的逐轮 hidden state，只多算 `lm_head`。
  多加一次前向时，每层 FSDP 都要做 collective，各 rank 的前向次数必须相同；`lm_head` 属于 root
  FSDP 单元，各 rank 调用次数不同也不会卡住。
- **不存完整分布。** 一个词表的 float32 约 200 KB，每个 token 四轮约 800 KB，所以只存 top-k。
- **磁盘。** 压缩前每个 token 约 218 字节（四轮、top-5）。512 条回答、平均 7,738 token
  时约 860 MB/步，100 步约 86 GB；压缩比尚未在真实数据上测过。用 `every_n_steps` 或
  `save_tokens: false` 减少占用。
- **前几轮是假设分布。** 实际采样只来自最后一轮；其余各轮表示“在这个上下文下若停在第 t 轮”的分布，
  上下文都是实际生成的 token。
- **分布来自训练 forward。** 这次前向使用完整的逐轮 KV，`decode_last` rollout 时也一样，所以
  审计的最后一轮不等于 `decode_last` 实际采样时用的分布。
- **自检。** `last_loop_log_prob_gap` 比较审计的最后一轮与 verl 的 `old_log_probs`，应接近 0；
  `unmatched_responses` 是对不上 driver batch 的回答数，应为 0。
- **失败不影响训练。** 审计出错时写 `error_rank<r>.txt`，并记录在 `summary.json`，训练继续。
- 审计步号优先使用 driver 在加载 checkpoint 后传给 worker 的真实 `global_steps`；续训缺少该元数据会报错。
  launcher 同时读出 checkpoint 步数 n，以 `loop_audit.first_step=n+1` 记录起始编号；新训练可用调用计数回退。
  已有 `summary.json` 的审计步不会被覆盖；启用 LoRA 仍会拒绝启动。

### 逐 token 的 advantage 审计

`audit.advantage_tokens`（`rltt_baseline/advantage_audit.py`，2026-12-08 加入，所有配置都打开）记录每个回答
token 的策略梯度系数由什么组成。driver 读 `_update_actor` 收到的 batch（advantage 已经算好），在这次更新返回之后
把整步写成 `<output_dir>/advantage_audit/step_<step>.npz`：

- 每个 token：`token_id`、`advantage`（verl 的 token advantage，GRPO 下每条回答内相同）、`student_log_prob`
  （verl 的 `old_log_probs`）；OPD 的 `sampled` / `k2` 估计器另有 `teacher_log_prob`、
  `r` = log π_T − log P_old 和 `coef` = `rl_coef`·A + `kd_coef`·R。每步只更新一次（比率为 1），GRPO + k2 的更新是
  −agg[coef · ∇log P(y)]，所以 `coef` 就是这个 token 实际的 advantage。
- 每条回答：`offsets`（第 i 条是 `offsets[i]:offsets[i+1]`）、`uid`（同一题的 8 条相同）、`score`、`correct`、
  `response_length`、`truncated`、`row_advantage`（Â_i）、`row_advantage_spread`（回答内 advantage 的最大偏差，
  GRPO 下为 0）。
- 标量：`step`、`method`、`rl_coef`、`kd_coef`、`estimator`、`teacher`、`omega`、`has_teacher`。

```python
from rltt_baseline.advantage_audit import read_step
d = read_step("<output_dir>/advantage_audit/step_000046.npz")
beta_r = float(d["kd_coef"]) * d["r"]          # 每个 token 的 β·R
```

- 只读，loss 不变，不增加前向；只在 verl 0.9.1 路径写（verl 0.6.1 只打印警告）。
- loss 里的 R 用训练前向的 log P，审计用同一组权重的 `old_log_probs`，两者只差数值误差。
  PLC 的 `old_log_probs` 是最后一轮；EP-GRPO 的是外推策略 π_ω。
- 磁盘：不压缩（float32 的 log-prob 几乎压不动，压缩会让 driver 每步多等几秒），有老师时每个 token 24 字节，
  512 条 × 约 8,000 token 约 100 MB/步、100 步约 10 GB；用 `every_n_steps` 调稀疏。写盘时间算在
  `timing_s/update_actor` 里，wandb 另记 `advantage_audit/write_s`。
- 更新失败的步不写。某步的文件已经存在时（续训前崩溃的那次尝试，或同一输出目录里的上一次运行），旧文件改名为
  `step_<step>.npz.stale-<时间>` 再写新的，所以 `step_<step>.npz` 总是这一步最后一次执行的数据。
- 出错时先打印日志，目录可写时再写 `error_step_<step>.txt`，wandb 记 `advantage_audit/error`，训练继续。
  wandb 另记 `advantage_audit/{tokens,responses,megabytes,write_s,replaced_stale}`。

### 逐轮梯度探测

```bash
python -m rltt_baseline.diagnostics.rollouts --model $LOOPRL_MODEL_DIR --data <parquet> --out r.jsonl
python -m rltt_baseline.diagnostics.probe --model $LOOPRL_MODEL_DIR --rollouts r.jsonl --out probe_out
```

`probe.py` 对每个 batch 把题目组分成 A、B 两半，按 GRPO、第 4 轮 NLL、Ouro SFT 式（exit 概率混合 logits）
三种 loss 分别求每一轮的梯度，保存每个参数张量的 Gram 矩阵（`grams.pt`）和汇总（`summary.json`）。

### EP-GRPO：在外推策略上做 on-policy GRPO（`configs/extrap_grpo_loopcd_1p4b_8gpu.yaml`）

训练的策略就是 LoopCD 的解码分布：π_ω = softmax(((1+ω)·log P⁽⁴⁾ − ω·sg[log P⁽¹⁾]) / T)。
vLLM 从 π_ω 采样，loss 是 π_ω 上的 GRPO，所以更新是 on-policy 的，没有 RLTT / PLC 前几轮那种
跨轮 off-policy 漂移。代码在 `rltt_baseline/extrap.py`（设置与 loss）、`extrap_workers.py`
（verl 0.6.1 actor）、`verl09_losses.py` / `verl09_engine.py`（verl 0.9 路径）；
π_ω 的逐 token log-prob 由模型前向的 `return_extrap_log_probs` 计算（`rltt_per_loop.extrap_token_stats`）。

- 对最后一轮 logits 的梯度：(1+ω)·A·(e_y − π_ω)，不除以 1+ω（用户 2026-11-19 决定）。ω 固定时这只是
  整体乘一个常数，AdamW 和梯度裁剪基本会把它抵消，所以学习率沿用对照组的 1e-6；`adaptive` 时它还会让
  犹豫的位置（ω_j 大）权重更大。
- 参照轮（第 1 轮）默认 stop-gradient（`ref_grad: false`）。打开梯度后，正优势会压低好 token
  在第 1 轮的概率，π_ω 变好但最后一轮没有学到东西（“对比 hacking”），这只作为消融。
- `extrap.omega=0` 就是这条代码路径上的 GRPO。loss 聚合用 GRPO 的 `seq-mean-token-mean`，
  所以 ω=0 与 GRPO 配置的 loss 一致（逐轮 padded 前向与 verl remove-padding 数值路径不同）。
- `margin_alpha`：按位置的权重 1 + α·(1 − (p₍₁₎ − p₍₂₎))，只依赖位置，不引入漂移；
  `adaptive`：自适应强度 ω·(1 − top-2 差)（rollout 和 loss 同时使用）；`delta_cap`：截断 log P⁽⁴⁾ − log P⁽¹⁾。
- launcher 自动加的 rollout 设置（`config.add_extrap_overrides`，yaml 里看不到）：
  `model.external_lib` 加 `rltt_baseline.vllm_loop_cd`；`rollout.engine_kwargs.vllm.hf_overrides`
  选 `OuroLoopCDForCausalLM` 并写入相同的 `loop_cd_*` 设置；`compilation_config={"mode": 0,
  "cudagraph_mode": "FULL_DECODE_ONLY"}`（不用 torch.compile，与 decode_last 相同）；
  `rollout.calculate_log_probs: true`，verl 记录 `training/rollout_probs_diff_*`
  （vLLM 的外推 log-prob 与 actor 的 log π_ω 之差，应接近 0）。不能与 `rollout.kv_layout=decode_last` 同用。
- verl 的 `old_log_probs` 和 `actor/entropy` 是 π_ω 的；最后一轮单独的值见 `rltt/loop_4_entropy`、
  `extrap/log_prob_minus_last_loop` 和逐轮审计（审计的 `last_loop_log_prob_gap` 改用 `old_log_probs_loops`
  的最后一轮比较）。其余指标：`extrap/entropy`、`extrap/omega_mean`、`extrap/margin_mean`、`extrap/weight_mean`。
- **`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**（新增的前向开关默认关闭，其他方法不受影响）。
- 每步耗时与 GRPO / PLC 不能直接比较：rollout 不用 torch.compile，actor 每个回答位置多算两次
  全词表 lm_head（第 1、4 轮）。

```bash
python -m rltt_baseline.launch --config configs/extrap_grpo_loopcd_1p4b_8gpu.yaml --dry-run
```

消融（命令行覆盖，各起一个 `wandb.run_name`）：`extrap.omega=0.3`、`extrap.adaptive=true extrap.omega=1.0`、
`extrap.margin_alpha=0.5`、`extrap.ref_grad=true`、`extrap.omega=0`。

### OPD：向冻结 base 模型的 LoopCD 分布做 on-policy 蒸馏（`configs/opd_loopcd_1p4b_8gpu.yaml`）

用户 2026-11-22 要求。第 4 轮在自己的 rollout 上，向固定的老师分布做逐 token 反向 KL 蒸馏：

- **老师**：冻结的初始模型（`actor_rollout_ref.model.path`，即 `LOOPRL_MODEL_DIR`）的 LoopCD 分布
  log π_T = log_softmax((1+w)·log P⁽⁴⁾_base − w·log P⁽¹⁾_base)，也就是 log 空间里的
  "分布 4 + w·(分布 4 − 分布 1)"，w = `opd.omega`（默认 0.5），参照轮 `opd.ref_loop`（默认 1）。
  老师整个训练中不变，断点续训也不重新计算。
- **学生**：当前模型的第 4 轮。rollout 是普通的最后一轮 vLLM，与 GRPO / RLTT / PLC 相同。
- **loss**，由 `opd.estimator` 选择：
  - `sampled`（`opd_loopcd_1p4b_8gpu.yaml`）：A_j = sg[log π_T(y_j) − log P⁽⁴⁾_old(y_j)]，loss = −agg[PPO(A_j)]。
    y ~ P⁽⁴⁾ 时，期望梯度等于每个前缀上 KL(P⁽⁴⁾ ‖ π_T) 的梯度。只支持反向 KL。
  - `full`：每个回答位置在全词表上精确计算 KL，loss = agg[KL]。`opd.divergence` 为 `reverse`
    （`opd_full_rkl_loopcd_1p4b_8gpu.yaml`）或 `forward`（`opd_full_fkl_loopcd_1p4b_8gpu.yaml`）。
    这两份配置都是 100 步、每步 512 条（64 题 × 8）、训练数据不变、top-p 1、温度 1。
  - 两种都只用当前位置自己这一项，不累加后续 token。
  - `k2`（用户 2026-11-23 要求，KDRL 的估计）：R_j = log π_T(y_j) − log P⁽⁴⁾(y_j)，loss = agg[½R_j²]。
    梯度 −R_j·∇log P⁽⁴⁾(y_j)，期望等于反向 KL 的梯度；没有 PPO 比率和截断，老师引擎与 `sampled` 相同。
  - `topk`（用户 2026-12-16）：`full` 限制在每个位置老师概率最高的 `opd.topk` 个 token 上（配置里 k = 32），
    学生和老师都在这个集合上重新归一化，loss = agg[KL(p̃ ‖ q̃)]（`divergence: reverse`；也支持 `forward`）。
    前向路径和老师模型与 `full` 相同（`rltt_per_loop.topk_renormalized`）。梯度只到达集合内的学生 logits，
    学生放在集合外的概率不受惩罚；wandb 另记 `opd/full_reverse_kl`（全词表反向 KL，不优化）、
    `opd/student_topk_mass`、`opd/teacher_topk_mass`，`opd/reverse_kl` / `opd/forward_kl` 是归一化后的 top-k 散度。
  - 默认**奖励不进入目标**：driver 照常评分（`reasoning/*`）、计算 GRPO advantage，但 loss 不用。
- **GRPO 项**：`opd.rl_coef`（默认 0）和 `opd.kd_coef`（β，默认 1），loss = rl_coef·GRPO(结果 advantage) + kd_coef·散度项。
  默认值下 loss 与原 OPD 逐位相同。`grpo_k2_loopcd_1p4b_8gpu.yaml`（用户 2026-11-23 要求）：`estimator: k2`、
  `rl_coef: 1`、`kd_coef: 0.01`，即 KDRL（arXiv 2506.02208）的 J_GRPO − β·k2，老师换成 base 的 LoopCD；
  β 为常数，没有实现 KDRL 的退火。
- 聚合（用户 2026-12-20）：所有纯 OPD 配置（`rl_coef` 0，37 份）用 `loss_agg: global-token-mean`：整步 Σ token loss ÷
  所有卡的回答 token 总数，每个 token 权重相同。GRPO + k2 配置仍用 `seq-mean-token-mean`（两项都先在每条回答内平均、
  再对回答平均）。之前：`opd_loopcd_1p4b_8gpu.yaml` 是 `drgrpo, norm_len 16384`，其余纯 OPD 配置是 `seq-mean-token-mean`
  （全词表配置 2026-11-23 起按 LoopOPD 的归一化；再之前是 `drgrpo`）。2026-12-20 之前的纯 OPD run 是旧聚合方式。
- 代码：`code/looprl_method/opd.py`（设置、loss、监控），全词表 KL 在 `rltt_per_loop.opd_full_kd`。verl 0.9 路径：
  - `sampled`：
    - `verl09_workers.py`：加载 CPU offload 的冻结老师引擎，复用 PLC 锚定项的代码；
    - `verl09_engine.py`：老师前向加 `return_extrap_log_probs`，输出 `teacher_log_probs`；
    - driver 把 `teacher_log_probs` 放进 batch。
  - `full`：
    - 每个 actor rank 持有一份不分片的 float32 老师（约 5.6 GB / 卡）；
    - 训练 micro-batch 里先跑老师的 `return_loop_hidden_states`；
    - 再把第 1、4 轮隐状态和老师 lm_head 传给学生的 `return_opd_kd`，逐块计算 KL 并做 checkpoint。
  - `verl09_losses.py`：两种 loss 的分支。
- **只支持 verl 0.9.1**：verl 0.6.1 下，dry-run 照常输出，真正启动时拒绝。
- **`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**：sampled 需要 `return_extrap_log_probs`，full 需要
  `return_loop_hidden_states` / `return_opd_kd`，topk 另需 `opd_topk`（2026-12-16 加入）。
- dry-run 的 `reference_policy`：sampled 以 `opd teacher:` 开头，full 以 `opd teacher (full vocabulary)` 开头。
  每步多一次冻结模型的逐轮前向，耗时不能和 GRPO 直接比较。
- 监控：
  - sampled：`opd/reverse_kl_k1`、`opd/reverse_kl_k3`、`opd/teacher_log_prob`、`opd/student_log_prob`、
    `opd/teacher_prefers_frac`、`opd/teacher_entropy`（sampled / k2 也有，用户 2026-12-18 加入：老师 π_T 在每个回答位置的
    全词表熵，含 `boost_cap`，按回答 token 平均；来自老师前向本来就算的熵，不多跑前向，不进 loss）；
  - full：`opd/reverse_kl`、`opd/forward_kl`、`opd/teacher_entropy`、`opd/top1_agree`；
  - 两者都看 `rltt/loop_4_entropy`：老师比 P⁽⁴⁾ 更尖，熵会下降。
- 评测：ω_eval = 0。参照线是 base + 测试时 LoopCD(w)。

```bash
python -m rltt_baseline.launch --config configs/opd_full_rkl_loopcd_1p4b_8gpu.yaml --dry-run
```

消融（命令行覆盖，各起一个 `wandb.run_name`）：`opd.omega=0.3`、`opd.omega=0`（老师 = base 第 4 轮，检查代码路径）。

#### RLTT 按原论文设置（`configs/rltt_paper_1p4b_8gpu.yaml`）

用户 2026-12-13 要求：对照组里生成 16,384 token 的 RLTT 训飞了，这份配置按 RLTT 论文（arXiv 2602.10520 Table 6）
的长度和训练量跑。它等于 `rltt_baseline_1p4b_8gpu.yaml` 改四项：

| 键 | 这份配置 | 对照组 | 依据 |
|---|---|---|---|
| `max_completion_length` | 2048 | 16384 | 论文 Table 6 |
| `max_prompt_length` | 1024 | 2048 | 原作 `run_rltt.slurm` 默认值 |
| `max_steps` | 70 | 100 | 论文 140 批 × 32 题、累积 2 = 70 次更新 × 64 题 |
| `train_file` | 8,417 条（`LOOPRL_TRAIN_FILE_2P6B`） | 14,684 条 | 用户 2026-12-26；论文用 MATH |

其余（64 题 × 8 条、lr 1e-6、weight decay 0.1、梯度裁剪 0.1、`exit_pdf` 权重、KL 关闭、seed 42）不变。
初始模型在这 8,417 题上平均约 10,000 token，生成上限 2,048 时早期几乎每条 rollout 都会被截断，读结果时要注明。
它不在对照组里，曲线不能和 16k 的 run 逐步比较。

```bash
python -m rltt_baseline.launch --config configs/rltt_paper_1p4b_8gpu.yaml --dry-run
bash scripts/run_train.sh configs/rltt_paper_1p4b_8gpu.yaml
```

#### LoopOPD / D-LoopOPD 基线（`configs/loopopd_1p4b_8gpu.yaml`、`configs/d_loopopd_1p4b_8gpu.yaml`，`opd.student_loop: 2`）

Wang et al.（arXiv 2610.10623）的两种无奖励跨轮蒸馏，用户 2026-12-12 要求实现，作为 1.4B 的基线：

| | rollout | 学生 | 老师 | loss |
|---|---|---|---|---|
| LoopOPD（算法 1，式 9） | 第 2 轮采样 | 第 2 轮 | **冻结初始模型**的第 4 轮 | 全词表反向 KL，整步所有回答 token 平均（`global-token-mean`，用户 2026-12-20；论文式 9 和之前是每条回答内平均、再对回答平均） |
| D-LoopOPD（算法 2，式 11） | 第 2 轮采样 | 第 2 轮 | **当前模型**的第 4 轮（stop-gradient） | 同上 |

- 两份配置只差 `opd.teacher`（`frozen` / `online`）和 wandb 命名；与 `opd_full_rkl_loopcd_1p4b_8gpu.yaml` 只差 `opd` 段。
- 共享参数用我们 1.4B 组的（64 题 × 8、lr 1e-6、weight decay 0.1、生成 16,384 token、100 步、训练集 14,684 条），
  不是论文 Table 7 的（Ouro-2.6B、32 题 × 8、weight decay 0.01、31,744 token）；聚合也不是论文式 9 的逐回答平均（见上表）。
- launcher 把 vLLM rollout 引擎的 `hf_overrides.total_ut_steps` 设成 2，让它从第 2 轮解码；训练的模型仍是 4 轮。
  `reasoning/*` 因此是第 2 轮 rollout 的指标，不能和其他方法的训练曲线直接比。
- `LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建（新的前向关键字 `opd_student_loop`）。LoopOPD 每张卡多持有一份冻结的
  初始模型（约 5.6 GB），D-LoopOPD 不加载老师副本。

```bash
bash scripts/prepare_model.sh $W/models --model 1.4B   # 先重建 LOOPRL_MODEL_DIR（1.4B）
python -m rltt_baseline.launch --config configs/loopopd_1p4b_8gpu.yaml --dry-run
bash scripts/run_train.sh configs/loopopd_1p4b_8gpu.yaml
bash scripts/run_train.sh configs/d_loopopd_1p4b_8gpu.yaml
```

#### ELPO：实时外推老师（`configs/elpo_online_rkl_loopcd_1p4b_8gpu.yaml`，`opd.teacher: online`）

用户 2026-11-26 要求。和 `opd_full_rkl_loopcd_1p4b_8gpu.yaml` 只差 `opd.teacher: online` 和 wandb 命名
（`tests/test_opd.py` 检查），改一份要同步改另一份：

- **老师**：**当前模型**的 LoopCD 分布，stop-gradient：
  log π_T = sg[log_softmax((1+w)·log P⁽⁴⁾_θ − w·log P⁽¹⁾_θ)]，取自学生训练前向自己的第 1、4 轮隐状态
  （隐状态 detach，老师那次 lm_head 在 no_grad 下算），梯度只经过学生的 log P⁽⁴⁾。每步一次更新，
  训练前向的参数就是 rollout 参数，所以老师是每一步 rollout 策略的外推分布。
- loss 与全词表反向 KL 配置相同：Σ_ij KL(P⁽⁴⁾ ‖ π_T) ÷ 回答 token 总数，`global-token-mean`（2026-12-20 前是 `seq-mean-token-mean`），奖励不进入目标。
- 不加载冻结老师、不多跑前向（比 frozen 老师省约 5.6 GB / 卡和一次逐轮前向）；老师的 logits 来自 bf16
  autocast 的前向（frozen 老师是 float32 副本）。dry-run 的 `reference_policy` 以
  `opd teacher (online, full vocabulary)` 开头。
- 目标随学生移动，没有固定点；ELPD 草稿（`paper_elpd`，fact d）的理想化论证预测 log P⁽⁴⁾ − log P⁽¹⁾
  会持续增大。重点看 `rltt/loop_4_entropy`、`opd/teacher_entropy`、`opd/reverse_kl`、`reasoning/accuracy`。
- `opd.omega=0` 时老师就是学生自己（loss 恒为 0），launcher 拒绝。
- 需要模型前向的 `opd_online_teacher`，**`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**。

```bash
python -m rltt_baseline.launch --config configs/elpo_online_rkl_loopcd_1p4b_8gpu.yaml --dry-run
```

#### GRPO + k2，实时老师（`configs/grpo_k2_online_loopcd_1p4b_8gpu.yaml`）

用户 2026-11-26 要求。和 `grpo_k2_loopcd_1p4b_8gpu.yaml` 只差 `opd.teacher: online`、`opd.kd_coef: 0.05`
（grpo_k2 是 0.01）和 wandb 命名（`tests/test_opd.py` 检查）：

- loss = GRPO(结果 advantage) + 0.05 · mean_i mean_j[½R_ij²]，R_ij = log π_T(y_ij) − log P⁽⁴⁾_θ(y_ij)，
  两项都是 `seq-mean-token-mean`。
- 老师 log π_T = sg[log_softmax(1.5·log P⁽⁴⁾_old − 0.5·log P⁽¹⁾_old)]：rollout 参数下当前模型的 LoopCD
  分布，由 actor 自己的 `compute_log_prob` 多输出 `teacher_log_probs`（`return_extrap_log_probs`），不加载
  冻结老师。每步一次更新，θ_old 就是更新时的 θ。θ = θ_old 时 R_j = 0.5·(log P⁽⁴⁾ − log P⁽¹⁾)(y_j) − log Z。
- 老师的 log-prob 来自 bf16 的 actor 前向（grpo_k2 的冻结老师是 float32）。dry-run 的 `reference_policy`
  以 `opd teacher (online)` 开头。

```bash
python -m rltt_baseline.launch --config configs/grpo_k2_online_loopcd_1p4b_8gpu.yaml --dry-run
```

#### GRPO + 采样 token OPD，实时老师，w 0.25（`configs/grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml`、`..._w025_32x8_...`）

用户 2026-12-21 要求。= 上面的实时老师配置改 `opd.omega: 0.25`、`opd.estimator: sampled`（奖励是采样 token 的
A_j = sg[log π_T − log P⁽⁴⁾_old](y_j)，PPO 形式；不用 k2）和 wandb 命名，β 仍 0.05；32 × 8 那份（快速验证）再把每步题数、
`data.train_batch_size`、`ppo_mini_batch_size` 从 64 改成 32（不在对照组里）。每步一次更新时比率为 1，蒸馏项梯度与 k2 相同。
实时老师下它的期望梯度是 −β·w·∇KL(P⁽⁴⁾_θ ‖ sg P⁽¹⁾)，w 减半预计让 run `kx15po3a`（w 0.5，第 72 步起崩溃）的漂移慢一半；
这是估计，见配置文件头。

```bash
python -m rltt_baseline.launch --config configs/grpo_sampled_online_w025_32x8_loopcd_1p4b_8gpu.yaml --dry-run
```

#### GRPO + w·隐式奖励 LogDiff（`configs/grpo_logdiff_1p4b_8gpu.yaml`）

用户 2026-12-24 要求。每个采样 token 的系数是 A_GRPO + w·A_implicit，只有一个系数 w = 0.0125：

- d = log P⁽⁴⁾ − log P⁽¹⁾（LogDiff，当前模型，stop-gradient），A_implicit = d − (1/w)·log Z_w，w 小时约等于
  d − KL(P⁽⁴⁾ ‖ P⁽¹⁾)，即减去该前缀上的均值。没有新代码：`teacher: online`、`estimator: sampled`、`kd_coef: 1` 下，
  `opd.omega` 就是 w。rollout 和评测都是普通的第 4 轮。
- = 上面 w 0.25、β 0.05 的配置只改 `opd.omega`、`opd.kd_coef` 和 wandb 命名（`tests/test_opd.py` 检查）。固定前缀上的期望梯度
  只取决于 `kd_coef · omega`，两份都是 0.0125，所以是同一个方法、同一个强度，只跑一份。
- 取值依据和要看的指标见配置文件头；没有跑过训练。

```bash
python -m rltt_baseline.launch --config configs/grpo_logdiff_1p4b_8gpu.yaml --dry-run
```

**不减基线的版本**（`configs/grpo_logdiff_nobaseline_1p4b_8gpu.yaml`，用户 2026-12-24 要求）：只加 `opd.reward_baseline: false`，
A = A_GRPO + λ·sg[log P⁽⁴⁾ − log P⁽¹⁾]，λ 仍是 0.0125。奖励直接取自 `compute_log_prob` 返回的逐轮 log-prob，不跑 LoopCD 前向。
固定前缀上两份的期望梯度相同，差别在采样梯度（原始 LogDiff 的均值为正）。wandb 记 `opd/logdiff_*`，不记 `opd/reverse_kl_*`。

```bash
python -m rltt_baseline.launch --config configs/grpo_logdiff_nobaseline_1p4b_8gpu.yaml --dry-run
```

#### 纯 OPD 的三种估计，每题 1 条，1.4B / 2.6B（用户 2026-12-16；k2 版 2026-12-18 删除）

同一个老师（冻结 base 的 LoopCD，w = 0.5，参照轮 1）、同一个学生（第 4 轮）、同一种聚合（`global-token-mean`，2026-12-20 前是 `seq-mean-token-mean`）、
没有奖励项（`rl_coef: 0`、`kd_coef: 1`），只差 `opd.estimator`（`tests/test_opd_estimators.py` 检查）：

| 估计 | 配置（`_1p4b` / `_2p6b`） | 每个回答位置上的项 |
|---|---|---|
| 采样 token 反向 KL 作 RL 奖励，组内基准 | `opd_sampled_n1_loopcd_{1p4b,2p6b}_8gpu.yaml` | A_j = sg[log π_T − log P⁽⁴⁾_old](y_j)，PPO 目标 |
| 老师 top-32 上的反向 KL，重新归一化 | `opd_topk32_rkl_n1_loopcd_{1p4b,2p6b}_8gpu.yaml` | KL(p̃ ‖ q̃)，在 π_T 的 top-32 上 |
| 全词表反向 KL | `opd_full_rkl_n1_loopcd_{1p4b,2p6b}_8gpu.yaml` | KL(P⁽⁴⁾ ‖ π_T) |

- 纯 OPD 不需要组内基线，所以每题只采 1 条：每步 512 题 × 1（`num_generations: 1`、`num_prompts_per_batch` /
  `data.train_batch_size` / `ppo_mini_batch_size` 512），每步 rollout 条数和 1.4B 组相同。其余共享参数与 1.4B 组相同
  （`opd_sampled_n1` 与 `opd_sampled_loopcd_1p4b_8gpu.yaml` 只差这四个键和 wandb 命名）。因为批的组成是共享键，这组**不登记在
  `MATCHED_GROUPS`**，曲线不能和 64 × 8 的 run 逐步比较；100 步共 51,200 题，约过 3.5 遍训练集。
- 刷新锚版本（用户 2026-12-16）：每份另有 `opd_<估计>_refresh_kl0025_n1_loopcd_1p4b_8gpu.yaml`（κ 0.025）和
  `opd_<估计>_refresh_kl003_n1_loopcd_2p6b_8gpu.yaml`（κ 0.03），只多 `teacher: refresh`、`refresh_threshold`、`refresh_window: 5`。
  D 用各自的估计：sampled 用 k1，full 用全词表 KL，topk 用 top-32 重新归一化的 KL。κ 是按 64 × 8、β = 0.05 的 run 上的 k1
  定的，没有在这组上标定。
- 2.6B：每步 256 题 × 1（= 2.6B 组每步的 256 条），48 层；每份与对应的 1.4B 份只差模型和每步题数，与两组之间的差别相同。
  100 步共 25,600 题，在 2.6B 的 8,417 条训练集上约 3.0 遍。全词表和 top-k 两份每卡持有约 10.6 GB 的 float32 老师。
- **纯 k2 配置已删除（用户 2026-12-18）**：每步一次更新时比率恒为 1，纯蒸馏下 `sampled` 与 `k2` 的梯度在数学上相同
  （`tests/test_opd.py::test_pure_sampled_opd_has_the_pure_k2_gradient_at_ratio_one`），差别只来自 `old_log_probs` 与训练前向的
  数值路径，所以只保留 `sampled`。`opd_k2_*` 共 12 份删除，没有 sampled 版本的 4 种 64 × 8 设置改写成 sampled（见下表）。
  k2 估计本身仍在代码里，GRPO + k2 的配置不变。删除前用 `opd_k2_*` 跑过的 run（如 `m0w5gp3f`），配置以其输出目录的
  `rltt_baseline_config.yaml` 和 git 历史为准。
- 每题 1 条时 verl 的 GRPO advantage 就是原始分数（组均值 0、标准差 1），loss 不用它；奖励照常记录（`reasoning/*`）。

#### 合并论文的配置族（用户 2026-12-02）

全部是 GRPO + k2、β = 0.05、w = 0.5、参照轮 1，loss 聚合 `seq-mean-token-mean`。冻结锚的 1.4B 结果复用 wandb
run `tpw90n1q`（commit 8d700bc，`grpo_k2_loopcd_1p4b_8gpu.yaml` + `opd.kd_coef=0.05`），所以同族都用它的设置。
各份只差方法键（`tests/test_opd.py`），2.6B 与 1.4B 只差模型和每步题数（1.4B 64 题、2.6B 32 题，各 × 8 条；用户 2026-12-12）。

| 运行 | 1.4B | 2.6B | 方法键 |
|---|---|---|---|
| Ours，冻结锚 | `grpo_k2_loopcd_beta005_1p4b_8gpu.yaml` | `grpo_k2_loopcd_beta005_2p6b_8gpu.yaml` | — |
| 纯 OPD（sampled，没有奖励、没有 β；用户 2026-12-18 替换删掉的纯 k2 配置） | `opd_sampled_loopcd_1p4b_8gpu.yaml` | — | `estimator: sampled`、`rl_coef: 0.0`、`kd_coef: 1.0` |
| 纯 OPD（sampled）冻结锚、w = 1.0（w = 0.5 的版本是上一行；用户 2026-12-20） | `opd_sampled_w1_loopcd_1p4b_8gpu.yaml` | — | 纯 OPD 改 `omega: 1.0` |
| 上两行改成 32 题 × 8（快速验证，不在对照组里；用户 2026-12-20） | `opd_sampled_32x8_loopcd_1p4b_8gpu.yaml` / `opd_sampled_w1_32x8_loopcd_1p4b_8gpu.yaml` | — | `num_prompts_per_batch`、`data.train_batch_size`、`ppo_mini_batch_size` 32 |
| Ours，刷新锚（主方法），固定阈值 | `grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml` | `grpo_k2_refresh_kl003_loopcd_2p6b_8gpu.yaml` | `teacher: refresh`、`refresh_threshold: 0.03`、`refresh_window: 5` |
| Ours，刷新锚（主方法），相对阈值 | `grpo_k2_refresh_init07_loopcd_1p4b_8gpu.yaml` | `grpo_k2_refresh_init07_loopcd_2p6b_8gpu.yaml` | `teacher: refresh`、`refresh_ratio: 0.7`、`refresh_window: 5` |
| Ours，刷新锚，固定阈值 0.025（用户 2026-12-06） | `grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml` | — | `teacher: refresh`、`refresh_threshold: 0.025`、`refresh_window: 5` |
| Ours，刷新锚，外推减小：w = 0.3、固定阈值 0.01（用户 2026-12-18；κ 按阶段起点 KL ∝ w² 估计） | `grpo_k2_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml` | — | `omega: 0.3`、`teacher: refresh`、`refresh_threshold: 0.01`、`refresh_window: 5` |
| 纯 OPD（sampled）+ 刷新锚，w = 0.3、固定阈值 0.01（用户 2026-12-18） | `opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml` | — | 纯 OPD 加 `omega: 0.3`、`teacher: refresh`、`refresh_threshold: 0.01`、`refresh_window: 5` |
| 纯 OPD（sampled）+ 刷新锚，w 按熵比值缩小（w₀ = 0.3）、阈值 0.3 × 阶段起点 KL（用户 2026-12-20） | `opd_sampled_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` | — | 上一行把 `refresh_threshold: 0.01` 换成 `refresh_phase_ratio: 0.3`，加 `omega_entropy_scaled: true` |
| 纯 OPD（top-32 反向 KL）+ 刷新锚，同上（w₀ = 0.3、c = 0.3；阈值用 top-32 的 KL；用户 2026-12-20） | `opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` | — | 上一行改 `estimator: topk`、`topk: 32` |
| 纯 OPD（top-32 反向 KL）+ 刷新锚，w 按熵缩小，w₀ = 0.5、c = 0.5（用户 2026-12-20） | `opd_topk32_rkl_refresh_entw05_ratio05_loopcd_1p4b_8gpu.yaml` | — | 上一行改 `omega: 0.5`、`refresh_phase_ratio: 0.5` |
| 上一行改成每步 32 题 × 8 条（用户 2026-12-20；**不在对照组里**） | `opd_topk32_rkl_refresh_entw05_ratio05_32x8_loopcd_1p4b_8gpu.yaml` | — | 只改 `num_prompts_per_batch`、`data.train_batch_size`、`ppo_mini_batch_size` 为 32 |
| 上面两份改成每步 32 题 × 8 条（用户 2026-12-20，先验证机制；**不在对照组里**） | `opd_sampled_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` / `opd_topk32_rkl_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` | — | 只改 `num_prompts_per_batch`、`data.train_batch_size`、`ppo_mini_batch_size` 为 32 |
| 冻结变尖老师 | `grpo_k2_sharpened_1p4b_8gpu.yaml` | `grpo_k2_sharpened_2p6b_8gpu.yaml` | `sharpen_only: true` |
| 冻结 w = 0 | `grpo_k2_w0_1p4b_8gpu.yaml` | — | `omega: 0.0` |
| GRPO + clip-higher | `grpo_cliphigher_1p4b_8gpu.yaml` | — | `clip_ratio_high: 0.28`（GRPO 配置） |

- **D 跟着估计走**（用户 2026-12-16）：`sampled` / `k2` 用采样 token 的 k1（下面的描述）；`full` 用全词表散度、`topk` 用
  top-k 重新归一化后的散度，都是 loss 自己的逐位置项，在训练前向里按 token 求和再除以 token 数（wandb：`opd_refresh/kl_full`、
  `opd_refresh/kl_topk`）。`full` / `topk` 刷新时每卡从锚目录重新加载老师副本。κ 的标定都基于 k1；全词表反向 KL 与 k1 期望相同，
  top-k 散度的量级没有标定。
- **刷新规则**（`code/looprl_method/refresh.py`，用户 2026-12-03 改定）：每步在 rollout 上算 D = k1 均值
  （log P⁽⁴⁾_old − log π_T），每步比较当前阶段最近 5 步 D 的平均与阈值 κ；低于 κ 时，下一步开始前把 actor 当前权重写到
  `<output>/opd_refresh/anchor_after_step_<t>`，再用它重建老师引擎。κ 全程固定：固定阈值版是 0.03；相对阈值版是
  0.7 × 前 5 步 D 的平均（1.4B 上 0.0304）。依据：在线锚的 KL（当前模型到自己的 LoopCD 分布，也就是每次刷新后的
  起点）约 0.042，冻结锚 `tpw90n1q` 的平台约 0.021，0.03 在两者之间；两种阈值在 `tpw90n1q` 上都在第 27 步后首次
  触发。见 `plan/method_story_refresh.md` 4.3。
- **阶段相对阈值与按熵缩小的 w**（用户 2026-12-19，`opd.refresh_phase_ratio`、`opd.omega_entropy_scaled`）：
  - `refresh_phase_ratio: c`（第三种给阈值的方式，三选一）：每个阶段的 κ = c × 该阶段第一步的 D。阶段第一步时锚就是采样这一步的模型
    （阶段 0 是初始模型，之后是刷新时拷过去的权重），所以这一步的 k1 是 KL(锚 ‖ 老师) 的估计，即这个阶段要走的距离；
    规则是“学生走完其中的 1 − c 就刷新”。阈值随 w 自动缩放（起点 KL 约 ∝ w²），不用再按 w 标定 κ。
  - `omega_entropy_scaled: true`（只能配 `refresh_phase_ratio`）：阶段 0 用 w₀ = `opd.omega`，每次刷新后的阶段用
    w_m = w₀ · min(1, H_m / H₀)。H 是 rollout 上最后一轮熵的 token 均值（`compute_log_prob` 那次前向的 `entropys`）；
    H₀ 取第 1–5 步的平均，H_m 取触发刷新的那 5 步的平均（单步的熵在题目之间波动约 ±7%，所以不用单步值）。
    driver 在锚移动之后立刻把 w_m 发给每个 actor rank（`set_opd_omega`：改 worker 的 `looprl_settings["opd"]["omega"]`，
    老师引擎每次前向都从它读 w）。
  - 它保证什么：w 随熵单调缩小，不会超过 w₀。它**不**保证每次刷新的熵降恒定（一阶近似下熵降 ≈ w₀·C_m/H₀，C 是 log P⁽⁴⁾ 与
    log P⁽⁴⁾ − log P⁽¹⁾ 的协方差，锚变尖时先升后降），也没有熵的正下界。坏 token 抬高该位置的熵时平均熵不降，w 也不降，
    这种情况只能靠 `opd.boost_cap`（这份配置没有设）。推导和玩具数值见 `experiment_method/merged-loop-rl/discussion/adaptive-w-refresh-2026-12-19/theory.md`（未跟踪）。
  - 两份配置（用户 2026-12-20，都是 w₀ = 0.3、c = 0.3、64 题 × 8、纯蒸馏，登记在 `MATCHED_GROUPS`）：`opd_sampled_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml`（采样 token，D 是 k1）和
    `opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml`（top-32 重新归一化的反向 KL，D 是 loss 自己的 top-32 KL，`opd_refresh/kl_topk`；熵 H 仍是最后一轮的全词表熵）。
    c = 0.3 即“学生走完阶段起点距离的 70% 才刷新”。100 步内能不能走到没有把握：run `de281692`（采样 token、固定 w 0.3）在它自己的规则刷新前，5 步平均只降到起点 k1 的 0.57–0.62，单步最低 0.44；冻结锚 run `tpw90n1q`（w 0.5、100 步、不刷新）的 5 步平均停在第 1 步的 0.50。D 若停在 0.3 × 起点之上，阶段 0 就不结束，这个 run 等于 w 0.3 的冻结锚（w 也不会变）。top-32 的 KL 在 w = 0.3 下没有 run 记录过，阶段长度未知；
    阈值是相对的，所以它的量级不用标定。top-k 那份每卡持有不分片的老师（约 5.6 GB），每次刷新从锚目录重新加载，
    `LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建（`opd_topk`）。刷新步和每个阶段的 w 要和结果一起报告。
  - w₀ 0.5、c 0.5 的 top-32 版本（用户 2026-12-20）：`opd_topk32_rkl_refresh_entw05_ratio05_loopcd_1p4b_8gpu.yaml` = 上面 top-32 那份只改 `omega: 0.5`、`refresh_phase_ratio: 0.5`、换 wandb 命名
    （64 题 × 8，登记在 `MATCHED_GROUPS`，`tests/test_opd_entropy_refresh.py` 检查）。阶段 0 用 w 0.5（冻结锚 run `tpw90n1q` 的 w），D 的 5 步平均低于阶段第一步的一半就刷新，
    之后每阶段 w_m = 0.5 · min(1, H_m / H₀)。`tpw90n1q` 的 k1 5 步平均正好停在第 1 步的 0.50，纯蒸馏下的 top-32 KL 会不会降到这条线以下没有记录；
    降不到就不刷新，这个 run 等于 w 0.5 的冻结锚（top-32 估计）。没有 `boost_cap`。
    32 × 8 版本 `opd_topk32_rkl_refresh_entw05_ratio05_32x8_loopcd_1p4b_8gpu.yaml` 只把每步题数 64 改成 32（同下面的 32 × 8 版本），**不登记在 `MATCHED_GROUPS`**，曲线不能和 64 × 8 逐步比较。
  - 32 × 8 版本（用户 2026-12-20，先验证机制）：`opd_sampled_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` 和 `opd_topk32_rkl_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` = 上面两份只把每步题数 64 改成 32（`num_prompts_per_batch`、
    `data.train_batch_size`、`ppo_mini_batch_size`，仍是每步一次更新）、换 wandb 命名（`tests/test_opd_entropy_refresh.py` 检查）。批大小是共享键，
    所以**不登记在 `MATCHED_GROUPS`**，曲线不能和 64 × 8 的 run 逐步比较；每步 256 条，100 步共 3,200 题。token 少一半，单步 D 的噪声约大 √2 倍，
    阈值是 0.3 × 阶段第一步这一步的 D。改 64 × 8 那两份时要同步改它们。
  - wandb 多出 `opd_refresh/omega`（当前阶段的 w；调度刷新的那一步已经是下一阶段的值）、`entropy`、`entropy_initial`、
    `entropy_ratio`、`phase_start_kl`；state.json 多出每步的熵和每次刷新的 `omega`、`entropy_ratio`。只有用了这两个键才多出，
    其他规则的 state.json 和指标不变。续训重放规则后恢复锚和它的 w；换了规则或 w₀ 就拒绝续训。
  - `advantage_audit` 的 npz 里 `omega` 写的是配置里的 w₀，不是当前阶段的 w（看 `opd_refresh/omega` 或 state.json）。
  - CPU 测试：`tests/test_opd_entropy_refresh.py`（规则、w、状态、续训、trainer 钩子、配置）。`set_opd_omega` 和换 w 之后的老师前向
    只能在训练环境验证。四种估计都走同一条路径，`sampled` 和 `topk` 各有一份配置。
- **记录**：`<output>/opd_refresh/state.json`（规则、每步的 D、每次刷新的步数、窗口均值、阈值、锚目录、同步耗时）；
  wandb 的 `opd_refresh/kl_k1`、`window_mean`、`window_fill`、`threshold`、`initial`、`phase`、`refreshes`、
  `refreshed`、`scheduled`。
- **续训**：driver 按 state.json 重放规则，加载最后一个锚；第 N 步的 checkpoint 恰好该刷新时，从恢复的权重重新刷新。
- **变尖老师**依赖模型前向新加的 `extrap_contrast`，`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建。
- 权重同步和老师重建只在 verl 0.9.1 训练环境里跑得到，CPU 测试覆盖规则、续训、锚目录写入和变尖老师公式
  （`tests/test_opd_refresh.py`）。

```bash
python -m rltt_baseline.launch --config configs/grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml --dry-run
python -m rltt_baseline.launch --config configs/grpo_k2_refresh_init07_loopcd_1p4b_8gpu.yaml --dry-run
```

### LoopCD 跨轮对比解码评测（只用于评测）

Apple 的 LoopCD（Liu et al., arXiv 2610.02185）：以最后一轮 s 为来源轮、较早的第 r 轮为参照轮做外推，
不训练。代码在 `rltt_baseline/loop_cd.py`（公式与配置）、`rltt_baseline/vllm_loop_cd.py`（vLLM 模型类
`OuroLoopCDForCausalLM`）、`rltt_baseline/eval_loopcd.py`（评测入口）。训练、rollout 和配置对照组都不受影响。

- logits 形式：z' = z_s + ω(z_s − z_r)，等价于 p' ∝ p_s (p_s/p_r)^ω。外推结果本身不归一化，代码返回
  log_softmax；temperature / top-p 在外推之后由 sampler 施加，与论文一致。
- 自适应强度：ω = ω_max[1 − (p₍₁₎ − p₍₂₎)]，p 取第 s 轮在温度 1 下的分布。
- hidden 形式：在最终 RMSNorm 之前的状态上做 h_s + ω(h_s − h_r)，lm_head 只算一次；只支持固定强度。
- 论文在 Ouro 上的取值（Table A4，参照轮都是第 1 轮）：1.4B-Thinking 数学推理固定 0.5，自适应上限 1.0；
  2.6B-Thinking 分别是 0.5 和 1.5；greedy 生成固定 0.3。ω 超过约 0.6 时生成质量崩溃。
- `--delta-cap` 是本仓库加的（论文没有，默认关闭）：把 log p_s − log p_r 截断到 [−c, c]。

```bash
python -m rltt_baseline.eval_loopcd --model <dir> --data aime24.jsonl --out out/aime24_base        # 不引导
python -m rltt_baseline.eval_loopcd --model <dir> --data aime24.jsonl --out out/aime24_cd05 --omega 0.5
python -m rltt_baseline.eval_loopcd --model <dir> --data aime24.jsonl --out out/aime24_ada --omega 1.0 --adaptive
python -m rltt_baseline.eval_loopcd ... --ref-loop 2 --omega 0.3      # 第 4 轮对第 2 轮
python -m rltt_baseline.eval_loopcd ... --loops 2 --omega 0.5         # 半深度：来源轮 = 第 2 轮
```

默认设置：每题 8 次、16,384 token、temperature 0.6、top-p 0.95、seed 42，prompt 和判分沿用 RLTT 评测的
`math_utils`。默认 `enforce_eager`：logits 形式的 forward 输出宽度是 2×hidden，CUDA graph 下还没验证。
适用的 vLLM 版本：0.12 / 0.14 / 0.15 和 B200 目标环境的 0.24.0（`runtime_compat.require_loop_cd_runtime`），
这些版本的 Ouro 模型接口一致，Ouro 都走 V1 model runner；其他版本直接报错。
vLLM 部分只能在 GPU 环境里验证；`tests/test_loop_cd.py` 在 CPU 上检查公式、归一化，以及在模拟 vLLM
原地 fused add 的桩上检查逐轮读出。第一次在 GPU 上跑时，先用 `--omega 0 --loopcd-arch-at-zero` 和
不加这个开关各跑一次，确认两者结果相同。

### 跨轮外推与等熵调温的推理实验（只用于评测）

固定 Ouro-1.4B-Thinking，比较 q_w ∝ P⁽⁴⁾(P⁽⁴⁾/P⁽¹⁾)^w 与逐前缀等熵的调温 u_α ∝ (P⁽⁴⁾)^α（α 使 H(u_α) = H(q_w)）。
题集是 AIME24、AIME25、HMMT 2025 年 2 月和 11 月（各 30 题，每题 16 次），温度 1、不截断候选、最长 16,384 token、
seed 42。共 12 个条件、23,040 条回答；**逐套运行**：一套题跑完全部条件再换下一套。需要 8 张 GPU。

```bash
bash scripts/run_inference_sweep.sh --dry-run                                   # 列出任务，不需要 GPU
bash scripts/run_inference_sweep.sh --model <Ouro-1.4B-Thinking> --out outputs/logdiff_1p4b
bash scripts/run_inference_sweep.sh --report --out outputs/logdiff_1p4b         # 由已完成的分片重建汇总
python -m rltt_baseline.inference_plot --out outputs/logdiff_1p4b               # figure.pdf / .png、table.csv
```

- `--suite aime|hmmt` 只跑一部分题集；`--batch 1` 只跑基线、w = 0.25 / 0.5 和两个等熵对照，`2` 是 w = −0.25 / 1.0 及
  对照，`3` 是 w = −0.1 / 0.1 / 0.75。同一个输出目录可以分次跑，已完成的分片校验后跳过；中断后用原命令续跑。
- 请显式传 `--model`：默认取 `LOOPRL_OURO_DIR`，它指向 2.6B 时会被拒绝。
- 第一个等熵条件之前，先在固定的基线前缀上用 float64 参考解核对求解器（`prefix_check.json`），参考解能匹配而
  求解器匹配不上的前缀超过 1% 就停止。
- `paired_<suite>.json` 是按题配对 bootstrap（10,000 次）的差值和 95% 区间：主比较是 `positive_vs_matched`，
  前提是 `positive_vs_base`。`summary.json` 的 `extra_positions` 是 vLLM 分块 prefill 多算、随后丢弃的位置数。
- GPU 上还没有跑过；`tests/test_inference_sweep.py` 在 CPU 上检查求解、调度、续跑、汇总和画图。

## 测试

```bash
python -m pytest tests          # 需要 transformers >= 4.56 的测试会自动跳过；verl 一致性测试需要 verl
```

## 已知差异与注意事项

- RLTT：原作论文写 140 步、Ouro-2.6B-Thinking；原作 `run_rltt.slurm` 默认 1.4B、5 个 epoch。配置按论文。
- RLTT：原作 actor 没有对 `exit_pdf` 权重做 detach，梯度会流入 exit gate；`prepare_model --detach-exit-pdf` 可关闭。
- RLTT：不支持熵正则（`entropy_coeff` 必须为 0），逐轮熵只用于记录。
- loss 聚合三种方法不同（2026-11-14 起）：GRPO 用原始 GRPO 的逐回答平均，PLC 用 Dr. GRPO（M = 16384），RLTT 保留
  原作的 micro-batch 内 token-mean。PLC 的 `plc.lam=0` 因此不再等于 GRPO 配置（只差聚合方式），三种方法的
  曲线差异里也包含聚合方式的差异；之前跑的 GRPO / PLC 结果是旧的聚合方式。
- 少于 2 张 GPU 时原作会换用自己的单卡训练器，本仓库的配置覆盖和新增指标不会生效，因此 launcher 直接拒绝。
- `rollout.kv_layout=decode_last` 只作用于 vLLM rollout；训练 forward 仍是完整 KV，见上文。
- RLTT 原作的 requirements 是自身有冲突的 pip freeze（numpy 1.26.4 与 opencv-python-headless 4.12），
  旧快照仅供历史复现；当前 `setup_env.sh` 使用正常依赖解析安装 B200 目标环境。


### verl 0.9.1 迁移路径

目标依赖由 `b200_environment.yaml` 和 `configs/b200.requirements.txt` 声明。
launcher 按精确版本组合选择原生 engine 路径，dry-run 同时输出 `native_verl_config`。
需要显式指定 `verl_overrides.data.val_files`（Parquet）。旧模型目录不会自动修改；
使用新版 `prepare_model` 在新目录生成兼容 Transformers 5 的建模文件。

当前 dense Ouro 路径使用 FSDP/FSDP2、Ulysses=1，关闭 remove-padding 和 fused kernels。
不支持 learned loop weights、vendor 跨 rollout 梯度累积大于 1、PPO critic 或 RM；
这些设置会显式报错。CPU 契约检查不替代多卡 loss/gradient/checkpoint/恢复验收。
