# LoopRL：给 Claude 的项目约定

先读并遵守 `AGENTS.md`（训练数据、seed 42、启动训练前报告全部参数），它对所有 agent 生效，
与本文件冲突时以它为准：

@AGENTS.md

在 looped language model（Ouro）上做 RL：GRPO 对照、RLTT 对照（arXiv 2602.10520）和我们的方法
PLC：最后一轮做 GRPO，前几轮用截断重要性比率的 off-policy 代理目标加正向 KL 信赖域学习
（`rltt_baseline/plc.py`；2026-11-13 起只保留这一种逻辑，旧的 posterior / gate loss / softmax(logp) /
RLTT-progressive 权重及其配置已删除）。原作代码在 `third_party/RLTT`（submodule，固定 commit，**不修改**）；
本仓库的适配代码在 `rltt_baseline/`，配置在 `configs/`，细节见 README.md。
合并论文的方法逻辑（OPD 老师与 loss、刷新锚、锚目录写入；用户 2026-12-02 要求从 `rltt_baseline` 移出）在
`code/looprl_method/`（包名 `looprl_method`；不叫 `code`，避免遮住标准库的 `code` 模块）。`rltt_baseline` 的
verl 集成（`verl09_engine` / `verl09_losses` / `verl09_workers` / `verl09_launcher`）只保留调用；导入 `rltt_baseline`
时会把 `code/` 加进 `sys.path`，launcher 也把它加进 Ray worker 的 `PYTHONPATH`。新的方法逻辑写进 `code/looprl_method/`。

launcher 会强制检查 `AGENTS.md` 的规则 1、2、4（训练文件 SHA256 与行数、seed 42、wandb online 且项目
`looprl-ouro`），违反就拒绝启动，没有跳过开关；对应常量在 `rltt_baseline/config.py`。

## 分支：代码统一在 main

- **所有代码、配置和文档的修改都直接在 `main` 上进行。** 不再为新功能或新方法开长期分支；
  `plc` 等旧分支已合并进 `main`（2026-11-04），之后不再在上面提交。
- 开始工作前先 `git checkout main && git pull --ff-only`，确认工作区干净，避免在旧分支上改。
- 需要隔离的短期实验可以临时开分支，但完成后尽快合回 `main` 并删除，不要让 `main` 与分支长期分叉；
  合并时 `configs/` 必须重新满足下面的对照组规则。
- 正式实验只用 `main` 上的 commit 跑，实验记录里写明该 commit。

## 配置对照组：方法之外的参数必须完全一致

实验结论靠的是"同一套设置下只换方法"。`configs/` 里的文件按**对照组**组织，组内文件除方法本身外
每个参数都必须相同，这样三种方法的曲线才能直接对比。

| 组 | GRPO | RLTT | PLC |
|---|---|---|---|
| 1.4B，8 卡，每步一次更新 | `grpo_baseline_1p4b_8gpu.yaml` | `rltt_baseline_1p4b_8gpu.yaml` | `plc_grpo_loopaux_1p4b_8gpu.yaml` |
| 2.6B，8 卡，每步一次更新 | `grpo_baseline_8gpu.yaml` | `rltt_baseline.yaml` | —（暂无） |
| 1.4B 消融：PLC 去掉 KL 项 | — | — | `plc_grpo_loopaux_nokl_1p4b_8gpu.yaml` |
| 1.4B：PLC 前几轮改为跨轮蒸馏 | — | — | `plc_grpo_loopkd_1p4b_8gpu.yaml` |
| 1.4B：同上，reverse KL | — | — | `plc_grpo_loopkd_rev_1p4b_8gpu.yaml` |
| 1.4B：PLC 精确比率 + 初始模型锚定项 | — | — | `plc_grpo_loopaux_nocap_refkl_1p4b_8gpu.yaml` |
| 1.4B：EP-GRPO（外推策略上的 GRPO，ω = 0.5） | — | — | `extrap_grpo_loopcd_1p4b_8gpu.yaml`（方法段 `extrap`） |
| 1.4B：OPD（向冻结 base 的 LoopCD 分布做 on-policy 蒸馏，w = 0.5，采样 token 反向 KL） | — | — | `opd_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：OPD，全词表反向 KL | — | — | `opd_full_rkl_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：OPD，全词表前向 KL | — | — | `opd_full_fkl_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：ELPO（实时外推老师：当前模型的 LoopCD 分布，stop-gradient，全词表反向 KL） | — | — | `elpo_online_rkl_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：LoopOPD 基线（arXiv 2610.10623；第 2 轮在自己的采样上向冻结初始模型的第 4 轮做全词表反向 KL，没有奖励） | — | — | `loopopd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：D-LoopOPD 基线（同上，老师换成当前模型的第 4 轮，stop-gradient） | — | — | `d_loopopd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 2.6B：LoopOPD / D-LoopOPD 基线（上两行的 2.6B 版：32 题 × 8，loss 用论文式 9 / 13 的 `seq-mean-token-mean`；用户 2026-12-21） | — | — | `loopopd_2p6b_8gpu.yaml` / `d_loopopd_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：GRPO + k2（KDRL 形式，老师同 OPD，β = 0.01） | — | — | `grpo_k2_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：GRPO + k2，实时老师（当前模型的 LoopCD 分布，stop-gradient，β = 0.05） | — | — | `grpo_k2_online_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：同上，外推减小、奖励改成采样 token 的 log-prob 差（`opd.omega` 0.25、`opd.estimator: sampled`，β 仍 0.05；用户 2026-12-21，见下） | — | — | `grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：上一行改成 32 题 × 8（**不在对照组里**：每步 256 条；用户 2026-12-21，快速验证） | — | — | `grpo_sampled_online_w025_32x8_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：GRPO + w·隐式奖励（LogDiff），只有一个系数 w = 0.0125（在线老师配置改 `opd.omega` 0.0125、`opd.kd_coef` 1；期望梯度与 w 0.25、β 0.05 那份相同，两份只跑一份；用户 2026-12-24，见下） | — | — | `grpo_logdiff_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：上一行去掉基线，奖励是原始 LogDiff：A = A_GRPO + λ·sg[log P⁽⁴⁾ − log P⁽¹⁾]，λ = 0.0125（`opd.reward_baseline: false`；用户 2026-12-24，见下） | — | — | `grpo_logdiff_nobaseline_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：合并论文 Ours，冻结锚（GRPO + k2，β = 0.05，w = 0.5；1.4B 即 run `tpw90n1q` 的设置） | — | — | `grpo_k2_loopcd_beta005_1p4b_8gpu.yaml` / `grpo_k2_loopcd_beta005_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD（采样 token 估计，没有奖励、没有 β：`rl_coef` 0、`kd_coef` 1；用户 2026-12-18 替换删掉的纯 k2 配置，见下） | — | — | `opd_sampled_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD，冻结锚、外推加大（纯 OPD 配置只改 `omega` 1.0；w = 0.5 的版本就是上一行；用户 2026-12-20，见下） | — | — | `opd_sampled_w1_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：上两行（纯 OPD 冻结锚 w 0.5 / 1.0）改成 32 题 × 8（**不在对照组里**：每步 256 条；用户 2026-12-20，快速验证） | — | — | `opd_sampled_32x8_loopcd_1p4b_8gpu.yaml` / `opd_sampled_w1_32x8_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：纯 OPD 的三种估计，每题 1 条（**不在对照组里**：512 / 256 题 × 1；用户 2026-12-16；见下） | — | — | `opd_sampled_n1_` / `opd_topk32_rkl_n1_` / `opd_full_rkl_n1_loopcd_{1p4b,2p6b}_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：上一行的刷新锚版本（κ = 0.025 / 0.03，D 用各自的估计；**不在对照组里**；用户 2026-12-16） | — | — | `opd_{sampled,topk32_rkl,full_rkl}_refresh_kl0025_n1_loopcd_1p4b_8gpu.yaml` / `..._refresh_kl003_n1_loopcd_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：合并论文主方法，刷新锚，固定阈值（同上，`teacher: refresh`，最近 5 步平均 KL < 0.03） | — | — | `grpo_k2_refresh_kl003_loopcd_1p4b_8gpu.yaml` / `grpo_k2_refresh_kl003_loopcd_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：合并论文主方法，刷新锚，相对阈值（同上，最近 5 步平均 KL < 0.7 × 前 5 步平均） | — | — | `grpo_k2_refresh_init07_loopcd_1p4b_8gpu.yaml` / `grpo_k2_refresh_init07_loopcd_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：刷新锚，固定阈值 0.025（同上，最近 5 步平均 KL < 0.025；用户 2026-12-06：阈值调低、刷新自然变少，不设刷新上限） | — | — | `grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：刷新锚，外推减小（κ = 0.025 的配置改 `opd.omega` 0.3、`refresh_threshold` 0.01；用户 2026-12-18，见下） | — | — | `grpo_k2_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD（采样 token）+ 刷新锚，外推减小（纯 OPD 配置加 w 0.3 和刷新规则 κ 0.01；用户 2026-12-18） | — | — | `opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD + 刷新锚，w 按熵比值缩小（w₀ = 0.3）、阈值 0.3 × 阶段起点 KL（`opd.omega_entropy_scaled`、`opd.refresh_phase_ratio`；采样 token 一份、top-32 反向 KL 一份；用户 2026-12-20，见下） | — | — | `opd_sampled_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` / `opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：同上 top-32 反向 KL 那份改成 w₀ = 0.5、c = 0.5（`opd.omega` 0.5、`opd.refresh_phase_ratio` 0.5，仍按熵缩小 w；用户 2026-12-20） | — | — | `opd_topk32_rkl_refresh_entw05_ratio05_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：上一行改成 32 题 × 8（**不在对照组里**：每步 256 条；用户 2026-12-20） | — | — | `opd_topk32_rkl_refresh_entw05_ratio05_32x8_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：上一行两份改成 32 题 × 8（**不在对照组里**：每步 256 条；用户 2026-12-20，先验证机制） | — | — | `opd_sampled_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` / `opd_topk32_rkl_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD（采样 token）+ 刷新锚 κ 0.025 + 有界老师（`opd.boost_cap` 1.5：老师对任何 token 不超过锚第 4 轮概率的 1.5 倍；用户 2026-12-18） | — | — | `opd_sampled_refresh_kl0025_cap15_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD（采样 token）+ 在线老师 + 有界老师（纯 OPD 配置改 `teacher: online`、加 `opd.boost_cap` 1.5；用户 2026-12-18） | — | — | `opd_sampled_online_cap15_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：纯 OPD 的三种估计 + 有界老师，每题 1 条（上界 1.5；刷新锚 κ = 0.025 三份、在线老师三份；**不在对照组里**：512 题 × 1；用户 2026-12-18） | — | — | `opd_{sampled,topk32_rkl,full_rkl}_refresh_kl0025_cap15_n1_loopcd_1p4b_8gpu.yaml` / `opd_{sampled,topk32_rkl,full_rkl}_online_cap15_n1_loopcd_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B / 2.6B：冻结变尖老师（老师 ∝ (P⁽⁴⁾_base)^1.5，没有 loop-1 项） | — | — | `grpo_k2_sharpened_1p4b_8gpu.yaml` / `grpo_k2_sharpened_2p6b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：冻结 w = 0（老师是 base 自己的第 4 轮） | — | — | `grpo_k2_w0_1p4b_8gpu.yaml`（方法段 `opd`） |
| 1.4B：GRPO + clip-higher（`clip_ratio_high` 0.28） | `grpo_cliphigher_1p4b_8gpu.yaml` | — | — |
| 1.4B：RLTT 按原论文设置（**不在对照组里**：生成 2,048、prompt 1,024、70 步、训练集 8,417 条；见下） | — | `rltt_paper_1p4b_8gpu.yaml` | — |

组内**允许**不同的只有：

- `trainer`（`grpo` / `rltt`）、`plc` 段、`extrap` 段、`opd` 段、`loss_agg` 段（loss 聚合方式，2026-11-14 起属于方法，见下文）、
  `wandb` 的 `run_name / tags / notes`；
- 两份原作脚本参数名不同但取值等价的键：GRPO 的 `use_ppo`；RLTT 的 `use_rltt_model`、
  `rltt_model_path`（= GRPO 的 `model_path`，即 `LOOPRL_MODEL_DIR`）、`rltt_logprob_chunk_size`、
  `loop_weighting`、`progressive_alpha`、`ref_offload: true`、`no_gradient_checkpointing: false`、
  `lr_scheduler_type: constant`；
- GRPO 配置里为补原作脚本缺失项而写的 `verl_overrides`：`algorithm.use_kl_in_reward: false`、
  `actor.grad_clip: 0.1`、`ref.fsdp_config.param_offload: true`。
  RLTT 脚本通过自己的参数设出同样的值。
- 例外（用户 2026-12-02）：`grpo_cliphigher_1p4b_8gpu.yaml` 的 `verl_overrides.actor_rollout_ref.actor.clip_ratio_high: 0.28`
  是它的方法（DAPO clip-higher），登记在测试的 `METHOD_VERL_OVERRIDES`；其余与 GRPO 配置相同
  （`test_cliphigher_config_is_the_grpo_config_with_clip_ratio_high`）。

- 例外（用户 2026-12-13）：`rltt_paper_1p4b_8gpu.yaml` 是 RLTT 按它自己论文的设置（arXiv 2602.10520 Table 6 和
  `run_rltt.slurm`），因为对照组里 16,384 token 的 RLTT 训飞了。它 = `rltt_baseline_1p4b_8gpu.yaml` 改四个键和 wandb 命名
  （`test_rltt_paper_config` 检查）：`max_completion_length` 2048、`max_prompt_length` 1024、`max_steps` 70，
  训练集换成 2.6B 组的 8,417 条（`LOOPRL_TRAIN_FILE_2P6B`，用户 2026-12-26，`AGENTS.md` 规则 1 的例外）。初始模型在这些题上
  平均约 10,000 token，2,048 下早期几乎每条 rollout 都会被截断，读结果时要注明。
  论文是每批 32 题 × 8、累积 2、140 步；原作循环把 2 批 rollout 拼成一次更新，等于每次更新 64 题、共 70 次更新，
  verl 0.9.1 路径不支持跨批累积，所以直接写成 64 题 × 8、累积 1、70 步（warmup 7 步）。数据（8,417 条）、模型（1.4B）、
  KL 关闭、`exit_pdf` 权重仍是我们的（论文：MATH、1.4B 和 2.6B、β 1e-3；原作没有参考模型，KL 对 rollout 策略算、每步一次更新时恒为 0）。
  长度、步数和训练集是共享键，所以它**不登记在 `MATCHED_GROUPS`**，曲线不能和 16k 的 run 逐步比较；论文里写成“RLTT，原作设置”，
  16k 的 RLTT 仍是对照组里的那一行。改 1.4B 的 RLTT 配置时要同步改它。

其余一切（数据、prompt / 生成长度、每步题数 × 采样数、步数、梯度累积、mini-batch、学习率与调度、
betas、weight decay、梯度裁剪、KL 系数、temperature、seed、vLLM 参数、checkpoint 内容、`model.num_hidden_layers`、
`rollout`、`env`、`audit`、`wandb.mode / dir / project / entity`（mode 必须是 `online`，见 `AGENTS.md`
规则 4；密钥从本地 gitignored 的 `env.local` 读取）、vLLM 的
`verl_overrides.actor_rollout_ref.rollout.max_num_batched_tokens`）组内必须一致。所有 run 都记到
同一个 wandb 项目 `looprl-ouro`，靠 run 名和 tag 区分方法与规模；消融和多 seed 的 run 用
`wandb.run_name=...` 起不同的名字。逐轮分布审计（`audit.loop_distribution`）
在所有配置里都打开；它只读 `compute_log_prob` 那次前向的隐状态，不改变训练，但每次运行写几十 GB，
要关或调稀疏时整组一起改。逐 token 的 advantage 审计（`audit.advantage_tokens`，用户 2026-12-08 要求，
`rltt_baseline/advantage_audit.py`）同样在所有配置里打开、属于共享键：driver 在每步更新之后把整步每个
回答 token 的 GRPO advantage、学生 log-prob，以及 OPD `sampled` / `k2` 下的老师 log-prob、R 和
`rl_coef·A + kd_coef·R` 写进 `<output_dir>/advantage_audit/step_<step>.npz`（不压缩，约 100 MB/步，只在 verl 0.9.1 路径写），
不改变训练。

这由 `tests/test_rltt_baseline.py::test_matched_configs_share_all_non_method_settings` 强制检查，
对照组列在该文件的 `MATCHED_GROUPS` 里。因此：

1. **改一个共享超参，就要改整组的所有文件**，然后跑 `pytest tests/test_rltt_baseline.py tests/test_plc.py`。
2. **新增一种方法或一份配置**，先从同组已有文件复制，只改方法相关的键，再把文件名加进 `MATCHED_GROUPS`
   以及 `test_mini_batch_is_one_accumulated_update`、`test_other_configs_have_plc_off` 的参数列表。
3. 临时实验用命令行 dot-list 覆盖（`args.max_steps=10 wandb.run_name=try`），不要为此另存一份配置。
4. 消融走同一份配置加覆盖。PLC 配置 `plc_grpo_loopaux_1p4b_8gpu.yaml` 的 `plc` 段只有
   `weight_mode`（is_trunc / early_prior）、`lam`、`trunc_cap`、`kl_coef`、`log_weight_stats` 五个键
   （2026-11-08 首存，2026-11-11 改为信赖域形式，2026-11-13 起是唯一的 PLC 逻辑）。消融：
   `plc.kl_coef=0.05 / 1.0`（信赖域大小）、`plc.kl_coef=0`（只有代理目标）、`plc.trunc_cap=2`、
   `plc.weight_mode=early_prior`（不乘比率）、`plc.lam=0`（PLC 代码路径上的 GRPO）。
   另有三个可选键（2026-11-13 加入，配置文件里不写，默认关闭，现有配置的 loss 逐位不变）：把前几轮拉回
   **冻结初始模型**同一轮分布的锚定项。`plc.init_kl_coef`（强度，默认 0 = 关；> 0 时 PLC worker 额外加载
   一份冻结的初始模型）、`plc.init_kl_form`（`k3`：r = P_init/P_new，|d| 小时等于 verl `low_var_kl`；`k3_reverse`：
   r = P_new/P_init，默认；`k2`：½(log P_new − log P_init)²）、`plc.init_kl_log_ratio_cap`（默认 3，
   |log 比值| 超过它后惩罚线性延伸，梯度有界）。典型用法 `plc.kl_coef=0 plc.init_kl_coef=0.05`
   （用锚定项替换指向最后一轮的 KL）。锚定项乘 `lam`，实际强度是 `lam·init_kl_coef`，
   `plc.lam=0` 时不能打开。
   `rltt_baseline_1p4b_8gpu.yaml` 是原作 REINFORCE 形式的 RLTT 对照。
   例外：`plc_grpo_loopaux_nokl_1p4b_8gpu.yaml` 是用户 2026-11-12 要求单独存的，等于 PLC 配置改
   `plc.kl_coef=0`（去掉正向 KL 项，只留代理目标），用来区分中间轮熵坍塌来自 KL 项还是代理目标。
   它登记在 `MATCHED_GROUPS` 里；`tests/test_plc.py` 检查它与 PLC 配置只差这一项和 wandb 命名，
   改 PLC 配置时要同步改它。
   另有两个键（2026-11-13 加入，默认值让现有配置的 loss 逐位不变）选择前几轮的监督形式：
   `plc.loop_loss`（`surrogate` 默认 = 上面的代理目标 + k1；`kd` = 在同一批第 4 轮 rollout 的每个
   回答位置上，把第 1–3 轮向 **stop-gradient 的第 4 轮**做全词表蒸馏，权重固定 α_t = 1/3，不用 advantage）
   和 `plc.kd_divergence`（`forward` = KL(sg P^(4) ‖ P^(t))，默认；`reverse` = KL(P^(t) ‖ sg P^(4))）。
   `kd` 要求 `weight_mode: early_prior`、`kl_coef: 0`，可以叠加锚定项。蒸馏项来自模型 forward 的
   `return_loop_kd`，所以 **`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**（开关默认关闭，其他方法不受影响）。
   `plc_grpo_loopkd_1p4b_8gpu.yaml` 是用户 2026-11-13 要求存的 kd 配置（forward，`lam` 0.1），登记在
   `MATCHED_GROUPS` 里；`tests/test_loop_kd.py` 检查它与 PLC 配置只差 `plc` 段和 wandb 命名。
   reverse 另存为 `plc_grpo_loopkd_rev_1p4b_8gpu.yaml`（用户 2026-11-13 要求）：只把 `kd_divergence` 改成
   `reverse`、换 wandb 命名，`tests/test_plc.py` 检查这一点；改 forward 配置时要同步改它。
   `plc_grpo_loopaux_nocap_refkl_1p4b_8gpu.yaml` 是用户 2026-11-13 要求存的：PLC 配置改
   `trunc_cap: .inf`（去掉比率上界，用精确比率）、`kl_coef: 0`（去掉指向第 4 轮的 k1），加锚定项
   `init_kl_coef: 0.1`、`init_kl_form: k3`。登记在 `MATCHED_GROUPS` 里；`tests/test_plc.py` 检查它与
   PLC 配置只差 `plc` 段和 wandb 命名。它会加载冻结初始模型，每步耗时不能和 GRPO / RLTT 直接比较。

两个组之间只差模型、每步题数和训练集（1.4B / 2.6B，`model.num_hidden_layers` 24 / 48；
`test_each_method_differs_between_sizes_only_in_model_and_batch` 检查两个组都有的方法；PLC 暂无 2.6B 配置）：
1.4B 每步 64 题 × 8 条（512 条 rollout）、mini-batch 64 题；2.6B 每步 32 题 × 8 条（256 条 rollout）、mini-batch 32 题
（用户 2026-12-12 把 2.6B 改成 256 条；每题仍采 8 条）。两个组都是梯度累积 1、100 步 = 100 次优化器更新，warmup 10 步
（1.4B 的 64 题是用户 2026-11-05 指定的；论文 Table 6 是每步 32 题、累积 2、140 步，即每次更新 64 题，
2.6B 现在每次更新只有 32 题）。2.6B 每次更新用的 rollout 是 1.4B 的一半，两种规模的曲线和每步耗时不能直接比较，
2026-12-12 之前没有跑过 2.6B 的正式 run。
训练集（用户 2026-12-18，`AGENTS.md` 规则 1）：1.4B 用 14,684 条（`LOOPRL_TRAIN_FILE`）；2.6B 用其中初始模型答对 1/4、2/4 的
8,417 条（仓库 `data/deepmath14684_passes1to2_8417/train.parquet`，`LOOPRL_TRAIN_FILE_2P6B`），所有 48 层配置的
`args.train_file` 都是 `${oc.env:LOOPRL_TRAIN_FILE_2P6B}`。launcher 按层数检查对应文件的 SHA256 和行数，拿错文件就拒绝（例外：`rltt_paper_1p4b_8gpu.yaml` 也用 8,417 条，用户 2026-12-26）。
2.6B 每步 32 题，100 步共 3,200 题，约 0.38 遍；之前的 2.6B run（如果有）用的是 14,684 条，不能和之后的比。
跨规模比较的测试（`pop_train_files`）把 `train_file` 当作两组之间允许的差别。
`test_matched_groups_are_one_update_per_step` 锁定这些值，改动要整组一起改。

## EP-GRPO：外推策略上的 on-policy GRPO（`extrap` 段，用户 2026-11-19 要求）

- `extrap_grpo_loopcd_1p4b_8gpu.yaml`：训练 π_ω = softmax(((1+ω)·log P⁽⁴⁾ − ω·sg[log P⁽¹⁾]) / T)
  （LoopCD-Logits，`rltt_baseline/loop_cd.py`），ω = 0.5，loss 是 π_ω 上的 GRPO（`rltt_baseline/extrap.py`），
  vLLM rollout 从同一个 π_ω 采样。登记在 `MATCHED_GROUPS` 的 1.4B 组；`_method_free_view` 把 `extrap`
  当作方法段。`extrap` 与 `plc` 不能同时打开，只用于 `trainer: rltt`。
- loss 聚合用 GRPO 的 `seq-mean-token-mean`（`extrap.omega=0` 时与 GRPO 配置的 loss 一致）。
- launcher 自动改 rollout（yaml 里看不到，写实验记录要注明）：`external_lib` 加 `rltt_baseline.vllm_loop_cd`、
  `hf_overrides` 选 `OuroLoopCDForCausalLM`、rollout 不用 torch.compile（CUDA graph 只用于 decode）、
  打开 `rollout.calculate_log_probs`。每步耗时不能和 GRPO / RLTT / PLC 直接比较。
- 依赖模型前向的 `return_extrap_log_probs`，**`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**。
- verl 的 `old_log_probs` / `actor/entropy` 是 π_ω 的，不是第 4 轮的。
- 测试：`tests/test_extrap.py`（π_ω 与 vLLM LoopCD 一致、梯度、loss、配置与 launcher）。

## OPD：向冻结 base 的 LoopCD 分布做 on-policy 蒸馏（`opd` 段，用户 2026-11-22 要求）

- `opd_loopcd_1p4b_8gpu.yaml`：老师是**冻结初始模型**的 log π_T = log_softmax((1+w)·log P⁽⁴⁾_base − w·log P⁽¹⁾_base)
  （"分布 4 + w·(分布 4 − 分布 1)"，按 log 空间理解），w = `opd.omega` = 0.5，参照轮 `opd.ref_loop` = 1。
  学生是第 4 轮，rollout 是普通的最后一轮 vLLM。默认**奖励不进入目标**（只记录 `reasoning/*`）。
  `opd.estimator` 选择三种估计（`code/looprl_method/opd.py`）：
  - `sampled`（默认）：只支持反向 KL。A_j = sg[log π_T(y_j) − log P⁽⁴⁾_old(y_j)]，loss = −agg[PPO(A_j)]。
  - `full`：每个回答位置在全词表上精确计算 KL，`opd.divergence` 为 `reverse`（KL(P⁽⁴⁾‖π_T)）或
    `forward`（KL(π_T‖P⁽⁴⁾)）。loss = agg[KL]。
  - `k2`（用户 2026-11-23 要求，KDRL arXiv 2506.02208 的估计）：只支持反向 KL。R_j = log π_T(y_j) − log P⁽⁴⁾(y_j)，
    loss = agg[½R_j²]，梯度 −R_j·∇log P⁽⁴⁾(y_j)，期望等于反向 KL 的梯度；没有 PPO 比率和截断。老师引擎与 `sampled` 相同。
- GRPO 项（用户 2026-11-23 要求）：`opd.rl_coef`（默认 0）和 `opd.kd_coef`（β，默认 1），
  loss = rl_coef·GRPO(结果 advantage) + kd_coef·散度项。GRPO 项与 `trainer: grpo` 同一个逐元素 PPO 目标
  （`plc.grpo_policy_loss`），advantage 是 driver 照常算的 GRPO advantage。默认值下 loss 和指标与原 OPD 逐位相同。
  `estimator: k2, rl_coef: 1, kd_coef: β` 就是 KDRL 的 J_GRPO − β·k2（老师换成 base 的 LoopCD）。β 只能是常数
  （KDRL 的线性退火没有实现）。`rl_coef > 0` 时 wandb 的 `loss/pg` 是 GRPO 项、`loss/kd` 是散度项（都已乘系数）。
  - `grpo_k2_loopcd_1p4b_8gpu.yaml`（用户 2026-11-23 要求存）：`estimator: k2`、`rl_coef: 1`、`kd_coef: 0.01`，
    `loss_agg: seq-mean-token-mean`（两项都先在每条回答内平均、再对回答平均，`kd_coef=0` 等于 GRPO 配置的 loss）。
    `tests/test_opd.py` 检查它与 `opd_loopcd_1p4b_8gpu.yaml` 只差 `opd` 段、`loss_agg` 和 wandb 命名。
  - 用户 2026-11-22 要求存了两份全词表配置（100 步、每步 512 条 = 64 题 × 8、训练数据不变、top-p 1、温度 1）：
    `opd_full_rkl_loopcd_1p4b_8gpu.yaml` 和 `opd_full_fkl_loopcd_1p4b_8gpu.yaml`。两份只差 `opd.divergence`
    和 wandb 命名（`tests/test_opd.py` 检查），改一份要同步改另一份。
  - `opd.teacher`（用户 2026-11-26 要求，ELPO）：`frozen`（默认，上面的冻结 base 老师）或 `online`
    （**当前模型**的 LoopCD 分布，stop-gradient：log π_T = sg[log_softmax((1+w)·log P⁽⁴⁾_θ − w·log P⁽¹⁾_θ)]，
    不加载老师副本；每步一次更新，所以老师是每步 rollout 策略的外推分布）。`full` 从学生训练前向自己的
    第 1、4 轮隐状态算老师；`sampled` / `k2` 由 actor 自己的 `compute_log_prob`（rollout 参数下）多输出
    `teacher_log_probs`，不多跑前向，dry-run 的 `reference_policy` 以 `opd teacher (online)` 开头。`omega`
    不能为 0。默认值下 loss 逐位不变（dry-run 的 `opd` 段多一个 `teacher: frozen`）。
    `grpo_k2_online_loopcd_1p4b_8gpu.yaml`（用户 2026-11-26 要求存）= `grpo_k2_loopcd_1p4b_8gpu.yaml` 改
    `teacher: online`、`kd_coef: 0.05`（β 是用户指定的，与 grpo_k2 的 0.01 不同）、换 wandb 命名
    （`tests/test_opd.py` 检查），改 grpo_k2 配置时要同步改它。
    在线老师 w 0.25（用户 2026-12-21）：`grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml` = 上面的在线配置改 `omega: 0.25`、`estimator: sampled`
    （用户：奖励用采样 token 的 log-prob 差 A_j = sg[log π_T − log P⁽⁴⁾_old](y_j)，不用 k2；β 仍 0.05。每步一次更新，比率为 1，梯度与 k2 相同，
    所以相对 run `kx15po3a` 期望梯度只差 w）、换 wandb 命名（`tests/test_opd.py` 检查），登记在 `MATCHED_GROUPS`；
    `grpo_sampled_online_w025_32x8_loopcd_1p4b_8gpu.yaml`（快速验证）= 它只把 `num_prompts_per_batch`、
    `data.train_batch_size`、`ppo_mini_batch_size` 从 64 改成 32、换 wandb 命名，**不登记在 `MATCHED_GROUPS`**，曲线不能和 64 × 8 逐步比较。
    依据（2026-12-21 对 wandb run 的分析）：在线老师下 A = R = w·(log P⁽⁴⁾ − log P⁽¹⁾) − log Z，E[log Z·∇log P⁽⁴⁾] = 0，所以蒸馏项的期望梯度
    = −β·w·∇KL(P⁽⁴⁾_θ ‖ sg P⁽¹⁾)，即以 β·w 为系数推大第 4 / 第 1 轮的 KL，没有不动点；期望上 w 0.25、β 0.05 与 w 0.5、β 0.025 相同。
    run `kx15po3a`（w 0.5）的 KL(P⁽⁴⁾‖P⁽¹⁾) 0.48 → 0.65（第 50 步）→ 0.97（第 70 步），KL 约 1.0 的第 72 步起训练正确率下降。按 1/w 线性外推，
    w 0.25 的第 100 步约等于 `kx15po3a` 的第 50 步、KL 约第 145 步到 1.0；这是单 seed 的估计（假设 Adam 和梯度裁剪不改变 k2 那部分步长的线性），
    没有测，32 × 8 下也没有核对。w 小只推迟漂移，不限住它。改在线配置时要同步改这两份；截至 2026-12-21 没有跑过训练。
    GRPO + w·隐式奖励（用户 2026-12-24 要求写配置；系数形式和取值由 Claude 选）：`grpo_logdiff_1p4b_8gpu.yaml` = `grpo_sampled_online_w025_loopcd_1p4b_8gpu.yaml` 只改
    `omega: 0.0125`、`kd_coef: 1.0`、换 wandb 命名（`tests/test_opd.py` 检查），登记在 `MATCHED_GROUPS`。每个 token 的系数是 A_GRPO + w·A_implicit，
    A_implicit = d − (1/w)·log Z_w，d = log P⁽⁴⁾ − log P⁽¹⁾（LogDiff，当前模型，stop-gradient），w 小时就是 d 减去它在该前缀上的均值 KL(P⁽⁴⁾‖P⁽¹⁾)。
    固定前缀上期望梯度只取决于 kd_coef·omega，所以它与 w 0.25、β 0.05 那份是同一个方法、同一个强度，**两份只跑一份**；这里的 w 是训练系数，
    不是推理实验里的外推强度 w。0.0125 的依据同上一条（`kx15po3a` 的一半，估计，没有测）；没有不动点，w 小只推迟漂移。
    第 1 步 `opd/reverse_kl_k1` / `_k3` 应约 3e-5，明显更大说明两次 lm_head 前向的 bf16 舍入不同，改用 w 0.25、β 0.05 那份。
    改 w 0.25 配置时要同步改它。截至 2026-12-24 没有跑过训练。
    不减基线的版本（用户 2026-12-24 要求两个版本各写一份）：`grpo_logdiff_nobaseline_1p4b_8gpu.yaml` = 它只加 `opd.reward_baseline: false`、换 wandb 命名
    （`tests/test_opd.py` 检查），登记在 `MATCHED_GROUPS`。这个键默认 `true`（loss 逐位不变，dry-run 的 `opd` 段多一个 `reward_baseline: true`）；
    `false` 时 A_j = w·(log P⁽⁴⁾ − log P⁽¹⁾)(y_j)，不减 log Z_w，直接用 `compute_log_prob` 本来就返回的逐轮 log-prob（`opd.raw_gap_targets`），
    不跑 LoopCD 前向，所以两份的每步耗时不能直接比较。只支持 `estimator: sampled`、`teacher: online`，不能配 `boost_cap` / `sharpen_only`。
    基线只取决于前缀，固定前缀上期望梯度相同；采样梯度不同（原始 LogDiff 均值约为 KL(P⁽⁴⁾‖P⁽¹⁾) > 0，且每条回答除以自己的长度）。
    wandb 记 `opd/logdiff_mean` / `_std` / `_positive_frac`，不记 `opd/reverse_kl_*`（目标没有归一化，不是 KL）；dry-run 的 `reference_policy`
    以 `opd raw loop gap (online)` 开头。改减基线的那份时要同步改它。截至 2026-12-24 没有跑过训练。
    `elpo_online_rkl_loopcd_1p4b_8gpu.yaml`（用户 2026-11-26
    要求存）= `opd_full_rkl_loopcd_1p4b_8gpu.yaml` 加 `teacher: online`、换 wandb 命名（`tests/test_opd.py`
    检查），改全词表反向 KL 配置时要同步改它。目标随学生移动、没有固定点（ELPD 草稿 fact d 预测外推方向
    持续放大），dry-run 的 `reference_policy` 以 `opd teacher (online, full vocabulary)` 开头。
  - 合并论文的配置族（用户 2026-12-02）：全部是 GRPO + k2（只蒸馏的那一份去掉 GRPO 项）、β = 0.05、w = 0.5、r = 1，因为冻结锚的结果复用
    run `tpw90n1q`（`grpo_k2_loopcd_1p4b_8gpu.yaml` + 命令行 `opd.kd_coef=0.05`，commit 8d700bc）。
    `grpo_k2_loopcd_beta005_{1p4b,2p6b}_8gpu.yaml`（冻结锚）是基准；`tests/test_opd.py` 检查其余各份只多出
    自己的方法键，2.6B 与 1.4B 只差模型和每步题数（64 / 32）：
    - `opd.teacher: refresh`（主方法；规则用户 2026-12-03 改定）：锚先是冻结初始模型；driver
      （`code/looprl_method/refresh.py`）每步在 rollout 上算 k1 均值 D，每步比较**最近 `opd.refresh_window`（5）步
      D 的平均**与阈值 κ（窗口只取当前阶段的步，所以每阶段至少 5 步）。κ 全程固定，两种给法二选一：
      `opd.refresh_threshold`（固定 KL，`grpo_k2_refresh_kl003_*` 写 0.03）或 `opd.refresh_ratio`（κ = 比例 × 前 5 步
      D 的平均，第 5 步定下，`grpo_k2_refresh_init07_*` 写 0.7；1.4B 上为 0.0304）。两份只差这一项和 wandb 命名
      （`tests/test_opd.py`）；2.6B 的 0.03 是按 1.4B 的曲线定的。`grpo_k2_refresh_kl0025_loopcd_1p4b_8gpu.yaml`（用户 2026-12-06）只把 0.03 改成 0.025、换 wandb 命名（`tests/test_opd.py` 检查）：冻结阶段 KL 的下限约 0.022，κ 越低首次刷新越晚（冻结 run 上 0.025 在第 45 步后），而每刷新一次下限会抬高（`nlmcfdh5` 第 6 阶段停在约 0.030），下限高过 κ 后不再刷新，所以刷新次数自然变少，不加第三个参数；预计 100 步内 2–3 次，是估计。2.6B 的下限未知，暂无 2.6B 副本。低于 κ 就在下一步开始时刷新：actor worker
      把当前权重写成模型目录 `<output>/opd_refresh/anchor_after_step_<t>`（`code/looprl_method/anchor.py`），再用它
      重建老师引擎（只换权重，config 仍是 `model.path` 的）。每阶段同一个 w，不设上限。状态逐步写入
      `<output>/opd_refresh/state.json`，续训时重放规则并加载最后一个锚（规则改了就拒绝续训，12-02 的分块规则的
      状态文件也不能续）。wandb 多出 `opd_refresh/*`；某阶段前 5 步已低于 κ 时日志报警（锚会每 5 步移动一次）。
      dry-run 的 `reference_policy` 以 `opd teacher (refreshed anchor` 开头。四种估计都支持（用户 2026-12-16：D 用
      估计自己的散度）：`sampled` / `k2` 的 D 是 compute_log_prob 时采样 token 的 k1（`opd_refresh/kl_k1`，原样不变）；
      `full` 的 D 是全词表散度（`opd_refresh/kl_full`），`topk` 的 D 是 top-k 重新归一化后的散度（`opd_refresh/kl_topk`），
      都取 loss 自己的逐位置项 `opd_kd`，在 `update_actor` 的训练前向里按 token 求和再除以 token 数（每步一次更新，前向时
      仍是采样这一步的参数，不多跑前向）。刷新时 `full` / `topk` 每卡从锚目录重新加载不分片的老师副本。状态文件记
      `statistic`，换了估计就拒绝续训。κ 都按 k1 标定过：全词表反向 KL 与 k1 的期望相同，top-k 散度没有标定。
      每个锚目录约 5.7 GB（1.4B，float32）/ 10.6 GB（2.6B）。
    - `opd.sharpen_only: true`（冻结变尖老师，`grpo_k2_sharpened_*`）：老师 log_softmax((1 + w)·log P⁽⁴⁾_a)，
      去掉 loop-1 项，等于 base 第 4 轮在温度 2/3 下的分布。依赖模型前向的 `extrap_contrast`（2026-12-02 加入），
      **`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**。只支持 `sampled` / `k2`。
    - `opd.omega: 0.0`（`grpo_k2_w0_1p4b_8gpu.yaml`）：老师是 base 自己的第 4 轮（只有 KL 拉回初始模型）。
    - **纯 k2 配置已删除（用户 2026-12-18）**：没有 GRPO 项时，每步一次更新下 PPO 比率恒为 1，`sampled` 的梯度
      −A_j·∇log P⁽⁴⁾ 与 `k2` 的 −R_j·∇log P⁽⁴⁾ 相同（`tests/test_opd.py::test_pure_sampled_opd_has_the_pure_k2_gradient_at_ratio_one`），
      所以纯蒸馏只保留 `sampled`。删掉的 12 份 `opd_k2_*`：只蒸馏 β 0.05 两份（冻结锚、刷新锚 κ 0.025，run `m0w5gp3f`）、纯 OPD、
      刷新锚 w 0.3、两份有界老师，以及每题 1 条的 k2 六份。没有 sampled 版本的 4 种 64 × 8 设置改写成 sampled（只换 `estimator`
      和 wandb 命名，登记在 `MATCHED_GROUPS`）：`opd_sampled_loopcd_1p4b_8gpu.yaml`（纯 OPD，冻结老师；= `opd_loopcd_1p4b_8gpu.yaml`
      换成 `seq-mean-token-mean` 聚合；2026-12-20 两份都改成 `global-token-mean`，此后只差 wandb 命名）、`opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml`、`opd_sampled_refresh_kl0025_cap15_loopcd_1p4b_8gpu.yaml`、
      `opd_sampled_online_cap15_loopcd_1p4b_8gpu.yaml`。k2 估计本身保留，GRPO + k2 的配置不变。删除前用 k2 配置跑过的 run，
      配置以其输出目录的 `rltt_baseline_config.yaml` 和 git 历史为准。
    - 冻结锚、w 1.0 的纯 OPD（用户 2026-12-20）：`opd_sampled_w1_loopcd_1p4b_8gpu.yaml` = `opd_sampled_loopcd_1p4b_8gpu.yaml`（w = 0.5 的版本）
      只改 `omega: 1.0`、换 wandb 命名（`tests/test_opd.py` 检查），64 × 8、`kd_coef` 1，登记在 `MATCHED_GROUPS`。
      目的：只蒸馏 + 刷新锚的 run `m0w5gp3f`（k2、β 0.05、κ 0.025、w 0.5）在第 36–50 步训练正确率最高（约 0.69），第 96–100 步坍塌；
      没有奖励时，刷新的自老师要么总外推量有限、要么发散，第 1 轮不变时收敛的刷新等于更大 w 的冻结老师（iter-02 m3-redesign）。
      按每阶段只吸收一部分估计，`m0w5gp3f` 峰值附近的等效 w 约 0.8–1.2，是估计，没有测。两份（w 0.5 / 1.0）检验冻结老师能否保住增益而不坍塌。
      与 `m0w5gp3f` 还差 `kd_coef`（1 对 0.05，梯度约 20 倍）和估计（sampled 对 k2，比率为 1 时梯度相同）。LoopCD 原文说解码时 w 超过约 0.6
      会崩，作为训练目标没有验证；没有 `boost_cap`，第 1 步的 k1 会大于 w 0.5 时的 0.0436，没有算过。改纯 OPD 配置时要同步改它。
      截至 2026-12-20 没有跑过训练。
      32 × 8 版本（用户 2026-12-20，快速验证）：`opd_sampled_32x8_loopcd_1p4b_8gpu.yaml` / `opd_sampled_w1_32x8_loopcd_1p4b_8gpu.yaml` = 这两份（w 0.5 / 1.0）
      只把 `num_prompts_per_batch`、`data.train_batch_size`、`ppo_mini_batch_size` 从 64 改成 32、换 wandb 命名（`tests/test_opd.py` 检查）；批是共享键，
      所以**不登记在 `MATCHED_GROUPS`**，曲线不能和 64 × 8 逐步比较。改 64 × 8 的两份时要同步改它们。
    - `opd.omega: 0.3` + 刷新锚 κ = 0.01（`grpo_k2_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml`，用户 2026-12-18）：= κ0.025 配置
      （run `fiz1vsif` 的设置）改 `omega: 0.3`、`refresh_threshold: 0.01`、换 wandb 命名（`tests/test_opd.py` 检查），老师仍是 LoopCD
      形式（没有 `boost_cap`）。目的：每阶段外推更小，减缓刷新连乘带来的熵下降。κ 是估计：阶段起点的 KL ≈ (w²/2)·Var_a(log P⁽⁴⁾ − log P⁽¹⁾)，
      w = 0.5 时第 1–5 步 k1 均值 0.0436、0.025 是它的 57%；w = 0.3 时起点约 0.016–0.019，0.01 约是 53–64%。没有在 w = 0.3 上标定；
      冻结下限若不随 w² 缩小，这个 run 可能一次都不刷新（等于 w = 0.3 的冻结锚），刷新步要和结果一起报告。老师与 w = 0.5 的 run 不同，
      比较看 benchmark。改 κ0.025 配置时要同步改它。
      纯 OPD 版本 `opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml`（用户 2026-12-18，采样 token 估计）= 它改 `estimator: sampled`、
      `rl_coef: 0`、`kd_coef: 1`、换 wandb 命名；也 = 纯 OPD 配置 `opd_sampled_loopcd_1p4b_8gpu.yaml` 改 `omega: 0.3`、加 `teacher: refresh`、
      `refresh_threshold: 0.01`、`refresh_window: 5`（`tests/test_opd.py` 两边都检查）。κ 按 k1 计、不受 β 影响，但没有 GRPO 项时 KL 下降速度可能不同，刷新步不强制与 GRPO + k2 版本相同。
      改这两份基准配置时要同步改它。
  - 阶段相对阈值与按熵缩小的 w（用户 2026-12-19；讨论与推导在 `experiment_method/merged-loop-rl/discussion/adaptive-w-refresh-2026-12-19/`，未跟踪）：
    `opd.refresh_phase_ratio: c` 是第三种给阈值的方式（与 `refresh_threshold` / `refresh_ratio` 三选一）：每个阶段的 κ = c × 该阶段第一步的 D
    （这一步锚就是采样它的模型，D 是 KL(锚 ‖ 老师) 的 k1 估计），即“学生走完阶段起点距离的 1 − c 就刷新”，阈值随 w 自动缩放。
    `opd.omega_entropy_scaled: true`（只能配 `refresh_phase_ratio`，否则拒绝）：阶段 0 用 w₀ = `opd.omega`，刷新后的阶段用
    w_m = w₀ · min(1, H_m / H₀)，H 是 rollout 上最后一轮熵的 token 均值，H₀ 取第 1–W 步平均，H_m 取触发刷新的那 W 步平均
    （用户原话是“第一步的熵”和“刷新步的熵”；单步熵在批之间波动约 ±7%，所以用窗口均值）。driver 在锚移动后调
    `set_opd_omega`，每个 rank 改 `looprl_settings["opd"]["omega"]`（actor 引擎、老师引擎和 loss 共用这一个 dict，每次前向都读它）。
    用户选这条规则是因为简单（否决了加敏感度 C⁺ 的版本）：它不保证每次刷新的熵降恒定，没有熵的正下界，坏 token 让平均熵不降时
    w 也不降（这两份配置没有 `boost_cap`）。两份配置（用户 2026-12-20：w₀ 0.3、c 0.3，即走完 70% 才刷新；之前写过 c 0.5、0.9 的版本，都没有提交，已被替换）：
    `opd_sampled_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` = `opd_sampled_refresh_w03_kl001_loopcd_1p4b_8gpu.yaml` 把 `refresh_threshold: 0.01` 换成 `refresh_phase_ratio: 0.3`、
    加 `omega_entropy_scaled: true`、换 wandb 命名；`opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` = 它改 `estimator: topk`、`topk: 32`、换 wandb 命名
    （D 是 loss 自己的 top-32 重新归一化 KL，`opd_refresh/kl_topk`；H 仍是最后一轮的全词表熵；每卡持有不分片老师，`LOOPRL_MODEL_DIR` 要重建）。
    `tests/test_opd_entropy_refresh.py` 检查，都登记在 `MATCHED_GROUPS`；改基准配置时要同步改这两份。c = 0.3 即“学生走完阶段起点距离的 70% 才刷新”。100 步内能不能走到没有把握：run `de281692`（采样 token、固定 w 0.3）在它自己的规则刷新前，5 步平均只降到起点 k1 的 0.57–0.62，单步最低 0.44；冻结锚 run `tpw90n1q`（w 0.5、100 步、不刷新）的 5 步平均停在第 1 步的 0.50。D 若停在 0.3 × 起点之上，阶段 0 就不结束，这个 run 等于 w 0.3 的冻结锚（w 也不会变）；top-32 的 KL 在 w = 0.3 下没有记录，阶段长度未知。刷新步和每阶段的 w（`opd_refresh/omega`）要和结果一起报告。
    w₀ 0.5、c 0.5 的 top-32 版本（用户 2026-12-20）：`opd_topk32_rkl_refresh_entw05_ratio05_loopcd_1p4b_8gpu.yaml` = `opd_topk32_rkl_refresh_entw03_ratio03_loopcd_1p4b_8gpu.yaml` 只改 `omega: 0.5`、
    `refresh_phase_ratio: 0.5`、换 wandb 命名（`tests/test_opd_entropy_refresh.py` 检查），64 × 8，登记在 `MATCHED_GROUPS`。阶段 0 的老师就是冻结锚 `tpw90n1q` 的 w；
    c = 0.5 即“走完阶段起点距离的一半就刷新”，刷新后 w_m = 0.5 · min(1, H_m / H₀)。`tpw90n1q`（GRPO + k2、β 0.05）的采样 token k1 的 5 步平均正好停在第 1 步的 0.50，
    纯蒸馏（`kd_coef` 1）下 top-32 KL 能不能降到 0.5 × 起点没有 run 记录过；降不到就一次都不刷新，等于 w 0.5 的冻结锚（top-32 估计）。没有 `boost_cap`。
    改 entw03 的 top-32 配置时要同步改它。32 × 8 版本 `opd_topk32_rkl_refresh_entw05_ratio05_32x8_loopcd_1p4b_8gpu.yaml` = 它只把 `num_prompts_per_batch`、`data.train_batch_size`、`ppo_mini_batch_size` 从 64 改成 32、
    换 wandb 命名（`tests/test_opd_entropy_refresh.py` 检查），**不登记在 `MATCHED_GROUPS`**；改 64 × 8 那份时要同步改它。截至 2026-12-20 两份都没有跑过训练。
    32 × 8 版本（用户 2026-12-20，先验证机制）：`opd_sampled_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` / `opd_topk32_rkl_refresh_entw03_ratio03_32x8_loopcd_1p4b_8gpu.yaml` = 这两份只把 `num_prompts_per_batch`、`data.train_batch_size`、
    `ppo_mini_batch_size` 从 64 改成 32、换 wandb 命名（`tests/test_opd_entropy_refresh.py` 检查）；批是共享键，所以**不登记在 `MATCHED_GROUPS`**，
    曲线不能和 64 × 8 逐步比较。单步 D 噪声更大，而阈值取阶段第一步这一步的 D。改 64 × 8 的两份时要同步改它们。默认值
    （`refresh_phase_ratio: null`、`omega_entropy_scaled: false`）下规则、state.json 和指标逐位不变，dry-run 的 `opd` 段多这两个键；
    旧的 state.json（没有这两个规则键）照常续训。`advantage_audit` 里的 `omega` 是 w₀。`set_opd_omega` 和换 w 后的老师前向只能在训练环境验证，
    截至 2026-12-20 没有跑过训练。
  - 纯 OPD 的三种估计，每题 1 条（用户 2026-12-16；k2 版 2026-12-18 删除）：`opd.estimator` 加了 `topk`（`opd.topk` = k，只有 `topk` 能设且必须设）：
    `full` 限制在每个位置老师概率最高的 k 个 token 上，学生和老师都在该集合上重新归一化再算 KL（`rltt_per_loop.topk_renormalized`；
    `reverse` / `forward` 都支持；学生放在集合外的概率不受惩罚，wandb 另记 `opd/full_reverse_kl`、`opd/student_topk_mass`、
    `opd/teacher_topk_mass`）。与 `full` 同一条前向路径和老师模型，依赖模型前向的 `opd_topk`，**`LOOPRL_MODEL_DIR` 要用
    `prepare_model` 重建**；其他估计不传这个参数，loss 逐位不变（dry-run 的 `opd` 段多一个 `topk: null`）。三份配置
    `opd_{sampled,topk32_rkl,full_rkl}_n1_loopcd_{1p4b,2p6b}_8gpu.yaml`（每种规模三份）只差 `opd` 段（`estimator`、`topk`）和 wandb 命名，都是
    纯蒸馏、冻结老师、`global-token-mean`（2026-12-20 前是 `seq-mean-token-mean`；`tests/test_opd_estimators.py` 检查）。纯 OPD 不需要组内基线，所以**每题 1 条**：
    `num_generations` 1、`num_prompts_per_batch` / `data.train_batch_size` / `ppo_mini_batch_size` 512（每步 rollout 条数与
    1.4B 组相同）；`opd_sampled_n1` = `opd_sampled_loopcd_1p4b_8gpu.yaml` 只改这四个键和 wandb 命名，`opd_full_rkl_n1` 同理对应
    `opd_full_rkl_loopcd_1p4b_8gpu.yaml`。批的组成是共享键，所以这组**不登记在 `MATCHED_GROUPS`**，曲线不能和 64 × 8 的
    run 逐步比较；100 步共 51,200 题，约过 3.5 遍训练集。2.6B 的三份 = 对应的 1.4B 份换模型（48 层）、每步 256 题 × 1
    （= 2.6B 组每步的 256 条；100 步 25,600 题，在 2.6B 的 8,417 条训练集上约 3.0 遍），与两组之间的差别相同；全词表和 top-k 两份每卡持有约 10.6 GB 的
    float32 老师。每题 1 条时 verl 的 GRPO advantage 是原始分数，loss 不用。改 1.4B 组的共享参数或这两份对应配置时要同步改这六份。
    每份另有刷新锚版本（用户 2026-12-16）：`opd_<估计>_refresh_kl0025_n1_loopcd_1p4b_8gpu.yaml`（κ 0.025）和
    `opd_<估计>_refresh_kl003_n1_loopcd_2p6b_8gpu.yaml`（κ 0.03），= 对应的冻结份加 `teacher: refresh`、`refresh_threshold`、
    `refresh_window: 5`、换 wandb 命名（`tests/test_opd_estimators.py` 检查）；改冻结份时要同步改。D 用各自的估计（见刷新锚一条）；
    κ 沿用 64 × 8、β = 0.05 的 GRPO + k2 run 上按 k1 定的值，没有在纯 OPD、每题 1 条上标定，top-k 散度的量级也没有标定，
    刷新发生在哪几步要和结果一起报告。
  - `opd.boost_cap`（用户 2026-12-18，有界外推老师；默认 null = LoopCD）：w 不变，只给老师加一个上界 c，
    对每个 token 保证 π_T(y) ≤ c·P⁽⁴⁾_a(y)（温度 1 下；c = 1.5 配 w = 0.5，是按概率外推 (1 + w)·P⁽⁴⁾ − w·P⁽¹⁾ 能给出的最大倍数）。
    LoopCD 的老师在某个位置本来就满足这个界时，该位置**逐位不变**；否则把超出的 token 压到正好 c·P⁽⁴⁾_a，其余 token 保持
    LoopCD 的相对比例（逐位置解截断水平，`rltt_per_loop.bounded_boost`，没有梯度）。长度 L 的回答每个阶段最多 c^L 倍。
    起因：只蒸馏 + 刷新锚的 run `m0w5gp3f` 在第 3、4 次刷新后塌到 1–2 个 token 的回答；LoopCD 的倍数 (P⁽⁴⁾/P⁽¹⁾)^w 没有上界，
    刷新把它连乘（每步采样 token 上 π_T/P⁽⁴⁾ − 1 的均值，冻结 run `tpw90n1q` 最大 2.7，三个刷新 run 到 1e4–1e5）。
    界加在**归一化之后**的倍数上：归一化前的倍数在初始模型上几何平均已是 1.24、95 分位 3.9，直接封顶会在大量位置减弱变尖
    （2026-12-18 的第一版就是这样，已改掉）。四种估计、三种老师都支持；`omega: 0` 和 `sharpen_only: true` 下拒绝，c 必须 > 1。
    设了之后老师不再是原文的 LoopCD，**与没设的 run（包括冻结锚 `tpw90n1q`）不能当同一老师比较**，κ 也没有在它上面标定过。
    默认值下 loss 逐位不变，dry-run 的 `opd` 段多一个 `boost_cap: null`。设了时依赖模型前向的 `extrap_boost_cap` /
    `opd_boost_cap`，**`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**；旧目录会被引擎拒绝（`engine_utils.require_model_keywords`），
    不会悄悄退回 LoopCD。两份配置（用户 2026-12-18，都是纯 OPD：没有奖励、没有 β（`kd_coef` 1），采样 token 估计（原为 k2，2026-12-18 改）；w = 0.5、上界 1.5，登记在 `MATCHED_GROUPS`，`tests/test_opd_bounded.py` 检查）：
    `opd_sampled_refresh_kl0025_cap15_loopcd_1p4b_8gpu.yaml` = 纯 OPD 配置 `opd_sampled_loopcd_1p4b_8gpu.yaml` 加 `teacher: refresh`、`refresh_threshold: 0.025`、`refresh_window: 5`、`boost_cap: 1.5`、换 wandb 命名；
    和 run `m0w5gp3f`（k2、β 0.05、没有上界）相比差 β 和上界两项，结果不同不能只归因于上界；
    `opd_sampled_online_cap15_loopcd_1p4b_8gpu.yaml` = `opd_sampled_loopcd_1p4b_8gpu.yaml` 加 `teacher: online`、`boost_cap: 1.5`、换 wandb 命名（在线老师每步学生就是锚，
    所以每个采样 token 的 A ≤ log 1.5；上界限制每步的幅度，不限制步数，在线老师仍然没有不动点）。改这两份的基准配置时要同步改它们。
    另有六份每题 1 条的配置（用户 2026-12-18：每种估计都按有界老师写一份；1.4B，不登记在 `MATCHED_GROUPS`）：
    `opd_<估计>_refresh_kl0025_cap15_n1_loopcd_1p4b_8gpu.yaml` = `opd_<估计>_refresh_kl0025_n1_loopcd_1p4b_8gpu.yaml` 只加 `boost_cap: 1.5`、换 wandb 命名；
    `opd_<估计>_online_cap15_n1_loopcd_1p4b_8gpu.yaml` = `opd_<估计>_n1_loopcd_1p4b_8gpu.yaml` 加 `teacher: online`、`boost_cap: 1.5`、换 wandb 命名
    （估计 = `sampled` / `topk32_rkl` / `full_rkl`；`tests/test_opd_bounded.py` 检查，同一种老师的三份只差估计）。改这些基准配置时要同步改它们。
    `topk` 下上界加在全词表的老师上，之后才取 top-32 并重新归一化，重新归一化后的倍数可以超过 1.5。没有 2.6B 副本。
    设了 `boost_cap` 时 dry-run 的 `reference_policy` 末尾多一句 `Bounded teacher (opd.boost_cap): no token above 1.5x ...`（不设时文字不变）。
    老师前向每个分块多几遍全词表的求和，耗时和显存没有在 GPU 上测过。测试：`tests/test_opd_bounded.py`。截至 2026-12-18 没有跑过训练。
  - `opd.student_loop`（用户 2026-12-12，LoopOPD / D-LoopOPD 基线，arXiv 2610.10623 算法 1 / 2）：默认 null（学生是最后一轮，
    loss 逐位不变；dry-run 的 `opd` 段多一个 `student_loop: null`）。设成 ℓ（论文 ℓ = 2）时学生改为第 ℓ 轮：
    - loss 是 KL(P⁽ℓ⁾_θ ‖ 老师) 的全词表反向 KL，在**第 ℓ 轮自己采样的** rollout 上算，`global-token-mean`（用户 2026-12-20；论文式 9 / 13 是逐回答平均 `seq-mean-token-mean`，之前用的是它）。
      `loopopd_1p4b_8gpu.yaml`：`teacher: frozen`、`omega: 0`，老师是冻结初始模型的第 4 轮。
      `d_loopopd_1p4b_8gpu.yaml`：`teacher: online`、`omega: 0`，老师是当前模型的第 4 轮（stop-gradient），只差这一个键
      和 wandb 命名（`tests/test_opd.py` 检查）；两份与 `opd_full_rkl_loopcd_1p4b_8gpu.yaml` 只差 `opd` 段和 wandb 命名。
    - 共享参数是**我们 1.4B 组的**（64 题 × 8、lr 1e-6、weight decay 0.1、16,384 token、100 步），不是论文 Table 7 的
      （2.6B、32 题 × 8、weight decay 0.01、31,744 token）；写实验记录时要注明这是在我们的设置下复现。
    - 2.6B 版（用户 2026-12-21）：`loopopd_2p6b_8gpu.yaml` / `d_loopopd_2p6b_8gpu.yaml` = 对应的 1.4B 份换成我们 2.6B 组的规模设置
      （48 层、每步 32 题 × 8、8,417 条训练集 `LOOPRL_TRAIN_FILE_2P6B`），并把 `loss_agg` 改回论文式 9 / 13 的 `seq-mean-token-mean`
      （先在每条回答内平均、再对回答平均）；其余共享参数仍是我们组的（weight decay 0.1、16,384 token 等，不是 Table 7 的 0.01、31,744）。
      它们是**唯一不用 `global-token-mean` 的纯 OPD 配置**（`tests/test_loss_agg.py` 的 `OPD_PAPER_SEQ_CONFIGS`）。登记在 `MATCHED_GROUPS` 的
      2.6B 组（键 `loopopd_2p6b` / `d_loopopd_2p6b`；loss 聚合与 1.4B 份不同，所以不参加跨规模的逐键比较），`tests/test_opd.py` 检查与 1.4B 份
      只差规模、批、训练集和 `loss_agg`，两份之间只差 `teacher`。冻结老师每卡持有约 10.6 GB 的不分片 float32 副本。改 1.4B 份时要同步改它们。
      截至 2026-12-21 没有跑过训练。
    - launcher 自动改 rollout（yaml 里看不到）：vLLM 引擎的 `hf_overrides.total_ut_steps` 设成 ℓ，原版 vLLM Ouro 模型
      就从第 ℓ 轮解码（权重不变）。`old_log_probs`、`actor/entropy` 是第 ℓ 轮的；`reasoning/*` 是第 ℓ 轮 rollout 的
      训练正确率和长度，**不能和其他方法（第 4 轮采样）的训练曲线直接比**，比较看 checkpoint 的 benchmark 评测。
    - 只支持 `estimator: full`、`teacher: frozen | online`、纯蒸馏（`rl_coef` 0、`kd_coef` 1）、`rollout.kv_layout: full`。
      依赖模型前向的 `opd_student_loop`（2026-12-12 加入），**`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**。
      本机没有 transformers ≥ 4.56，真实小模型上的测试（`tests/test_rltt_baseline_modeling.py`）和 GPU 端
      （vLLM 用 2 轮解码、worker）都只能在训练环境验证。
    - 默认值（`teacher: frozen`、`sharpen_only: false`）下 loss 逐位不变；dry-run 的 `opd` 段多出
      `refresh_threshold`、`refresh_ratio`（默认都是 null，只有 `teacher: refresh` 能设，且必须设其一）、
      `refresh_window`、`sharpen_only` 四个键。测试：`tests/test_opd_refresh.py`（规则、续训、
      锚目录、变尖老师公式、trainer 钩子）。权重同步与引擎重建只能在训练环境验证。
- 登记在 `MATCHED_GROUPS` 的 1.4B 组（合并论文的配置族另登记在 2.6B 组）；`_method_free_view` 把 `opd` 当作方法段。`opd` 与 `plc`、`extrap`
  不能同时打开，只用于 `trainer: rltt`。
- loss 聚合（用户 2026-12-20）：**所有纯 OPD 配置**（例外：2.6B 的 LoopOPD / D-LoopOPD 两份按论文用 `seq-mean-token-mean`，用户 2026-12-21）（`opd` 段打开、`rl_coef` 0，共 37 份：sampled、全词表、top-k、在线 / 刷新 /
  有界老师、每题 1 条、32 × 8、LoopOPD / D-LoopOPD / ELPO）用 `global-token-mean`（整步 Σ token loss / 回答 token 总数，每个 token
  权重相同；`tests/test_loss_agg.py::test_pure_opd_configs_use_the_global_token_mean` 扫描 `configs/` 检查，新加纯 OPD 配置也要用它）。
  GRPO + k2 配置（`rl_coef` 1）仍用 `seq-mean-token-mean`。之前：`opd_loopcd_1p4b_8gpu.yaml` 是 `drgrpo`（M 16384，token 权重
  相同，与 global 只差每步一个标量），其余纯 OPD 配置是 `seq-mean-token-mean`（全词表配置 2026-11-23 起按 LoopOPD 式 9 改的；
  再之前是 `drgrpo`）。2026-12-20 之前的纯 OPD run 是旧聚合方式，和之后的 run 比较时要注明；LoopOPD / D-LoopOPD 不再是论文式 9
  的归一化。`opd_sampled_loopcd_1p4b_8gpu.yaml` 与 `opd_loopcd_1p4b_8gpu.yaml` 原来只差聚合，现在只差 wandb 命名。
- **只在 verl 0.9.1 路径实现**，verl 0.6.1 下 dry-run 照常输出，真正启动时 launcher 拒绝。frozen 老师都是
  `actor_rollout_ref.model.path` 的冻结 float32 副本，断点续训不重新加载（online 老师没有副本）：
  - `sampled`：actor worker 加载一份 CPU offload 的老师引擎（与 PLC 锚定项同一段代码），在 `compute_log_prob`
    时输出 `teacher_log_probs`，driver 放进 batch。dry-run 的 `reference_policy` 以 `opd teacher:` 开头。
  - `full`：每个 actor rank 持有一份不分片的老师（约 5.6 GB / 卡）。每个训练 micro-batch 先跑老师的逐轮前向
    （`return_loop_hidden_states`），再把它第 1、4 轮的隐状态和 lm_head 传进学生的前向（`return_opd_kd`），
    逐块计算 KL 并做 checkpoint。dry-run 的 `reference_policy` 以 `opd teacher (full vocabulary)` 开头。
  - 每步耗时不能和 GRPO / RLTT 直接比较。
- 依赖模型前向的 `return_extrap_log_probs`（sampled）以及 `return_loop_hidden_states` / `return_opd_kd`（full；
  online 老师另需 `opd_online_teacher`），
  **`LOOPRL_MODEL_DIR` 要用 `prepare_model` 重建**。
- 老师熵指标（用户 2026-12-18）：`sampled` / `k2` 也记 `opd/teacher_entropy`（与 `full` / `topk` 同名同义）：老师引擎
  （冻结 / 刷新锚的引擎，或在线老师时 actor 自己的 `compute_log_prob`）把 `_chunk_extrap` 本来就算的全词表熵作为
  `teacher_entropy` 传进 batch，`opd_stats` 按回答 token 求均值（按 micro-batch 平均，与其他 `opd/*` 相同）。含 `boost_cap`、
  采样温度；不多跑前向、不进 loss，其他指标逐位不变。之前的 sampled / k2 run 没有这个指标。
- 测试：`tests/test_opd.py`（老师公式、sampled 的期望梯度等于反向 KL 的梯度、全词表 KL 的数值与梯度、loss、
  配置、launcher、verl 0.9 objective）；`tests/test_rltt_baseline_modeling.py` 在真实小模型上测全词表 KL
  （需要 transformers ≥ 4.56）。GPU 端（引擎前向、worker、driver）只能在训练环境验证。

## loss 聚合：按方法设置（`loss_agg` 段，用户 2026-11-14 指定）

- verl 0.6.1 的 `token-mean` 在每个 micro-batch 内按 token 平均再乘 `B/N`，动态 batch 下 token 权重取决于
  切分。`loss_agg` 段（`rltt_baseline/loss_agg.py`）改为每条回答一个只取决于它自己的除数 `d_i`，
  micro-batch 贡献 `(1/B)·Σ_i S_i/d_i`（每个 micro-batch 从自己的 `response_mask` 算 `d_i`），整步 loss 与切分无关：
  - **PLC（所有 PLC 配置）**：`mode: drgrpo`、`norm_len: 16384`（Dr. GRPO，`d_i = M`），整步
    `Σ token loss / (条数 · 16384)`。作用于 PLC loss 的每一项（最后一轮 GRPO、代理目标、k1、KD、锚定项、
    熵和 KL 项）。
  - **GRPO（两份 GRPO 配置）**：`mode: seq-mean-token-mean`（`d_i = L_i`，该回答自己的长度），每条回答先在
    自己的 token 上平均、再对 512 条回答平均，即原始 GRPO（DeepSeekMath）的 `1/G Σ_i 1/|o_i| Σ_t`（用户
    2026-11-14 指定；同日早先的 `group-token-mean` 已删除）。Dr. GRPO 指出它有长度偏差。由
    `grpo_workers.py` 的 `RowAggPPOActor` 实现（verl 0.6.1 `update_policy` 的副本，只换聚合；策略项是
    `plc.grpo_policy_loss`，与 verl vanilla 和 PLC 最后一轮同一个逐元素目标）。不直接用 verl 的
    `loss_agg_mode: seq-mean-token-mean`，因为 driver 的 `actor/entropy` 指标也用它，会让 GRPO 的熵指标和
    PLC / RLTT 的口径不同。
  - **RLTT**：不写 `loss_agg`，保留原作 micro-batch 内 token-mean（loss 在 `third_party` 里，不能改）。
    launcher 拒绝给不带 PLC 的 `trainer: rltt` 设别的模式。
  - **`global-token-mean`**（用户 2026-12-20；所有纯 OPD 配置用它，见 OPD 一节）：整步 loss = Σ 全部回答 token 的 loss / 这次更新的
    回答 token 总数 T（所有卡），每个 token 权重都是 1/T。`d_i = T / G`（G 是这次更新的条数），T 取 verl 0.9.1
    `FSDPEngine.forward_backward_batch` 在切 micro-batch 之前跨卡 all-reduce 的 `batch_num_tokens`（`loss_mask` = `response_mask`
    的和），由 `verl09_losses.looprl_loss` 传给 `objective`；缺这个字段就报错，不退回别的聚合。纯 OPD 的四种估计和
    GRPO + OPD 的两项都走同一个除数，同一个 token 上 GRPO : 散度仍是 rl_coef : kd_coef。只在 verl 0.9.1 路径实现
    （verl 0.6.1 的 PLC / GRPO / EP-GRPO worker 没有全局 token 数，launcher 在 dry-run 之后拒绝启动）；要求每步一次更新
    （`ppo_mini_batch_size` = `data.train_batch_size`，否则 dry-run 就拒绝），这时 T 就是整步的回答 token 数。
    `tests/test_loss_agg.py` 用 `objective` 和 `verl09_losses.microbatch_scale` 模拟 verl 的切分与跨卡平均，检查 loss 和
    梯度等于 Σ / T、与切分无关；真实的 `batch_num_tokens` 只能在训练环境验证（`loss/total` 应等于 Σ token loss / T）。
    改用它的 run 和 seq-mean-token-mean 的 run 多一个聚合差别，β 等系数没有在它上面调过，实验记录要写明。
- verl 的 `actor.loss_agg_mode` 保持 `token-mean`（driver 的 `actor/entropy` 指标用它），launcher 拒绝改它。
- 后果，写实验记录时要注明：三种方法的曲线差异里包含聚合方式的差异；`plc.lam=0` 不再等于 GRPO 配置
  （只差聚合）；2026-11-14 之前的 GRPO / PLC 结果是旧聚合方式；`actor/pg_loss`、`actor/total_loss`
  的量级变了（drgrpo 下约小 `平均长度/16384` 倍），`loss_agg/row_div_mean` 记录平均除数。
- wandb 的 `loss/total`、`loss/pg`、`loss/kd` 等（三种方法都有）是实际优化的目标函数：每卡把各 micro-batch
  的项乘 backward 前的缩放 `B/N` 求和，verl 再对卡取平均（`loss_agg.LossTracker`）。verl 的 `actor/pg_loss`
  是 micro-batch 平均，不等于实际 loss，比较时用 `loss/*`。比率为 1 时策略梯度项的数值只是加权 advantage
  和（GRPO 逐回答平均下恒约为 0），不反映训练进度。
- 新增一种 PLC 配置时照样写 `loss_agg` 段；`tests/test_loss_agg.py` 检查各配置的取值、切分无关性和
  dry-run 输出，`_method_free_view` 把 `loss_agg` 当作方法相关的段。

## vLLM token 预算：32768

- 每份配置写 `verl_overrides.actor_rollout_ref.rollout.max_num_batched_tokens: 32768`。
  verl 0.6.1 默认 8192，而原作脚本开着 chunked prefill、`max_model_len` = 2048 + 16384 = 18432；
  这时 verl 要求 `max_num_batched_tokens >= max_model_len`，否则 vLLM 初始化直接报错。
- launcher 的 `check_rollout_token_budget` 在 dry-run 阶段就拒绝不满足这一条的配置。
- 同一处还显式写出其余与训练有关的 rollout 参数：`top_p` 1.0、`top_k` -1、`do_sample` true、
  `ignore_eos` false、`max_num_seqs` 1024、`dtype` bfloat16。取值等于 verl 0.6.1 默认值，写出来是为了
  不依赖默认值；它们是共享键，测试锁定，改任何一个都要整组一起改。

## 官方前向的 early exit：关闭（`early_exit_threshold: null`）

- vLLM 采样始终用第 4 轮（最后一轮）。GRPO 的 log-prob（以及 RLTT 的 `old_log_probs`，它走 verl 父类的
  `compute_log_prob`）来自官方 `OuroForCausalLM.forward`，verl 调用时不传退出参数，于是回落到 config 的
  `early_exit_threshold`（Ouro 官方值 1.0）：逐 token 取累积退出概率第一次 >= 1.0 的那一轮。bf16 下
  累积和会提前舍入成 1.0，部分 token 的 log-prob 会来自更早的轮，和采样分布不一致。
- 因此每份配置都写 `verl_overrides.actor_rollout_ref.model.override_config.early_exit_threshold: null`。
  verl 0.6.1 在 `from_pretrained` 之前把它写进 HF config，官方前向就走"取最后一轮"分支。它只影响官方
  前向；RLTT / PLC 的逐轮前向和 vLLM 都不读它。这是共享键。launcher 的 `check_last_loop_logits`
  在 dry-run 阶段就拒绝没有这一项（或命令行把它改掉、或设了 `early_exit_step`）的运行；
  `tests/test_exit_threshold.py` 检查每份配置和这道检查。
- 2026-11-12 加入这一项之前的 GRPO 结果没有这一项，属于旧行为；RLTT / PLC 的 loss 不受影响（RLTT 的
  `actor/kl_loss` 和 `actor/entropy` 指标受影响）。

## KL：全部关闭

- 每份配置都写 `args.beta: 0.0`，并在 `verl_overrides.actor_rollout_ref.actor` 写 `use_kl_loss: false`、
  `kl_loss_coef: 0.0`。这是共享键，组内必须一致。
- 原作 RLTT 脚本没有注册参考模型 worker（只有 ActorRollout），它的 actor 在没有 `ref_log_prob` 时用
  `old_log_probs` 代替，所以 RLTT / PLC 即使开着 KL 也只是对旧策略算，接近 0。
- GRPO 脚本注册了参考模型；verl 0.6.1 只要注册了就会加载并每步前向一次，与 `use_kl_loss` 无关。
  launcher 在最终 verl 配置里 `use_kl_loss` 和 `use_kl_in_reward` 都为 false 时，从
  `role_worker_mapping` 里去掉 `Role.RefPolicy`，所以 KL 关闭时三种方法都不加载参考模型，
  每步耗时可以直接比较。结果记录在 `rltt_baseline_resolved.json` 的 `reference_policy` 字段。
- 要重新打开 KL，必须先解决 RLTT / PLC 没有参考模型的问题，否则三种方法的 KL 含义不同。
- 例外：PLC 的 `plc.init_kl_coef > 0` 是**方法组件**，不是这里的共享 KL。它只对前几轮生效，由 PLC 的
  actor worker 自己加载一份冻结、CPU offload 的初始模型（`actor_rollout_ref.model.path`，即
  `LOOPRL_MODEL_DIR`；断点续训时不重新加载，锚点不变），每步多做一次逐轮前向。dry-run 的
  `reference_policy` 这时以 `plc anchor` 开头；这类 run 的每步耗时不能和 GRPO / RLTT 直接比较，
  实验记录里要写明。

## 随机种子：全部锁定 42

- 训练配置 `args.seed: 42`（driver 的 `torch.manual_seed` / `set_seed`），并且
  `verl_overrides.data.seed: ${args.seed}`：verl 0.6.1 的 dataloader 打乱种子默认为空，不从 `args.seed`
  派生，必须显式写，否则数据顺序不受 seed 控制。改 seed 只改 `args.seed`，`data.seed` 跟着插值。
- vLLM 采样引擎的 seed 在 verl 0.6.1 里不可配置（`RolloutConfig` 没有 `seed` 字段，引擎固定用 0）；
  三种方法相同，但 temperature 1.0 下多卡批处理本身不保证逐位复现，不要指望两次训练 rollout 完全一致。
- 评估 / 诊断脚本默认 seed 也是 42：本仓库的 `rltt_baseline.diagnostics.rollouts` 与 `probe`
  （`--seed`，默认 42）；原作 `third_party/RLTT` 的评估脚本 `--seed` / `--base_seed` 默认本来就是 42，
  跑评估时不要传别的 seed，否则结果不能和同组比较。
- 新加任何带随机性的脚本，`--seed` 默认写 42。

## 配置文件看不出来、但会随 `trainer` 一起改变的东西

- `trainer: rltt`（RLTT 与 PLC）的 actor 用自定义前向：padded 输入、模型内分块算逐轮 log-prob；
  `trainer: grpo` 走 verl 标准 actor（remove-padding 路径）。数学等价，数值路径不同。KL 关闭时
  三者都没有参考模型（见上面"KL：全部关闭"）。
- exit gate 是否被训练由**模型目录**决定：`prepare_model` 默认写 `rltt_detach_exit_pdf: false`，
  原作 RLTT 用 `exit_pdf` 权重时梯度因此会流进 gate；GRPO 和 PLC 的 loss 都不经过 gate。
  三种方法共用 `LOOPRL_MODEL_DIR`，换模型目录相当于换了实验设置，要在实验记录里写明。
- 原作脚本会原地改模型目录：`rltt_train.py` 在 `rltt_logprob_chunk_size` 不一致时重写
  `config.json`，`grpo_train.py` 会改 `modeling_ouro.py`（launcher 拒绝官方目录以避免后者）。
  不要把 `LOOPRL_MODEL_DIR` 指向共享的官方模型目录。

## 硬件：8×H800 用 `--hardware h800`（用户 2026-12-11 要求支持）

- 配置按 180 GB B200 调；80 GB 的 H800 上用 `python -m rltt_baseline.launch --hardware h800`
  （`run_train.sh` 里设 `LOOPRL_HARDWARE=h800`）。profile 在 `rltt_baseline/hardware.py`，六项覆盖排在命令行覆盖之前：
  `rollout.free_cache_engine=true`、`model.override_config.rltt_logprob_checkpoint=true`、
  `ppo_max_token_len` / `log_prob_max_token_len` 18432、`vllm_gpu_memory_utilization` 0.85（用户 2026-12-18 从 0.7 改：
  H800 上尽量用满显存；没在 H800 上跑过，每卡持有不分片老师的 OPD `full` / `topk` 配置最紧；yaml 仍是 0.5，默认 profile 不变）、
  `actor.fsdp_config.param_offload=true`（用户 2026-12-21：actor 参数在 rollout 期间放 CPU，OPD `full` / `topk` 的不分片老师也随之只在
  `update_actor` 时上 GPU；否则 2.6B 老师 10.6 GB 常驻，估算 0.85 放不下。计算不变，每步多 CPU↔GPU 拷贝，耗时没测；优化器是 8-bit AdamW，
  状态小，不 offload）。
  它们不改训练目标：逐回答归一化的 loss（除原作 RLTT 外的所有方法）与切分无关；原作 RLTT
  （`rltt_baseline*.yaml`）的 micro-batch token-mean 会变，按 micro-batch 平均的诊断指标（`rltt/loop_*_entropy`、
  `opd/*`、`plc/*_per_loop`）也会变，dry-run 的 `hardware.notes` 按实际生效的 token 上限提示。
  `LOOPRL_HARDWARE` 可以写在 `env.local` 里。
- profile 是共享设置：同一对照组的 run 用同一个 profile；启动前按 `AGENTS.md` 规则 3 报告参数时，
  把 dry-run 的 `hardware` 段（profile、覆盖、GPU）一起报告。yaml 不改，`MATCHED_GROUPS` 不受影响。
- 环境：驱动 ≥ 580 用 `configs/b200.requirements.txt`（cu130，同一个栈）；更旧的驱动用
  `bash scripts/setup_env.sh <venv> cu129`（`configs/h800_cu129.requirements.txt`，同版本的 CUDA 12.9 构建）。
  两份依赖除 CUDA 构建外版本必须相同（`tests/test_hardware.py` 检查）。flash-attn 在第二步对已装 torch 编译。
- H800 与 B200 的 vLLM 注意力后端不同（FA3 / FlashInfer），跨机器的曲线不逐位可比，实验记录写明 GPU 型号。

## 只改实现的提速（用户 2026-12-11 要求，不改训练）

- 六项：driver 指标和审计汇总放后台线程、checkpoint 的 `huggingface/` 导出后台写、审计分片后台压缩、
  GRPO / OPD / extrap 训练前向不对用不到的轮求导（`per_loop_grad`）、冻结 / 刷新 OPD 老师只算 LoopCD
  log-prob、刷新锚时把 actor 分片直接拷进老师引擎。细节见 README“只改实现的提速”。
- 约束：这些改动不得改变 loss、梯度、采样、日志指标的数值、checkpoint 内容和续训；以后改这几处
  （`engine_utils.py`、`verl09_engine.py`、`verl09_audit.py`、`metrics.py`、`anchor.copy_engine_weights`）
  要保持这一点，`tests/test_speedups.py` 检查可在 CPU 上验证的部分。
- `per_loop_grad` 需要用 `prepare_model` 重建 `LOOPRL_MODEL_DIR`；旧目录能跑但没有这项提速。

## 其他

- 训练用 `bash scripts/run_train.sh <config> [overrides]`；它先跑 `--dry-run` 校验配置再启动。
  解析后的完整配置写到 `<output_dir>/rltt_baseline_config.yaml`，对比两次实验先 diff 这个文件。
- 单元测试只需 CPU：`pytest`。GPU 相关代码（verl / vLLM worker）只能在训练环境里验证。
- 代码风格：`ruff`，行宽 100；`third_party/` 不检查也不修改。
