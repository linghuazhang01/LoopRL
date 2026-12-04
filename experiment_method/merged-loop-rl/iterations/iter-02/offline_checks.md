# 离线检查 A、①、R：runbook 与事先写定的判据（2026-12-05）

> 来源：`../../discussion/m3-redesign/decisions.md` 第 #10 条与"开训前离线检查"表。K2（冻结-100 对 GRPO-100 的验证集比较）另按 `next_experiments.md` 第 1 步做，本页不含。
> 代码：`code/looprl_method/offline/`（CPU 测试 `tests/test_offline_checks.py`，22 项通过）。脚本只读模型、不训练，不属于 AGENTS.md 规则 3 的"训练启动"，但 seed 一律默认 42、不要传别的值。
> **判据在任何一次运行之前写定。** 写判据时看过的只有四个 run 的训练日志（`../../results.md`），没有看过任何验证集、benchmark 或本页检查的结果。运行之后不改判据；需要补充的内容只追加在文末"修改记录"里，注明日期和原因。

## 1. 三个检查回答什么

| 检查 | 问题 | 影响哪个 M3 选项 |
|---|---|---|
| A 第 1 轮漂移 | 训练后的模型第 1 轮相对初始模型移动了多少？D4（log π_T = l₄,b + w·sg[l₄,θ − l₁,θ]）的梯度 = 冻结老师（ω = 1.0、β = 0.025）+ 漂移项 βw·p⊙(δ − E_p δ)，δ = l₁,θ − l₁,b；漂移项太小，D4 就只是冻结老师换参数 | 选项 2（D4） |
| ① ω = 1.0 是否健康 | 初始模型在 LoopCD ω = 1.0 下解码是否明显变差（D4 在 w = 0.5 时等于冻结 ω = 1.0） | 选项 2 |
| R 排名换位 | 当前 LoopCD 的排名和初始老师的排名差多少、差在哪些 token 上（排名老师 q(v) = u_{k(v)}：初始老师排好序的概率按当前 LoopCD 的排名重新分配） | 选项 3（排名老师） |

选项 1（有界刷新）和选项 4（冻结锚作主方法、M3 改为稳定性分析）不由这三个检查决定。四选一由用户定。

## 2. 事先写定的判据

记号：下面的量都来自 `teacher_probe` 的 `summary.json`，按 token 汇总（先对所有位置求和再相除）；"噪声底"是伪 checkpoint `base@bf16`（初始权重在 bf16 autocast 下前向，相对 fp32 初始模型的量），代表只由数值精度产生的值；"CI"是对前缀做 bootstrap 的 95% 区间（2,000 次，seed 42）。"有质量的位置"指 `body` 桶（去掉每条回答最后 32 个 token）以及 `mid_entropy` + `high_entropy` 桶（学生熵 ≥ 0.05）。

### A：第 1 轮漂移

在 checkpoint 冻结-100、GRPO-100、刷新锚 `anchor_after_step_28`、`anchor_after_step_44` 上逐个判断：

- **该 checkpoint 有可检验的漂移**：同时满足
  1. `ratio_var_delta_to_var_fb` 的 CI 下界 ≥ 0.05；
  2. `grad_ratio_drift_to_static` ≥ 3 × 噪声底的同一个量；
  3. 在 `body` 桶和 `mid_entropy` 桶上，`ratio_var_delta_to_var_fb` 的点估计 ≥ 0.05，`grad_ratio_drift_to_static` ≥ 3 × 噪声底同一桶的值（桶上没有 CI，用点估计；排除只发生在回答结尾或近乎确定的位置）。
- **该 checkpoint 没有可检验的漂移**：`ratio_var_delta_to_var_fb` 的点估计 < 0.05，或 `grad_ratio_drift_to_static` < 3 × 噪声底。
- 其余：该 checkpoint 未决。

结论：
- **D4 值得训练**：冻结-100 有可检验的漂移，并且另外至少一个 checkpoint 也有。
- **D4 = 冻结老师换参数**：冻结-100 没有可检验的漂移。这时 D4 不单独训练；"冻结 ω = 1.0、β = 0.025"只作为我们一侧的一个超参候选（不改代码，`grpo_k2_loopcd_beta005_1p4b_8gpu.yaml` 加 `opd.omega=1.0 opd.kd_coef=0.025`，GRPO 一侧给对等预算）。
- 其余：未决，默认不训练 D4（更便宜），在汇报里写明。

为什么以冻结-100 为准：D4 的训练动态等于"冻结 ω = 1.0、β = 0.025 + 漂移"，现有 checkpoint 里冻结-100 最接近 D4 训练中会出现的模型；GRPO-100 和刷新锚用来看漂移是否可复现。

只报告、不设阈值：`slope_delta_on_g`（第 1 轮的变化是否跟着第 4 轮的变化走：共享参数下两者可能同向）、`grad_cosine_drift_static`、`by_correct`（对错回答分开）、`mean_kl_d4` 与 `mean_kl_matched_static`。

### ①：ω = 1.0 是否健康

在健康检查切片（训练集 seed 42 顺序里第 131–165 批，未见过）的前 512 题上，每题 4 条，评测协议 T = 0.6、top-p 0.95、16,384 token，初始模型，A = LoopCD ω = 0.5，B = LoopCD ω = 1.0，`compare_evals --rule check1`：

- **通过**（D4 可以用 w = 0.5）：准确率差（B − A）的 95% 配对 CI 下界 > −3 点，**并且**截断率差的点估计 ≤ +2 点，**并且**平均长度比 B/A 的点估计 ≤ 1.15。
- **不通过**：D4 这一族不做（Claude 的意见）；如果用户仍想要 D4，只能另议更小的 w，本页不预设。
- Codex 的限定照写：一次解码只作退化筛查，不能用来在训练方法之间做选择。
- 只报告：两种老师在固定前缀上的全词表熵（`teacher_probe` 的 `mean_teacher0_entropy` 是 ω = 0.5，`mean_teacher_omega0_entropy` 是 ω = 1.0），以及可选的 ω = 0（不加 LoopCD）一行。

用健康检查切片而不用验证切片（第 198–229 批）：①是筛查，不消耗留给 K2 和主比较的验证题。

### R：排名换位

- **排名老师值得一次训练**：至少 2 个 checkpoint 同时满足
  1. `mean_tv_rank_heavy` ≥ 0.01，且 ≥ 3 × 噪声底的同一个量；
  2. 换位不集中在回答结尾：`final` 桶贡献的 `tv_rank_heavy` 总量（`final.mean_tv_rank_heavy × final.positions`）不到全部的一半；
  3. 换位不集中在 EOS：`mean_eos_abs_shift / (2 × mean_tv_rank)` < 0.5（EOS 上移动的概率占全部移动量的比例）；
  4. fp32 复核：这 2 个 checkpoint 在同一批 64 条前缀上分别用 `--dtype fp32` 和 `--dtype bf16-autocast` 重跑，两者的 `mean_tv_rank_heavy` 相差不超过 20%（排除 bf16 近并列造成的名次抖动）。
- **放弃排名老师**：没有 2 个 checkpoint 满足条件 1；或者满足条件 1 的 checkpoint 都违反条件 2、3、4 中的某一条（只在尾部、近并列或 EOS）。
- 只报告：`mean_top1_swap`、`mean_tv_raw`（直接用当前 LoopCD 衡量的同一个差，作尺度参照）、`timing.rank_seconds_per_1k_positions`（按排名重新分配概率的开销，估实现成本）。

### 结果到选项

| A | ① | R | 还剩的 M3 选项（由用户选） |
|---|---|---|---|
| 值得训练 | 通过 | — | 选项 2 可行：D4（w = 0.5）+ 精确对照"冻结 ω = 1.0、β = 0.025"，两者同预算 |
| 换参数 / 未决 | — | — | 选项 2 退化为冻结锚的一个超参候选，不作为"移动老师" |
| — | 不通过 | — | 选项 2 不做 |
| — | — | 值得训练 | 选项 3 可行：要改模型前向（全词表排序），先实现、冒烟，再给一次训练 |
| — | — | 放弃 | 选项 3 不做 |

选项 1、4 始终保留。

## 3. 在训练机上怎么跑

前提：`main` 分支，训练环境（verl 0.9.1、vLLM、transformers），`LOOPRL_MODEL_DIR` 是 `prepare_model` 重建过的模型目录（模型前向要有 `return_loop_hidden_states`）。

```bash
cd <repo> && git checkout main && git pull --ff-only
export PYTHONPATH=$PWD/code:$PWD${PYTHONPATH:+:$PYTHONPATH}
OUT=<输出根目录>/offline_checks_20261205
```

### 3.0 找到 checkpoint（只读）

- 冻结-100（`tpw90n1q`）、GRPO-100（`cf9pywf1`）：`<run 输出>/.../global_step_100/actor/huggingface/`（配置 `save_contents` 含 `hf_model`；每 run 只留最近两步）。先 `ls` 确认里面有 `*.safetensors`；如果只有 config 和 tokenizer，用 verl 的 merger 转出来再用：
  `python -m verl.model_merger merge --backend fsdp --local_dir <run>/global_step_100/actor --target_dir $OUT/ckpt/<name>`
- 刷新锚（`nlmcfdh5`）：`<run 输出>/opd_refresh/anchor_after_step_28/`、`anchor_after_step_44/`（目录里有 `ANCHOR_COMPLETE.json` 才算写完；float32，约 5.7 GB）。其余锚（56、68、78、87）可以加进 A、R，作补充，不改判据。

### 3.1 验证题 manifest（E0c，`dev_manifest`）

```bash
python -m looprl_method.offline.dev_manifest \
  --resolved <tpw90n1q 输出>/rltt_baseline_resolved.json \
  --wandb-run tpw90n1q --wandb-run cf9pywf1 --wandb-run nlmcfdh5 --wandb-run kx15po3a \
  --test-questions <评测根目录>/base/data/questions.jsonl \
  --out $OUT/dev_manifest
```

- 用 verl 自己的 `create_rl_dataset` / `create_rl_sampler` 和这次 run 解析后的配置回放第一个 epoch 的顺序（每批 64 题，`drop_last`，一个 epoch 229 批），再用每个 run 的 wandb `prompt_length/mean` 逐步核对（差 > 0.001 就算不符）。`--wandb-run` 从 wandb API 读历史（`WANDB_API_KEY` 按 launcher 的规则从环境变量或 `env.local` 取）；训练机不能联网时，把本地 `runs/wandb/*_hist.json`（被 `.gitignore` 忽略，不在仓库里）拷过去，改用 `--wandb-history <id>=<路径>`。没有任何 wandb 核对时脚本以退出码 1 结束。
- `resolved.json` 里没有 `native_verl_config` 时改用 `--config configs/grpo_k2_loopcd_1p4b_8gpu.yaml opd.kd_coef=0.05`（数据段在各配置里相同）。
- **退出码不为 0（顺序核对失败）就停下**，把 `manifest.json` 发回，不做后面的步骤。
- 输出：`seen.jsonl`（第 1–100 批，只有 ID）、`health.jsonl`（131–165）、`c2extra.jsonl`（166–197）、`dev.jsonl`（198–229），和 `manifest.json`（顺序 hash、核对结果、每个切片排除了哪些题和原因：与已见题文本相同、与测试题完全相同或 8-gram 覆盖 ≥ 0.5）。manifest 定下后不再改（`next_experiments.md` 0.3）。

### 3.2 固定前缀（`sample`，A、R 共用）

```bash
python -m looprl_method.offline.sample --model $LOOPRL_MODEL_DIR \
  --slice $OUT/dev_manifest/health.jsonl --max-problems 256 --prompt train \
  --temperature 1.0 --top-p 1.0 --n 1 --save-token-ids --out $OUT/prefixes_base
```

初始模型按训练时的采样设置（训练 prompt 的 token ID、T = 1、top-p 1、16,384 token）对每题采一条。每条样本是独立的 n = 1 请求，种子由（题目 ID、样本号、42）派生。

### 3.3 检查 A 和 R（`teacher_probe`）

```bash
python -m looprl_method.offline.teacher_probe --model-dir $LOOPRL_MODEL_DIR \
  --prefixes $OUT/prefixes_base/samples.jsonl --noise-floor \
  --checkpoint frozen100=<tpw90n1q>/global_step_100/actor/huggingface \
  --checkpoint grpo100=<cf9pywf1>/global_step_100/actor/huggingface \
  --checkpoint anchor28=<nlmcfdh5>/opd_refresh/anchor_after_step_28 \
  --checkpoint anchor44=<nlmcfdh5>/opd_refresh/anchor_after_step_44 \
  --out $OUT/probe_bf16
```

- 初始模型始终 float32；checkpoint 默认在 bf16 autocast 下前向（和训练一样）。每个 checkpoint 写完就更新 `summary.json`，中断后已完成的不会丢。
- R 的 fp32 复核（只对按判据条件 1 入选的 checkpoint）：同一命令只留这些 `--checkpoint`、去掉 `--noise-floor`、加 `--max-prefixes 64`，分别用 `--dtype fp32`（输出 `$OUT/probe_fp32`）和 `--dtype bf16-autocast`（输出 `$OUT/probe_bf16_64`）各跑一次。`--max-prefixes` 用 seed 42 抽样，两次是同一批前缀。

### 3.4 检查 ①（`sample` + `compare_evals`）

```bash
for W in 0.5 1.0; do
  python -m looprl_method.offline.sample --model $LOOPRL_MODEL_DIR \
    --slice $OUT/dev_manifest/health.jsonl --max-problems 512 --prompt eval \
    --omega $W --n 4 --temperature 0.6 --top-p 0.95 --out $OUT/check1_w$W
done
python -m looprl_method.offline.compare_evals --a $OUT/check1_w0.5 --b $OUT/check1_w1.0 \
  --rule check1 --out $OUT/check1_w1.0_vs_w0.5.json
```

两个 ω 可以分到两张卡上同时跑（各设 `CUDA_VISIBLE_DEVICES`）。可选的 ω = 0 参照行：`--omega 0`，只报告。

### 3.5 估计用时

| 步骤 | 估计 GPU 小时 | 说明 |
|---|---|---|
| 3.1 manifest | 0（CPU） | 要能加载 tokenizer 和 verl |
| 3.2 前缀 | 约 0.5 | 256 条，最长 16k |
| 3.3 A + R | 约 1.5–2.5 | 4 个 checkpoint + 噪声底，每个两次全序列前向 + 全词表统计；fp32 复核另加约 0.5 |
| 3.4 ① | 约 2–4 | 2 × 2,048 条，LoopCD 默认 enforce_eager |
| 合计 | 约 4–7 | 比 m3-redesign 记录的 1–3 GPU 小时多，主要因为 ① 用 512 × 4 条 |

这些是估计，没有实测；第一步跑完后按 `timing` 修正。

## 4. 发回哪些文件

`$OUT/dev_manifest/manifest.json`、`$OUT/probe_bf16/summary.json`（复核时加 `probe_fp32/`、`probe_bf16_64/` 的 `summary.json`）、`$OUT/check1_w*/summary.json`、`$OUT/check1_w1.0_vs_w0.5.json`。逐题样本和 `per_prefix_*.jsonl` 留在训练机，按需取。审核组讨论时附 `runs/wandb/tables.txt`，不要让成员打开 `*_hist.json`（原始历史文件很大）。

## 5. 已知的局限

- 前缀来自初始模型，不是各 checkpoint 自己的 rollout：每个位置上的统计是精确的全词表期望，但位置的分布是初始策略的。D4 的梯度恒等式逐位置成立，不受影响；漂移和换位的大小在 checkpoint 自己的 rollout 上可能不同。
- A 用现有 checkpoint 估计 D4 训练中会出现的漂移；D4 自己的训练可能产生不同的漂移（`decisions.md` #6 中 Codex 的限定：共享参数可能让实际映射扩张）。A 的"换参数"结论只说明以现有训练为参照时漂移很小。
- `tv_rank` 衡量的是排名老师相对初始老师的移动，不是排名老师训练出来的效果。
- 刷新锚在第 98 步之后没有 checkpoint；`anchor_after_step_*` 是各阶段起点的权重。

## 修改记录

（运行前定稿；之后的改动只在这里追加。）
