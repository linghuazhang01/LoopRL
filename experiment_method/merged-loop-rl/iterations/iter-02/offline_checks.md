# 离线检查 A、①、R：runbook 与事先写定的判据（2026-12-05）

> 来源：`../../discussion/m3-redesign/decisions.md` 第 #10 条与"开训前离线检查"表。K2（冻结-100 对 GRPO-100 的验证集比较）另按 `next_experiments.md` 第 1 步做，本页不含。
> 代码：`code/looprl_method/offline/`，一键运行 `scripts/offline_checks.sh`（CPU 测试 `tests/test_offline_checks.py`）。判据由 `decide.py` 照本页第 2 节逐条执行。脚本只读模型、不训练，不属于 AGENTS.md 规则 3 的"训练启动"，但 seed 一律默认 42、不要传别的值。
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

## 3. 数据从哪里来（2026-12-05 盘点）

| 输入 | 来源 | 状态 |
|---|---|---|
| 初始模型 | `ByteDance/Ouro-1.4B-Thinking` @ 3aaa2224（公开），`rltt_baseline.fetch_model` 按训练方式重建 | 可下载 |
| 冻结-100（tpw90n1q 第 100 步） | HF `icemoon28/Ouro-1.4B-Thinking-GRPO-K2-beta005-step100` @ 81ea0442（私有，fp32，`provenance.json` 写明 run 和步数） | 可下载 |
| GRPO-100（cf9pywf1 第 100 步） | HF `icemoon28/Ouro-1.4B-Thinking-GRPO-loop4-seqmean-step100` @ 9790db9b（私有） | 可下载 |
| 训练数据 14,684 条 | HF `icemoon28/LoopRL-DeepMath-14684` @ 6e0be984（SHA256 与 AGENTS.md 规则 1 一致） | 可下载 |
| 测试题 1,637 条（9 个 benchmark，查重用） | HF `icemoon28/looprl-ouro-1p4b-eval-pass8` @ 9460f8de（SHA256 与冻结评测套件一致） | 可下载 |
| 四个 run 每步的 `prompt_length/mean` 与数据配置 | wandb，已存进仓库 `code/looprl_method/offline/prompt_length_history.json` | 在仓库里，远端不需要 wandb |
| 刷新锚（nlmcfdh5 `opd_refresh/anchor_after_step_*`）、刷新 / 在线锚的 checkpoint | 不在 HF，wandb 也没有模型 artifact；只在跑过它们的训练机上 | **拿不到**，有的话用 `ANCHOR_DIRS` 加进来 |

两个 checkpoint 的权重名（269 个张量）和初始模型完全一致（读 safetensors 头核对）。

训练顺序已在本地核对：四个 run 的每步平均 prompt 长度完全相同；它们训练用的是 seed 42 生成器的**第二个**排列（第一个排列一步也对不上，第二个 100/100 步完全一致），即 verl 在训练前把 sampler 迭代过一次。`dev_manifest` 不依赖 verl，按这个结论重放，并在每次运行时用仓库里的长度再核对一遍。本地用真实数据跑出的 manifest（远端应得到相同的值）：

| 项 | 值 |
|---|---|
| `order_sha256` | `342388894d175bec5f3990f83f19b92e04aebec1e937415c89203fabb74568b6` |
| wandb 核对 | tpw90n1q 100/100、cf9pywf1 100/100、nlmcfdh5 98/98、kx15po3a 98/98，最大差 0；四个 run 数据配置无差异 |
| seen（1–100） | 6,400 题，`ids_sha256` a810aaff… |
| health（131–165） | 2,240 题，排除 0，`ids_sha256` fcdcc6e7… |
| c2extra（166–197） | 2,047 题，排除 1（与已见题文本相同），`ids_sha256` 9d592adf… |
| dev（198–229） | 2,046 题，排除 2（与已见题文本相同），`ids_sha256` a4fbd9b9… |
| 与 9 个测试集重叠 | 0 题（完全相同或 8-gram 覆盖 ≥ 0.5） |

## 4. 在远端机器上怎么跑

前提：一台有 3 张以上空闲 GPU 的机器，训练环境（verl 0.9.1 环境里的 vLLM、transformers、torch），`main` 分支且含本页对应的 commit，`git submodule update --init`（检查 ① 的评测 prompt 和判分来自 `third_party/RLTT`），`env.local` 里有 `HF_TOKEN`（或 `huggingface-cli login`；私有仓库要用）。下载约 15 GB。

```bash
cd <repo> && git checkout main && git pull --ff-only && git submodule update --init
PYTHON=<训练环境的 python> bash scripts/offline_checks.sh <工作目录> 0,1,2
```

脚本依次做：

1. `fetch_inputs`：下载并核对上表的全部输入（固定 revision、SHA256、`provenance.json`），写 `inputs/inputs.json`。已有 `LOOPRL_MODEL_DIR` 时设好环境变量即可复用，不再重建初始模型。
2. `dev_manifest`（CPU）：重放训练顺序、核对 wandb 长度、写四个切片；**核对不通过时以退出码 1 停下**。
3. 三张卡并行：GPU0 先采固定前缀（health 前 256 题，初始模型，训练 prompt，T = 1、top-p 1、16,384 token，每题 1 条），再跑 `teacher_probe`（初始模型 fp32；冻结-100、GRPO-100、`ANCHOR_DIRS` 里的锚在 bf16 autocast 下；加噪声底 `base@bf16`）；GPU1、GPU2 分别跑检查 ① 的 ω = 0.5、1.0（health 前 512 题 × 4 条，T = 0.6、top-p 0.95）。所有样本按（题目 ID、样本号、42）派生种子，每条是独立的 n = 1 请求。
4. R 条件 1 有至少 2 个 checkpoint 入选时，自动在同一批 64 条前缀上做 fp32 与 bf16 复核（条件 4）。
5. `compare_evals --rule check1`，然后 `decide.py` 按第 2 节逐条判定，写 `decision.json`；把摘要文件收进 `report/` 并打包 `report.tar.gz`。

中途失败时修好原因、用同一条命令重跑：已完成的步骤跳过，未完成的输出目录改名为 `<目录>.incomplete.<时间>` 后重做。日志在 `<工作目录>/logs/`。

| 步骤 | 估计 GPU 小时 | 说明 |
|---|---|---|
| 下载 + manifest | 0 | 约 15 GB；manifest 在 CPU 上几十秒 |
| 前缀 | 约 0.5 | 256 条，最长 16k |
| A + R | 约 1–2 | 2 个 checkpoint + 噪声底（有锚时按个数增加）；fp32 复核另加约 0.5 |
| ① | 约 2–4（两张卡并行） | 2 × 2,048 条，LoopCD 默认 enforce_eager |
| 合计 | 约 4–7 | 估计，没有实测；以 `logs/steps.log` 的时间为准 |

## 5. 发回哪些文件

`<工作目录>/report.tar.gz`：`decision.json`（三个检查的逐条判定和"结果到选项"）、`manifest.json`、`inputs.json`、`probe_*.summary.json`、`check1_*.summary.json`、`check1_w1.0_vs_w0.5.json`、`prefixes_base.summary.json`、`steps.log`。逐题样本和 `per_prefix_*.jsonl` 留在远端，按需取。审核组讨论时附 `runs/wandb/tables.txt`，不要让成员打开 `*_hist.json`（原始历史文件很大）。

## 6. 已知的局限

- 前缀来自初始模型，不是各 checkpoint 自己的 rollout：每个位置上的统计是精确的全词表期望，但位置的分布是初始策略的。D4 的梯度恒等式逐位置成立，不受影响；漂移和换位的大小在 checkpoint 自己的 rollout 上可能不同。
- A 用现有 checkpoint 估计 D4 训练中会出现的漂移；D4 自己的训练可能产生不同的漂移（`decisions.md` #6 中 Codex 的限定：共享参数可能让实际映射扩张）。A 的"换参数"结论只说明以现有训练为参照时漂移很小。
- `tv_rank` 衡量的是排名老师相对初始老师的移动，不是排名老师训练出来的效果。
- 刷新锚在第 98 步之后没有 checkpoint；`anchor_after_step_*` 是各阶段起点的权重，而且不在 HF 上（第 3 节）。

## 修改记录

（运行前定稿；之后的改动只在这里追加。）

- 2026-12-05（仍在任何一次运行之前；判据和阈值不变）：
  1. 输入改为从 HF 下载（第 3 节）。可下载的 checkpoint 只有冻结-100 和 GRPO-100；刷新锚 28 / 44 不在 HF 上，远端机器有它们时用 `ANCHOR_DIRS` 加进来，否则 A、R 只在这两个 checkpoint 上判定。判据原文照旧："另外至少一个 checkpoint"（A）在只有两个时就是 GRPO-100，"至少 2 个 checkpoint"（R）就是这两个都要满足。
  2. 训练顺序的回放从"用 verl 的 sampler 迭代一次"改为"seed 42 生成器的第二个排列"：按原来的写法得到的是第一个排列，wandb 核对会失败；第二个排列与四个 run 的每步长度完全一致（第 3 节）。切片的批次范围不变。
  3. 判据改由 `decide.py` 机械执行（代码与第 2 节逐条对应，CPU 测试覆盖），检查 ① 用 `compare_evals --rule check1`。R 的条件 1 有 2 个以上 checkpoint 入选，但 fp32 复核还没跑时，`decide.py` 输出"等待复核"，不下结论。
