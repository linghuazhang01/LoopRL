# 14,684 训练集里答对 1/4、2/4 的 8,417 题（用户 2026-12-18）

`train.parquet` 是 14,684 条合并过滤训练集（`icemoon28/LoopRL-DeepMath-14684`，`data/train.parquet`，
SHA256 `353b572a…0b41`）的子集。筛选条件是初始模型答对次数 `passes` 为 1 或 2（每题采 4 条）。
答对次数取自同一仓库 commit `09bddcd` 的 `filter/sample14684.parquet`，这份文件与训练集逐行对齐。

| 项 | 值 |
|---|---|
| 条数 | 8,417（1/4：3,896；2/4：4,521） |
| SHA256 | `ba783e1d003a666941d25636cec4d71ba7bda73ad9afde8d8d4ed4692e417b51` |
| 行顺序 | 保持原训练集里的顺序；`manifest.json` 的 `train_14684_index` 列出每行在 14,684 里的行号 |
| 列和 schema | 与原 `train.parquet` 相同（`data_source`、`prompt`、`ability`、`reward_model`、`extra_info`），内容逐字不变 |
| 去掉的部分 | 3/4 的 6,267 题 |

生成脚本做了以下检查：先核对原文件的 SHA256；再确认 `sample14684.parquet` 的 `train_14684_index` 是 0..14683，
且它的 gold 与训练集的 `reward_model.ground_truth` 逐行相等；最后把写出的文件读回来，确认条数和 schema 一致。

## 组成

- 来源批次：rest45k 6,841 题，12k 1,576 题。两批的判分器不同，`passes` 不完全可比（见
  `data/deepmath14684_filter_analysis_2026-12-18.md`）。
- 答案类型：`other` 6,132，`integer` 2,281，`zero_one` 4。其中 353 题是真假题（都来自 rest45k 批）。
- 回答长：在 rest45k 的 6,841 题里，每题平均长度的中位数是 10,506 token；3,143 题至少有一条采样到达
  16,384 上限（截断一律判错）。所以这里的 1/4、2/4 有一部分是被截断拉低的，不全是难题。
  12k 批的题没有长度数据。

## 用途：2.6B 的训练集（用户 2026-12-18）

`AGENTS.md` 规则 1 规定 2.6B 的训练用这份文件，1.4B 仍用 14,684 条。所有 2.6B 配置（`model.num_hidden_layers: 48`）
的 `args.train_file` 都读环境变量 `LOOPRL_TRAIN_FILE_2P6B`：

```bash
export LOOPRL_TRAIN_FILE_2P6B=$PWD/data/deepmath14684_passes1to2_8417/train.parquet
```

launcher 按层数检查文件：48 层要求这份的 SHA256 和 8,417 行（`rltt_baseline/config.py` 的
`REQUIRED_TRAIN_SHA256_2P6B`、`REQUIRED_TRAIN_ROWS_2P6B`），其余要求 14,684 条那份，拿错文件就拒绝启动。
2.6B 每步 32 题，100 步用 3,200 题，约 0.38 遍；每题 1 条的 2.6B 配置每步 256 题，100 步约 3.0 遍。
