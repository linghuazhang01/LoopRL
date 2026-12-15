# 轻量索引规范：`ideas_index.json`、视图渲染与内联引用

**所有状态、分数、排序、查新与裁决均以 `<sd>/ideas_index.json` 为唯一事实源**，`candidates.md`、`idea_log.md`、`ideas/README.md` 直接依据 `ideas_index.json` 同步生成。

## 1. 内联行号规范

正文与 `ideas_index.json` 统一用行内引用 **`[<key>:Lstart-end]`** 溯源，推荐在后面标明证据角色：
- `出发点`（局限/现象来源）
- `裂缝`（揭示反常或旧前提不稳）
- `来源结果`（外部设计有效或基线结果）
- `已有覆盖`（竞品做到哪）

示例：`[2502.17416:L412-435]（出发点）`。第 7 步终验逐条核对每个引用的 `key` 在 `papers.tsv` 是否为 `read_level=full`（覆盖率 ≥ 95%），且所引行号全部落在 `research-wiki/txt/<key>.txt` 的 `lines_read` 范围内。

## 2. `ideas_index.json` 格式

```json
{
  "schema_version": 3,
  "ideas": [
    {
      "idea_id": "IDEA-01",
      "title": "一句话标题",
      "one_liner": "核心机制与目标一句话",
      "route": "L|D|X|D-out|自由",
      "composition": "none|in_domain_AB|cross_problem_AB",
      "claim_type": "性能增益|竞争解释|实际等效|测量效度",
      "angle": "自由破题 / 透镜名 / +FW",
      "mechanism": "到底动了什么前提/组件/耦合接口、为什么能解",
      "proposer": "codex,claude",
      "evidence": [
        "[2502.17416:L412-435]（出发点）",
        "[2611.31939:L210-228]（裂缝）"
      ],
      "fit": "贴题 / 本域A+B耦合 / 跨问题迁移拼接 / 破主流惯例（仅备注不淘汰）",
      "probe": ["2607.20519"],
      "decision": "保留|合并|淘汰",
      "decision_reason": "粗筛或 4.2 对抗修补/淘汰简述",
      "rank": {"position": 1, "pool": "本题", "wins": 5, "comparisons": 6},
      "status": "未解决|部分解决|已解决|待定|淘汰",
      "done_before": "未找到|部分做过|已做过|同期竞争|待定",
      "novelty_score": 7,
      "novelty_report": "novelty/IDEA-01/NOVELTY_REPORT.md",
      "review_verdict": "4.2 R2 对抗优化通过",
      "feasibility": "代码官方 / 数据公开 / 约 20 A100h",
      "recommendation": "第 1 推荐：差异扎实且止损成本低",
      "doc": "ideas/IDEA-01-short-slug.md"
    }
  ]
}
```

## 3. 配对排序与三份视图生成规则（先判准入、再分池）

1. **`<sd>/pairs.tsv` 与 `rank`**：
   - `D-out` 归入 `外迁` 池单独配对排序，其余（`L / D / X / 自由`）在 `本题` 池配对排序，AB/BA 正反序均衡防位置偏置。只计未参与任一方提案且评判适用于双方定版的有效票（实质换机制后，改案者相关票与仅评过旧机制的票从双方战绩剔除，`comparisons` 记有效比较数，主持人参考票另注）。
   - 同池按有效票净胜率排（胜 1 分、平 0.5 分，单候选列首）：查新前同率或无有效票时，据适用于定版的 R2 理由择先（仍同按 `idea_id`）写入 `rank.position`；跨池送检在两池队首间按同一规则择先并在 `decision_reason` 追加送检顺位；仅第 6 步最终入选的同池同率者按实得 `novelty_score` 破平（仍同沿原序）并回写 `rank.position`。
2. **三份 Markdown 视图同步规则**：
   - **`idea_log.md`**：展示 `ideas_index.json` 里的全部候选（含 `decision` 为 `淘汰` / `合并` 的记录及原因）。
   - **`candidates.md`**：展示所有 `decision == "保留"` 的候选及工程预检状态。
   - **`ideas/README.md`（必须先过准入关口，再分主池与外迁池！）**：
     - **未过准入（统一归入下方“### 不进推荐 / 待定”表，绝不混入主推荐表或 `D-out` 推荐表）**：满足任一条件——`done_before == "已做过"`、`status in ("已解决", "淘汰", "待定")`、`novelty_score` 缺失、或 `novelty_score < novelty-min`（默认 `< 6`）。
     - **已过准入**：关键全文齐备、`novelty_score ≥ novelty-min` 且非已做过/已解决的保留候选，仅取第 6 步最终准入的至多 `top-k` 项按 `route != "D-out"`（主排序表）与 `route == "D-out"`（外迁推荐表）分别按 `rank.position` 排序输出；其余超额过线者保留查新分数，在 `candidates.md` 列为过线备选。
