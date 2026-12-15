# idea 验证模式（I1–I7）

用户给出具体 idea，想知道它有没有被做过、够不够新时用。不做第 4–5 步；“全文规则”、第 2 步检索顺序、第 3 步读法照旧，对象换成用户的 idea。边做边落盘；不建 `limitations.md`、`components.md`、`idea_log.md`、`candidates.md`。

除防止没读全文不下结论外，特别防三件事：
- **按摘要判撞车：** 疑似做过同一件事的论文必须全读完正文与附录，逐条 claim 对照。
- **只问“有没有做过”：** 没人做过不代表够新——按 `— novelty-min`（默认 6）卡增量门槛，无任何耦合设计的生硬堆叠或无适配改造的纯换数据集硬跑一律判不够；但有明确互补耦合机制的 `A + B` 或跨问题适配拼接 `A_源 + B_目标` 属于合格增量。
- **拿远隔 Domain 论文越界否定：** 严格遵守底线 5 的 Domain 邻近性铁律——只有本 domain 同设定（或换任务学名但算子/约束/终点逐项数学等价的同构工作）才能判“已做过 / 淘汰”，严禁拿远隔 domain 的经验论文压低新颖分或判撞车。

## I1. 定 idea、claim 与锚点

1. `— idea:` 是一段文字或文件，写多次就各自验证写文档，共享台账 `<sd>`。用户说“验证当前项目 idea”时在项目内（`paper_proposal/`、`idea/`、`plan/`、`proposal*`、`README.md`）查找，多个明显候选时询问用户。
2. 新建或复用 `<root>/search/<domain-slug>/`，**idea 原话照抄**进 `README.md`；拆写：问题、设定、方法思路、**主 claim 类型**、**贡献 claim C1…Cn**、可证伪预测；立 2–4 条硬锚点（满足全部为本 domain 可比设定，缺任一条为近邻设定），并写明紧邻 domain 与远隔 domain 边界。
3. 项目已有查新/笔记仅作线索，相关论文在 `papers.tsv` 为 `read_level=full`（覆盖率 ≥ 95%）方可作依据。

## I2. 检索

按第 2 步顺序（本地 `papers.tsv` / `research-wiki` / Zotero / Obsidian → arXiv → 十大顶会 → 正向施引 → 一次脱域纯数学机制检索 → `WebSearch` → Codex 协同检索 `codex_exec.py --search`），区别：
- arXiv 与顶会窗口默认 **24 个月**（`— venues: off` 时跳过顶会；`— cosearch: off` 跳过 Codex 协同检索）；
- 每条 claim 至少一组多角度 `AND` query；施引选核心奠基作与最接近工作（避开 >300 施引枢纽）；
- 所有候选核实真实存在后记入 `<sd>/papers.tsv`，筛选分三档：直接相关（本 domain / 数学同构） / 近邻（紧邻 domain） / 无关（含远隔 domain 外围背景）。

## I3. 全文阅读

直接相关与关键近邻的论文**全部**按全文规则下载 PDF 并用 `pdftotext` 转入 `research-wiki/txt/<key>.txt`，分段精读正文与附录（覆盖率 ≥ 95% 记 `read_level=full`，不占 `read` 上限）；缺公开全文立即记入 `fulltext_requests.tsv`（`blocking`）并向用户集中请求。笔记照第 3 步写，加一节 `## 和 idea 的关系` 逐条 claim 写做过/部分做过/没做及所属 Domain，附 `[<key>:Lstart-end]`。

## I4. 逐条对照与打分

可比设定指满足全部锚点的本 domain 工作（或逐项数学等价的换皮工作）；紧邻 domain 设定最多算“部分做过”；远隔 domain 只作背景参考，绝不计为已做过或扣分。“已做过”必须点名已读全文论文。每条 claim 判 `已做过 / 部分做过 / 未找到 / 同期竞争 / 待定`，整体按 `novelty-check`（报告存于 `<sd>/novelty/<idea-id>/NOVELTY_REPORT.md`）打 1–10 分并与 `— novelty-min`（默认 6）对照：
- **通过（≥ `novelty-min`，通常 ≥ 6）：** 剩余差异对应具体机制、互补耦合接口或跨问题适配障碍（附 `[key:L]`），能被单次可区分实验回答，并写出一句评审可核对的差异陈述；
- **不通过 / 淘汰（`< novelty-min` 或本 domain `已做过` / `ABANDON`）：** 说明被哪篇本 domain / 数学等价论文具体做掉，或为什么 delta 过薄；补充 1–3 条基于最接近工作局限的加强方向（标明未经验证）。

## I5. 写验证文档与入库

按 `references/idea-doc.md` 框架写 `ideas/IDEA-NN-<slug>.md`（第 2 节填“最接近的工作与逐条对照表”和开放问题证据 `[key:L]`，第 4 节严格守 `[ABSTRACT-ONLY]` / `[FULLTEXT-MISSING]` 行级铁律，第 5 节记审核讨论，第 6 节写下游 `idea-iteration` 实验接口与可行性）。由 I6 审定后按 `literature-intake` 完成入库与第 7 步确定性终验。

## I6. 审核组独立核查（最多 3 轮）

验证模式没有第 4.2 步讨论，因此保留此处共同审核避免单模型误判：启动 `agent-panel --mode review --cwd <root>` 存于 `<sd>/discussion/idea-review/`，**第 1 轮务必加 `--search --codex-effort max --claude-effort max`**。审核必查：
1. 网上是否有遗漏的**本 domain 可比设定（或数学同构）**撞车工作（给链接，主持人先读完全文再裁决；严禁拿远隔 domain 论文判撞车）；
2. 逐条对照是否忠于原文 `[<key>:L]`，是否混淆本 domain 可比设定与紧邻/远隔设定；
3. `novelty_score` 与过线/淘汰（`< novelty-min`）是否站得住；
4. 加强建议、claim 与锚点是否忠于原话。

流程按多轮对抗：第 1 轮独立攻击 → 第 2 轮交叉核对汇总编号问题 → 主持人读完新反例写 `defense.md`（接受/部分接受/反驳，不乱加新 claim）→ 若无未决 CRITICAL 且无未读反例可于第 1 或第 2 轮后结束（写明 `审核在第 N 轮后结束：<理由>`），否则第 3 轮给 `SATISFIED / PARTIAL / NOT_SATISFIED` 定案。结束后写回文档第 5 节，按 `literature-intake` 入库并完成第 7 步终验。

## I7. 汇报

写好 `ideas/README.md` 汇总表，在回复里向用户完整交待：每条 idea 是否做过、新颖性打分与差异陈述、逐条 claim 对照、加强建议（标未验证）、审核组轮数/实际模型/结论、检索覆盖与 Codex 协同检索统计、缺全文清单，以及通过者衔接 `idea-iteration` 的启动路径。
