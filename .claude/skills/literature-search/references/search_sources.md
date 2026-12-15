# 多源检索、防幻觉核验与批量筛选细则

用于 `SKILL.md` 的 Step 2 与 Step 3。核心原则：**精准构建多角度检索式、先复用本地资产、结构化 API 与语义网页互补、所有非 API 直出条目必须经过防幻觉真实性核验**。

---

## 1. 本地四处优先查重与继承

联网拉取前依次检查以下四处，命中的相关论文直接并入 `<sd>/papers.tsv`（`sources` 记 `local` / `zotero` / `obsidian`）：

1. **同项目历史台账与缓存**：
   ```bash
   rg -i "<核心英文术语正则>" "<root>/search/" "<root>/research-wiki/" "<root>/research_wiki/"
   ```
   - 若其他 `<root>/search/*/` 台账中某篇已标 `read_level=full` 且 `<wiki>/txt/<key>.txt` 存在，直接复用其 `txt_lines`、`lines_read`、`refs_lines`、`coverage` 与精读笔记，无需重下重读。
2. **项目 Wiki 与 Obsidian Vault**：
   ```bash
   python3 .claude/skills/literature-intake/scripts/lit_store.py check --project "<root>" --title "<核心关键词>"
   ```
   - 若已配置 `obsidian-vault` MCP，可补充调用 `search_notes` 查用户过往阅读总结（注意：二手读书笔记仅作检索线索，后续若引用具体细节仍需对照 `<wiki>/txt/<key>.txt` 原文行号）。
3. **Zotero 文献库**：
   - 若已配置 `zotero` MCP，调用 `zotero_search_items` 或 `zotero_semantic_search` 搜索用户已有收藏，并检查本机 `~/Zotero/storage/` 是否已有现成 PDF。

---

## 2. arXiv 检索式构造规范

- **避免单一宽泛词或过窄词**：针对同一课题设计 **3–6 组互补 `AND` 查询**，分别覆盖：
  1. `任务/问题标准名 AND 核心机制同义词`
  2. `特定场景/约束词 AND 模型族名`
  3. `代表基准数据集/指标缩写 AND 方法关键词`
- **API 限流保护**：通过 `scripts/lit_search.py arxiv` 请求 `https://export.arxiv.org/api/query`，翻页间隔固定 ≥ 3 秒；单条 query 总命中若超 800–1000 篇，说明检索式过宽，必须收窄条件或限定 `--categories`（如 `cs.CL,cs.LG,cs.AI,cs.CV`）后再入账；若遇 arXiv API 临时限流（HTTP 429/503），自动切换 `lit_search.py openalex` 按关键词检索。

---

## 3. 十大顶会检索与录用核验

目标十大顶会：**ICML、ICLR、NeurIPS、ACL、NAACL、EMNLP、ICCV、CVPR、AAAI、IJCAI**。

1. **OpenAlex 批量拉取**：
   - 使用 `lit_search.py openalex --venues all --months <venue-months>` 检索近 `<venue-months>` 个月主会、Findings 与 Datasets & Benchmarks 论文（自动过滤掉 Workshop 短文）。
   - **主键归一规则**：若 OpenAlex 记录关联了 arXiv ID，统一用纯 arXiv ID（去版本号，如 `2502.01234`）作 `arxiv_id` 主键并在 `venue` 列填会议简称（如 `ICLR 2026`）；若无 arXiv 版本，自动生成规范主键 `ext-<会议简称小写><年份>-<一作姓氏小写>-<标题首实词小写>`（如 `ext-acl2026-wang-routing`），并在 `url` 列记录官方 PDF 或论文集页面。
2. **当年新放榜会议补盲与 `targeted` 顶会范文严核**：
   - OpenAlex 对刚放榜 1–2 个月内的会议可能尚未索引完毕，须用 `WebSearch`（限定 `openreview.net`、`aclanthology.org`、`proceedings.mlr.press`、`openaccess.thecvf.com`、`proceedings.neurips.cc`）补齐。
   - 若本次为 `targeted` 模式（如为 `llm-paper-writer` 找 CCF-A / 顶会正式录用范文），**必须逐篇核验其在官方会议论文集或 OpenReview 的状态为 Accepted Main Conference**，严禁把 Under Review / Withdrawn / 纯 arXiv 预印本标为已录用顶会文章。

---

## 4. 正反向引文追踪（Citation Chasing）

选 1–3 篇最贴题的种子论文（优先选子问题奠基作或最近高相关代表作，避开引用 > 300 的通用大模型基础报告）：

- **正向施引（Forward Citations）**：查谁在近 24 个月引用并改进/评测了该种子论文；
- **反向引文（Backward References）**：查种子论文的方法小节直接建立在哪 1–2 篇前序工作之上。
- 通过 `lit_search.py citations --paper-id ARXIV:<id> --direction both --months 24` 拉取（内部调用 Semantic Scholar Graph API，遇限流自动回退 OpenAlex `cites:` 过滤）。

---

## 5. `WebSearch` 语义补盲 + Codex 协同检索 + 防幻觉硬校验

### Codex 协同检索请求模板（写入 `<sd>/cosearch/request.md`）

```markdown
请开启联网搜索，协助做一次严谨的学术文献补漏检索（不要编造任何论文 ID 或标题）。

1. 检索主题：<核心问题与方法设定>
2. 应排除的无关方向：<排除边界>
3. 时间范围：<起始日期 YYYY-MM-DD> 至 <截止日期 YYYY-MM-DD>
4. 重点来源：arXiv 预印本、十大顶会（ICML, ICLR, NeurIPS, ACL, NAACL, EMNLP, ICCV, CVPR, AAAI, IJCAI）最新录用论文（含 OpenReview / ACL Anthology / PMLR / CVF 新放榜论文）及重要技术报告。
5. 本地已找到的部分论文 ID（请跳过这些，重点找漏网之鱼，最多返回 35 篇最相关的）：
   <已知 ID 列表>

请按以下 TSV 格式输出每一篇找到的论文（必须附上你核实过的真实 arXiv ID 或官方页面 URL）：
key_or_arxiv_id	date	venue	title	url	one_line_relevance
```

后台运行命令：
```bash
python3 .claude/skills/ask-codex/scripts/codex_exec.py start \
  --search --cwd "<root>" \
  --prompt-file "<sd>/cosearch/request.md" \
  --dir "<sd>/cosearch/codex" \
  --effort high
```

### 防幻觉硬校验（入账死线）

`WebSearch` 摘要与大模型联网检索偶有 ID 串号或标题拼凑。**入账前必须逐篇运行**：
```bash
python3 .claude/skills/literature-search/scripts/lit_search.py verify \
  --sd "<sd>" --arxiv-id "<id>" --expected-title "<标题>"
```
（非 arXiv 论文传 `--title "<标题>" --url "<官方链接>"` 由脚本查 OpenAlex 或核验官方会议页面标题）。
- 仅校验 `verified: true` 且标题重合度达标的论文会自动写入 `papers.tsv`；
- 校验失败的条目一律丢弃，绝不写入 `papers.tsv`；若 Codex 进程超时或未登录失败，在 `README.md` 如实注明“Codex 协同检索未启用/失败”，严禁伪造协同检索结果。

---

## 6. 大规模摘要并行筛选（候选 > 150 篇时）

1. 在 `<sd>/README.md` 写死统一的 `relevant / maybe / irrelevant` 判定规则。
2. 将 `screen=unscreened` 的论文按每批 30–50 篇导出到 `<sd>/screening/batch_NN.md`。
3. 并行启动只读子进程初筛：
   - **Claude Code**：使用 `Agent(model="sonnet")` 读取 `batch_NN.md` 与 `README.md` 标准，输出 `arxiv_id\tscreen\treason`；
   - **Antigravity**：使用 `invoke_subagent`（`TypeName: "research"`, `Model: "flash"`）或调用 `python3 .claude/skills/ask-antigravity/scripts/agy_exec.py start --model gemini-4-neon-high --cwd "<root>" --dir "<sd>/screening/worker_NN" --prompt-file ...`；
4. 主持人校验返回 TSV 行数与输入批次 ID 一一对应后存入 `<sd>/screening/result_NN.tsv` 并更新 `papers.tsv`，随后从 `relevant`、`maybe`、`irrelevant` 各随机抽查约 8 篇复核质量。
