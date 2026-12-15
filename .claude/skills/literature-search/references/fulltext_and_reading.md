# 全文获取、≥95% 覆盖率精读与笔记规范

用于 `SKILL.md` 的 Step 4 与 Step 5。核心原则：**本地缓存优先、合规拉取公开 PDF、统一 `pdftotext` 行号基准、未读满 95% 不标 `full`、所有实质结论带 `[<key>:Lstart-end]` 原文坐标**。

---

## 1. 取全文优先级与合规规范

按以下顺序获取全文并统一落入 `<wiki>/pdf/<key>.pdf` 与 `<wiki>/txt/<key>.txt`（`<wiki>` 为 `<root>/research-wiki` 或已有的 `<root>/research_wiki`）：

1. **本地缓存优先**：
   - 检查 `<wiki>/txt/<key>.txt` 是否已存在且 ≥ 5000 字节；
   - 运行 `python3 .claude/skills/literature-intake/scripts/lit_store.py check --project "<root>" --id "<key>" --title "<标题>"` 查找项目其他目录或 Obsidian Vault 中已有的 PDF；
   - 检查 Zotero（`zotero_get_item_metadata` / `zotero_get_item_fulltext` 或本机 `~/Zotero/storage/` 下的本地 PDF）；
   - 检查 `<wiki>/inbox/` 用户是否已放入对应 PDF。
   - *注意*：若同一篇论文此前已用另一个 `key` 存过 `txt/`，统一改用已有 `key`，避免一份论文两套行号。
2. **公开正式版 PDF 拉取与文本抽取**：
   - 优先使用 [`scripts/lit_search.py`](./../scripts/lit_search.py) 的 `fetch-pdf` 子命令批量串行处理：
     ```bash
     python3 .claude/skills/literature-search/scripts/lit_search.py fetch-pdf --sd "<sd>" --keys "<key1>,<key2>"
     ```
   - 脚本自动执行的校验步骤（若手动拉取也必须严格一致）：
     1. 从 `https://arxiv.org/pdf/<id>` 或 `papers.tsv` / OpenAlex / Semantic Scholar `openAccessPdf` / ACL Anthology / PMLR / CVF / NeurIPS 公开直链下载；
     2. **合规红线**：遇到 CAPTCHA / Cloudflare Turnstile / 人机验证墙或出版社付费墙时**立即停止**，严禁尝试绕过验证或访问盗版镜像；
     3. 校验文件头前 5 字节为 `%PDF-`（防止把 HTML 登录页/报错页存成 `.pdf`）；
     4. 运行 `pdftotext "<wiki>/pdf/<key>.pdf" "<wiki>/txt/<key>.txt"` 生成行号基准文本，并运行 `pdftotext -layout "<wiki>/pdf/<key>.pdf" "<wiki>/txt/<key>.layout.txt"` 生成保列对齐版文本（专供核对多列实验大表）；
     5. 校验 `<wiki>/txt/<key>.txt` 文件大小 ≥ 5000 字节（小于 5000 字节多为纯扫描图或残缺封面，视为抽取失败并清理残缺 `.txt`）；
     6. 统计总行数写入 `papers.tsv` 的 `txt_lines`，`read_level` 更新为 `unread-downloaded`。
3. **获取失败的分级登记（`<sd>/fulltext_requests.tsv`）**：
   - 列格式：`key	title	why	tried	link	status	requested	tier	blocks`
   - `tier=blocking`：核心代表作、定向检索必读目标论文、或支撑关键对比结论的必读文献；
   - `tier=deferred`：次要参考或周边线索；
   - 将所有 `status=waiting` 且 `tier=blocking` 的条目合并为一条简洁清单发给用户，请用户将 PDF 放入 `<wiki>/inbox/`；拿到全文前，在 `landscape.md` 提及该论文的每一行均须标注 `[FULLTEXT-MISSING]`。

---

## 2. 全文精读覆盖率硬标准（≥ 95%）

1. **分段通读全文**：
   - 按每次约 800 行分段阅读 `<wiki>/txt/<key>.txt`，必须完整覆盖：**Abstract、Introduction、Related Work、Method（含全部算法框与公式）、Experiments（主表、消融、分析；错位表格对照 `.layout.txt`）、Limitations、Conclusion 及 Appendix 附录**。
   - 仅 **References（参考文献列表）** 在定位到起止行号（`refs_lines`，如 `680-895`）后可跳读，但若 Appendix 位于 References 之后（如 `896-1180`），**必须继续读完 Appendix**！
2. **如实登记阅读覆盖率**：
   ```bash
   python3 .claude/skills/literature-search/scripts/lit_search.py mark-read \
     --sd "<sd>" --key "<key>" --lines-read "1-679,896-1180" --refs-lines "680-895"
   ```
   - 覆盖率计算公式：`coverage = (已读不重复行数 + 参考文献行数) / txt_lines`。
   - **只有 `coverage >= 0.95` 时脚本才会将 `read_level` 置为 `full`**；不足 0.95 仅记为 `partial`，必须补读漏掉的正文/附录段落后重跑 `mark-read`。
3. **并行子进程精读抽检（> 4 篇时）**：
   - 并行派发只读子进程精读已下载好的 `<wiki>/txt/<key>.txt`（每进程 1–2 篇）时，要求子进程在笔记首行写明 `<!-- READ key=<key> lines_read=... refs_lines=... -->`；
   - 主持人回收笔记后，**每篇必须用 `rg -n` 或分段读取实地抽查至少 2 处 `[<key>:Lstart-end]` 引文行号**，确认与 `txt/<key>.txt` 内容完全吻合后再调用 `mark-read` 入账。

---

## 3. 单篇精读笔记标准模板（`<sd>/notes/<key>.md`）

每篇 `read_level=full` 的论文均须在 `<sd>/notes/<key>.md` 留下结构化中文精读笔记（关键专业术语、数据集名、指标名、超参名保留英文，所有核心事实均带 `[<key>:Lstart-end]`）：

```markdown
<!-- READ key=<key> lines_read=<如 1-679,896-1180> refs_lines=<如 680-895> -->
# <论文标题> (`<key>`)

- **作者与机构**：<首作者 ... 末作者（通讯）及核心机构>
- **发表状态 / 日期**：<会议名称与年份（如 ICLR 2026 Main / arXiv 2026-03 v2）>
- **开源资产**：<GitHub / HuggingFace / 项目主页链接，原文无则写“原文未提供” + 行号>

## 1. 核心 Claim 与问题定位
- **解决什么具体子问题**：... `[<key>:Lxx-yy]`
- **核心切入点与主要贡献**：... `[<key>:Lxx-yy]`

## 2. 方法机制与技术细节
- **核心架构 / 目标函数 / 算法流程**：写明输入输出、关键数学形式与训练/推理开销 `[<key>:Lxx-yy]`
- **相比前序基线的实质机制差异**：... `[<key>:Lxx-yy]`

## 3. 实验设置与关键数字
- **模型底座与规模**：... `[<key>:Lxx-yy]`
- **数据集、对比 Baselines 与评测指标**：... `[<key>:Lxx-yy]`
- **主实验核心数字**（注明模型、数据集与版本）：... `[<key>:Lxx-yy]`
- **消融与分析实验关键发现**（含反常子群或代价轴，如延迟/显存开销）：... `[<key>:Lxx-yy]`

## 4. 批判性审视与方法边界
- **作者自述局限（【作者】）**：... `[<key>:Lxx-yy]`
- **精读识别的隐含前提 / 评测盲区 / 脆弱环节（【推断】）**：哪条结论依赖特定假设或缺乏某类对照 `[<key>:Lxx-yy]`
- **未完全解释的实验现象（【现象】，有则记）**：... `[<key>:Lxx-yy]`

## 5. 与本次检索主题的关联及延伸线索（Hooks）
- **在领域图谱中的位置**：（奠基基线 / 当前 SOTA / 竞争路线 / 评测基准）
- **待追查延伸线索（可选，供 `hooks.tsv` 使用）**：如共同引用的原始前提论文或与之结论冲突的可比工作
```
