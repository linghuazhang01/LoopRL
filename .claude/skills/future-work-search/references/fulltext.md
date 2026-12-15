# 全文规则：取全文与向用户要全文的细节

用于 `SKILL.md`“全文规则”。每次取全文尝试（成功或失败）同步记入 `<sd>/search_log.tsv` 或 `<sd>/fulltext_requests.tsv`。

## 取全文顺序：先本地，再网络，最后问用户

1. **本地优先（`research-wiki`、同项目其他台账、Zotero、Obsidian）：**
   - 先看 `<root>/research-wiki/txt/<key>.txt` 是否已存在且 ≥ 5000 字节（存在则直接复用）；
   - 运行 `python3 .claude/skills/literature-intake/scripts/lit_store.py check --project <root> --id <id> --title "<标题>"` 查项目内其他位置与 Obsidian Vault PDF；并查 Zotero（Zotero MCP 或本机 `~/Zotero/storage/` 下的现成 PDF）。若同标题论文已在 `research-wiki/` 用另一个 `key` 存过全文，直接改用已有 `key`，不存两份。
   - 注意：Obsidian 读书笔记只能提供线索，所有 `[<key>:Lstart-end]` 行号引用必须来自 `<root>/research-wiki/txt/<key>.txt`。
2. **arXiv 与公开正式版 PDF 下载及文本抽取：**
   - 无 arXiv ID 的论文先按规范定唯一主键：`ext-<venue><year>-<firstauthor>-<word>`（例如 `ext-iclr2026-chen-editing`，先搜 `papers.tsv` 确保同标题复用同一 key）。
   - 用 `curl` 拉取 arXiv PDF（`https://arxiv.org/pdf/<id>`）或通过 `WebSearch` 找到的公开正式版 PDF 直链（ACL Anthology、PMLR、CVF、NeurIPS/AAAI/IJCAI 论文集、作者主页/GitHub、Semantic Scholar `openAccessPdf`、OpenAlex `best_oa_location`）。**遇 CAPTCHA / 人机验证墙立即停下，不用盗版镜像、不绕过验证、不拿摘要页顶替。**
   - 校验文件以 `%PDF-` 开头后写入 `<root>/research-wiki/pdf/<key>.pdf`，并抽取两份文本：
     ```bash
     curl -sSLf -m 180 -o "<root>/research-wiki/pdf/<key>.pdf" "<PDF_URL>"
     head -c 5 "<root>/research-wiki/pdf/<key>.pdf" | grep -q "%PDF-"
     pdftotext "<root>/research-wiki/pdf/<key>.pdf" "<root>/research-wiki/txt/<key>.txt"
     pdftotext -layout "<root>/research-wiki/pdf/<key>.pdf" "<root>/research-wiki/txt/<key>.layout.txt"
     wc -c -l "<root>/research-wiki/txt/<key>.txt"
     ```
   - 抽出的 `<key>.txt` 若小于 5000 字节（扫描件、封面或截断下载），删除残缺 `.txt`（若本机装有 `deepxiv` CLI 且为 arXiv 论文，可尝试 `deepxiv paper <id> --raw > <root>/research-wiki/txt/<id>.txt` 并同样校验 ≥ 5000 字节；否则按失败转下一步）。
   - 抽取成功后，将总行数写入 `<sd>/papers.tsv` 的 `txt_lines` 列，`read_level` 置为 `unread-downloaded`。

## 都失败时：登记、分级与集中请求

1. **登记 `<sd>/fulltext_requests.tsv`**：列包含 `key	title	why	tried	link	status	requested	tier	blocks`（先查同项目其他 `search/*/fulltext_requests.tsv` 防重复索要）。
2. **分级：**
   - `blocking`：第 3 步核心精读论文、第 6 步某候选查新等它裁决、或 4.2 / I6 讨论成员提出的本 domain / 紧邻 domain 关键反例论文；
   - `deferred`（默认）：仅有标题或摘要的远端线索，直到有候选真正依赖时再升为 `blocking`。
3. **集中请求与回补：** 将新的 `blocking` 请求合并在一条消息里发给用户，请用户将 PDF 放入 `<root>/research-wiki/inbox/`。等待期间依赖该文的候选结论写“待定”，不阻塞其余候选推进。用户提供文件后用 `pdftotext` 转入 `research-wiki/txt/<key>.txt`、`status` 改为 `provided` 并读完全文补判；用户确认不可得时 `status` 记 `unavailable`，定稿文档凡出现该 `key` 的每一行保留 `[FULLTEXT-MISSING]`，依赖结论写“未核实”。
