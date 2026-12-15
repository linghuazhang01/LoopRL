---
name: arxiv-zh-html
description: >-
  将指定的 arXiv 论文（ID、URL 或本地 PDF）生成两份带图与公式排版的单文件中文 HTML：
  一份“全文逐节精译版（含附录）”和一份“详实深度精读导读版（含重绘中文图表+原图、附录拆解与批判性阅读）”，
  自动联动 Zotero 与 Obsidian 总结笔记并归档。当用户要求“翻译/精读 arXiv 论文”“转成带图中文 HTML”时使用。
---

# arXiv 论文双版本带图中文 HTML（全文精译 + 详实精读导读）

**核心原则**：仅供个人离线阅读，无版权限制（既可直接嵌入原论文高清图，也可用真实数据重绘中文图表）。所有事实与数字**严禁猜测**，必须 100% 溯源至原文文本/源码并标注原 PDF 页码 `〔原文 p.N〕`。默认产出 `full`（全文精译）与 `guide`（深度精读）两份自包含单文件 HTML（用户也可指定只出其一）。

## 流程

### 1. 准备输入：先查 Zotero / Obsidian，补齐全文与全部附录
1. **找原版 PDF 与源码（消除乱序与附录盲区）**：
   - 优先用 `zotero` MCP（`zotero_search_items` / `zotero_get_item_children`）及 `~/Desktop/Project/Notes/{Zotero,papers}/` 查找已有 PDF；未命中再下载 `https://arxiv.org/pdf/<id>.pdf`。
   - 用 `pdftotext` 提取带分页符（`\f`）的全本 `paper.txt`（第 1 页至**末页附录**，用于锚定 `〔原文 p.N〕`）。
   - **同步拉取 `e-print` 源码包**（`https://arxiv.org/e-print/<id>`）：读取全部 `.tex`（含附录文件）与原图。遇到 `.tex` 内联 TikZ 图，用 PyMuPDF `page.get_drawings()` + `page.get_text("blocks")` 自动求包围盒按 300 DPI 精准裁取（勿盲猜坐标）；遇到矢量 PDF 数据图，可直接提取 PDF 绘图坐标核验数值与图例。若 `pdftotext` 乱序且无源码，用 `read_file` 直接检视对应 PDF 渲染页。
2. **找（或补写）Obsidian 中文总结笔记（作为分析主线）**：
   - 优先用 `obsidian-vault` MCP（`search_notes` / `read_note`）在 `Obsidian/Research/**/Papers/` 查 `<id>` 或标题。
   - **已存在**：读取它作为精读版的观点主线（保留用户原有观点，后续仅在顶部补双链及更新阅读程度）。
   - **不存在**：通读正文与附录后，按 `literature-intake` 模板用 `write_note` 在 `Obsidian/Research/<项目名小写>/Papers/<id>--<短标题>.md`（无项目归属放 `quickresearch/Papers/`）新建总结笔记。

### 2. 全篇（含附录）扫盲与逐节大纲规划
动笔前先盘点**正文所有节 + 全部附录（Appendix A/B/C…）**，制定逐节大纲与配图映射：
- **附录全覆盖**：与正文某节强相关的附录（具体构造案例、关键超参、去污染细则、补充消融）**直接并入对应正文章节讲透**（标题标 `§2.2 + 附录 B.4 〔原文 p.4, p.28〕`）；其余独立附录归入精读版末尾 **“附录要点全览”**。若逐页核查全文无独立 Appendix，也在该节明确注明并归拢正文中的细粒度评测协议/超参清单。
- **图表分工**：复杂架构/定性图直接嵌原论文高清图；核心实验数据图写 `make_figures.py` 用真实表格数字重绘成高清中文图表。

### 3. 撰写双版本带图稿（排版与绘图防坑规范）

- **Markdown / 公式通用铁律**：
  - 正文开头**不写一级标题 `#`**（统一由 pandoc `--metadata title="..."` 生成大标题，防 `#TOC` 多套一层列表）；`## / ###` 标题内用纯文本/Unicode（如 `k=1`、`α=0.3`），不放 `$...$` 以免污染目录。
  - 公式用 `$...$` / `$$...$$`，**禁用 `\rm`、`\bf`、`\it` 等旧式 TeX 命令**（Pandoc `--mathml` 会报错退回裸源码），一律改为 `\mathrm{}`、`\mathbf{}`。
  - 图表注统一包在 `::: caption` 中（不用 `>` 引用块）；列数 ≥9 的宽表外包 `::: {.table-wrap .compact}` 防截断。
- **版本 A：全文精译版（`<id>.full.zh.md`）**
  - 按原文章节（含正文与核心附录）**逐段完整精翻**，严禁缩略；术语首现附英文，参考文献保留英文。
  - 完整重建所有表格并核对数字，对应位置嵌入**全部原论文高清图**并完整翻译图注（若发现原文图注与图内图例自相矛盾，在译注中如实指出）。
- **版本 B：详实深度精读导读版（`<id>.guide.zh.md`）**
  > **铁律：用自己的话把来龙去脉与工程细节彻底讲透（非逐句硬译，更严禁浓缩成干瘪大纲）**。最多摘引极短关键英文原句（≤15 词并标 `〔原文 p.N〕`）。
  - **开篇信息 + `::: summary`（蓝框「一句话概括」）**：标题、机构、arXiv/代码/权重链接，概括做法、涨跌分化与核心价值。
  - **逐节深度拆解（标题带 `(§X.Y, 附录 Z)〔原文 p.N〕`）**：
    - **通俗理解 & 为什么重要**：先用白话讲清设计动机、直觉与代价，再解释公式符号与指标具体算法（最好配一组手算走查）。
    - **具体实例落地**：拿正文或附录中的 1–2 个具体样本/数据流走一遍完整输入→处理→输出。
    - **中文重绘图 + 原图配合**：`matplotlib` 设 `font.sans-serif = ["Hiragino Sans GB", "PingFang HK", "Arial Unicode MS", "DejaVu Sans"]`（macOS 注册名为 `PingFang HK`），特殊符号/上标（如 `$\tau^3$`、`$\gamma$`）一律走 mathtext、用 `*` 替代生僻剑号 `†` 防 `□` 缺字；图注注明数据来源表，每张图下必写 **“怎么读这张图”**。
    - **穿插高亮框**：`::: finding`（绿框）提炼 **核心发现**（标页码/表号）；`::: warn`（橙框 **读者注意**）点明基线公平性、未披露方差、隐含偏置或原文勘误。
  - **固定收尾四节**：① **附录要点全览**；② **核心结论 / Findings 汇总表**（`# | 一句话结论 | 支撑定量证据 | 页码/图表`）；③ **批判性阅读与 follow-up**（声明为导读判断：脆弱假设、3 个具体可做的 follow-up、未核实内容）；④ **术语中英对照表**（`英文 | 中文 | 在本文具体语境中的含义`）。

### 4. 编译单文件 HTML、双复核与 Obsidian 归档
1. **编译自包含 HTML**（确保 Pandoc stderr **零 `[WARNING]`**，且输出中无残留裸 `$`）：
   ```bash
   for kind in full guide; do
     pandoc "<id>.${kind}.zh.md" -f markdown -t html5 -o "<id>.${kind}.zh.html" \
       --standalone --embed-resources --mathml --toc --toc-depth=3 \
       --metadata title="<论文标题>（${kind}）" -c ".claude/skills/arxiv-zh-html/style.css"
   done
   ```
2. **视觉与数字双复核**：
   - 逐张用 `read_file` 检视所有生成的 PNG（确保零 `□` 缺字、零文字裁切或图例重叠；注：勿用 WeasyPrint 输出判断 MathML 公式是否乱码，因其会重复打印 `<annotation>` 源码）。
   - 随机抽查 **8–10 个关键数字** 回查 `.tex` / `paper.txt` 确保完全一致。
3. **归档至 Obsidian**：
   - 存入 `~/Desktop/Project/Notes/papers/zh/<id>--<英文短标题>.{full,guide}.zh.html`；
   - 用 `obsidian-vault` MCP `patch_note` 在 Obsidian 总结笔记顶部补双链：
     `[[<id>--<英文短标题>.guide.zh.html|深度精读 HTML]] | [[<id>--<英文短标题>.full.zh.html|全文精译 HTML]]`（若原笔记标“未看图”，顺带更新首段阅读程度）。
