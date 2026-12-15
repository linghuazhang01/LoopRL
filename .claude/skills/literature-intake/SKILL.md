---
name: literature-intake
description: 控制项目文献的保存位置。只要读到、引用或决定使用一篇新论文，就用本 skill 把它存进 Zotero、把总结写进 Obsidian、把 PDF 和笔记存进项目文件夹（默认 research-wiki/），并先在三处查重。用户说“存一下这篇”“入库”“收录”“加到 Zotero”“记到 Obsidian”“保存文献”，或在文献调研、读论文、deep-research、idea-discovery、auto-research、写 related work 的过程中读完了某篇论文时，都要使用，即使用户没有提到 skill 名字。只是搜索、看标题后放弃的论文不用入库；只想读懂一篇论文时先用 paper-reading-zh，读完再入库。
---

# 文献入库

一篇新文献存三处，各管一件事。三处都写完才算入库。

| 位置 | 存什么 | 默认路径 |
|---|---|---|
| Zotero | 条目和 PDF 附件，作为文献本身 | 与项目目录同名的 collection |
| Obsidian | 中文总结，供以后回看 | `Obsidian/Research/<项目名小写>/Papers/<arXiv ID>--<短标题>.md` |
| 项目文件夹 | wiki 笔记和 PDF，供项目内引用 | `research-wiki/papers/<slug>.md`、`research-wiki/pdf/<arXiv ID>.pdf` |

用户指定了别的位置时，按用户指定的来。项目文件夹优先用已有的 `research-wiki/` 或 `research_wiki/`。两者都不存在时先问用户，因为有些项目规定新增一级目录要先请示。

## 什么算新文献

入库：读过全文或正文段落的论文、结论里引用的论文、用户要求保存的论文。

不入库：检索时只看过标题或摘要就筛掉的候选。这类论文一次会有几百篇，全进 Zotero 后真正读过的论文反而难找。它们留在各自的检索台账里。

只读过摘要但结论引用了它，也要入库，并在总结里写明阅读程度。

## 流程

下面的 `lit_store.py` 指 `.claude/skills/literature-intake/scripts/lit_store.py`，在项目根目录运行。

### 1. 三处查重

```bash
python3 .claude/skills/literature-intake/scripts/lit_store.py check --id 2604.06374 --title "The Illusion of Superposition"
```

它在项目和 Obsidian 里全量搜索，返回全部命中，不要用 `head` 截断结果。论文可能已经在 `auto-research/`、`idea/`、`good_paper/`、`plan/sources/` 里，这时直接利用已有笔记写总结，不用重读。

再用 `zotero_search_items` 按标题查 Zotero。查到的那一处跳过写入，其余照常做，所以补全只缺一两处的论文时也走这个流程。

`unfilled_sections` 大于 0 表示 wiki 笔记只有空模板，要当作没读过，并在第 4 步补全。

### 2. 存进 Zotero

用 `zotero_get_collections` 找到项目 collection，没有就用 `zotero_create_collection` 新建，然后：

- arXiv 论文：`zotero_add_items_by_arxiv`，传 `collection_key` 和 `attach_pdf: true`
- 其他论文：`zotero_add_items_by_identifier`，传 DOI 或链接

不传 `collection_key` 的话，条目会落到库的根目录，和其他项目混在一起。

导入工具可能留下重复条目：它先用 Web API 建一条，再经本地 Zotero 存一条带 PDF 的，后者才是返回的 key。所以导入后要用 `zotero_search_items` 按标题再查一次。若出现同名的两条，用 `zotero_get_item_metadata` 确认哪条有附件，用 `zotero_move_items_to_collection` 确保它在项目 collection 里，再用 `zotero_delete_items` 把没有附件的那条移到回收站。

本地存的那一条还会进入 Zotero 桌面端当前选中的 collection，而不是 `collection_key`。所以导入后要查它实际在哪些 collection 里：

```bash
curl -s "http://127.0.0.1:23119/api/users/0/items/<item key>" | python3 -c "import json,sys; print(json.load(sys.stdin)['data']['collections'])"
```

用 `zotero_move_items_to_collection` 的 `add` 补上项目 collection，用 `remove` 移出其他 collection，这样不会污染用户别的分类。

导入时没带上 PDF 的条目，用 `zotero_find_and_attach_pdfs` 补。它可能新建一条带 PDF 的条目，并在结果里返回 `effective item`。这时旧条目就成了重复：把新 key 加进项目 collection，再把旧条目移到回收站。

`zotero_delete_items` 对只存在于本地、尚未同步的条目会返回 404，这不代表条目已删除。等 Zotero 同步后重试。如果一直删不掉，就在汇报里列出 key，请用户在 Zotero 里手动删除。

`zotero_get_collection_items` 和 `zotero_reconcile_collection_duplicates` 可能读不到刚写入的内容，Zotero 同步之前会显示 collection 为空或没有重复。核对时以 `zotero_search_items`、`zotero_get_item_metadata` 和上面的本地接口为准。

### 3. 存进项目文件夹

```bash
python3 .claude/skills/literature-intake/scripts/lit_store.py save --id 2604.06374 --thesis "一句话结论" --tags "latent-reasoning,interpretability"
```

非 arXiv 论文传 `--title --authors --year --venue --doi --pdf-url`。这个命令通过 `research_wiki.py` 建页，并更新索引和日志。不要手写页面或手改 `index.md`，它们是自动生成的。

不要对已有页面加 `--update`，它会用空模板覆盖已写好的内容。要改已有笔记就直接编辑。

### 4. 写总结

总结写两份。Obsidian 用下面的模板。wiki 笔记要把每个 `_TODO` 小节都填上。

空的 wiki 笔记看起来已经入库，实际上没有内容，以后搜索时容易被直接跳过。没读到的小节写“未读”，不要留 `_TODO`。

用 `write_note` 写 Obsidian，路径见开头的表格。短标题用英文连字符，比如 `2604.06374--Illusion-of-Superposition.md`，这样按 arXiv ID 能直接搜到。如果查重发现别的目录已有这篇的总结，就不新建，把已有路径写进 wiki 笔记。

```markdown
# <简称>：<标题>（<arXiv ID>）

<作者>，<机构>，<日期>，<venue>。阅读程度：<读了哪些部分，看没看图>。

## 核心 claim

## 方法

## 实验设置

## 关键数字

## 作者自述的局限

## 对本项目的含义（推断）
```

写总结时注意：

- 阅读程度要具体，比如“PDF 全文含图”“PDF 文本 §1–4，没看图”“只读摘要”“二手，来自 XX 论文”。用这条总结下结论时，要知道证据有多硬。
- 数字要注明模型、任务和 arXiv 版本。同一篇论文的不同版本，数字甚至结论都可能不同。2604.06374 的 v1 认为容量过大导致捷径，v2 改口说不能只用容量解释。
- `save` 自动填入的 Abstract 来自 arXiv API，可能和最新 PDF 不一致，venue 也可能还是 arXiv。以 PDF 首页为准，有出入时改 venue 并在笔记里说明。
- 作者的结果和自己的推断分开写，推断放在最后一节。

### 5. 核对并汇报

再跑一次第 1 步的 `check`，确认 wiki 笔记、PDF 和 Obsidian 总结都在，且 `unfilled_sections` 为 0。然后按论文报告：

| 论文 | Zotero | Obsidian | 项目文件夹 |
|---|---|---|---|
| 2604.06374 | 已存 | 已写 | 已存，PDF 已下载 |

## 某一处失败时

三处互相独立，一处失败不影响另外两处。把失败的那一处和原因写进汇报，不要写成已入库。Zotero 写入失败时常见原因是缺 `ZOTERO_API_KEY`，告诉用户即可。

`save` 的 PDF 下载失败时会保留笔记，并在 `warnings` 里说明。网络恢复后不加 `--update` 重跑一次 `save` 就会补上 PDF。

## 批量入库

一次入库多篇时，第 1 步逐篇查重。总结仍要逐篇写。需要用子 agent 代写时，把论文全文路径交给它，并让它标明阅读程度。

`zotero_add_items_by_arxiv` 虽然接受多个 ID，但批量调用时 arXiv 会返回 429 或超时：2026-11-02 一次传 8 个，失败 6 个。所以每次调用只传一个 ID，同一条消息里并行发多个调用即可，这样 38 篇全部成功。`save` 也要逐篇跑并留间隔；已经下载过的 PDF 先复制到 `research-wiki/pdf/`，可以少访问一次 arXiv。

全部导入后统一检查一次 collection 和附件，而不是逐篇检查。用 `zotero_get_recent` 看同名条目，用第 2 步的本地接口查 collection。

## 不改变的约定

- `auto-research/`、`idea/` 等 skill 的产出留在原目录。本 skill 只是把其中读过的论文另外入库。
- 不写 `paper_proposal/` 和 `experiment_records/`，这两个目录有各自的审核规则。
