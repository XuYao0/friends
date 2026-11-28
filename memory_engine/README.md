# Friends + MELD 长期对话记忆

Python 3.12+ 标准库实现。可以直接从 `friends/` 导入 `memory_engine`。下例打开已有记忆目录，为一条 MELD 台词取历史。首次使用空目录时，检索结果为空。

```python
from memory_engine import MemoryStore, get_local_context, load_meld_targets, retrieve

db = "/home/xuyao/gp/experiment/MELD_Friends_DB/meld_friends.sqlite3"
store = MemoryStore("memories")
target = load_meld_targets(db, splits="test")[0]
history = get_local_context(db, target, mode="meld_dialog", window=12)
result = retrieve(store, {"people": ["Ross", "Rachel"], "keywords": ["on a break"]},
                  target_order=target.target_order, current_scene_pk=target.scene_pk,
                  target_season=target.season)
```

## 建立记忆

- `load_scenes(db, seasons=[3], episodes=[16], skip_empty=True)` 按剧本顺序读取场景。起止位置采用全剧唯一的剧本发言主键。无发言场景的起止位置为 `None`。合并双集按剧本文件读取，筛选任一集都会返回该文件。
- 将场景标识、季集、文件编号、首末场景的主键与集内编号、首末发言位置和 `present` 传给 `parse_fast_markdown(model_text, metadata)`。单场景的首末场景相同；合并场景以最后一条发言为可见边界。程序提供的在场人物优先于模型填写的名字。摘要写 2–4 句英文并交代结果，情绪与关系写 1–3 条。提示词要求 3–8 个简短英文检索词，优先选事件、关系变化、秘密、计划和情绪。解析器支持带引号的逗号短语，按首次出现去重。场外提及人物为空时留白，解析器会过滤占位词。
- `store.save_fast_record(record)` 写入 `fast/S03/S03E16_sc04.md` 和 `fast_index.json`。模型返回 `SKIP` 时只存索引，保留坐标和在场人物。`store.save_character_card(card)` 写入如 `slow/S01_end/Ross.md` 的角色卡和 `slow_index.json`。再次打开同一路径即可加载。省略路径的 `MemoryStore()` 仅使用内存。

## 检索与对照实验

人物按名字或别名匹配角色卡。每人只取目标季之前最新的版本，第 1 季没有可见角色卡。`always_include_people` 可额外注入指定人物的卡片。只查人物时，场景结果为空。

单独调用 `retrieve()` 默认使用 3 个 BM25 槽和 1 个最近进展槽。Stage B 识别默认使用 5+2。BM25 的词频、文档频率、平均字段长度和新近程度均取自可见场景。关键词须连续匹配同一字段项，关键词栏、摘要和情绪条目的权重依次为 3、1、1；默认优先排列同时命中关键词和人物的场景，人物加分权重为 2.5。总分按时间远近乘以 1 至 1.6。最近进展槽优先选覆盖最多查询人物的场景，再优先考虑已解决或仍在进行的事件，最后按时间选最新。

默认至少要有一个可见场景命中事件关键词，才补最近进展，以满足“100 个 Ross 场景、事件零命中时返回 0 条”的验收条件。`require_keyword_hit_for_update=False` 可让最近进展槽在 BM25 零命中时独立工作。`enable_recency_slot=False` 将全部槽位用于 BM25。

- Step 5 用 `result.ablate_fast_records()` 逐次取得被移除的场景 ID 和剩余命中，维持原顺序，不补位。
- Step 6 用 `overlay = store.with_replaced_fast_record(record_id, replacement)` 替换同 ID 记录，随后对 `overlay` 调用同一个 `retrieve`。可用 `dataclasses.replace(record, skipped=True)` 切换跳过状态。内存副本与原目录隔离。

## 上下文与标签

数据库以 SQLite 只读模式打开。三种模式都按原剧本字符位置截断，同一发言的目标前缀占一个窗口位置。`meld_dialog` 读取同一划分及对话中、在 MELD 和剧本两个顺序上都在目标之前的已对齐片段。`same_scene` 取本场景先前对白，`script_window` 按全剧顺序向前取，可跨场景和集。未对齐目标无法定位上下文。模型输入使用 `target.actor_input()` 和历史；评分时取 `target.evaluation_only["gold_emotion"]`。

```bash
/home/xuyao/gp/experiment/.venv/bin/python -W error -m unittest discover -s /home/xuyao/gp/friends/memory_engine/tests -v
```

## 六名主角的匿名副本

在 `friends/` 目录运行。第一条命令逐文件校验只读备份，从备份生成数据库和记忆库，校验通过后发布到各自的匿名路径。第二条命令使用匿名数据库生成配套划分。

```bash
../experiment/.venv/bin/python -m memory_engine.cli anonymize
../experiment/.venv/bin/python -m memory_engine.cli build-split --db-path ../experiment/MELD_Friends_DB_anon/meld_friends_anon.sqlite3 --name scheme_a_v1_anon
```

`anonymize --product backup` 可单独创建或复核备份。指定 `--product db` 或 `--product memory` 可单独生成尚未创建的副本。每次都会核对原件和备份的 SHA-256。原始模型调用记录随记忆库完整备份，匿名记忆目录只包含检索所用的 Markdown 和索引。

## Scheme A 冻结划分

在 `friends/` 下用以下命令重建划分，并用离线 Mock 检查验证集的前 8 条台词。已有冻结文件可以直接传给 `recognize`。

```bash
cd /home/xuyao/gp/friends
PY=/home/xuyao/gp/experiment/.venv/bin/python
MANIFEST=../experiment/MELD_Friends_splits/scheme_a_v1.json
"$PY" -m memory_engine.cli build-split
"$PY" -m memory_engine.cli recognize --split-manifest "$MANIFEST" --split-subset dev_all \
  --limit 8 --store-dir memory_engine/run/memory --output-dir memory_engine/run/scheme-a-dev
```

`build-split` 按季将已对齐的整集依集号分给 train、dev、test。默认名称为 `scheme_a_v1`，种子为 42。`--db-path`、`--exp014-dir`、`--deepseek-tsv` 和 `--output-dir` 可覆盖路径。省略 TSV 参数时，CLI 在 014 目录下查找 `analysis/historical_deepseek_vs_014.tsv`。该文件缺失时，DeepSeek 入选数为 0，清单的 `inputs.deepseek` 为 `null`。要保存另一种子生成的划分，可用 `--name` 另存。

`--split-subset` 从清单取固定样本，随后按 `--seasons`、`--episodes` 过滤，最后按剧本顺序取 `--limit` 条。截取前缀后正负比例可能变化。此模式要求 `--subset all`。使用清单时须省略原始 MELD 筛选项 `--splits`。只传 `--split-manifest` 可为常规识别附加历史分层。Stage B 校验数据库 SHA-256，若同目录有配套 JSONL，还会校验其哈希和成员列表。预测行新增 `history_tier`，汇总新增 `both_positive` 指标；模型消息仍只包含原有识别输入。

Python 接口可直接读取清单。要保留剧本顺序，使用清单中的列表；要按 ID 查成员或分层，使用两个辅助函数。

```python
from memory_engine import get_sample_tiers, get_subset_sample_ids, load_split_manifest

path = "../experiment/MELD_Friends_splits/scheme_a_v1.json"
manifest = load_split_manifest(path)
ordered_ids = manifest["subsets"]["train_balanced_1to1"]
train_ids = get_subset_sample_ids(manifest, "train_balanced_1to1")
tiers = get_sample_tiers(path)  # 也接受样本 JSONL 路径
```

各子集的样本数、七类情绪分布和审计字段见[冻结划分说明](../../experiment/MELD_Friends_splits/README.md)。

## 两阶段运行

在 `/home/xuyao/gp/friends` 下执行。各子命令均可加 `--help` 查看参数。实时命令默认使用离线 Mock。下面的演示命令读取真实数据库，在包内临时目录构建第 1 季第 1 集的场景记忆和角色卡，再识别第 2 季第 1 集的 4 句台词。它会验证输出文件并清理临时目录。若要查看输出，加 `--output-dir memory_engine/demo-output`。

```bash
cd /home/xuyao/gp/friends
/home/xuyao/gp/experiment/.venv/bin/python -m memory_engine.cli demo
```

以下命令演示独立运行三个步骤。前两步共用记忆目录，识别步骤只读该目录，可以用同一批记忆重复评测不同的识别设置。

```bash
PY=/home/xuyao/gp/experiment/.venv/bin/python
"$PY" -m memory_engine.cli build-fast --seasons 1 --store-dir memory_engine/run/memory
"$PY" -m memory_engine.cli build-slow --seasons 1 --store-dir memory_engine/run/memory
"$PY" -m memory_engine.cli recognize --seasons 2 --splits test \
  --store-dir memory_engine/run/memory --output-dir memory_engine/run/test
```

**Stage A 场景与角色卡。** `build-fast` 默认为 4 个并发请求，每个请求只包含一个场景的对白。在当前数据库中，227 个剧本文件共有 4,501 个场景，3,815 个场景有对白。全库的季、集、场景编号组合唯一。单场景 ID 形如 `S03E16_sc04`，合并双集沿用源文件首集编号。如果其他数据库中有多个文件共用同一季集，ID 会加入文件编号，例如 `S01E01_f2_sc01`。`--max-keywords` 默认 8，可提高或降低。续跑时，已成功写入的摘要和模型返回的 `SKIP` 都会跳过，出错的场景会重试。`--overwrite` 会重新生成所选记录。

`build-slow` 按季递增处理，将人物上一张可见卡和当季包含此人的场景摘要按剧本顺序交给模型。默认更新六位主角，可用 `--characters Ross Rachel` 指定角色，用 `--min-extra-character-scenes 3` 加入当季至少在三个有效场景中出场或被提及的人物。缺少所选范围内的场景记录时，当季列入 `incomplete_seasons`。模型返回的 `SKIP` 算作该场景已处理。整季实验省略 `--episodes`；指定集数时，角色卡只概括选中的集。演示或其他小样本实验应使用独立的记忆目录。

场景与角色卡的每次生成尝试分别记入 `stage_a_fast_trace.jsonl` 和 `stage_a_slow_trace.jsonl`，包含请求模型、API 实际返回模型、耗时、用量、错误及完整的原始响应对象 `raw`。Markdown 解析失败同样保留原始响应。一次调用内有 HTTP 重试时，先前收到的响应保存在 `prior_http_responses`。构建汇总的 `written` 只计入有效记忆，`skipped_by_model` 单列新生成的跳过记录。

**Stage B 识别。** 默认向模型提供整个 MELD 对话中严格早于目标的已对齐对白，并在系统提示中附带与 `001` 一致的 7 类情绪显式定义（`EMOTION_CRITERIA`；历史实验 `017` / `018` 运行于补入定义之前，复盘对比时见对应实验 README）。可以用 `--local-window 12` 截短，用 `--context-mode same_scene` 读取同场先前对白。使用 `--context-mode script_window` 时须明确给出窗口大小。对话足够时，模型一次调用直接输出含 `emotion`、`reason` 的 JSON。首轮不暴露季集。调用 `search_memory` 后，工具输出以 `Current position: S03E16` 这样的当前季集开头。场景标题标出相对距离，例如 `[BM25 #1 | 2 episodes earlier]`，角色卡标明截止季，例如 `[Character Card | end of S02, previous season]`。零命中时仍显示当前季集。解析失败可按 `--max-parse-retries` 请求纠正，仍失败的样本计入错误。

| 识别参数 | 默认值与含义 |
| --- | --- |
| `--bm25-slots`、`--recency-slots` | 5 个关键词检索位和 2 个最近进展位 |
| `--require-keyword-hit-for-update` | 默认关闭。给出关键词但零命中时，仍能取查询人物的最近进展 |
| `--no-enable-recency-slot` | 关闭最近进展，把总槽数用于 BM25 |
| `--recency-weight` | 0.6，控制时间乘数的最大增幅 |
| `--people-weight` | 2.5，控制人物匹配加分 |
| `--people-coverage-weight` | 0.75。按命中人物在可见历史中的稀有度计算覆盖率，再将 BM25 候选分数乘以 `1 + 权重 × 覆盖率`。设为 0 可复现原评分 |
| `--[no-]prefer-people-match` | 默认启用，优先排列同时命中关键词和人物的场景 |
| `--inject-present-cards` | 默认关闭。开启时只注入目标说话人和可见对白中说话人的先前季角色卡 |
| `--disable-search` | 关闭工具和卡片注入，运行零记忆基线 |
| `--max-search-rounds` | 1 轮。每轮可含多个工具调用，最后一次请求关闭工具 |
| `--subset`、`--exp014-dir` | 默认 `all`。可选择 `014_positive` 或 `balanced_1to1`，并提供 014 根目录 |
| `--seed`、`--limit` | 种子默认 42。平衡采样先按划分、季、集过滤，再从已标注正负例中等量取样。总数上限为奇数时向下取偶数 |

**识别输出。** `predictions.jsonl` 每行记录一条样本的结果、工具调用、召回、最终请求的完整消息、预测、金标和 014 决策。`trace.jsonl` 按请求保存原始响应。金标和 014 决策只用于筛选、保存和评分。默认续跑同一实验，已成功的样本直接纳入汇总，失败样本重新识别。切换模型或实验条件时使用新的输出目录；`--no-resume` 会从头写入所选输出目录的识别结果。

`summary.json` 包含运行配置、实际模型名、报告的 token 用量，以及成功样本的准确率、固定七类 macro-F1、按真实类别样本数加权的 weighted-F1 和各类 F1。无样本的类 F1 取 0。搜索触发率和平均召回数以全部成功样本为分母；平均召回卡数只计工具返回的卡片。分组指标分别汇总触发和未触发搜索的样本，以及具有明确 014 正负标注的样本。Mock 演示用于检查流程，演示分数没有模型性能含义。

**HTTP 客户端。** 每个构建或识别命令都可用 `--client chat` 或 `--client responses`，并指定 `--model`。`--api-key-env` 接受环境变量名，客户端只在发送 HTTP 请求时取值。`--base-url` 指向 API 根路径，例如 `http://localhost:8000/v1`。本地免鉴权服务可使用 `--allow-empty-api-key` 并将 `--api-key-env` 指向未设置的本地专用变量。Chat 支持 `--max-token-field max_tokens` 以适配使用此字段的服务。两种客户端都支持 `--reasoning-effort`、`--timeout-s` 和 `--max-retries`；不接受温度参数的模型可用 `--temperature none`。Responses 续调会回传模型原生的推理和函数调用项。

## OpenAI Batch 批处理

准备和离线重解析都在本地运行。提交、查询状态和在线收集会发送 HTTP 请求，默认从 `OPENAI_API_KEY` 读取密钥。这三个步骤都可用 `--api-key-env` 指定其他环境变量名。密钥仅随 HTTP 认证头发送。

以下命令在 `/home/xuyao/gp/friends` 执行。将 `MODEL` 设置为账号可用的 Batch 模型名。示例先处理整季场景，再用同一记忆目录生成该季角色卡。

```bash
PY=/home/xuyao/gp/experiment/.venv/bin/python
STORE=memory_engine/run/memory
FAST=memory_engine/run/batch-fast-s01
SLOW=memory_engine/run/batch-slow-s01
MODEL=gpt-5-mini

"$PY" -m memory_engine.cli batch-prepare-fast --seasons 1 --store-dir "$STORE" \
  --batch-dir "$FAST" --model "$MODEL" --temperature none
"$PY" -m memory_engine.cli batch-submit --batch-dir "$FAST"
"$PY" -m memory_engine.cli batch-status --batch-dir "$FAST" --wait
"$PY" -m memory_engine.cli batch-collect-fast --batch-dir "$FAST"

"$PY" -m memory_engine.cli batch-prepare-slow --season 1 --store-dir "$STORE" \
  --batch-dir "$SLOW" --model "$MODEL" --temperature none
"$PY" -m memory_engine.cli batch-submit --batch-dir "$SLOW"
"$PY" -m memory_engine.cli batch-status --batch-dir "$SLOW" --wait
"$PY" -m memory_engine.cli batch-collect-slow --batch-dir "$SLOW"
```

- **准备请求**。Fast 支持 `--seasons`、`--episodes`、`--max-keywords`（默认 8）和 `--overwrite`。它跳过无对白场景，默认跳过已有摘要和已有 `SKIP`。Slow 检查指定季的每个有对白场景，按角色汇集当季有效摘要，并读取严格早于该季的最新角色卡。可用 `--characters` 或 `--min-extra-character-scenes` 选人。两个准备命令均支持 `--db-path`、`--model`、`--reasoning-effort`、`--max-tokens`（默认 1536）和 `--temperature none`。端点默认为 `/v1/responses`，Chat 模型可指定 `--endpoint /v1/chat/completions`。
- **提交与等待**。准备结果在 `batch_requests.jsonl` 和 `batch_manifest.json`。清单保存请求模型、端点、配置，以及每个 ID 对应的场景坐标、在场人物或角色卡标识。待处理数为 0 时可结束本次运行，不生成上传文件。提交使用 24 小时完成窗口。已有批次 ID 时，只有显式指定 `batch-submit --force` 才会再次提交整批并可能再次计费。`batch-status` 查询一次，`--wait` 每隔 30 秒查询至终态，可用 `--poll-interval-s` 调整。
- **核对原始响应**。上传、创建、状态响应分别原样保存在 `file_upload_raw.json`、`batch_create_raw.json`、`batch_status_raw.json`。后续查询替换当前快照时，旧响应保存在 `history/`。在线收集先刷新状态，再把服务端提供的输出和错误文件逐字节保存为 `batch_output_raw.jsonl` 和 `batch_error_raw.jsonl`。收集器按 `custom_id` 匹配乱序行。每行的完整原文（含换行）、实际模型名和用量都写入对应阶段的 trace。
- **失败与续跑**。`batch_collect_summary.json` 分别统计有效写入、模型跳过、API 错误、解析错误和缺失项，并汇总模型名和用量。`batch_collect_errors.jsonl` 给出出错的 ID 与原因。收集会先处理全部结果，再用非零退出码报告错误或缺失。要补跑，沿用原记忆目录、使用新的批次目录重新准备，或直接运行实时构建命令。默认只会选取尚未成功写入的项。
- **离线重解析**。例如 `"$PY" -m memory_engine.cli batch-collect-fast --batch-dir "$FAST" --from-local --store-dir memory_engine/run/replay`。此命令只读取批次清单和本地原始文件；原数据库和密钥均可离线。Slow 同样支持 `--from-local`。省略 `--store-dir` 会写回清单记录的记忆目录。重复收集按同一 ID 写入，并追加本次解析的 trace。


### 两轮 Batch 识别

沿用上面的 `PY`、`STORE` 和 `MODEL`。首轮支持实时 `recognize` 的全部样本筛选与检索选项。两个批次使用相同的端点和模型配置。

```bash
OUT=memory_engine/run/recognition
R1=memory_engine/run/batch-recognize-r1
R2=memory_engine/run/batch-recognize-r2

"$PY" -m memory_engine.cli batch-prepare-recognize-r1 --seasons 2 --store-dir "$STORE" \
  --output-dir "$OUT" --batch-dir "$R1" --model "$MODEL" --temperature none
"$PY" -m memory_engine.cli batch-submit --batch-dir "$R1"
"$PY" -m memory_engine.cli batch-status --batch-dir "$R1" --wait
"$PY" -m memory_engine.cli batch-collect-recognize-r1 --batch-dir "$R1" --r2-batch-dir "$R2"

# 仅当 queued_r2_search 或 queued_r2_parse_retry 大于 0 时执行
"$PY" -m memory_engine.cli batch-submit --batch-dir "$R2"
"$PY" -m memory_engine.cli batch-status --batch-dir "$R2" --wait
"$PY" -m memory_engine.cli batch-collect-recognize-r2 --batch-dir "$R2"
```

首轮直接回答立即写入预测。一次搜索轮可执行多个本地检索，第二轮将完整工具结果交给模型生成最终 JSON。首轮 JSON 无效时，提供 `--r2-batch-dir` 且 `--max-parse-retries` 至少为 1 可安排一次格式纠正。第二轮只接收最终预测。若需严格单轮，使用 `--disable-search --max-parse-retries 0`。

两轮各自归档上传、创建、状态及原始输出和错误文件。`trace.jsonl` 保留每条回包原文、轮次、模型和用量。`summary.json` 按所选样本 ID 汇总，搜索和纠正样本合计两轮用量。首轮收集后，分类指标仅覆盖已成功预测的样本，`errors` 暂含等待第二轮的样本。两轮收集均可加 `--from-local` 离线重放。重建第二轮请求时使用新的第二轮目录，首轮本地检索应使用准备时的记忆快照。补跑失败样本可沿用识别输出目录，并用新的首轮批次目录重新准备。
