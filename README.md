# Friends ERC 实验框架（TypeScript）

这是新的实验 agent 入口。运行器负责按剧本时间推进；记忆、检索、模型、提示词和 reader 分别通过配置选择。旧 `ac/` Python 原型留作历史资料，新实现不调用它，也不继承它的记忆方案或 25 类标签。

默认任务是 MELD 七类情绪识别：`neutral / joy / sadness / anger / surprise / fear / disgust`。代码面向长期历史实验，不把某一种记忆结构预设为最终方法。

Qwen2.5-7B 七分类头的训练命令和数据说明见[最近三个场景与人物卡的 fold 0 消融](docs/recent_scene_fold0.md)。

Friends 058 用 Qwen3-4B 学习场景摘要和检索。1,353 句策略训练题按整集分三折，每名 28 分类 Reader 用另外两折和原测试集 339 句训练，只给留出折打分。Writer 与 Retriever 各训练一套，三个角色均关闭显式 CoT。主方法取 `--contrast-lambda 1`，普通 GRPO 取 `--contrast-lambda 0`，二者共用 SFT 权重。数据与运行说明见 `gp/experiment/058_Friends记忆写入召回与情绪识别/README.md`。[训练入口](route2_grpo/history28/pipeline.py) · [情绪对比奖励](route2_grpo/history28/rewards.py)

用 Astra 检索词训练的原版 Fold 0 分类头去掉全部记忆后，可从学校服务器的 `friends` 目录运行 `python -m route2_grpo.evaluation.astra_fold0_no_memory --bundle-dir "$BASE/bundle" --model-dir "$BASE/models/Qwen2.5-7B-Instruct"`。结果保存在持久盘的 `experiment/030_Astra检索词分类头_fold0_去除全部记忆/runs/fold0/`。

## 先跑一个不花 API 费用的例子

需要 Node.js **22.13 或更新版本**。依赖由 `package-lock.json` 固定，使用 npm：

```bash
cd /home/xuyao/gp/friends
npm ci
npm test
npm run demo
```

demo 用虚构对话和确定性 mock 模型，验证完整运行流程。结果放在 `.runs/`，**其中的分数不代表模型的情绪识别能力**。真实实验默认写入旁边的 `experiment/NNN_名称/`，自动选下一个三位编号；数据目录不编号。

```bash
# 查看可用组件；校验数据，不请求模型
npm run lab -- plugins
npm run lab -- validate configs/meld-tree.json

# 使用已设置的 OPENAI_API_KEY；此命令会调用 API
npm run lab -- run configs/meld-tree.json

# 指定输出位置，以及从同一位置恢复
npm run lab -- run configs/meld-tree.json --out ../experiment/014_my_trial
npm run lab -- run configs/meld-tree.json --out ../experiment/014_my_trial --resume
```

`014_my_trial` 只是命令示例，实际使用应选择空闲编号，或让程序自动编号。新运行拒绝覆盖已有目录。恢复时必须使用原配置；不能改过参数后把结果接到同一次实验。

## 配置与对照实验

现成配置均默认选择 **train 的前 20 个已关联目标**，用于小规模检查；删去 `data.options.limitTargets` 才会使用整个已关联训练集。除离线 demo 外，模型配置为 `gpt-6-luna`、`low`，别名标为未固定日期版本；实际 API 返回模型名另记在 trace 中。

| 配置 | 设置 |
|---|---|
| `configs/demo.json` | mock + 时间树，完全离线 |
| `configs/meld-local.json` | 当前台词 + 前 12 条历史，无长期记忆 |
| `configs/meld-cards.json` | 新人物/事件卡片 + 12 条历史 |
| `configs/meld-tree.json` | 固定时间树 + 12 条历史 |
| `configs/meld-reader-only.json` | writer/merger 单独冻结配置，reader 轨迹标为可训练 |

每份配置都显式指定同样的角色、窗口、预算等参数。改配置中的插件名就能切换相应方法：

| 类型 | 内置插件 | 改动效果 |
|---|---|---|
| `memory` | `none` | 只用局部历史 |
| `memory` | `raw` | 保留固定原文块，作为原文检索参照 |
| `memory` | `independent` | 每块单独摘要，writer 不读旧摘要 |
| `memory` | `tree` | 固定二进制时间树，合并仅看两个子节点 |
| `memory` | `cards` | 自由增改删人物卡和事件卡，writer 可读现有卡 |
| `memory` | `generic` | 相同增改删接口，卡片不区分人物/事件；这是内部通用参照，不冒充复现某篇论文 |
| `retrieval` | `recent` / `lexical` | 按新近程度 / 简单词项匹配选择材料 |
| `provider` | `mock` / `openai-responses` / `openai-compatible` | 离线验证 / Responses / Chat Completions 协议 |
| `reader`、`prompt` | `meld` | 七类判断与三种角色提示 |
| `data` | `meld-sqlite` / `json` / `jsonl` | 既有数据库 / 原生时间线 / 旧逐台词格式 |

`cards/generic` 使用 `maxCards` 和 `maxRecordChars`；块记忆使用 `blockSize` 和 `maxRecordChars`。卡片满时模型必须显式删除，环境不会自动替它丢弃旧卡。未完成的块以原文保留，只有块结束后才生成摘要。

四组研究对照可以这样表达：

| 组别 | memory | 角色策略与 `trainableRoles` |
|---|---|---|
| A 人物/事件卡联合 | `cards` | 同一个 policy；三角色均标可训练 |
| B 人物/事件卡固定 writer | `cards` | 独立 writer 与 reader policy；仅 reader 可训练 |
| C 通用记录固定 writer | `generic` | 同 B |
| D 通用记录联合 | `generic` | 同 A |

这里的“可训练”是**轨迹导出标记**，不会自动训练或冻结服务端权重。真正训练时，B/C 的 writer 必须绑定独立、固定版本的模型或材料；只给共享模型屏蔽 writer loss 不算冻结。配置会拒绝同一个 policy 同时承担冻结与可训练角色。最终统一模型可让三个角色指向同一个 policy。

## 数据与时间边界

默认直接**只读** `../experiment/MELD_Friends_DB/meld_friends.sqlite3`，不复制或修改数据库。源台词按照 season、episode、剧本文件和文件内顺序推进；MELD 样本通过既有关联表和字符区间挂在源台词上。

一次源台词的执行顺序是：

1. 使用此前的记忆与历史，对该源台词里的 MELD 目标逐一预测。
2. 模型返回后，外部评分器才读取对应金标签。
3. 所有目标预测完成后，把完整源台词交给 writer。

同一长发言里后面的目标可以看到前面的原文片段；前面的目标看不到后面的文本。字符位置按 Unicode 字符计数，与 Python 的字符切片一致。当前片段之前的前缀占一条局部历史，最多保留 `localWindow` 条；设为 0 就没有局部原文。所有目标都不把模型先前的预测作为事实写进记忆。

SQL 选项 `split/season/episode/limitTargets` **筛选评分目标**，不会删除目标之前的历史，因此默认可以跨集读取。若要人为限定历史起点，显式设置 `sourceStartSeason/sourceStartEpisode`，并把这算作不同实验协议。默认源是台词文本及场景 ID，不额外注入完整场景说明、未来剧情概括或音视频。

未关联样本计入 `provenance.skipped.unaligned`；坏位置或非法标签默认报错。`invalid: "skip"` 会显式统计排除原因。MELD 文本与映射原文不完全一致时保留现有数据，使用既有区间控制可见性，并记录差异样本 ID。空源台词保留其时间位置，不捏造内容。不会做额外人名替换；可在数据插件中实现并固定映射版本。

原生 JSON 格式见 `examples/dialogue.json`，包含独立的 `observations`、`targets`、`labels`。旧 JSONL 接受 `global_utterance_id/speaker/utterance/season/episode/scene_id/emotion`；只接受 MELD 七类，空标签允许仅预测。`raw/reason/emotion` 等标注字段不会透传给模型。

## 模型调用、预算和结果

稳定的角色指令放在 system/instructions，变化的历史与目标放在后面的消息。每次工具调用都实际执行、校验参数并记录返回；报错结果也会回到模型。默认不开工具，内置 `memory_get` 只读已经选中的证据。外部工具按角色显式启用。

API key 只从 `apiKeyEnv` 指定的环境变量读取，不放配置或日志。OpenAI 用 `openai-responses`；其他支持 Chat Completions 的服务用 `openai-compatible`，可配置 `baseUrl`、`model`、`reasoningEffort`、`maxOutputTokens`、`timeoutMs`。仅支持 JSON mode 的服务设置 `outputFormat: "json_object"`，需要旧参数名时设置 `maxTokenField: "max_tokens"`。适配器仍在本地检查输出，不将无效标签默认为 neutral。

`maxCalls/maxTokens` 限制下一次请求是否可启动；token 数使用 API 实际返回用量，因此最后一次响应可能越过 token 阈值。失败但返回 usage 的请求也计费；无法取得用量的失败记为 `unknownCostFailures`。mock token 数只是字符估计。`maxEvidenceChars` 限制选中记忆的正文字符数，不能当作整个 prompt 的 token 上限。局部原文、结构元数据和工具往返仍消耗 token。

一次运行保存：

| 文件 | 内容 |
|---|---|
| `manifest.json` | 完整配置、数据来源、代码/数据指纹、运行身份 |
| `trace.jsonl` | 实际请求、响应、工具、记忆动作、预测与外部评分 |
| `checkpoint.json` | 已提交的时间位置、记忆、局部历史、预测与用量 |
| `predictions.jsonl` | 每个目标的预测、金标签及使用的记忆 |
| `summary.json` | 完成状态、Accuracy、Macro-F1、Weighted-F1 与调用用量 |

指标使用 0–1 数值。Macro-F1 固定对七类平均，未出现的类别为 0；无金标签时评分为 null。比较两次运行必须是相同目标集合和金标签：

```bash
npm run lab -- compare /绝对路径/实验A /绝对路径/实验B
npm run lab -- export /绝对路径/已完成实验
```

`compare` 输出改正、新错、共同错例 ID 与净准确率变化。`export` 生成 `training-trajectories.jsonl`，保存已完成、已提交动作的实际模型输入输出，以及 writer/merger 对应的未来标签反馈、reader 自己的当前反馈。A0 回报使用“未来正确数 / 整个流的有标签目标总数”，不会逐动作改分母。API 没有返回 token 概率时明确留空，后续训练器须用训练模型重新计算。

断点每 `checkpointEvery` 条源记录保存。中断后，尚未提交的片段保存在 `interrupted-attempts.jsonl`，恢复时重跑这部分；实际已发生的调用与已知费用仍累计。已中断动作不混进训练导出。API 服务端随机性不受本地 `seed` 保证；精确回放测试使用确定性 mock，不能将这些测试说成真实 API 可逐字复现。

## 加一个自己的插件

完整例子是 `examples/custom-plugin.ts`。模块导出 `register(registry)`，在配置中加入：

```json
{
  "plugins": ["../examples/custom-plugin.ts"],
  "retrieval": {"plugin": "events-only"}
}
```

这是合并到完整配置里的两项，不能单独运行。更换检索、记忆或 reader 都不需要修改主循环。接口和研究方案对应关系见 `docs/architecture.md`。插件是本地受信任 TypeScript 代码，不是隔离运行的沙箱；插件作者应遵守标签与时间边界。

## 当前完成范围

已实现可运行的在线框架、六种记忆插件、数据/模型适配、预算、可恢复记录、逐例评价和训练轨迹导出。时间树还有 `requestForNode/viewAt/replaceNode` 以及 `compareNodeCandidates`：从原历史输入采候选，隔离重算祖先，再在每个目标自己的历史状态评分；测试覆盖叶节点与合并节点、路径重算与完整回放一致性。

**尚未实现神经网络参数训练器，也未进行真实模型效果实验。** SFT、PPO/GRPO、OPD、按采样概率加权的完整训练调度仍需单独接入。当前候选比较使用固定目标集合的平均正确率和 leave-one-out 优势，不宣称实现了全流无偏梯度。两份研究文档中的 A0 优先、C 候选及同树对照关系保留在架构中。
