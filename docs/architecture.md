# 实验架构与扩展接口

主流程只做时间推进和记录。改变研究方法时优先新增插件，而不是在运行器里不断增加 `if method == ...`。

```text
DataPlugin ──→ observations + targets ──→ Runner
               labels ─────────────────→ 外部评价

Runner: 合法历史 → Memory.view → Retrieval.select → Reader.predict
                                                  ↓
                                  Runtime → Provider / 实际工具
             预测结束 → Memory.observe             ↓
                                  Trace + Checkpoint + Metrics
```

## 模块位置

| 位置 | 负责什么 |
|---|---|
| `src/core/types.ts` | 各插件的数据约定；Observation/Target 不含标签 |
| `src/core/registry.ts` | 登记插件工厂；重名报错，每次运行建立独立实例 |
| `src/core/runner.ts` | 时间顺序、同发言的片段、先预测后写入 |
| `src/core/runtime.ts` | 角色→策略、真实工具循环、校验、预算与事件 |
| `src/core/config.ts` | 配置验证、内置插件和外部模块加载 |
| `src/core/storage.ts` | JSONL 记录与原子替换 checkpoint |
| `src/core/evaluate.ts` | 七类指标及相同目标集合的逐例比较 |
| `src/plugins/` | 记忆、模型适配、提示、reader、检索与只读工具 |
| `src/data/datasets.ts` | 只读 SQL / JSON / 旧 JSONL；字段投影与来源检查 |
| `src/training/` | 轨迹反馈导出、同源候选比较；不做参数优化 |

## 插件怎么写

工厂接收自己的 `options`，返回实现了对应接口的对象：

```ts
export function register(registry: Registry) {
  registry.register('memory', 'my-memory', options => new MyMemory(options));
  registry.register('retrieval', 'my-retriever', options => new MyRetriever(options));
}
```

所有插件都带 `id/version`。配置里名称相同的组件，未来改变行为时应更新版本；策略 `version` 应记录实际检查点或明确注明模型别名未固定。CLI 指纹覆盖正在执行的 src 或 dist、配置、加载后的数据、依赖锁，以及外部插件的静态相对导入文件。运行期间不热更新插件。动态计算出的导入路径或插件另外读取的资源，需要由插件配置记录版本，不能假设程序自动发现所有外部依赖。

`MemoryPlugin` 的四个主要接口：

- `observe(observation, runtime)`：观察一个已经完成的源发言，可调用 writer/merger。
- `view()`：提供当前时刻可见的记忆记录，记录有真实来源和最晚时间。
- `snapshot()`：返回可 JSON 序列化的完整状态。
- `restore(snapshot)`：校验版本并恢复独立状态，不与原分支共享可变对象。

主循环不会把 gold、未来目标集合或之前预测传给记忆。MemoryRecord 的完整来源用于记录和回放；摘要树的合并与 reader prompt 只传记录 ID、时间区间和内容，避免把数万条后代 ID 再塞回模型上下文。

`Runtime.generate` 是模型调用的统一入口。自定义 reader、writer 和 merge 都应经由它，才能使用同一套预算和实际请求记录。自定义工具通过 `registerTool` 登记，声明角色、JSON schema 和执行函数；运行配置决定启用哪些工具。工具接收该阶段可见材料，不接收数据集和 gold。默认 reader 的工具只读已选择材料，不提供文件系统或 SQL 任意查询能力。

Retriever 必须返回可见记录范围内的材料，不能自行补入未来剧情。`maxEvidenceChars` 是正文字符预算；如果新增向量检索或外部原文档案，要同时记录它的额外存储、输入和调用成本。

## 三种研究机制的关系

**A0 完整流**由正常运行与 `exportTrajectories` 支持。一个已提交写入可以关联它之后的多个真实标签。源点之前来自恢复快照且本次没有生成的动作，不伪装成本次生成动作；导出的是当前运行实际记录。导出中的 `trainable` 供训练器筛选。系统提示、历史和工具返回是上下文，只有实际生成动作适合作为生成概率/损失部分。

**B 独立块**使用 `independent`。writer 仅读自己块内原文，没有全局人物卡回流；reader 在读时综合不同历史记录。它与自由卡片的表达能力不同，应作为不同结构比较。

**C 固定时间树**使用 `tree`。叶块边界只由固定条数决定，合并按二进制进位；13 个完成块的前沿是 `[1,8]、[9,12]、[13]`。没有完成的块仍是原文。每个叶仅读指定原文，每个 merge 仅读指定两子记录。

```ts
const request = memory.requestForNode('tree:1-1'); // 原动作真实条件
const branch = await memory.replaceNode('tree:1-1', candidateText, runtime);
const visible = branch.viewAt(targetOrder);        // 严格早于目标
```

`replaceNode` 支持叶或合并节点，重算快照里所有受影响祖先，保持其他分支不变。若快照包含很长后续流，也会承担那些祖先的重算成本；近距离诊断可传对应前缀快照。来源档案和所有历史节点保留在 snapshot，属于训练/诊断存储，不能把实际程序常驻空间宣传为仅 O(log W)。

`compareNodeCandidates` 在外部选定同一组未来目标之后，从源的真实输入独立产生多个候选，允许内容相同。每候选独立建立 reader/retrieval 实例，重新选择证据与判断；gold 仅用于最后计算每目标 0/1 向量。源写入不知道未来目标。节点随机键可供自定义确定性 provider 使用；远端 API 当前不保证固定随机性。

路径重算与完整树回放的一致性，在**固定策略、固定节点随机条件、节点只读规定依赖**时成立。测试验证了实现中的这个性质。若插件改成全局卡回流、跨子树工具写回或语义重组拓扑，必须重新计算完整依赖，不能继续套用只重算祖先的保证。

C 应与同树 A0 比训练方式，再用自由卡片比较结构表达力；不能用“换结构并增加训练”一个实验归因。当前提供执行接口和轨迹，不宣称训练完成、性能提高或成本优势。

## 借鉴依据

只借鉴分层思路，未复制上游源码：

- Pi：薄 agent loop、模型函数注入、工具真实返回、外部扩展登记、可分支会话记录。文档 `/home/xuyao/code/knowledge/pi/OVERVIEW.md`；源码 `/home/xuyao/code/pi/packages/agent/src/agent-loop.ts`、`packages/coding-agent/src/core/session-manager.ts`。
- Hermes：统一模型 transport/response 与稳定提示前缀。文档 `/home/xuyao/code/knowledge/hermes/OVERVIEW.md`；源码 `/home/xuyao/code/hermes-agent/agent/transports/base.py`、`types.py`。
- 研究设计依据：`/home/xuyao/Documents/Codex/2026-11-11/idea-agent-utterance-meld-friends-1/训练策略备忘_记忆方案与情绪理解联合优化_2026-11-14.md` 与同目录 `难点一_远期情绪反馈如何训练早期记忆_研究方案_2026-11-15.md`。

没有引入这些项目的交互终端、网关、多进程工作器和热加载。实验代码保持一套小型 TypeScript 运行器，便于追踪每个对照实际改了哪个部件。
