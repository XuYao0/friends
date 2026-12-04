# 固定分类头检验 Astra 检索的旧场景

使用 Qwen2.5-7B-Instruct 的带记忆七分类头。这个分类头用 Scheme A 训练池另外两折的 6,414 条人工情绪标签训练一轮，训练时由 Astra 决定检索、给出查询，场景与人物卡放在局部前文和目标台词之前。评估始终使用同一套 Fold 0 LoRA 和分类头权重，留出的 3,224 句不参与训练。

| 组别 | 每句提供的材料 |
|---|---|
| A | 最近至多 12 句前文、目标台词及可用的目标说话人人物卡 |
| B | 在 A 上加入 Astra 实际检索命中的最多 5 条 BM25 场景，沿用原顺序和原文 |
| C | 在 A 上加入数目相同的替换场景，按 B 对应位置匹配摘要长度 |

三组共用目标说话人截至前一季的最新匿名人物卡。人物卡缺失时三组一起留空。对有场景的位置三组保留相同的当前季集提示，以免给出季集编号本身变成组间差异。Astra 的近期进展槽位从全部输入中移除。C 从截至目标之前已经结束、具有可用摘要的场景中挑选，同时排除当前场景、原 BM25 匹配和原近期进展。每个位置优先匹配用 Qwen 分词器计算的场景正文长度，与原文相差 token 数最少者优先；并列时按固定种子和样本 ID 抽取，单句内不重复。C 在提示中使用与 B 同样的场景标题格式。

主要报告真正命中 BM25 的 1,166 句（其中 955 句有 5 条命中），同时报告整个 Fold 0 的 3,224 句。其余 2,058 句没有 BM25 命中，三组的输入、概率和预测完全相同。B 减 A 衡量加入这批场景后的变化；B 减 C 衡量真实匹配相比等长替换的变化。C 的剧情有时也可能和台词有关。报告提供加权 F1、准确率、各类 F1、逐句救回和带错清单，以及按整集配对重抽样 10,000 次得到的区间。

## 运行

在学校服务器拉取 `memory-engine` 分支后使用校内 Python 3.12 训练环境。把实验输出路径设置在持久盘，程序在其中分两步创建 `prepared/` 和 `scored/`。下面的准备命令只使用 CPU；第二条调用同一入口，在同一张支持 BF16 的 GPU 上完成推理。可按显存调整 `--batch-size`，默认 4。

```bash
export BASE=/cpfs01/projects-HDD/cfff-e1f2e4aee9c2_HDD/xy_24210240361
export BUNDLE_DIR="$BASE/bundle"
export MODEL_DIR="$BASE/models/Qwen2.5-7B-Instruct"
if [ -f "$HOME/.venv_route2/bin/activate" ]; then
  source "$HOME/.venv_route2/bin/activate"
else
  source "$BASE/.venv_route2/bin/activate"
fi
unset PYTHONPATH
cd "$BASE/friends"
export BM25_OUT="$BASE/friends/.runs/astra_bm25_fold0"
python -u -m route2_grpo.evaluation.astra_bm25_fold0 --bundle-dir "$BUNDLE_DIR" --model-dir "$MODEL_DIR" --out-dir "$BM25_OUT" --prepare-only
python -u -m route2_grpo.evaluation.astra_bm25_fold0 --bundle-dir "$BUNDLE_DIR" --model-dir "$MODEL_DIR" --out-dir "$BM25_OUT"
```

默认从 `$BUNDLE_DIR` 读取 `train_all_mem_from_027_astra_9638.jsonl` 和 `composite_memory_016_023.json`，从 `$BUNDLE_DIR/runs/memory_scorer_027_memfirst_f0/` 读取原始逐句预测与 `checkpoint_fold0/` 或 `checkpoint_fold0.zip`。可用 `--data` 和 `--checkpoint-run` 显式指定另存的路径。程序校验数据、原始预测、分类头与 LoRA 权重的 SHA-256，并校验已生成材料；可以在本机完成 CPU 准备，再把整个 `prepared/` 复制到服务器输出目录。

- `prepared/preparation.json` 包含来源、摘要数、各位置真实与替换摘要 token 差、组间整段提示 token 差和截断检查。`prepared/evidence.jsonl` 逐句保存材料 ID 和三种输入的哈希，`prepared/inputs.jsonl` 以哈希去重保存逐字完整模型输入。分词结果也有独立哈希。
- 相同输入只执行一次前向。另用原实验中对话、带记忆各 8 个有明确分类间隔的原始输入检查模板与模型重载。16 个输入的哈希须与原始记录一致。重载后的每条预测、原始标签预测和七维分数的最大绝对差随报告保存。若某条预测与旧记录不一致，程序保留全部预测和指标并以非零状态退出；使用结果前先查看 `original_probes.json`。
- `scored/predictions_A.jsonl`、`predictions_B.jsonl`、`predictions_C.jsonl` 保存逐句预测、七类对数概率和输入哈希。`scored/comparison.json` 保存两项配对分析，`scored/original_probes.json` 保存复现检查。
