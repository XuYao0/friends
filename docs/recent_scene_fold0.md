# 最近三个场景与人物卡的 fold 0 消融

四个模型从同一份 Qwen2.5-7B-Instruct 权重独立开始训练，训练 LoRA 和七类情绪的线性分类头。所有模型都看得到目标说话人和目标台词，目标放在输入末尾。

| 组别 | 前文最多 12 句 | 最近 3 个场景摘要 | 目标说话人的人物卡 |
|---|---|---|---|
| `full` | 有 | 有 | 有 |
| `no_local_dialogue` | 去掉 | 有 | 有 |
| `no_recent_scenes` | 有 | 去掉 | 有 |
| `no_character_card` | 有 | 有 | 去掉 |

**训练和评估数据。** 使用 Scheme A 训练池的 9,638 条匿名 MELD 台词和原始七类标签。沿用按集划好的三折，在另外两折的 6,414 条上训练，在 fold 0 的 3,224 条上评估。四组使用相同样本，每句按相同规则取材料，训练和评估都关闭随机丢记忆。

- 前文沿用冻结数据包中的局部对话，每句最多 12 条。
- 场景取本集当前场景之前最近三个有对话记录的场景，按从早到晚排列。片头、广告等没有对话记录的段落跳过。三个位置里如有被记忆库标为跳过的场景，留空，不用更早的场景补齐。
- 人物卡取目标说话人在本季开始前最近一张可用卡，按匿名人名或别名匹配。第一季或没有历史卡的说话人留空。
- 第六季 15、16 集合用一份剧本，原稿在场景 19 标出了第二集开头，场景 20 是第一段台词。有一条训练台词的 MELD 集号和对齐的剧本集号冲突，该条仍参与训练，省略场景摘要。评估集中没有这种冲突。
- Fold 0 有前文的为 2,910 条，有人物卡的为 2,536 条。有 0、1、2、3 条场景摘要的分别为 161、299、662、2,102 条。

## 在学校服务器先试两步

在 `friends` 目录拉取代码，激活训练用的 CUDA 环境，沿用服务器上的 `MODEL_DIR`。以下命令会用实际 Qwen 权重训练完整输入组，1 个 epoch、2 条训练样本、2 次参数更新，训练和评估的 minibatch 均为 1。

```bash
git switch memory-engine
git pull --ff-only origin memory-engine
python -m route2_grpo.training.recent_scene_ablation --smoke
```

默认自带三条虚构样例。加 `--bundle-dir "$BUNDLE_DIR"` 可换用两条真实训练台词和一条 fold 0 台词，三条都具有完整的 12 句前文、3 个场景和人物卡。若尚未设置 `MODEL_DIR`，可传 `--model-name-or-path /实际权重目录`。跑完两步、评估和权重重载后，末行显示 `SMOKE PASS`。每次运行单独保存到 `.runs/recent_scene_fold0/smoke/` 下。

## 在学校服务器运行四组正式实验

进入 `friends` 仓库，使用之前训练分类头的 Python 3.12 和 CUDA 环境。数据沿用原来的 `bundle_026.tar.gz`，压缩包可用 `tar -xzf bundle_026.tar.gz` 解压。把下面两处路径换成服务器的实际路径。

```bash
git switch memory-engine
git pull --ff-only origin memory-engine
export BUNDLE_DIR=/path/to/bundle
export MODEL_DIR=/path/to/Qwen2.5-7B-Instruct

python -m route2_grpo.training.recent_scene_ablation \
  --bundle-dir "$BUNDLE_DIR" \
  --model-name-or-path "$MODEL_DIR"
```

数据目录内需要 `train_all_eval_9638.jsonl` 和 `composite_memory_016_023.json`。程序校验文件摘要，与旧训练包完全一致才开始。新环境可在装好与 GPU 匹配的 PyTorch 后运行 `python -m pip install -r route2_grpo/training/requirements_gpu.txt`。之前的 A100 环境使用 torch 2.5.1+cu121、transformers 4.49.0、peft 0.14.0、accelerate 1.4.0。

默认在一张支持 BF16 的 GPU 上依次跑四组。每组 1 轮，种子 42，默认每次前向训练 1 条、评估 2 条，累计 16 条更新一次参数。四组共用相同的随机批次划分。要单独核查材料，可加 `--prepare-only`。中断后原样重跑，会跳过已完成且校验通过的组，从头训练中断的那一组。

## 读取结果

默认输出到 `.runs/recent_scene_fold0/`。可以用 `--out-dir` 指定路径。

- `preparation.json` 记录训练和评估样本数、各项材料的覆盖率。`evidence.jsonl` 逐句列出实际选中的场景、人物卡和局部前文条数。
- `runs/<组名>/oof_preds_fold0.jsonl` 保存逐句预测和七类概率的对数。每组旁边的 `oof_fold0_summary.json` 包含训练、评估输入的截断数和模型重新载入的核查结果。
- `comparison.json` 汇总准确率、按类别样本数加权的 F1、七类等权的 Macro-F1、每类 F1、混淆矩阵和 NLL。NLL 是模型给正确类别的概率取负对数后的平均值，越低越好。
- `paired_comparisons` 对三组分别给出“完整模型减去消融模型”的指标差，另列两种模型各自独有的正确句数。这样能看出加回一项材料时救回几句，又丢了几句。同一字段下的 `changed_inputs` 另外报告移除该项后输入文本确实发生变化的台词数，以及这批台词上两组的分数。
