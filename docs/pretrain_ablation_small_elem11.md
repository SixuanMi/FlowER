# FlowER 小规模消融实验：预训练是否有效

## 目标
验证在 `flower_new_dataset` 子集上，BE 去噪预训练是否能提升下游基元反应预测效果（或至少提升收敛速度/稳定性）。

## 数据处理（RDKit 过滤）
已提供脚本：
`scripts/prepare_small_ablation_data.py`

处理逻辑：
1. 用 RDKit 解析每条反应（reactants 与 products 都解析）。
2. 仅保留元素集合为 `{H, C, N, O, S, P, F, Cl, Br, I, B}` 的样本。
3. 小规模抽样得到反应训练/验证/测试集。
4. 从抽样反应中提取单分子，生成预训练文件：
   - `pretrain_train.txt`（格式 `mol>>mol|0`，可直接复用 `train.py`）
   - `pretrain_val.txt`

## 建议的实验对照组
保持相同模型结构、相同训练预算，仅改变是否先做预训练。

1. `Scratch`：
   直接在反应数据上训练。
2. `Pretrain -> Finetune`：
   先在 `pretrain_train.txt` 预训练，再在反应数据上微调。

可选第三组（若资源允许）：
3. `Longer Scratch`：
   用与 (2) 总步数相近的更长 scratch 训练，判断收益是否仅来自“多训练了步数”。

## 小模型设置（快速验证）
建议参数：
1. `EMB_DIM=128`
2. `ENC_NUM_LAYERS=6`
3. `ENC_HEADS=8`
4. `ENC_FILTER_SIZE=512`
5. `TRAIN_BATCH_SIZE=1024`
6. `MAX_STEPS=20000`
7. `SAVE_ITER=5000`
8. `EVAL_ITER=5000`

这些参数已可通过环境变量注入（`settings.py` 已支持）。

## 一键脚本
已提供：
`scripts/run_pretrain_ablation_small.sh`

### 1) 预训练
```bash
sh scripts/run_pretrain_ablation_small.sh pretrain
```

### 2) 下游 scratch
```bash
sh scripts/run_pretrain_ablation_small.sh scratch
```

### 3) 预训练后微调
```bash
PRETRAIN_CKPT=/abs/path/to/pretrain/model.20000_3.pt \
sh scripts/run_pretrain_ablation_small.sh finetune_pt
```

### 4) 评估（测试集）
```bash
MODEL_DIR=/abs/path/to/checkpoints/dir \
MODEL_NAME=model.20000_3.pt \
sh scripts/run_pretrain_ablation_small.sh eval
```

## 公平对比原则
1. 同一随机种子集（建议 `seed in {1,2,3}`）。
2. 同一反应训练集与验证集。
3. 同一模型结构和优化器设置。
4. 比较同一 checkpoint 步数（例如 5k/10k/20k）。

## 主要观察指标
1. `Top-1`（`eval_multiGPU.py` 中的 `Topk accuracies`，实际是 top-1 是否命中）。
2. 训练曲线收敛速度（同 step 下验证表现）。
3. 生成有效性（可选）：`BEmatrix_to_mol` 成功率、守恒相关统计。

## 结果记录模板（建议）
对每个 seed 和每个组记录：
1. 最佳 step
2. 该 step 的验证 top-1
3. 测试 top-1
4. 训练时间

最后报告：
1. `mean ± std`（按 seed）
2. `Pretrain->Finetune` 相对 `Scratch` 的绝对增益（百分点）

## 预期解释口径
1. 若 `Pretrain->Finetune` 在早期 step 明显更高：说明预训练改善了初始化与收敛效率。
2. 若最终 top-1 也更高：说明预训练贡献了可迁移的结构先验。
3. 若差距消失但前期更快：预训练主要收益在“优化加速”而非最终上限。

---
状态：方案已落地为可执行脚本，待完整训练后填充结果。

## 3 Seed 一键总控（3x3）
已新增：
`scripts/run_pretrain_ablation_multiseed.sh`

默认行为：
1. seeds: `1 2 3`
2. 每个 seed 训练四个实验目录：
   - 预训练：`pretrain`（用于后续 finetune 初始化）
   - `scratch20k`
   - `finetune40k`（从对应 seed 的 pretrain ckpt 加载）
   - `scratch40k`
3. 对每个 seed 执行全量测试评估（`compare_ablation_eval.sh`）。
4. 自动生成跨 seed 汇总报告。

### 一键运行
```bash
sh scripts/run_pretrain_ablation_multiseed.sh
```

### 常用可选参数
```bash
SEEDS="1 2 3" \
EXP_PREFIX=ablation_3x3 \
PRETRAIN_STEPS=20000 \
SCRATCH_STEPS=20000 \
FINETUNE_STEPS=40000 \
SCRATCH_LONG_STEPS=40000 \
sh scripts/run_pretrain_ablation_multiseed.sh
```

### 只重做评估和报告（不重训）
```bash
SKIP_TRAIN=1 sh scripts/run_pretrain_ablation_multiseed.sh
```

### 强制覆盖重跑
```bash
FORCE_RERUN=1 sh scripts/run_pretrain_ablation_multiseed.sh
```

## 自动报告输出
总控脚本结束后会在：
`results/<data_name>/<RUN_GROUP>/`
生成：
1. `raw_per_seed.tsv`
2. `aggregate_by_label.tsv`
3. `report.md`

并且每个 seed 的对比目录会保留为：
`results/<data_name>/<RUN_GROUP>_seed{seed}/`
