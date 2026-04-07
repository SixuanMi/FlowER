# FlowER 迁移方案：加入反应方向能垒条件（设计草案）

## 文档目的
用于记录“在不大改 FlowER 主干的前提下，将反应方向能垒作为条件输入模型”的最小可行实现方案，便于后续讨论和落地实现。

## 当前结论（先给短答案）
1. 可以改，属于中等复杂度改造，不需要重写主干架构。
2. 最小可行路径是新增一个标量条件 `reaction_cond`，贯通数据管线到 `model.forward(...)`。
3. 预计核心修改文件 5 个：`utils/data_utils.py`、`model/attn_encoder.py`、`train.py`、`eval_multiGPU.py`、`beam_predict*.py`（搜索若也要用条件则需要）。
4. 需要重新训练或继续训练新模型，老 checkpoint 不能无缝直接复用为 strict 加载。

## 非目标
1. 本文不直接改代码。
2. 本文不定义最终数据集字段命名标准（可后续讨论确定）。
3. 本文不做完整实验设计，只提供可执行工程改造路径。

## 改造总体思路
1. 数据行中增加方向能垒字段，解析后得到 `reaction_cond`（例如形状 `[B, 1]`）。
2. 在编码器中新增一个很小的条件投影层（MLP/Linear），把标量映射到 `d_model`。
3. 将条件嵌入加到 token 表示 `a_i` 上，再进入现有 12 层注意力编码器。
4. 训练、评估（ODE）、搜索（beam）全链路统一传递该条件。

## 建议的数据格式（建议稿）
建议把每行训练样本改成：

`mapped_reaction|sequence_idx|barrier`

示例：

`[A:1]...[B:2]>>[A:1]...[B:2]|11831|14.7`

说明：
1. `barrier` 为当前方向能垒，数值型。
2. 若已有双向样本，则正反向分别存对应方向能垒。
3. `sequence_idx` 继续保留给 pathway 分组评估使用。

## 文件级改动清单（最小可行）

### 1) `utils/data_utils.py`
目标：把 `barrier` 从文本解析为 batch tensor。

建议改动：
1. `process_smiles(...)` 支持解析 `|barrier`，返回 `barrier` 字段。
2. `ReactionDataset.parse_data(...)` / `parse_data_parallel(...)` 存储 `self.reaction_conds`。
3. `ReactionBatch` 新增成员 `reaction_conds`，并在 `to()` / `pin_memory()` 中迁移。
4. `__getitem__` 中组装 `reaction_conds_batch: torch.float32`。

兼容建议：
1. 当行中没有 barrier 时，给默认值（如 0.0），并可计数 warning。
2. 建议在数据解析时做合法性检查（`float` 可解析，非 NaN）。

### 2) `model/attn_encoder.py`
目标：把标量条件注入模型。

建议改动：
1. `AttnEncoderXL.__init__` 新增条件投影层，例如：
   `self.cond_proj = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))`
2. `forward` 签名改为：
   `forward(self, src, lengths, bond_matrix, timestep, reaction_cond=None)`
3. 在进入 attention stack 前做注入：
   `a_i = a_i + cond_emb.unsqueeze(1)`。
4. 当 `reaction_cond is None` 时回退为零向量，保持向后兼容。

为什么先用这种注入：
1. 改动小，不破坏当前 `rel_emb = [RBF, time]` 的维度逻辑。
2. 易于 ablation（开关条件输入）。

### 3) `train.py`
目标：训练时传入条件。

建议改动：
1. 从 batch 读取 `reaction_conds`。
2. 调用改成：
   `vt = model(y_emb, y_len, xt, t, reaction_cond=reaction_conds)`。
3. 日志里打印条件统计（可选，便于排查归一化是否生效）。

### 4) `eval_multiGPU.py`
目标：ODE 推理时也使用同一条件。

建议改动：
1. `predict_batch(...)` 中从 `data_batch` 取 `reaction_conds`。
2. `repeat_interleave(sample_size)` 后同步扩展条件。
3. ODE RHS 调用改成：
   `model.forward(y_emb_repeated, y_len_batch_repeated, x, t, reaction_cond=cond_repeated)`。

### 5) `beam_predict.py` 与 `beam_predict_multiGPU.py`
目标：若搜索也需要方向偏好，必须传条件。

注意点：
1. 现有 beam 输入主要是 reactant 或 `reactant>>product1|...`，未包含 barrier。
2. 若要在搜索使用 barrier，需要定义“每次扩展时 barrier 来源”。
3. 常见选择：
   - 外部能垒模型在线估计；
   - 从规则库/预计算表查询；
   - 暂时固定默认值，仅在训练与评估阶段使用 barrier。

## 归一化建议（重要）
能垒作为连续标量，建议至少做一种归一化：
1. `z-score`: `(x - mean) / std`
2. 或按固定尺度缩放到 `[-3, 3]` 左右。

落点建议：
1. 可在数据预处理阶段离线归一化并写回文件。
2. 或在 `ReactionDataset` 里在线归一化（需固定统计量，避免 train/test 漂移）。

## 训练与加载兼容性
1. 新增 `cond_proj` 后，旧 checkpoint 用 `strict=True` 会缺参数。
2. 过渡期可使用 `strict=False` 加载主干，再训练新层。
3. 最稳妥是从当前权重 warm-start 继续训练，并监控早期 loss 震荡。

## 复杂度评估
1. 工程改动规模：约 80-150 行。
2. 复杂度：中等。
3. 主要风险：数据格式不一致、ODE 路径漏传条件、搜索阶段条件定义不清。

## 验证清单（实现后应检查）
1. 单元检查：一个 batch 内 `reaction_conds.shape == [B,1]`。
2. 前向检查：`reaction_cond=None` 与默认值行为一致。
3. 训练检查：loss 能正常下降，无 NaN。
4. 推理检查：`eval_multiGPU.py` 全流程可跑通，且条件变化会影响输出分布。
5. 搜索检查：若启用 barrier 条件，确认每层扩展都拿到正确条件。

## 可选增强（后续）
1. 不只加单标量 barrier，可扩展为 `[Ea_forward, Ea_reverse, dG, T]`。
2. 条件注入方式从“加法”升级到 FiLM / AdaLN。
3. 加入可逆一致性正则（forward/backward consistency）。

## 需后续确认的问题
1. 你的 barrier 单位与温度条件（kcal/mol、eV、298K 或可变 T）。
2. 训练/验证/测试是否都提供 barrier。
3. 搜索阶段 barrier 的来源和时效性。

## 建议的实施顺序
1. 先实现最小可行：数据解析 + 训练 + eval 贯通。
2. 再决定 beam 是否接入 barrier。
3. 最后做条件注入方式对比实验（add vs FiLM）。

---
状态：规划完成，尚未改代码。
