# DequantSituQuant（反量化 → Situ 激活 → 量化）

> 名称含 "situ_quant" 的直接对应算子：在 Situ 激活函数**前后**分别添加 dequant 与 quant 操作，一步完成"反量化 → Situ 激活 → 量化"。常用于 MoE grouped matmul 之后的激活+回量化（支持 groupIndex）。aclnn 接口：`aclnnDequantSituQuant`。

- 源码路径：`ops-nn/quant/dequant_situ_quant/`
- 支持芯片：**Atlas A3 系列、Atlas A2 系列**（注册 ascend910b / ascend910_93）
- 重要文件：`docs/aclnnDequantSituQuant.md`、`op_host/dequant_situ_quant_infershape.cpp`

## 1. 计算流程

### Step 1 — 反量化（按 x 的 dtype 分三条路径）

- INT8 路径：`dequantOut_i = cast_to_float(x_i) × weight_scale_i + bias_i`
- INT32 路径：`dequantOut_i = cast_to_float(x_i) × weight_scale_i × activation_scale_i + bias_i`
- BF16/FLOAT16 路径（预反量化，不做运算）：`dequantOut_i = cast_to_float(x_i)`

### Step 2 — Situ 激活

```
situ_a = β × tanh(gate / β) × sigmoid(gate)
当 linear_beta > 0 时：up = linear_beta × tanh(up / linear_beta)
situOut = situ_a × up
```

- activate_left=true 时 gate 取 dequantOut 前半、up 取后半；false 时反之。

### Step 3 — 量化（两种模式）

- `quant_type = static`：`y_i = trunc(situOut_i / quant_scale_i + quant_offset_i)`
- `quant_type = dynamic`：`scale_i = absmax(situOut_i) / 127`；`y_i = trunc(situOut_i / scale_i)`

## 2. 输入输出（shape 与 dtype）

记号：x 最后一维为 **2H**（H = x.shape[-1]/2），x 为 2 维时写作 `[M, 2H]`。

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | INT8：2-8 维；INT32/BF16/FLOAT16：必须 2 维 `[M, 2H]`；最后一维须为 2 的倍数 | INT8 / INT32 / BFLOAT16 / FLOAT16 | ND |
| weightScaleOptional | 输入 | `(2H,)` 或 `(1,)`；INT8/INT32 必选，BF16/FP16 不使用 | FLOAT | ND |
| activationScaleOptional | 输入 | `(1,)`；仅 INT32 必选 | FLOAT | ND |
| biasOptional | 输入 | `(2H,)` 或 `(1,)`；INT8/INT32 可选，BF16/FP16 不使用 | FLOAT | ND |
| quantScaleOptional | 输入 | static 必选，`(H,)` 或 `(1,)`；dynamic 可选（作 smoothScale）；仅 INT8 使用 | FLOAT | ND |
| quantOffsetOptional | 输入 | static 必选，shape 同 quantScale | FLOAT | ND |
| groupIndexOptional | 输入 | INT32/BF16/FLOAT16 可选（MoE 分组），INT8 不使用 | INT64 | ND |
| beta | 输入（标量） | - | float，不能为 0，默认 4.0 | - |
| linearBeta | 输入（标量） | - | float，≤0 不启用，默认 25.0 | - |
| activateLeft | 输入（标量） | - | bool，默认 **true** | - |
| quantTypeOptional | 输入（标量） | - | char*，{"static","dynamic"}，默认 "dynamic" | - |
| **yOut** | 输出 | INT8：`x.shape[:-1] + [H]`；其他：`[M, H]` | INT8 | ND |
| **yScaleOut** | 输出 | INT8：`x.shape[:-1]`；其他：`[M]`；static 模式时输出无意义值 | FLOAT | ND |

- 所有 tensor 参数均**不支持非连续 Tensor**。
- shape 代码：y = x 尾维减半（infershape.cpp:60-66）；yScale：INT8 → x.shape[:-1]，非 INT8 → `[M]`（infershape.cpp:68-74）。

## 3. 属性表（图模式 IR）

| 属性 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| beta | FLOAT | 4.0 | 不能为 0 |
| linear_beta | FLOAT | 25.0 | ≤0 不启用 |
| activate_left | BOOL | true | gate 取前/后半部分 |
| quant_type | STRING | "dynamic" | static / dynamic |

## 4. dtype 路径组合与约束

- **INT8**：必须提供 weightScaleOptional；禁止 activationScaleOptional 和 groupIndexOptional。
- **INT32**：必须提供 weightScaleOptional + activationScaleOptional；禁止 quantScaleOptional 和 quantOffsetOptional。
- **BF16/FLOAT16**：所有可选输入均不使用（预反量化模式）。
- quant_type=static 时 quantScale/quantOffset 必须提供；dynamic 时 quantScale 可选（作 smoothScale）。
- x 最后一维须为 2 的倍数；INT8 时维度 ≥2，INT32/BF16/FP16 时必须 2 维；beta 不能为 0；不支持空 Tensor。
- 所有输入不支持 ±inf 或 nan。
- A2/A3 内存上限校验：`weight_scale + bias + quant_scale + quant_offset + (activation_scale + y_scale)/40 + H×10 < 192KB`。
- 默认确定性计算。
