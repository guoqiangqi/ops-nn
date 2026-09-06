# MultiAddRmsNormDynamicQuant · 需求分析（01）

> 本算子已存在于 ops-nn（`norm/multi_add_rms_norm_dynamic_quant`，A2/910b + A3/910_93 已支持），本次为**移植到 arch35 / Ascend950**（新增 ascend950 支持，能力边界对齐 A2）。
> A2 权威来源：`op_host/*_def.cpp` + `op_graph/*_proto.h`（REG_OP）+ `op_host/*_tiling.cpp`（实机 dtype/shape 约束）+ README。

## 1. 功能

融合算子：把 RmsNorm 前的 **n 个 Add（n=0~4）** + **RmsNorm 归一化** + 其后的 **DynamicQuant（对称动态量化）** 融成一个算子，减少中间张量搬入搬出。

## 2. 算法（含 infershape 结论）

设最后一维（归一化维）为 `D`，前置维展平为 `N`（每行 D 个元素）：

1. **Multi-Add**：`x1` 是长度 1~5 的 TensorList（`x1a + x1b? + ... + x1e?`），先逐元素求和；再 `x = Σx1 + x2`。
2. **RmsNorm**：`y = x / Rms(x) · gamma`，`Rms(x) = sqrt(mean(x²) + epsilon)`，按最后一维 D 归约。
3. **DynamicQuant（按 smooth_scale 输入个数分三种，行方向对称量化）**：
   - **无 smooth_scale**：`scale1 = row_max(|y|)/127`，`y1 = round(y/scale1)`；`y2/scale2` 无实际意义。
   - **仅 smooth_scale1**：`input = y·smoothScale1`，`scale1 = row_max(|input|)/127`，`y1 = round(input/scale1)`；`y2/scale2` 无实际意义。
   - **smooth_scale1+2 都有**：`input_k = y·smoothScale_k`，`scale_k = row_max(|input_k|)/127`，`y_k = round(input_k/scale_k)`（k=1,2），五个输出均有效。

**infershape 结论**：`y1/y2 = x 的 shape，dtype INT8`；`x/y = x 的 shape，dtype 同输入`；`scale1/scale2 = 逐行标量（[N] / 去掉最后一维），dtype FLOAT`。`gamma` 须与最后一维 `D` 一致。

## 3. A2 支持范围清单（权威）

| 维度 | A2 | 依据 |
|---|---|---|
| x1（TensorList）长度 | **1 ~ 5**（对应 Add 数 n=0~4） | def `DYNAMIC_INPUT(x1)`；README |
| x1/x2/gamma/smooth_scale dtype | **float16 / bfloat16** | def/proto `TensorType({DT_FLOAT16, DT_BF16})` |
| y1/y2 dtype | **int8** | proto `OUTPUT(y1/y2, DT_INT8)` |
| x/y dtype | float16 / bfloat16（同输入） | proto |
| scale1/scale2 dtype | **float32** | proto `OUTPUT(scale1/scale2, DT_FLOAT)` |
| gamma | 与 x1 **最后一维一致** | README |
| smooth_scale1/2 | **可选**（0/1/2 个，决定输出有效性） | def `OPTIONAL_INPUT` |
| attr | `epsilon`（Float，默认 1e-6） | def `Attr("epsilon")` |
| format | ND | def/proto |
| 空 tensor | **支持**（空进空出：任一轴为 0 时输出同形空张量，不做计算） | tiling 空规约短路 |
| 通路 | **GE 图 + 融合 pass**（无 aclnn / tf / onnx） | 仅 `op_graph/`（含 `fusion_pass/`），无 `op_api/` |
| 产品 | Ascend910b / Ascend910_93 | def `AddConfig` |

## 4. A5（arch35 / Ascend950）支持范围清单

支持面**全部对齐 A2，无扩展、无缩减**。

| 维度 | A5 支持范围 | 相对 A2 |
|---|---|---|
| x1 长度 / dtype | 1~5；float16 / bfloat16 | 一致 |
| y1/y2 / scale1/scale2 dtype | int8 / float32 | 一致 |
| x/y dtype | float16 / bfloat16 | 一致 |
| gamma / smooth_scale | 同 A2（末维一致；0/1/2 可选） | 一致 |
| attr epsilon | Float 1e-6 | 一致 |
| 空 tensor | **支持**（空进空出） | 🆕【A5】
| 通路 | GE 图 + 融合 pass（无 aclnn/tf/onnx） | 一致 |
| 产品 | **新增 Ascend950** | 🆕【A5】仅新增 ascend950 目标；能力边界不变 |

> A5 无任何超出 A2 的支持面。arch35 内核 / tiling / 双代路由属**实现细节**，见 02 设计。

## 5. 目标架构

- Ascend950 → NpuArch `DAV_3510` → `__NPU_ARCH__==3510` → 仓目录 `arch35` / regbase。
- 移植前基线：def 仅 `AddConfig("ascend910b"/"ascend910_93")`、无 `op_kernel/arch35`、README 仅 A2/A3。
- **本次已完成**：def 加 `AddConfig("ascend950")`（现代法，`opFile.value`=op名）+ `op_kernel/arch35/` regbase 内核 + 顶层 `multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp`（`add_kernel_sources` 接线）+ README 补 Ascend950。`config/` 仍仅 910b/910_93——ascend950 binary 走 def AddConfig，**不建 `config/ascend950`**（见 02 §7）。

## 6. 附属说明（每条标【A2】/【A5】）

- **【A5】空 tensor 支持**：任一轴为 0（含末维/归约轴为 0、多轴同时为 0）时空进空出，输出为同形空张量，不做计算、不报错。
- **【A2】通路无 aclnn**：仓中该算子只有 GE proto + fusion_pass，无 op_api/aclnn；A5 对齐，不新增 aclnn。
- **【A2】DynamicQuant 语义按 smooth_scale 个数三分支**：0→仅 y1/scale1 有效；1→y1/scale1（含 smooth）；2→y1/y2/scale1/scale2 全有效。
- **【A5】仅新增 ascend950 目标**，dtype/shape/attr/通路边界一律对齐 A2（910b）。
- **【A5】arch35 内核范式 = regbase**（已定，见 02 §1）：A2 为 TQue 式 normal/single_row/cut_d；arch35 全 regbase 化，TilingKey 100/101/102/103（perf/base/single_row/split_reduce）。
