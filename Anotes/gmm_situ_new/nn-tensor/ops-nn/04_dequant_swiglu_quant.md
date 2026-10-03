# DequantSwigluQuant（反量化 → Swiglu 激活 → 量化）

> 与 DequantSituQuant 结构平行的 Swiglu 版本（dequant → 激活 → quant），V2 支持 MoE groupIndex 与 FP8/FP4 输出，是 situ 激活变体的重要参考。aclnn 接口：`aclnnDequantSwigluQuant` / `aclnnDequantSwigluQuantV2`。

- 源码路径：`ops-nn/quant/dequant_swiglu_quant/`
- 支持芯片：V1：Ascend 950 + Atlas A2（A3 支持性文档与 README 表述不一致，README 含 A3/kirin X90/9030）；V2：950 + A3 + A2
- 重要文件：`docs/aclnnDequantSwigluQuant.md`、`docs/aclnnDequantSwigluQuantV2.md`、`op_host/dequant_swiglu_quant_infershape.cpp`

## 1. 计算流程

```
dequantOut = Dequant(x, weightScaleOptional, activationScaleOptional, biasOptional)
swigluOut  = Swiglu(dequantOut)
out        = Quant(swigluOut, quantScaleOptional, quantOffsetOptional)
```

### swigluMode 四种模式（V2）

| mode | 名称 | 公式 |
| --- | --- | --- |
| 0 | 传统 swiglu | `swigluOut = Swish(A) × B`，A=前半、B=后半 |
| 1 | GPT-OSS 奇偶分块 | x_glu=偶数索引、x_linear=奇数索引；`x_glu.clamp(max=clamp_limit)`，`x_linear.clamp(±clamp_limit)`，`swigluOut = (x_glu × sigmoid(glu_alpha × x_glu)) × (x_linear + glu_bias)` |
| 2 | GPT-OSS 连续分块 | 公式同 mode 1，但 x_glu=前半、x_linear=后半 |
| 3 | clamp 后置 | `gate = SiLU(gate).clamp(max=clamp_limit)`，`up.clamp(±clamp_limit)`，`swigluOut = gate × up`（不用 glu_alpha/glu_bias） |

## 2. 输入输出（shape 与 dtype，V2 全量）

记号：x = `[X1,...,Xn, 2H]`。

| 参数 | 方向 | shape | dtype | 格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | `[X1,...,Xn, 2H]`，2-8 维；activateDim 对应维须为 2 的倍数 | FLOAT16 / BFLOAT16 / INT32 | ND |
| weightScaleOptional | 输入 | `[2H]` / `[1, 2H]`；groupIndex 非空时 `[groupNum, 2H]` | FLOAT | ND |
| activationScaleOptional | 输入 | `[X1,...,Xn]`（= x 去尾维，1-7 维） | FLOAT | ND |
| biasOptional | 输入 | `[2H]`；groupIndex 非空时 `[groupNum, 2H]` | FLOAT / FLOAT16 / BFLOAT16 / INT32 | ND |
| quantScaleOptional | 输入 | static→`[1]`；dynamic→`[H]`、`[2H]` 或 `[groupNum, H]` | FLOAT | ND |
| quantOffsetOptional | 输入 | static 必选、shape 同 quantScale；dynamic 不需要 | FLOAT | ND |
| groupIndexOptional | 输入 | `[groupNum]` 或 `[groupNum, 2]`，groupNum ≥1 | INT64 | ND |
| activateLeft | 输入（标量） | - | bool；swigluMode=1 时必须 true | - |
| quantModeOptional | 输入（标量） | - | char*，{"dynamic","static"}，默认 "static" | - |
| dstType | 输入（标量） | - | int64，{2:INT8, 34:HIFLOAT8, 35:FLOAT8_E5M2, 36:FLOAT8_E4M3FN, 40:FLOAT4_E2M1, 41:FLOAT4_E1M2} | - |
| roundModeOptional | 输入（标量） | - | char*，{"rint","round","floor","ceil","trunc"}；INT8/E5M2/E4M3FN 仅 "rint"，HIFLOAT8 仅 "round" | - |
| activateDim | 输入（标量） | - | int64，[-xDim, xDim-1]；非尾轴时禁 groupIndex 且 quantMode 仅 dynamic | - |
| swigluMode | 输入（标量） | - | int64，{0,1,2,3}，默认 0 | - |
| clampLimit / gluAlpha / gluBias | 输入（标量） | - | double：>0 且 <inf 默认 7.0 / 默认 1.702 / 默认 1.0 | - |
| **yOut** | 输出 | activateDim 为尾轴：`[X1,...,Xn, H]`；非尾轴：仅 activateDim 维减半且尾轴 <5120；FP4 输出时最后一维须为偶数 | INT8 / HIFLOAT8 / FLOAT8_E5M2 / FLOAT8_E4M3FN / FLOAT4_E2M1 / FLOAT4_E1M2 | ND |
| **scaleOut** | 输出 | 尾轴：`[X1,...,Xn]`；非尾轴：activateDim 维减半后的去尾维；static 时不计算 | FLOAT | ND |

- 全部 tensor 参数不支持非连续 Tensor。
- V1 差异：无 dstType/roundMode/activateDim/swigluMode 等 V2 参数，yOut 固定 INT8；A2 上 static→quantScale/quantOffset 为 `[1]`，dynamic→`[H/2]`；950 上 quantOffset 暂不支持。

## 3. 约束（V2 通用）

- INT32 x → weightScale 必选；非 INT32 → weightScale/activationScale/bias 禁止输入。
- FP4 输出时 yOut 最后一维须为 2 的倍数；非尾轴 activateDim 时 yOut 尾轴 ≤5120。
- groupIndex 所有元素之和 ≤ x 除尾轴外各维乘积。
- A2/A3：groupIndex 输入时 x 尾轴 ≤7232；x 最后一维必须能被 64 整除；dynamic 时 quantOffset 必须为空。
- A2/A3 上 V2 限制：x 仅 2 维、dtype 仅 INT32/BF16；groupIndex 仅 1 维且不支持空指针；dstType 仅 INT8；activateDim 仅 -1。
- 所有输入不支持 ±inf 或 nan。
- 内存上限（A2/A3）：`weightScale + bias + quantScale + quantOffset + (activationScale + scaleOut)/40 + x尾维H×10 < 192KB`。
