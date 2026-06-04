# AddRmsNormQuantV2 需求分析文档

## 1. 算子概述

AddRmsNormQuantV2 是在 AddRmsNormQuant (V1) 基础上的增强版本，新增了对 RmsNorm 归一化中间结果（不含 beta）的可选输出能力。

## 2. 与 V1 的差异

| 对比项 | V1 (AddRmsNormQuant) | V2 (AddRmsNormQuantV2) |
|--------|----------------------|------------------------|
| 输入 | x1, x2, gamma, scales1, scales2?, zp1?, zp2?, beta? | 同 V1 + output_res（通过 rmsNormOut 是否为空隐式控制） |
| 输出 | y1, y2, x | y1, y2, x?, resOut?（可选，由 output_res 控制） |
| resOut | 无 | 量化前的 RmsNorm 结果（不含 beta） |
| 目标架构 | 910B/910_93/310P/950(RegBase) | arch35 (950 RegBase) only |

## 3. 输入/输出定义

### 3.1 输入

| 参数名 | 必选/可选 | 数据类型 | 说明 |
|--------|-----------|----------|------|
| x1 | 必选 | FLOAT16, BFLOAT16 | 源数据张量 |
| x2 | 必选 | FLOAT16, BFLOAT16 | 源数据张量，shape 同 x1 |
| gamma | 必选 | FLOAT16, BFLOAT16 | RmsNorm 权重 |
| scales1 | 必选 | FLOAT32, BFLOAT16, FLOAT16 | y1 量化 scale |
| scales2Optional | 可选 | 同 scales1 | y2 量化 scale |
| zeroPoints1Optional | 可选 | INT32, BFLOAT16, FLOAT, FLOAT16 | y1 量化 offset |
| zeroPoints2Optional | 可选 | 同 zp1 | y2 量化 offset |
| betaOptional | 可选 | FLOAT16, BFLOAT16 | RmsNorm 偏置项 |

### 3.2 输出

| 参数名 | 必选/可选 | 数据类型 | 说明 |
|--------|-----------|----------|------|
| y1Out | 必选 | INT8 | 量化输出 1 |
| y2Out | 必选 | INT8 | 量化输出 2（scales2 为空时输出无效） |
| xOut | 可选 | FLOAT16, BFLOAT16 | x1+x2 的和 |
| rmsNormOut (resOut) | 可选 | FLOAT16, BFLOAT16 | RmsNorm 结果（不含 beta） |

### 3.3 属性

| 属性名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| axis | int64 | -1 | 量化轴（当前仅支持 -1） |
| epsilon | double | 1e-6 | 防止除零 |
| divMode | bool | true | 量化算法选择（除法/乘法） |

## 4. 工作模式

V2 通过 `xOut` 和 `rmsNormOut` 的空/非空组合确定工作模式：

| 模式 | betaOptional | xOut | rmsNormOut | 说明 |
|------|-------------|------|------------|------|
| Mode 0 (postRmsNormQuant) | 非空 | 非空 | 空 | 含 beta 的完整 RmsNorm + 量化，输出 x |
| Mode 1 (preRmsNormQuant) | 空 | 空 | 非空 | 不含 beta 的 RmsNorm 输出 + 量化 |
| V1 兼容模式 | 可选 | 非空 | 空 | 降级到 V1 路径 |

## 5. 计算公式

```
x = x1 + x2
rms = sqrt(mean(x^2) + epsilon)
rstd = 1.0 / rms
y_norm = x * rstd * gamma              # RmsNorm 结果（不含 beta）
rmsNormOut = y_norm                    # 可选输出（Mode 1 时输出）
y = y_norm + beta                      # 含 beta（Mode 0 时）
y = y_norm                             # 不含 beta（Mode 1 时）

# 量化（divMode=true）
y1 = round(y / scales1 + zeroPoints1)
y2 = round(y / scales2 + zeroPoints2)

# 量化（divMode=false）
y1 = round(y * scales1 + zeroPoints1)
y2 = round(y * scales2 + zeroPoints2)
```

## 6. 目标平台

- **仅 arch35**（Ascend 950 RegBase 架构）
- 不修改 V1 的任何实现

## 7. 精度要求

- 满足精度 2.0 标准
- 参考 `ops-precision-standard` skill 中各 dtype 的 atol/rtol 要求

## 8. 性能要求

- 与 A2/A3 相比，等带宽算力持平
- V2 新增 resOut 输出不应显著影响主路径性能

## 9. 现有代码分析

### 9.1 已有 V2 骨架

| 文件 | 状态 | 说明 |
|------|------|------|
| `op_host/add_rms_norm_quant_v2_def.cpp` | ✅ 已有 | 算子注册（910b/910_93/310p），缺少 ascend950 config |
| `op_host/CMakeLists.txt` | ✅ 已有 | 依赖 add_rms_norm_quant |
| `op_host/op_api/aclnn_add_rms_norm_quant_v2.{h,cpp}` | ✅ 已有 | 完整 ACLNN 接口，含 V1/V2 路由 |
| `op_kernel/add_rms_norm_quant_v2.cpp` | ✅ 已有 | 非 RegBase kernel 入口（910B/910_93） |
| `docs/aclnnAddRmsNormQuantV2.md` | ✅ 已有 | 完整 API 文档 |

### 9.2 待实现（arch35）

| 文件 | 说明 |
|------|------|
| `op_host/add_rms_norm_quant_v2_infershape.cpp` | InferShape（含 resOut 可选输出） |
| `op_host/add_rms_norm_quant_v2_tiling.cpp` | V2 RegBase Tiling |
| `op_host/add_rms_norm_quant_v2_tiling.h` | V2 Tiling 头文件 |
| `op_kernel/arch35/add_rms_norm_quant_v2_regbase*.h` | arch35 RegBase kernel（含 resOut 输出） |
| `op_kernel/CMakeLists.txt` | Kernel 构建配置 |
| `op_host/add_rms_norm_quant_v2_def.cpp` | 补充 ascend950 config |

## 10. V1 代码复用分析

- **Tiling**: V1 `add_rms_norm_quant_tiling.cpp` 已包含 `Tiling4AddRmsNormQuantV2` 和 `IMPL_OP_OPTILING(AddRmsNormQuantV2)`，但仅覆盖非 RegBase 路径。需新增 RegBase 路径。
- **TilingData**: V1 `add_rms_norm_quant_tiling.h` 已注册 `REGISTER_TILING_DATA_CLASS(AddRmsNormQuantV2, AddRMSNormQuantTilingData)`。V2 RegBase 需注册对应的 RegbaseTilingData。
- **Kernel**: V1 arch35 RegBase kernel 不含 resOut 参数。V2 需新增带 resOut 的 RegBase kernel 类。
- **op_api**: V2 ACLNN 层已完整实现，含 V1/V2 路由逻辑，无需修改。
