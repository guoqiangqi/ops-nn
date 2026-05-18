# MM 接口 FP16/BF16 输入 FP32 输出技术文档

## 1. 接口功能概述

### 1.1 数学定义

MM（Matrix Multiplication）接口实现二维矩阵乘法运算：

$$
\text{out} = \text{mat1} \times \text{mat2}
$$

其中 `mat1` 为 `(M, K)` 矩阵，`mat2` 为 `(K, N)` 矩阵，输出 `out` 为 `(M, N)` 矩阵。

### 1.2 主要用途

- 深度学习全连接层的矩阵乘法核心计算
- 线性变换、注意力机制中的投影计算
- 大语言模型推理中的 GEMM 计算

### 1.3 输入输出参数规范

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `self` (mat1) | aclTensor | `(M, K)` | 左矩阵，支持 FP16/BF16/FP32 |
| `mat2` | aclTensor | `(K, N)` | 右矩阵，支持 FP16/BF16/FP32 |
| `out` | aclTensor | `(M, N)` | 输出张量，支持 FP16/BF16/FP32 |
| `cubeMathType` | int8_t | 标量 | Cube 计算模式控制参数 |

**cubeMathType 取值说明：**

| 值 | 名称 | 说明 |
|----|------|------|
| 0 | KEEP_DTYPE | 保持输入数据类型计算 |
| 1 | ALLOW_FP32_DOWN_PRECISION | 允许 FP32 降精度 |
| 2 | USE_FP16 | 强制使用 FP16 计算 |
| 3 | USE_HF32 | 使用 HF32 模式 |
| 4 | USE_FP32_ADD | 使用 FP32 加法 |

---

## 2. 原始实现与修改后实现的对比

### 2.1 核心判断函数重命名及扩展

**原始实现（`NeedEnable3510Fp32Output`）：**

```cpp
bool NeedEnable3510Fp32Output(
    op::DataType selfDtype, op::DataType mat2Dtype, op::DataType outputDtype, int8_t cubeMathType,
    const aclTensor* bias = nullptr, bool isFusion = false)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_3510) {
        return false;
    }
    bool isSameLowPrecisionInput =
        (selfDtype == DataType::DT_FLOAT16 && mat2Dtype == DataType::DT_FLOAT16) ||
        (selfDtype == DataType::DT_BF16 && mat2Dtype == DataType::DT_BF16);
    if (!isSameLowPrecisionInput) {
        return false;
    }
    bool isLowPrecisionFp32Output = outputDtype == DataType::DT_FLOAT;
    bool isFusionAddMatmulFp32Output = isFusion && bias == nullptr && cubeMathType == USE_FP32_ADD;
    return isLowPrecisionFp32Output || isFusionAddMatmulFp32Output;
}
```

**修改后实现（`NeedEnableFp32Output`）：**

```cpp
bool NeedEnableFp32Output(
    op::DataType selfDtype, op::DataType mat2Dtype, op::DataType outputDtype, int8_t cubeMathType,
    const aclTensor* bias = nullptr, bool isFusion = false)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != NpuArch::DAV_2201 && npuArch != NpuArch::DAV_3510) {
        return false;
    }
    bool isLowPrecisionInput =
        (selfDtype == DataType::DT_FLOAT16 && mat2Dtype == DataType::DT_FLOAT16) ||
        (selfDtype == DataType::DT_BF16 && mat2Dtype == DataType::DT_BF16);
    if (!isLowPrecisionInput) {
        return false;
    }
    bool isFp32Output = outputDtype == DataType::DT_FLOAT;
    bool isFusionAddMatmulFp32Output = isFusion && bias == nullptr && cubeMathType == USE_FP32_ADD;
    return isFp32Output || isFusionAddMatmulFp32Output;
}
```

### 2.2 MatMulV3 路径中的 FP32 输出处理

**原始实现：**

```cpp
if (enableFp32Output){
    const aclTensor* mmOut =
        l0op::MatMulV3NdFp162Fp32(x1, x2, bias, transposeX1, transposeX2, offsetX, opImplModeEnum, executor);
    return mmOut;
} else if (mmOpInfo.support_info.output_dtype == DataType::DT_FLOAT &&
    ((mmOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT16 &&
      mmOpInfo.support_info.self_dtype == DataType::DT_FLOAT16) ||
     (mmOpInfo.support_info.mat2_dtype == DataType::DT_BF16 &&
      mmOpInfo.support_info.self_dtype == DataType::DT_BF16)) &&
    bias == nullptr) {
    // NzNzNd path...
}
```

**修改后实现：**

```cpp
if (enable16In32Out && npuArch == NpuArch::DAV_3510) {
    const aclTensor* mmOut =
        l0op::MatMulV3NdFp162Fp32(x1, x2, bias, transposeX1, transposeX2, offsetX, opImplModeEnum, executor);
    return mmOut;
} else if (enable16In32Out && bias == nullptr) {
    if (CheckSupportInfoFormatNzNzNd(mmOpInfo)) {
        OP_LOGD("check SocVersion, call MatMulV3NzNzNdFp162Fp32.");
        x1 = l0op::ReFormat(x1, op::Format::FORMAT_FRACTAL_NZ);
        x2 = l0op::ReFormat(x2, op::Format::FORMAT_FRACTAL_NZ);
        const aclTensor* mmOut = l0op::MatMulV3NzNzNdFp162Fp32(
            x1, x2, bias, transposeX1, transposeX2, offsetX, opImplModeEnum, executor);
        return mmOut;
    }
    const aclTensor* mmOut =
        l0op::MatMulV3NdFp162Fp32(x1, x2, bias, transposeX1, transposeX2, offsetX, opImplModeEnum, executor);
    OP_LOGI("hit matmulv3 fp16/bp16 in fp32 out case.");
    return mmOut;
}
```

### 2.3 MatMulV2 路径中的 FP32 输出处理

**原始实现：**

```cpp
} else if (
    mmOpInfo.support_info.output_dtype == DataType::DT_FLOAT &&
    ((mmOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT16 &&
      mmOpInfo.support_info.self_dtype == DataType::DT_FLOAT16) ||
     (mmOpInfo.support_info.mat2_dtype == DataType::DT_BF16 &&
      mmOpInfo.support_info.self_dtype == DataType::DT_BF16)) &&
    bias == nullptr) {
    // Split K Mode
    const aclTensor* mmOut = ...
}
```

**修改后实现：**

```cpp
} else if (enable16In32Out && bias == nullptr) {
    OP_LOGI("hit matmulv2 fp16/bp16 in fp32 out case.");
    if (mmOpInfo.support_info.self_format != mmOpInfo.support_info.mat2_format) {
        auto finalFormat = IsFormatSupportNd(x1, x2) ? op::Format::FORMAT_ND : op::Format::FORMAT_FRACTAL_NZ;
        x1 = l0op::ReFormat(x1, finalFormat);
        x2 = l0op::ReFormat(x2, finalFormat);
    }
    const aclTensor* mmOut = ...
}
```

### 2.4 K=1 特殊场景的精度提升

**原始实现：**

```cpp
} else if (ifKEqual1) {
    mmOut = l0op::Mul(selfTransdataOut, mat2TransdataOut, executor);
}
```

**修改后实现：**

```cpp
} else if (ifKEqual1) {
    if (enable16In32Out) {
        selfCastfp32 = l0op::Cast(selfTransdataOut, op::DataType::DT_FLOAT, executor);
        CHECK_RET(selfCastfp32 != nullptr, nullptr);
        mat2Castfp32 = l0op::Cast(mat2TransdataOut, op::DataType::DT_FLOAT, executor);
        CHECK_RET(mat2Castfp32 != nullptr, nullptr);
    }
    mmOut = l0op::Mul(selfCastfp32, mat2Castfp32, executor);
}
```

### 2.5 SetMmSupportDType 中的平台判断变更

**原始实现：**

```cpp
} else if (npuArch == NpuArch::DAV_3510 && lowPrecisionInput &&
    (mmOpInfo.ori_info.output_dtype == DataType::DT_FLOAT)) {
    mmOpInfo.support_info.output_dtype = DataType::DT_FLOAT;
}
```

**修改后实现：**

```cpp
} else if (IsInputSupportFp32() && lowPrecisionInput && (mmOpInfo.ori_info.output_dtype == DataType::DT_FLOAT)) {
    mmOpInfo.support_info.output_dtype = DataType::DT_FLOAT;
}
```

---

## 3. 关键代码变更说明

### 3.1 `NeedEnable3510Fp32Output` → `NeedEnableFp32Output` 重构

**技术原理：** 原函数名 `NeedEnable3510Fp32Output` 硬编码了 3510 平台，限制了功能扩展。新函数名 `NeedEnableFp32Output` 更通用，同时将平台判断从仅支持 `DAV_3510` 扩展为同时支持 `DAV_2201`（A2）和 `DAV_3510`（A3）。

**实现思路：** 通过 `GetCurrentPlatformInfo().GetCurNpuArch()` 获取当前 NPU 架构，判断是否为支持 16in32out 的平台。

**必要性：** A2（DAV_2201）平台同样具备 16 位输入 32 位输出的 Cube 计算能力，需要统一支持。

### 3.2 MatMulV3 路径 FP32 输出条件简化

**技术原理：** 原始实现中，FP32 输出路径的判断条件冗长，直接比较 dtype 枚举值。修改后使用 `enable16In32Out` 统一判断，同时区分 DAV_3510（走 `MatMulV3NdFp162Fp32` 原生路径）和其他支持平台。在非 DAV_3510 平台的 16in32out 路径中，还增加了 `CheckSupportInfoFormatNzNzNd` 子分支判断：若支持 NzNzNd 格式，先 ReFormat 到 FRACTAL_NZ 再调用 `MatMulV3NzNzNdFp162Fp32`；否则直接调用 `MatMulV3NdFp162Fp32`。

**实现思路：** DAV_3510 平台有专用的硬件加速路径，直接调用 `MatMulV3NdFp162Fp32`。其他支持平台（如 DAV_2201）在 bias==nullptr 时，根据格式支持情况选择 NzNzNd 或 ND 路径。

**必要性：** 简化条件判断逻辑，减少代码重复，提高可维护性。NzNzNd 子分支确保在特定格式下获得最优性能。

### 3.3 MatMulV2 路径格式一致性检查

**技术原理：** 在 Split K 模式（MatMulV2 路径）下，当 self 和 mat2 的存储格式不一致时（如一个 ND 一个 NZ），直接计算会导致错误。新增格式一致性检查，在计算前将两者统一到相同格式。

**实现思路：** 检查 `self_format != mat2_format` 时，根据 `IsFormatSupportNd` 判断是否支持 ND 格式，选择统一的目标格式后调用 `l0op::ReFormat` 进行格式转换。

**必要性：** 16in32out 场景下，V2 路径对输入格式一致性有严格要求，不一致格式会导致计算结果错误或运行时异常。

### 3.4 K=1 场景精度提升

**技术原理：** 当 K=1 时，矩阵乘法退化为逐元素乘法（`l0op::Mul`）。原始实现直接对 FP16/BF16 输入执行 Mul 操作，结果仍为低精度类型。修改后在 16in32out 场景下，先将输入 Cast 到 FP32，再执行 Mul，确保输出精度。

**实现思路：** 通过 `enable16In32Out` 判断是否需要升精度，若需要则先调用 `l0op::Cast` 将两个输入张量转为 `DT_FLOAT`，再执行 `l0op::Mul`。

**必要性：** K=1 是矩阵乘法的退化场景，如果不做精度提升，即使最终输出要求 FP32，中间计算仍在低精度下进行，导致精度损失。注意此变更仅限于 `ExecMmOpWithBias` 函数，`MatmulCommonProcess` 和 `ExecMmOpWithTrans` 中的 K=1 路径未做此修改（因这两个函数在 16in32out 场景下通常不会被调用到 K=1 分支）。

### 3.5 `SetMmSupportDType` 平台判断通用化

**技术原理：** 原始实现硬编码 `npuArch == NpuArch::DAV_3510` 判断是否支持低精度输入 FP32 输出。修改后使用 `IsInputSupportFp32()` 函数统一判断，该函数内部会根据实际平台能力返回结果。

**实现思路：** `IsInputSupportFp32()` 封装了平台能力判断逻辑，支持 DAV_2201 和 DAV_3510 等多个平台。

**必要性：** 避免在每个需要平台判断的地方硬编码架构类型，提高代码的可扩展性和可维护性。

---

## 4. 性能影响分析

### 4.1 计算效率

| 场景 | 原始实现 | 修改后实现 | 影响 |
|------|----------|------------|------|
| MatMulV3 FP16→FP32 | 仅 DAV_3510 支持 | DAV_2201 + DAV_3510 支持 | A2 平台新增能力，无性能回退 |
| MatMulV2 FP16→FP32 | 无格式检查 | 新增格式一致性检查 | 极少量 ReFormat 开销 |
| K=1 场景 | 低精度 Mul | Cast→FP32→Mul | 额外 2 次 Cast 操作 |

### 4.2 内存占用

| 变更点 | 额外内存开销 | 说明 |
|--------|-------------|------|
| K=1 场景 Cast | 2 × 输入张量大小 × 2 | FP16→FP32 每个张量翻倍 |
| 格式一致性 ReFormat | 取决于张量大小和格式 | 仅在格式不一致时触发 |

### 4.3 功耗影响

- 16in32out 场景下 Cube 计算单元以 FP32 精度运行，相比 FP16 计算功耗略有增加
- A2 平台新增支持后，整体计算量不变，功耗影响可忽略

---

## 5. 潜在风险及应对措施

### 5.1 精度损失风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| BF16 输入精度 | BF16 仅 7 位尾数，Cast 到 FP32 后精度不会提升，但可避免累加溢出 | 测试用例设置合理精度容差（rtol=0.005, atol=0.005） |
| K=1 场景 Cast 精度 | FP16→FP32 Cast 本身无损，BF16→FP32 也无损 | 无额外风险 |

### 5.2 性能退化风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| K=1 场景额外 Cast | 两次 Cast 操作增加延迟 | K=1 场景本身计算量极小，Cast 开销占比低 |
| 格式一致性 ReFormat | 额外格式转换开销 | 仅在格式不一致时触发，正常场景无影响 |

### 5.3 兼容性风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| 旧平台不支持 | 非 DAV_2201/DAV_3510 平台不触发 16in32out | `NeedEnableFp32Output` 内部有平台判断，自动降级 |
| API 接口变更 | 函数名从 `NeedEnable3510Fp32Output` 改为 `NeedEnableFp32Output` | 头文件同步更新，所有调用点已迁移 |
| 配置文件变更 | mat_mul_v3_binary.json 新增 FP16→FP32 和 BF16→FP32 二进制配置 | 新增配置不影响已有配置，向后兼容 |

### 5.4 回滚机制

如需回滚，需恢复以下文件：
1. `matmul/common/op_host/op_api/matmul_util.h` - 恢复函数声明
2. `matmul/common/op_host/op_api/matmul_util.cpp` - 恢复原始判断逻辑
3. `matmul/mat_mul_v3/op_host/config/ascend910b/mat_mul_v3_binary.json` - 移除新增配置项
4. `matmul/mat_mul_v3/op_host/config/ascend910_93/mat_mul_v3_binary.json` - 移除新增配置项
5. `matmul/mat_mul_v3/tests/ut/op_host/test_aclnn_mm.cpp` - 移除新增测试用例

---

## 6. 新增测试用例

| 测试名称 | 输入类型 | 输出类型 | cubeMathType | 说明 |
|----------|----------|----------|--------------|------|
| `mm_V3_FP16_FP16_FP32_KEEP_DTYPE` | FP16×FP16 | FP32 | KEEP_DTYPE | V3 大尺寸路径 |
| `mm_V2_FP16_FP16_FP32_KEEP_DTYPE` | FP16×FP16 | FP32 | KEEP_DTYPE | V2 路径 |
| `mm_V3_BF16_BF16__FP32_KEEP_DTYPE` | BF16×BF16 | FP32 | KEEP_DTYPE | V3 大尺寸路径 BF16 |
| `mm_V2_BF16_BF16_FP32_KEEP_DTYPE` | BF16×BF16 | FP32 | KEEP_DTYPE | V2 路径 BF16 |
