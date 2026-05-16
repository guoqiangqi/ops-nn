# ADDMM 接口 FP16/BF16 输入 FP32 输出技术文档

## 1. 接口功能概述

### 1.1 数学定义

ADDMM（Add Matrix Multiplication）接口实现矩阵乘法与偏置加法的融合运算：

$$
\text{out} = \beta \cdot \text{self} + \alpha \cdot (\text{mat1} \times \text{mat2})
$$

其中 `mat1` 为 `(M, K)` 矩阵，`mat2` 为 `(K, N)` 矩阵，`self` 为偏置张量（shape 为 `(M, N)` 或可广播形状），`alpha` 和 `beta` 为标量缩放系数。

### 1.2 主要用途

- 深度学习全连接层：`y = Wx + b` 的融合计算
- 残差连接中的线性变换与偏置融合
- 大语言模型中 MLP 层的 gate/up/down 投影计算

### 1.3 输入输出参数规范

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `self` (bias) | aclTensor | `(M, N)` 或可广播 | 偏置张量，支持 FP16/BF16/FP32 |
| `mat1` | aclTensor | `(M, K)` | 左矩阵，支持 FP16/BF16/FP32 |
| `mat2` | aclTensor | `(K, N)` | 右矩阵，支持 FP16/BF16/FP32 |
| `beta` | aclScalar | 标量 | self 的缩放系数 |
| `alpha` | aclScalar | 标量 | 矩阵乘法结果的缩放系数 |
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

### 2.1 GemmV3 融合路径扩展

**原始实现：**

```cpp
aclnnStatus Impl() override{
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    bool isSupportNpuArch = (npuArch == NpuArch::DAV_2201);
    if (CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) && isSupportNpuArch) {
        auto outGemmV3 = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor);
        CHECK_RET(outGemmV3 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = outGemmV3;
        return ACLNN_SUCCESS;
    }
    // ... 后续分解路径
}
```

**修改后实现：**

```cpp
aclnnStatus Impl() override{
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    bool isSupportNpuArch = (npuArch == NpuArch::DAV_2201);
    bool enable16In32Out = NeedEnableFp32Output(
        matA->GetDataType(), matB->GetDataType(), output->GetDataType(), cubeMathType);
    bool needBroadcast = CheckAddmmTensorShapeNeedBroadcast(matA, matB, bias);
    // A2/A3上对于 16in32out,且不需要broadcast场景 直接走gemmV3
    if ((CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) ||
        (enable16In32Out && !needBroadcast)) && isSupportNpuArch) {
        auto outGemmV3 = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor);
        CHECK_RET(outGemmV3 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = outGemmV3;
        return ACLNN_SUCCESS;
    }
    // ... 后续分解路径
}
```

### 2.2 新增 Bias 合法性校验

**原始实现：**

```cpp
aclnnStatus aclnnAddmmGetWorkspaceSize(
    // ... 参数检查
    auto ret = CheckInputParams(addmmTensor, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 直接创建 Executor
```

**修改后实现：**

```cpp
aclnnStatus aclnnAddmmGetWorkspaceSize(
    // ... 参数检查
    auto ret = CheckInputParams(addmmTensor, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(Check16In32OutWithBiasValid(mat1->GetDataType(), mat2->GetDataType(), out->GetDataType(), self), ACLNN_ERR_PARAM_INVALID);
    // 创建 Executor
```

### 2.3 cube_util.cpp 中 Broadcast 检查重构

**原始实现：**

```cpp
if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201) {
    if (dimNum != selfDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "when cubeMathType = 4:USE_FP32_ADD, do not support self's dimnum != matmul out's dimnum.");
        return false;
    }
    const op::Shape selfShape = self->GetViewShape();
    const op::Shape mat1Shape = mat1->GetViewShape();
    const op::Shape mat2Shape = mat2->GetViewShape();
    if (dimNum == 3UL) {
        OP_CHECK(selfShape[0] == mat1Shape[0] && selfShape[1] == mat1Shape[1] && selfShape[2] == mat2Shape[2],
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "when cubeMathType = 4:USE_FP32_ADD, self shape should equal to matmul out shape."),
            return false);
    } else if (dimNum == 2UL) {
        OP_CHECK(selfShape[0] == mat1Shape[0] && selfShape[1] == mat2Shape[1],
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "when cubeMathType = 4:USE_FP32_ADD, self shape should equal to matmul out shape."),
            return false);
    }
}
```

**修改后实现：**

```cpp
if (npuArch == NpuArch::DAV_2201) {
    bool needBroadcast = CheckAddmmTensorShapeNeedBroadcast(mat1, mat2, self);
    OP_CHECK(!needBroadcast,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "when cubeMathType = 4:USE_FP32_ADD, do not support broadcast between self and mmout."),
        return false);
}
```

### 2.4 新增辅助函数

**`CheckAddmmTensorShapeNeedBroadcast`：**

```cpp
bool CheckAddmmTensorShapeNeedBroadcast(const aclTensor* mat1, const aclTensor* mat2, const aclTensor* self)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    uint64_t dimNum = mat1->GetViewShape().GetDimNum();
    uint64_t selfDimNum = self->GetViewShape().GetDimNum();
    if (dimNum != selfDimNum) {
        OP_LOGI("self's dimnum != matmul out's dimnum.");
        return true;
    }
    const op::Shape selfShape = self->GetViewShape();
    const op::Shape mat1Shape = mat1->GetViewShape();
    const op::Shape mat2Shape = mat2->GetViewShape();
    if (dimNum == 3UL) {
        OP_CHECK(selfShape[0] == mat1Shape[0] && selfShape[1] == mat1Shape[1] && selfShape[2] == mat2Shape[2],
            OP_LOGI("self shape not equal to matmul out shape."),
            return true);
    } else if (dimNum == 2UL) {
        OP_CHECK(selfShape[0] == mat1Shape[0] && selfShape[1] == mat2Shape[1],
            OP_LOGI("self shape not equal to matmul out shape."),
            return true);
    }
    return false;
}
```

**`Check16In32OutWithBiasValid`：**

```cpp
bool Check16In32OutWithBiasValid(
    op::DataType selfDtype, op::DataType mat2Dtype, op::DataType outputDtype, const aclTensor* bias)
{
    bool isFp32Output = outputDtype == DataType::DT_FLOAT;
    if (!isFp32Output) {
        return true;
    }
    bool isLowPrecisionInput =
        (selfDtype == DataType::DT_FLOAT16 && mat2Dtype == DataType::DT_FLOAT16) ||
        (selfDtype == DataType::DT_BF16 && mat2Dtype == DataType::DT_BF16);
    if (isLowPrecisionInput && bias != nullptr) {
        op::DataType biasDataType = bias->GetDataType();
        return biasDataType == selfDtype || biasDataType == DataType::DT_FLOAT;
    }
    return true;
}
```

---

## 3. 关键代码变更说明

### 3.1 GemmV3 融合路径扩展支持 16in32out

**技术原理：** 原始实现中，GemmV3 融合路径仅在 `CheckGemmV3WithAlphaBeta` 返回 true 时触发。修改后，当检测到 16in32out 场景且不需要 broadcast 时，也直接走 GemmV3 融合路径。

**实现思路：** 通过 `NeedEnableFp32Output` 判断是否为 16in32out 场景，通过 `CheckAddmmTensorShapeNeedBroadcast` 判断 self 与 mmout 是否需要 broadcast。两者同时满足时，走 GemmV3 融合路径可获得更优性能。

**必要性：** 16in32out 场景下，GemmV3 融合路径可以利用硬件的 FP32 输出能力，避免分解为 Muls + Matmul + Add 三步操作，减少中间结果写回和精度损失。

### 3.2 Bias 合法性校验

**技术原理：** 在 16in32out 场景下（输入 FP16/BF16，输出 FP32），如果 bias（self）存在，其数据类型必须与输入类型一致或为 FP32。否则会导致 GemmV3 融合路径中的类型不匹配错误。

**实现思路：** 新增 `Check16In32OutWithBiasValid` 函数，在 `aclnnAddmmGetWorkspaceSize` 入口处校验。当输出为 FP32 且输入为低精度类型时，检查 bias 的 dtype 是否为输入类型或 FP32。

**必要性：** 防止不合法的 bias 类型组合进入计算流程，提前报错避免运行时异常。

### 3.3 Broadcast 检查重构

**技术原理：** 原始实现中，`CheckCubeMathTypeForAddMm` 函数内嵌了详细的 broadcast 检查逻辑，代码冗长且与 `CheckAddmmTensorShapeNeedBroadcast` 功能重复。

**实现思路：** 将 broadcast 检查逻辑抽取为独立函数 `CheckAddmmTensorShapeNeedBroadcast`，在 `CheckCubeMathTypeForAddMm` 中调用该函数。同时将错误日志级别从 `OP_LOGE` 改为 `OP_LOGI`（在检查函数内部），使日志语义更准确。

**必要性：** 代码复用，减少重复逻辑。`CheckAddmmTensorShapeNeedBroadcast` 同时被 Addmm 的 `Impl` 方法和 `CheckCubeMathTypeForAddMm` 使用。

### 3.4 GemmV3 配置文件新增

**技术原理：** GemmV3 二进制配置文件（`gemm_v3_binary.json`）定义了硬件支持的算子二进制变体。新增 FP16→FP32 和 BF16→FP32 的配置项，使 GemmV3 融合路径能够正确匹配和调度。

**实现思路：** 在 `ascend910b` 和 `ascend910_93` 两个平台的配置文件中，新增以下二进制配置：
- `GemmV3_ND_ND_ND_ND_FP16_FP16_FP16_FP32`：FP16 输入 FP32 输出
- `GemmV3_ND_ND_ND_ND_BF16_BF16_BF16_FP32`：BF16 输入 FP32 输出
- `GemmV3_ND_ND_ND_ND_FP32_FP32_FP32_FP32`：FP32 输入 FP32 输出

**必要性：** 没有对应的二进制配置，GemmV3 融合路径无法被调度执行。

---

## 4. 性能影响分析

### 4.1 计算效率

| 场景 | 原始实现 | 修改后实现 | 影响 |
|------|----------|------------|------|
| 16in32out 无 broadcast | Muls+Matmul+Add 三步 | GemmV3 融合单步 | 显著提升，减少 2 次中间写回 |
| 16in32out 有 broadcast | Muls+Matmul+Add 三步 | 保持三步分解 | 无变化 |
| USE_FP32_ADD 场景 | 逐维度检查 broadcast | 统一函数检查 | 检查开销略减 |

### 4.2 内存占用

| 变更点 | 额外内存开销 | 说明 |
|--------|-------------|------|
| GemmV3 融合 | 减少中间结果 | 融合后无需存储 Muls 和 Matmul 中间结果 |
| Bias 校验 | 无 | 仅参数检查，无内存开销 |

### 4.3 功耗影响

- GemmV3 融合路径减少数据搬运次数，降低功耗
- 16in32out 场景下 Cube 计算单元以 FP32 精度运行，单次计算功耗略增但总次数减少

---

## 5. 潜在风险及应对措施

### 5.1 精度损失风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| GemmV3 融合精度 | 融合路径的累加精度可能与分解路径略有差异 | 测试用例设置合理精度容差（rtol=0.001~0.005） |
| Bias 类型限制 | 16in32out 场景下 bias 仅支持与输入同类型或 FP32 | `Check16In32OutWithBiasValid` 提前校验并报错 |

### 5.2 性能退化风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| Broadcast 场景回退 | 有 broadcast 时仍走分解路径，无性能提升 | 分解路径已优化，性能可接受 |
| GemmV3 调度失败 | 二进制配置不匹配时回退到分解路径 | 配置文件已覆盖主流场景 |

### 5.3 兼容性风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| 新增 bias 校验 | 原本可通过的不合法 bias 类型现在会被拒绝 | 这是正确的严格化，不构成兼容性问题 |
| cube_util.cpp 重构 | `CheckCubeMathTypeForAddMm` 行为不变，仅内部实现重构 | 接口行为完全兼容 |
| GemmV3 配置新增 | 新增二进制配置不影响已有配置 | 向后兼容 |

### 5.4 回滚机制

如需回滚，需恢复以下文件：
1. `matmul/mat_mul_v3/op_host/op_api/aclnn_addmm.cpp` - 恢复原始 GemmV3 判断逻辑，移除 bias 校验
2. `matmul/common/op_host/op_api/cube_util.cpp` - 恢复内联 broadcast 检查
3. `matmul/common/op_host/op_api/matmul_util.cpp` - 移除 `CheckAddmmTensorShapeNeedBroadcast` 和 `Check16In32OutWithBiasValid`
4. `matmul/common/op_host/op_api/matmul_util.h` - 移除新增函数声明
5. `matmul/gemm_v3/op_host/config/ascend910b/gemm_v3_binary.json` - 移除新增配置
6. `matmul/gemm_v3/op_host/config/ascend910_93/gemm_v3_binary.json` - 移除新增配置
7. `matmul/mat_mul_v3/tests/ut/op_host/test_aclnn_addmm.cpp` - 移除新增测试用例

---

## 6. 新增测试用例

| 测试名称 | 输入类型 | 输出类型 | cubeMathType | 说明 |
|----------|----------|----------|--------------|------|
| `addmm_16in32out_fp16_fp16_fp32_basic` | FP16×FP16 | FP32 | KEEP_DTYPE | 基本场景 |
| `addmm_16in32out_bf16_bf16_fp32_basic` | BF16×BF16 | FP32 | KEEP_DTYPE | 基本场景 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_use_hf32` | FP16×FP16 | FP32 | USE_HF32 | HF32 模式 |
| `addmm_16in32out_bf16_bf16_fp32_use_hf32` | BF16×BF16 | FP32 | USE_HF32 | HF32 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_allow_fp32_down_precision` | FP16×FP16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度允许 |
| `addmm_16in32out_bf16_bf16_fp32_allow_fp32_down_precision` | BF16×BF16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_2d_bias` | FP16×FP16 | FP32 | KEEP_DTYPE | 2D bias |
| `addmm_16in32out_bf16_bf16_fp32_2d_bias` | BF16×BF16 | FP32 | KEEP_DTYPE | 2D bias BF16 |
| `addmm_16in32out_fp16_fp16_fp32_1xn_bias` | FP16×FP16 | FP32 | KEEP_DTYPE | 1×N bias |
| `addmm_16in32out_bf16_bf16_fp32_1xn_bias` | BF16×BF16 | FP32 | KEEP_DTYPE | 1×N bias BF16 |
| `addmm_16in32out_fp16_fp16_fp32_beta0` | FP16×FP16 | FP32 | KEEP_DTYPE | beta=0 |
| `addmm_16in32out_bf16_bf16_fp32_beta0` | BF16×BF16 | FP32 | KEEP_DTYPE | beta=0 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_alpha_not_one` | FP16×FP16 | FP32 | KEEP_DTYPE | alpha=2.5 |
| `addmm_16in32out_bf16_bf16_fp32_alpha_not_one` | BF16×BF16 | FP32 | KEEP_DTYPE | alpha=2.5 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_alpha0` | FP16×FP16 | FP32 | KEEP_DTYPE | alpha=0 |
| `addmm_16in32out_fp16_fp16_fp32_not_contiguous` | FP16×FP16 | FP32 | KEEP_DTYPE | 非连续内存 |
| `addmm_16in32out_bf16_bf16_fp32_not_contiguous` | BF16×BF16 | FP32 | KEEP_DTYPE | 非连续 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_inplace` | FP16×FP16 | - | KEEP_DTYPE | Inplace 操作 |
| `addmm_16in32out_bf16_bf16_fp32_inplace` | BF16×BF16 | - | KEEP_DTYPE | Inplace BF16 |
| `addmm_16in32out_fp16_fp16_fp32_use_fp32_add` | FP16×FP16 | FP16 | USE_FP32_ADD | FP32 加法 |
| `addmm_16in32out_bf16_bf16_fp32_use_fp32_add` | BF16×BF16 | BF16 | USE_FP32_ADD | FP32 加法 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_k1_special` | FP16×FP16 | FP32 | KEEP_DTYPE | K=1 特殊 |
| `addmm_16in32out_bf16_bf16_fp32_k1_special` | BF16×BF16 | FP32 | KEEP_DTYPE | K=1 BF16 |
| `addmm_16in32out_fp16_fp16_fp32_empty_tensor` | FP16×FP16 | FP32 | KEEP_DTYPE | 空 Tensor |
