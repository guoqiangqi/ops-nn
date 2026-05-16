# BMM 接口 FP16/BF16 输入 FP32 输出技术文档

## 1. 接口功能概述

### 1.1 数学定义

BMM（Batch Matrix Multiplication）接口实现批量二维矩阵乘法运算：

$$
\text{out}[i] = \text{batch1}[i] \times \text{batch2}[i], \quad i = 0, 1, \ldots, B-1
$$

其中 `batch1` 为 `(B, M, K)` 张量，`batch2` 为 `(B, K, N)` 张量，输出 `out` 为 `(B, M, N)` 张量，`B` 为 batch 维度。

### 1.2 主要用途

- Transformer 注意力机制中的批量 Q×K^T 和 Attention×V 计算
- 批量线性变换
- 多头注意力（Multi-Head Attention）核心计算

### 1.3 输入输出参数规范

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `self` (batch1) | aclTensor | `(B, M, K)` | 左矩阵批次，支持 FP16/BF16/FP32 |
| `mat2` (batch2) | aclTensor | `(B, K, N)` | 右矩阵批次，支持 FP16/BF16/FP32 |
| `out` | aclTensor | `(B, M, N)` | 输出张量，支持 FP16/BF16/FP32 |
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

### 2.1 核心判断函数调用更新

**原始实现：**

```cpp
bool enable3510Fp32Output = NeedEnable3510Fp32Output(
    self->GetDataType(), mat2->GetDataType(), out->GetDataType(), cubeMathType);
```

**修改后实现（`GetBatchMatmulOp` 内部调用）：**

```cpp
bool enable16In32Out = NeedEnableFp32Output(
    matmulOpInfo.support_info.self_dtype, matmulOpInfo.support_info.mat2_dtype,
    matmulOpInfo.support_info.output_dtype, KEEP_DTYPE, bias);
```

**修改后实现（`CheckDtypeValidWeightNz` 等外部调用）：**

```cpp
bool enable16In32Out = NeedEnableFp32Output(
    self->GetDataType(), mat2->GetDataType(), out->GetDataType(), cubeMathType);
```

> **注意：** `GetBatchMatmulOp` 内部使用 `matmulOpInfo.support_info.*` 而非原始 tensor 的 `GetDataType()`，且第4个参数传 `KEEP_DTYPE` 而非 `cubeMathType`，第5个参数显式传入 `bias`。

### 2.2 BatchMatMul 主计算路径中的 FP32 输出处理

**原始实现：**

```cpp
if (enable16In32Out) {
    OP_LOGI("Hit batch_mat_mul_v3 fp16/bf16 in - fp32 out scenario.");
    bmmOpOut = l0op::BatchMatMulV3NdFp16Bf162Fp32(
        selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX, matmulOpInfo.enableHf32, executor);
} else if (enable3510Fp32Output) {
    OP_LOGI("Hit batch_mat_mul_v3 fp16/bf16 in - fp32 out 3510 scenario.");
    bmmOpOut = l0op::BatchMatMulV3NdFp16Bf162Fp32(
        selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX, matmulOpInfo.enableHf32, executor);
} else {
    OP_LOGI("Hit BatchMatMulV3Nd scenario.");
    bmmOpOut = l0op::BatchMatMulV3Nd(...);
}
```

**修改后实现：**

```cpp
if (enable16In32Out) {
    OP_LOGI("Hit batch_mat_mul_v3 fp16/bf16 in - fp32 out scenario.");
    bmmOpOut = l0op::BatchMatMulV3NdFp16Bf162Fp32(
        selfTransdata, mat2Transdata, bias, nullptr, adjX1, adjX2, offsetX, matmulOpInfo.enableHf32, executor);
} else {
    OP_LOGI("Hit BatchMatMulV3Nd scenario.");
    bmmOpOut = l0op::BatchMatMulV3Nd(...);
}
```

### 2.3 BF16 输入类型路径合并

**原始实现：**

```cpp
if (matmulOpInfo.support_info.self_dtype == op::DataType::DT_FLOAT16) {
    if (matmulOpInfo.support_info.output_dtype == op::DataType::DT_FLOAT16) {
        // FP16 输入 FP16 输出场景
    }
} else {
    // 输入是FP32/BF16,输出是FP32/BF16的场景
    bmmOpOut = l0op::BatchMatMulNd(...);
}
```

**修改后实现：**

```cpp
if (matmulOpInfo.support_info.self_dtype == op::DataType::DT_FLOAT16 ||
    matmulOpInfo.support_info.self_dtype == op::DataType::DT_BF16) {
    if (matmulOpInfo.support_info.output_dtype == op::DataType::DT_FLOAT16) {
        // FP16 输入 FP16 输出场景
    }
} else {
    // 输入是FP32,输出是FP32/BF16的场景
    bmmOpOut = l0op::BatchMatMulNd(...);
}
```

### 2.4 K=1 特殊场景精度提升

**原始实现（ExecBatchMatmulOpWithBiasAndAttrs）：**

```cpp
} else if (ifKEqual1) {
    bmmOpOut = l0op::Mul(selfTransdata, mat2Transdata, executor);
}
```

**修改后实现：**

```cpp
bool enable16In32Out = NeedEnableFp32Output(
    self->GetDataType(), mat2->GetDataType(), out->GetDataType(), cubeMathType, bias);
auto selfCastfp32 = selfTransdata;
auto mat2Castfp32 = mat2Transdata;
// ...
} else if (ifKEqual1) {
    if (enable16In32Out) {
        selfCastfp32 = l0op::Cast(selfTransdata, op::DataType::DT_FLOAT, executor);
        CHECK_RET(selfCastfp32 != nullptr, nullptr);
        mat2Castfp32 = l0op::Cast(mat2Transdata, op::DataType::DT_FLOAT, executor);
        CHECK_RET(mat2Castfp32 != nullptr, nullptr);
    }
    bmmOpOut = l0op::Mul(selfCastfp32, mat2Castfp32, executor);
}
```

### 2.5 WeightNz 路径中的函数名更新

**原始实现：**

```cpp
bool enable3510Fp32Output = NeedEnable3510Fp32Output(
    self->GetDataType(), mat2->GetDataType(), out->GetDataType(), cubeMathType);
// ...
if (enable3510Fp32Output) {
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
} else {
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
}
```

**修改后实现：**

```cpp
bool enable16In32Out = NeedEnableFp32Output(
    self->GetDataType(), mat2->GetDataType(), out->GetDataType(), cubeMathType);
// ...
if (enable16In32Out) {
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST, return false);
} else {
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_WEIGHTNZ, return false);
}
```

### 2.6 `GetBatchMatmulOp` 的 `isBaddbmm` 参数移除

**原始实现：**

```cpp
bmmOpOut = GetBatchMatmulOp(
    selfTransdata, mat2Transdata, bias, matmulOpInfo, adjX1, adjX2, 0, executor, isBaddbmm);
```

**修改后实现：**

```cpp
bmmOpOut = GetBatchMatmulOp(
    selfTransdata, mat2Transdata, bias, matmulOpInfo, adjX1, adjX2, 0, executor);
```

> **注意：** `isBaddbmm` 参数仅从 `GetBatchMatmulOp` 函数中移除。该参数仍存在于 `ExecBatchMatmulOpWithBiasAndAttrs`、`ExecBmmOpWithBias`、`ExecBmmOp`、`ExecBmmOpV2`、`GetBatchMatmulOpInfo`、`CreateBatchMatmulOpInfo` 等其他函数中。

---

## 3. 关键代码变更说明

### 3.1 冗余 3510 分支删除

**技术原理：** 原始实现中，`enable16In32Out` 和 `enable3510Fp32Output` 两个分支调用了完全相同的 `BatchMatMulV3NdFp16Bf162Fp32` 函数，属于代码冗余。

**实现思路：** 删除 `enable3510Fp32Output` 分支，仅保留 `enable16In32Out` 分支即可覆盖所有 16in32out 场景。

**必要性：** 消除代码冗余，降低维护成本，避免未来修改时遗漏某个分支。

### 3.2 BF16 输入类型路径合并

**技术原理：** 原始实现中，BF16 输入被错误地归类到 FP32/BF16 的 else 分支，走 `BatchMatMulNd` 路径而非 `BatchMatMulV3Nd` 路径。BF16 和 FP16 同属低精度类型，在 16in32out 场景下的处理逻辑应一致。

**实现思路：** 将 `self_dtype == DT_FLOAT16` 的判断扩展为 `self_dtype == DT_FLOAT16 || self_dtype == DT_BF16`，使 BF16 输入也能正确进入 V3 路径。

**必要性：** 修复 BF16 输入在 16in32out 场景下走错计算路径的问题，确保 BF16 输入也能通过 `BatchMatMulV3NdFp16Bf162Fp32` 获得正确的 FP32 输出。

### 3.3 K=1 场景精度提升

**技术原理：** 与 MM 接口相同，当 K=1 时矩阵乘法退化为逐元素乘法。原始实现直接对 FP16/BF16 输入执行 Mul，输出仍为低精度。修改后在 16in32out 场景下先 Cast 到 FP32 再 Mul。

**实现思路：** 在 `ExecBatchMatmulOpWithBiasAndAttrs` 和 `ExecBatchMatmulOpWithBiasAndAttrsV2` 两个函数中均添加了相同的精度提升逻辑。

**必要性：** 保证 K=1 退化场景下的输出精度与正常矩阵乘法场景一致。

### 3.4 `GetBatchMatmulOp` 的 `isBaddbmm` 参数移除

**技术原理：** `GetBatchMatmulOp` 函数的 `isBaddbmm` 参数在当前实现中已无实际用途，移除可简化接口。

**实现思路：** 从 `GetBatchMatmulOp` 函数签名中移除 `isBaddbmm` 参数，所有调用点同步更新。注意该参数仍保留在其他需要区分 baddbmm 场景的函数中（如 `ExecBatchMatmulOpWithBiasAndAttrs` 等）。

**必要性：** 简化 `GetBatchMatmulOp` 函数接口，减少不必要的参数传递。

---

## 4. 性能影响分析

### 4.1 计算效率

| 场景 | 原始实现 | 修改后实现 | 影响 |
|------|----------|------------|------|
| BMM FP16→FP32 | 仅 DAV_3510 | DAV_2201 + DAV_3510 | A2 平台新增能力 |
| BMM BF16→FP32 | 走 BatchMatMulNd 错误路径 | 走 BatchMatMulV3NdFp16Bf162Fp32 正确路径 | 精度提升，性能可能略有变化 |
| K=1 场景 | 低精度 Mul | Cast→FP32→Mul | 额外 2 次 Cast 操作 |

### 4.2 内存占用

| 变更点 | 额外内存开销 | 说明 |
|--------|-------------|------|
| K=1 场景 Cast | 2 × 输入张量大小 × 2 | FP16/BF16→FP32 每个张量翻倍 |
| Batch 维度 Cast | 与 batch 大小成正比 | 仅在 K=1 且 16in32out 时触发 |

### 4.3 功耗影响

- 16in32out 场景下 Cube 计算单元以 FP32 精度运行，功耗略有增加
- BF16 路径修正后走 V3 路径，Cube 利用率更高，整体功耗效率提升

---

## 5. 潜在风险及应对措施

### 5.1 精度损失风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| BF16 累加精度 | BF16 尾数仅 7 位，大规模矩阵乘法累加可能损失精度 | 通过 FP32 输出保留累加精度，测试容差 rtol=0.005 |
| K=1 Cast 精度 | FP16→FP32 和 BF16→FP32 的 Cast 操作本身无损 | 无额外风险 |

### 5.2 性能退化风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| BF16 路径变更 | BF16 从 BatchMatMulNd 切换到 BatchMatMulV3NdFp16Bf162Fp32 | V3 路径通常性能更优，需实测验证 |
| K=1 额外 Cast | 两次 Cast 操作增加延迟 | K=1 场景计算量极小，Cast 开销占比低 |

### 5.3 兼容性风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| 旧平台不支持 | 非 DAV_2201/DAV_3510 平台不触发 16in32out | `NeedEnableFp32Output` 内部有平台判断 |
| isBaddbmm 参数移除 | 调用方需同步更新 | 所有内部调用点已更新 |
| 配置文件变更 | batch_mat_mul_v3_binary.json 新增 FP16/BF16→FP32 配置 | 新增配置不影响已有配置 |

### 5.4 回滚机制

如需回滚，需恢复以下文件：
1. `matmul/common/op_host/op_api/batch_matmul_util.cpp` - 恢复原始判断逻辑和分支
2. `matmul/common/op_host/op_api/matmul_util.h` - 恢复函数声明
3. `matmul/common/op_host/op_api/matmul_util.cpp` - 恢复 `NeedEnableFp32Output` 为 `NeedEnable3510Fp32Output`
4. `matmul/batch_mat_mul_v3/op_host/op_api/aclnn_batch_matmul.cpp` - 恢复函数调用
5. `matmul/batch_mat_mul_v3/op_host/config/ascend910b/batch_mat_mul_v3_binary.json` - 移除新增配置
6. `matmul/batch_mat_mul_v3/op_host/config/ascend910_93/batch_mat_mul_v3_binary.json` - 移除新增配置
7. `matmul/batch_mat_mul_v3/tests/ut/op_host/test_aclnn_batch_matmul.cpp` - 移除新增测试用例

---

## 6. 新增测试用例

| 测试名称 | 输入类型 | 输出类型 | cubeMathType | 说明 |
|----------|----------|----------|--------------|------|
| `batch_matmul_16in32out_fp16_fp16_fp32_keep_dtype_aligned` | FP16×FP16 | FP32 | KEEP_DTYPE | 对齐形状 |
| `batch_matmul_16in32out_bf16_bf16_fp32_keep_dtype_aligned` | BF16×BF16 | FP32 | KEEP_DTYPE | 对齐形状 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_keep_dtype_not_aligned` | FP16×FP16 | FP32 | KEEP_DTYPE | 非对齐形状 |
| `batch_matmul_16in32out_bf16_bf16_fp32_keep_dtype_not_aligned` | BF16×BF16 | FP32 | KEEP_DTYPE | 非对齐形状 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_use_hf32` | FP16×FP16 | FP32 | USE_HF32 | HF32 模式 |
| `batch_matmul_16in32out_bf16_bf16_fp32_use_hf32` | BF16×BF16 | FP32 | USE_HF32 | HF32 模式 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_allow_fp32_down_precision` | FP16×FP16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度允许 |
| `batch_matmul_16in32out_bf16_bf16_fp32_allow_fp32_down_precision` | BF16×BF16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度允许 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_large_batch` | FP16×FP16 | FP32 | KEEP_DTYPE | 大 batch (B=128) |
| `batch_matmul_16in32out_bf16_bf16_fp32_large_batch` | BF16×BF16 | FP32 | KEEP_DTYPE | 大 batch BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_batch_broadcast` | FP16×FP16 | FP32 | KEEP_DTYPE | batch 维度广播 |
| `batch_matmul_16in32out_bf16_bf16_fp32_batch_broadcast` | BF16×BF16 | FP32 | KEEP_DTYPE | batch 广播 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_k1_special` | FP16×FP16 | FP32 | KEEP_DTYPE | K=1 特殊场景 |
| `batch_matmul_16in32out_bf16_bf16_fp32_k1_special` | BF16×BF16 | FP32 | KEEP_DTYPE | K=1 BF16 |
| `batch_matmul_16in32out_fp16_fp16_fp32_empty_tensor` | FP16×FP16 | FP32 | KEEP_DTYPE | 空 Tensor |
| `batch_matmul_16in32out_fp16_fp16_fp32_transpose` | FP16×FP16 | FP32 | KEEP_DTYPE | 转置场景 |
| `batch_matmul_16in32out_bf16_bf16_fp32_transpose` | BF16×BF16 | FP32 | KEEP_DTYPE | 转置 BF16 |
