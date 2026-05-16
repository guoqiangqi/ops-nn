# BADDMM 接口 FP16/BF16 输入 FP32 输出技术文档

## 1. 接口功能概述

### 1.1 数学定义

BADDMM（Batch Add Matrix Multiplication）接口实现批量矩阵乘法与偏置加法的融合运算：

$$
\text{out}[i] = \beta \cdot \text{self}[i] + \alpha \cdot (\text{batch1}[i] \times \text{batch2}[i]), \quad i = 0, 1, \ldots, B-1
$$

其中 `batch1` 为 `(B, M, K)` 张量，`batch2` 为 `(B, K, N)` 张量，`self` 为偏置张量（shape 为 `(B, M, N)` 或可广播形状），`alpha` 和 `beta` 为标量缩放系数。

### 1.2 主要用途

- Transformer 中带残差连接的批量注意力计算
- 批量线性变换与偏置融合
- 多头注意力中 Q×K^T + bias 的融合计算

### 1.3 输入输出参数规范

| 参数 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `self` (bias) | aclTensor | `(B, M, N)` 或可广播 | 偏置张量，支持 FP16/BF16/FP32 |
| `batch1` | aclTensor | `(B, M, K)` | 左矩阵批次，支持 FP16/BF16/FP32 |
| `batch2` | aclTensor | `(B, K, N)` | 右矩阵批次，支持 FP16/BF16/FP32 |
| `beta` | aclScalar | 标量 | self 的缩放系数 |
| `alpha` | aclScalar | 标量 | 矩阵乘法结果的缩放系数 |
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

### 2.1 GemmV3 融合路径扩展

**原始实现：**

```cpp
if (CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType)) {
    const aclTensor* bmmOut = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor);
    CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    convOut = bmmOut;
    return ACLNN_SUCCESS;
}
```

**修改后实现：**

```cpp
bool enable16In32Out = NeedEnableFp32Output(
    matA->GetDataType(), matB->GetDataType(), output->GetDataType(), cubeMathType);
bool needBroadcast = CheckAddmmTensorShapeNeedBroadcast(matA, matB, bias);
// A2/A3上对于 16in32out,且不需要broadcast场景 直接走gemmV3
if (CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) || (enable16In32Out && !needBroadcast)) {
    const aclTensor* bmmOut = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor);
    CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    convOut = bmmOut;
    return ACLNN_SUCCESS;
}
```

### 2.2 新增 Bias 合法性校验

**原始实现：**

```cpp
aclnnStatus aclnnBaddbmmGetWorkspaceSize(
    // ... 参数检查
    auto ret = CheckInputParams(self, batch1, batch2, beta, alpha, out, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 直接创建 Executor
```

**修改后实现：**

```cpp
aclnnStatus aclnnBaddbmmGetWorkspaceSize(
    // ... 参数检查
    auto ret = CheckInputParams(self, batch1, batch2, beta, alpha, out, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(Check16In32OutWithBiasValid(batch1->GetDataType(), batch2->GetDataType(), out->GetDataType(), self), ACLNN_ERR_PARAM_INVALID);
    // 创建 Executor
```

### 2.3 空 Tensor 处理中的类型转换

**原始实现：**

```cpp
if (isProcessEmptyTensor(batch1, batch2)) {
    auto emptyOut = bmmProcessEmptyTensor(batch1, batch2, uniqueExecutor.get());
    CHECK_RET(emptyOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(emptyOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // ...
}
```

**修改后实现：**

```cpp
const aclTensor* castOut = nullptr;
if (isProcessEmptyTensor(batch1, batch2)) {
    auto emptyOut = bmmProcessEmptyTensor(batch1, batch2, uniqueExecutor.get());
    CHECK_RET(emptyOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    castOut = l0op::Cast(emptyOut, out->GetDataType(), uniqueExecutor.get());
    auto viewCopyResult = l0op::ViewCopy(castOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // ...
}
```

### 2.4 BatchMatMul 公共路径变更（影响 BADDMM 底层）

BADDMM 底层调用 `ExecBatchMatmulOpWithBiasAndAttrs`，该函数的变更已在 BMM 文档中详述，主要包括：
- `NeedEnable3510Fp32Output` → `NeedEnableFp32Output` 重命名
- K=1 场景精度提升（Cast→FP32→Mul）
- BF16 输入路径合并到 FP16 路径
- `isBaddbmm` 参数移除

---

## 3. 关键代码变更说明

### 3.1 GemmV3 融合路径扩展支持 16in32out

**技术原理：** 与 ADDMM 接口类似，BADDMM 的 GemmV3 融合路径原本仅在 `CheckGemmV3WithAlphaBeta` 返回 true 时触发。修改后，当检测到 16in32out 场景且不需要 broadcast 时，也直接走 GemmV3 融合路径。

**实现思路：** 通过 `NeedEnableFp32Output` 判断 16in32out 场景，通过 `CheckAddmmTensorShapeNeedBroadcast` 判断是否需要 broadcast。注意 BADDMM 不像 ADDMM 那样有 `isSupportNpuArch` 限制，因为 BADDMM 的 GemmV3 路径在 A2 和 A3 平台均可使用。

**必要性：** 16in32out 场景下，GemmV3 融合路径可以利用硬件的 FP32 输出能力，避免分解为 Muls + BMM + Add 三步操作。

### 3.2 Bias 合法性校验

**技术原理：** 与 ADDMM 相同，在 16in32out 场景下，bias（self）的数据类型必须与输入类型一致或为 FP32。

**实现思路：** 复用 `Check16In32OutWithBiasValid` 函数，在 `aclnnBaddbmmGetWorkspaceSize` 入口处校验。

**必要性：** 防止不合法的 bias 类型组合进入 GemmV3 融合路径，提前报错。

### 3.3 空 Tensor 处理中的类型转换

**技术原理：** 原始实现中，空 Tensor 的处理结果 `emptyOut` 直接通过 `ViewCopy` 拷贝到输出。但在 16in32out 场景下，`emptyOut` 的数据类型可能与 `out` 不一致（例如 `emptyOut` 为 FP16 而 `out` 为 FP32），导致 ViewCopy 类型不匹配。

**实现思路：** 在 ViewCopy 之前插入 `l0op::Cast` 操作，将 `emptyOut` 转换为 `out` 的数据类型。

**必要性：** 修复 16in32out 场景下空 Tensor 处理的类型不匹配问题，确保输出类型正确。

### 3.4 BatchMatMul 公共路径变更

**技术原理：** BADDMM 底层调用 BatchMatMul 的公共计算函数，所有 BatchMatMul 层面的变更（函数重命名、K=1 精度提升、BF16 路径合并等）均自动影响 BADDMM。

**实现思路：** 变更集中在 `batch_matmul_util.cpp` 中的公共函数，BADDMM 无需额外修改。

**必要性：** 公共代码修改确保所有依赖 BatchMatMul 的接口行为一致。

---

## 4. 性能影响分析

### 4.1 计算效率

| 场景 | 原始实现 | 修改后实现 | 影响 |
|------|----------|------------|------|
| 16in32out 无 broadcast | Muls+BMM+Add 三步 | GemmV3 融合单步 | 显著提升 |
| 16in32out 有 broadcast | Muls+BMM+Add 三步 | 保持三步分解 | 无变化 |
| 空 Tensor | ViewCopy 直接拷贝 | Cast+ViewCopy | 极少量 Cast 开销 |

### 4.2 内存占用

| 变更点 | 额外内存开销 | 说明 |
|--------|-------------|------|
| GemmV3 融合 | 减少中间结果 | 融合后无需存储 Muls 和 BMM 中间结果 |
| 空 Tensor Cast | 空 Tensor 大小 × dtype 差异 | 空 Tensor 大小为 0，实际无开销 |

### 4.3 功耗影响

- GemmV3 融合路径减少数据搬运次数，降低功耗
- 16in32out 场景下 Cube 计算单元以 FP32 精度运行，单次计算功耗略增但总次数减少

---

## 5. 潜在风险及应对措施

### 5.1 精度损失风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| GemmV3 融合精度 | 融合路径的累加精度可能与分解路径略有差异 | 测试用例设置合理精度容差（rtol=0.001~0.005） |
| 空 Tensor Cast | Cast 操作本身无损 | 无额外风险 |
| Bias 类型限制 | 16in32out 场景下 bias 仅支持与输入同类型或 FP32 | `Check16In32OutWithBiasValid` 提前校验 |

### 5.2 性能退化风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| Broadcast 场景回退 | 有 broadcast 时仍走分解路径 | 分解路径已优化，性能可接受 |
| GemmV3 调度失败 | 二进制配置不匹配时回退到分解路径 | 配置文件已覆盖主流场景 |

### 5.3 兼容性风险

| 风险 | 说明 | 应对措施 |
|------|------|----------|
| 新增 bias 校验 | 原本可通过的不合法 bias 类型现在会被拒绝 | 严格化校验是正确行为 |
| 空 Tensor Cast | 新增 Cast 操作可能影响空 Tensor 场景的执行路径 | Cast 对空 Tensor 无实际计算开销 |
| BatchMatMul 公共路径变更 | 底层行为变更可能影响 BADDMM | 变更为正向优化，无兼容性回退 |

### 5.4 回滚机制

如需回滚，需恢复以下文件：
1. `matmul/batch_mat_mul_v3/op_host/op_api/aclnn_baddbmm.cpp` - 恢复原始 GemmV3 判断逻辑，移除 bias 校验和空 Tensor Cast
2. `matmul/common/op_host/op_api/batch_matmul_util.cpp` - 恢复原始 BatchMatMul 逻辑
3. `matmul/common/op_host/op_api/matmul_util.cpp` - 恢复 `NeedEnable3510Fp32Output`
4. `matmul/common/op_host/op_api/matmul_util.h` - 恢复原始函数声明
5. `matmul/batch_mat_mul_v3/op_host/config/ascend910b/batch_mat_mul_v3_binary.json` - 移除新增配置
6. `matmul/batch_mat_mul_v3/op_host/config/ascend910_93/batch_mat_mul_v3_binary.json` - 移除新增配置
7. `matmul/batch_mat_mul_v3/tests/ut/op_host/test_aclnn_baddbmm.cpp` - 移除新增测试用例

---

## 6. 新增测试用例

| 测试名称 | 输入类型 | 输出类型 | cubeMathType | 说明 |
|----------|----------|----------|--------------|------|
| `baddbmm_16in32out_fp16_fp16_fp32_basic` | FP16×FP16 | FP32 | KEEP_DTYPE | 基本场景 |
| `baddbmm_16in32out_bf16_bf16_fp32_basic` | BF16×BF16 | FP32 | KEEP_DTYPE | 基本场景 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_use_hf32` | FP16×FP16 | FP32 | USE_HF32 | HF32 模式 |
| `baddbmm_16in32out_bf16_bf16_fp32_use_hf32` | BF16×BF16 | FP32 | USE_HF32 | HF32 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_allow_fp32_down_precision` | FP16×FP16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度允许 |
| `baddbmm_16in32out_bf16_bf16_fp32_allow_fp32_down_precision` | BF16×BF16 | FP32 | ALLOW_FP32_DOWN_PRECISION | 降精度 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_2d_bias` | FP16×FP16 | FP32 | KEEP_DTYPE | 2D bias (B,M,N) |
| `baddbmm_16in32out_bf16_bf16_fp32_2d_bias` | BF16×BF16 | FP32 | KEEP_DTYPE | 2D bias BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_1xn_bias` | FP16×FP16 | FP32 | KEEP_DTYPE | 1×N bias |
| `baddbmm_16in32out_bf16_bf16_fp32_1xn_bias` | BF16×BF16 | FP32 | KEEP_DTYPE | 1×N bias BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_beta0` | FP16×FP16 | FP32 | KEEP_DTYPE | beta=0 |
| `baddbmm_16in32out_bf16_bf16_fp32_beta0` | BF16×BF16 | FP32 | KEEP_DTYPE | beta=0 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_alpha_not_one` | FP16×FP16 | FP32 | KEEP_DTYPE | alpha=2.5 |
| `baddbmm_16in32out_bf16_bf16_fp32_alpha_not_one` | BF16×BF16 | FP32 | KEEP_DTYPE | alpha=2.5 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_alpha0` | FP16×FP16 | FP32 | KEEP_DTYPE | alpha=0 |
| `baddbmm_16in32out_bf16_bf16_fp32_alpha0` | BF16×BF16 | FP32 | KEEP_DTYPE | alpha=0 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_not_contiguous` | FP16×FP16 | FP32 | KEEP_DTYPE | 非连续内存 |
| `baddbmm_16in32out_bf16_bf16_fp32_not_contiguous` | BF16×BF16 | FP32 | KEEP_DTYPE | 非连续 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_inplace` | FP16×FP16 | - | KEEP_DTYPE | Inplace 操作 |
| `baddbmm_16in32out_bf16_bf16_fp32_inplace` | BF16×BF16 | - | KEEP_DTYPE | Inplace BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_inplace_beta0` | FP16×FP16 | - | KEEP_DTYPE | Inplace beta=0 |
| `baddbmm_16in32out_bf16_bf16_fp32_inplace_beta0` | BF16×BF16 | - | KEEP_DTYPE | Inplace beta=0 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_inplace_alpha_not_one` | FP16×FP16 | - | KEEP_DTYPE | Inplace alpha=2.5 |
| `baddbmm_16in32out_bf16_bf16_fp32_inplace_alpha_not_one` | BF16×BF16 | - | KEEP_DTYPE | Inplace alpha=2.5 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_use_fp32_add_bf16_out` | BF16×BF16 | BF16 | USE_FP32_ADD | FP32 加法 BF16 输出 |
| `baddbmm_16in32out_fp16_fp16_fp32_k1_special` | FP16×FP16 | FP32 | KEEP_DTYPE | K=1 特殊 |
| `baddbmm_16in32out_bf16_bf16_fp32_k1_special` | BF16×BF16 | FP32 | KEEP_DTYPE | K=1 BF16 |
| `baddbmm_16in32out_fp16_fp16_fp32_empty_tensor` | FP16×FP16 | FP32 | KEEP_DTYPE | 空 Tensor |
| `baddbmm_16in32out_bf16_bf16_fp32_empty_tensor` | BF16×BF16 | FP32 | KEEP_DTYPE | 空 Tensor BF16 |

---

## 7. 跨接口公共变更汇总

以下变更同时影响 MM、BMM、ADDMM、BADDMM 四个接口，属于公共基础设施变更：

### 7.1 `NeedEnable3510Fp32Output` → `NeedEnableFp32Output`

| 属性 | 原始 | 修改后 |
|------|------|--------|
| 函数名 | `NeedEnable3510Fp32Output` | `NeedEnableFp32Output` |
| 支持平台 | 仅 DAV_3510 | DAV_2201 + DAV_3510 |
| 变量命名 | `isSameLowPrecisionInput` / `isLowPrecisionFp32Output` | `isLowPrecisionInput` / `isFp32Output` |

### 7.2 新增公共函数

| 函数名 | 功能 | 使用接口 |
|--------|------|----------|
| `CheckAddmmTensorShapeNeedBroadcast` | 检查 self 与 mmout 是否需要 broadcast | ADDMM, BADDMM |
| `Check16In32OutWithBiasValid` | 校验 16in32out 场景下 bias 类型合法性 | ADDMM, BADDMM |

### 7.3 配置文件新增

| 配置文件 | 新增项 |
|----------|--------|
| `mat_mul_v3_binary.json` (ascend910b/910_93) | `MatMulV3_ND_ND_ND_ND_FP16_FP16_FP16_FP32` |
| `gemm_v3_binary.json` (ascend910b/910_93) | `GemmV3_ND_ND_ND_ND_FP16_FP16_FP16_FP32`, `GemmV3_ND_ND_ND_ND_BF16_BF16_BF16_FP32`, `GemmV3_ND_ND_ND_ND_FP32_FP32_FP32_FP32` |
| `batch_mat_mul_v3_binary.json` (ascend910b/910_93) | FP16/BF16→FP32 批量矩阵乘法配置 |
