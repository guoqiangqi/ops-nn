# qbmm_gelu_dynamicmxquant 融合算子需求分析报告

**文档版本**: v1.0
**创建日期**: 2026-06-01
**目标平台**: Ascend950 (arch35)
**算子类型**: 融合算子

---

## 1. 需求背景

### 1.1 需求来源

**场景**: 融合算子场景 - LLM 推理性能优化

在 LLM 推理场景中，特别是 Transformer 架构的 FFN (Feed Forward Network) 部分，存在以下计算流程：

```
量化矩阵乘法 → 激活函数 → 动态量化输出
```

**需求动机**:
1. **性能优化**: 减少中间结果的 GM ↔ UB 搬运开销
2. **内存节省**: 避免 FP16/BF16 中间结果占用大量显存
3. **低精度计算**: 利用 FP8 格式提升计算吞吐量
4. **硬件特性**: 充分利用 Ascend950 的 FP8 加速单元

### 1.2 基线对齐

**参考实现**: 基于 ops-nn 现有算子组合

| 算子组件 | ops-nn 现有算子 | 文件路径 |
|---------|----------------|---------|
| 量化矩阵乘法 | `quant_batch_matmul_inplace_add` | matmul/quant_batch_matmul_inplace_add |
| GELU 激活 | `gelu` | activation/gelu |
| 动态 MX 量化 | `grouped_dynamic_mx_quant` | quant/grouped_dynamic_mx_quant |

**计算流程分解**:
```python
# 分步实现
x1_fp8, x2_fp8  # FP8 E4M3FN 输入
x1_scale, x2_scale  # E8M0 scale

# Step 1: 量化矩阵乘法
matmul_result = quant_batch_matmul(x1_fp8, x2_fp8, x1_scale, x2_scale)

# Step 2: GELU 激活
gelu_result = gelu(matmul_result)

# Step 3: 动态 MX 量化
y_fp8, y_scale = grouped_dynamic_mx_quant(gelu_result)
```

**融合算子目标**:
```python
# 融合实现
y_fp8, y_scale = qbmm_gelu_dynamicmxquant(x1_fp8, x2_fp8, x1_scale, x2_scale)
```

---

## 2. 运行环境

### 2.1 硬件平台

| 项目 | 规格 | 说明 |
|-----|------|------|
| **服务器型号** | Atlas A5 推理系列 | Ascend950PR (Prefill) |
| **芯片号** | Ascend950PR | NpuArch::DAV_3510 |
| **编译宏架构** | DAV_3510 | arch35 目录 |
| **架构代号** | A5 | 新一代推理芯片 |

### 2.2 Ascend950 硬件特性

**核心特性**（arch35 独有）:

| 特性 | 说明 | 适用场景 |
|-----|------|---------|
| **FP8 支持** | FP8_E4M3FN / FP8_E5M2 | 量化矩阵乘法输入 |
| **E8M0 Scale** | FP8_E8M0 格式 scale | MX 量化 scale 因子 |
| **Regbase 编程** | 直接操作寄存器 | 高性能量化计算 |
| **L0/L1 缓存** | 更大的缓存容量 | 矩阵乘法优化 |

**FP8 格式说明**:

| 格式 | 数据类型 | 指数位 | 尾数位 | 适用场景 |
|-----|---------|--------|--------|---------|
| **FP8 E4M3FN** | `fp8_e4m3fn_t` | 4 | 3 | 激活值、权重 |
| **FP8 E5M2** | `fp8_e5m2_t` | 5 | 2 | 梯度、中间结果 |
| **FP8 E8M0** | `fp8_e8m0_t` | 8 | 0 | MX scale 因子 |

### 2.3 软件环境

| 项目 | 版本要求 |
|-----|---------|
| **CANN 版本** | >= 8.5.0 |
| **Ascend C SDK** | >= 9.0 |
| **编译工具链** | 支持 arch35 编译 |

---

## 3. 调用方式

### 3.1 支持的调用方式

| 调用方式 | 支持状态 | 说明 |
|---------|---------|------|
| **ACLNN 调用** | ✅ **必需** | ACLNN 接口直接调用 |
| **torch_npu 单算子** | ❌ 不支持 | 本期不实现 |
| **torch.compile 入图** | ❌ 不支持 | 本期不实现 |
| **GE 图模式-静态 shape** | ❌ 不支持 | 本期不实现 |
| **GE 图模式-动态 shape** | ❌ 不支持 | 本期不实现 |

**理由**: 融合算子主要面向 ACLNN 直接调用场景，暂不支持图模式。

---

## 4. 算子规格

### 4.1 算子名称

**算子名称**: `qbmm_gelu_dynamicmxquant`

**算子分类**: 融合算子（matmul + activation + quant）

### 4.2 数学公式

**完整计算流程**:

```
输入:
  x1: FP8_E4M3FN [batch, M, K]  (左矩阵)
  x2: FP8_E4M3FN [batch, K, N]  (右矩阵)
  x1_scale: FP8_E8M0 [batch, M, K/block_size]  (左矩阵 scale)
  x2_scale: FP8_E8M0 [batch, K, N/block_size]  (右矩阵 scale)

计算过程:
  # Step 1: 反量化 + 矩阵乘法
  x1_dequant = x1 * x1_scale  # FP8 → 高精度 (FP16/BF16)
  x2_dequant = x2 * x2_scale
  matmul_result = x1_dequant @ x2_dequant  # [batch, M, N]
  
  # Step 2: GELU 激活
  gelu_result = 0.5 * matmul_result * (1 + erf(matmul_result / sqrt(2)))
  
  # Step 3: 动态 MX 量化
  # 按 block_size 分组计算 max(abs(x))，生成 scale
  y_scale = calculate_mx_scale(gelu_result)  # FP8_E8M0
  y = quantize_to_fp8(gelu_result, y_scale)  # FP8_E4M3FN

输出:
  y: FP8_E4M3FN [batch, M, N]
  y_scale: FP8_E8M0 [batch, M, N/block_size]
```

**简化公式**:

```
y, y_scale = DynamicMXQuant(GELU(DequantMatmul(x1, x2, x1_scale, x2_scale)))
```

### 4.3 输入规格

| 输入名称 | 数据类型 | Shape 格式 | 说明 |
|---------|---------|-----------|------|
| `x1` | FP8_E4M3FN | [batch, M, K] | 左矩阵（激活值） |
| `x2` | FP8_E4M3FN | [batch, K, N] | 右矩阵（权重） |
| `x1_scale` | FP8_E8M0 | [batch, M, K/block_size] | 左矩阵 MX scale |
| `x2_scale` | FP8_E8M0 | [batch, K, N/block_size] | 右矩阵 MX scale |

**Shape 约束**:
1. `x1.shape[2]` == `x2.shape[1]` (K 维度匹配)
2. `batch` 维度可选，支持非 batch 场景
3. `block_size` 默认为 32（MX 量化标准）
4. `x1_scale.shape[2]` == `K / block_size`
5. `x2_scale.shape[2]` == `N / block_size`

### 4.4 输出规格

| 输出名称 | 数据类型 | Shape 格式 | 说明 |
|---------|---------|-----------|------|
| `y` | FP8_E4M3FN | [batch, M, N] | 量化结果 |
| `y_scale` | FP8_E8M0 | [batch, M, N/block_size] | MX scale 因子 |

**输出 Shape 推导**:
- `y.shape` == `matmul([batch, M, K], [batch, K, N])`
- `y_scale.shape` 基于 `y.shape` 和 `block_size` 计算

### 4.5 支持数据类型

**输入数据类型组合**:

| 组合编号 | x1 dtype | x2 dtype | x1_scale dtype | x2_scale dtype |
|---------|---------|---------|---------------|---------------|
| 1 | FP8_E4M3FN | FP8_E4M3FN | FP8_E8M0 | FP8_E8M0 |
| 2 | FP8_E5M2 | FP8_E5M2 | FP8_E8M0 | FP8_E8M0 |
| 3 | FP8_E4M3FN | FP8_E5M2 | FP8_E8M0 | FP8_E8M0 |
| 4 | FP8_E5M2 | FP8_E4M3FN | FP8_E8M0 | FP8_E8M0 |

**输出数据类型**:
- `y`: FP8_E4M3FN（固定）
- `y_scale`: FP8_E8M0（固定）

**中间计算精度**:
- 矩阵乘法: 使用 FP16/BF16 高精度计算
- GELU: 使用 FP16/BF16 计算
- 动态量化: FP16/BF16 → FP8_E4M3FN

### 4.6 精度要求

| 精度指标 | 要求 | 说明 |
|---------|------|------|
| **相对误差** | rtol <= 0.001 | FP16 计算精度基准 |
| **绝对误差** | atol <= 0.001 | FP16 计算精度基准 |
| **量化误差** | MX量化误差符合标准 | E8M0 scale 计算正确性 |

**验证方法**:
- 对比分步计算结果与融合算子结果
- 验证 MX scale 计算的准确性
- 验证 FP8 量化/反量化的正确性

---

## 5. ACLNN API 接口定义

### 5.1 接口名称

**算子接口**: `aclnnQbmmGeluDynamicmxquant`

### 5.2 接口签名

**两段式接口设计**:

```cpp
// 第一段：计算 workspace 大小
aclnnStatus aclnnQbmmGeluDynamicmxquantGetWorkspaceSize(
    const aclTensor* x1,                     // 必需：左矩阵 FP8
    const aclTensor* x2,                     // 必需：右矩阵 FP8
    const aclTensor* x1Scale,                // 必需：左矩阵 scale E8M0
    const aclTensor* x2Scale,                // 必需：右矩阵 scale E8M0
    int64_t blockSize,                       // 可选：量化块大小，默认 32
    char* roundMode,                         // 可选：舍入模式，默认 "rint"
    aclTensor* y,                            // 必需：输出 FP8
    aclTensor* yScale,                       // 必需：输出 scale E8M0
    uint64_t* workspaceSize,                 // 输出：workspace 大小
    aclOpExecutor** executor                 // 输出：执行器
);

// 第二段：执行计算
aclnnStatus aclnnQbmmGeluDynamicmxquant(
    void* workspace,                         // workspace 内存
    uint64_t workspaceSize,                  // workspace 大小
    aclOpExecutor* executor,                 // 执行器
    aclrtStream stream                       // 计算流
);
```

### 5.3 参数说明

#### 输入参数

| 参数名 | 类型 | 必需性 | 说明 |
|-------|------|--------|------|
| `x1` | `aclTensor*` | 必需 | 左矩阵，FP8_E4M3FN/FP8_E5M2，shape: [batch, M, K] |
| `x2` | `aclTensor*` | 必需 | 右矩阵，FP8_E4M3FN/FP8_E5M2，shape: [batch, K, N] |
| `x1Scale` | `aclTensor*` | 必需 | 左矩阵 scale，FP8_E8M0，shape: [batch, M, K/blockSize] |
| `x2Scale` | `aclTensor*` | 必需 | 右矩阵 scale，FP8_E8M0，shape: [batch, K, N/blockSize] |
| `blockSize` | `int64_t` | 可选 | MX 量化块大小，默认 32 |
| `roundMode` | `char*` | 可选 | 舍入模式，支持 "rint"/"floor"/"round"，默认 "rint" |

#### 输出参数

| 参数名 | 类型 | 必需性 | 说明 |
|-------|------|--------|------|
| `y` | `aclTensor*` | 必需 | 输出矩阵，FP8_E4M3FN，shape: [batch, M, N] |
| `yScale` | `aclTensor*` | 必需 | 输出 scale，FP8_E8M0，shape: [batch, M, N/blockSize] |

#### Workspace 参数

| 参数名 | 类型 | 说明 |
|-------|------|------|
| `workspaceSize` | `uint64_t*` | 输出：所需 workspace 大小（字节） |
| `executor` | `aclOpExecutor**` | 输出：算子执行器 |

### 5.4 参数约束

#### Shape 约束

1. **矩阵乘法约束**:
   - `x1.shape[2] == x2.shape[1]` (K 维度匹配)
   - `x1.shape[0] == x2.shape[0]` (batch 维度匹配，如有)

2. **Scale 约束**:
   - `x1Scale.shape[2] == ceil(x1.shape[2] / blockSize)`
   - `x2Scale.shape[2] == ceil(x2.shape[2] / blockSize)`
   - `yScale.shape[2] == ceil(y.shape[2] / blockSize)`

3. **Block Size 约束**:
   - `blockSize` 取值范围: {32, 64, 128}
   - 默认值: 32（MX 量化标准）

#### 数据类型约束

1. **输入 dtype 组合**:
   - x1, x2 支持 FP8_E4M3FN 或 FP8_E5M2
   - x1Scale, x2Scale 必须为 FP8_E8M0

2. **输出 dtype 固定**:
   - y 必须为 FP8_E4M3FN
   - yScale 必须为 FP8_E8M0

#### 内存布局约束

1. **Format**: 仅支持 `ACL_FORMAT_ND` (ND layout)
2. **连续性**: 支持 non-contiguous tensor（通过 strides）
3. **对齐**: 需满足 32 字节对齐要求

### 5.5 边界情况处理

| 边界情况 | 处理方式 | 说明 |
|---------|---------|------|
| **K == 0** | 输出全 0 | 矩阵乘法结果为 0 |
| **M == 0 或 N == 0** | 返回空 tensor | Shape 保持正确 |
| **单元素 tensor** | 正常计算 | 支持 1x1 矩阵乘法 |
| **超大 tensor** | 多核切分 | SplitK/SplitM/SplitN 策略 |
| **非对齐 tensor** | Padding | 32 字节对齐处理 |

### 5.6 返回值

| 返回值 | 说明 |
|-------|------|
| `ACL_SUCCESS` | 执行成功 |
| `ACL_ERROR_INVALID_PARAM` | 参数错误（shape/dtype 不匹配） |
| `ACL_ERROR_UNSUPPORTED_DATA_TYPE` | 不支持的数据类型组合 |
| `ACL_ERROR_MEM_ALLOC_FAILED` | workspace 分配失败 |

---

## 6. 性能要求（可选）

### 6.1 性能指标

| 性能指标 | 目标要求 | 基线参考 |
|---------|---------|---------|
| **AI Core 利用率** | >= 80% | 对标 mat_mul_v3 FP8 实现 |
| **内存带宽利用率** | >= 70% | 对标 quant_batch_matmul |
| **计算延迟** | <= 1000 us/op | batch=1, M=1024, K=1024, N=1024 |
| **融合收益** | >= 30% 性能提升 | 对比分步实现（3次算子调用） |

### 6.2 性能优化策略

**核心优化方向**:
1. **数据流优化**: 减少中间结果的 GM ↔ UB 搬运
2. **流水线并行**: Matmul → GELU → Quant 流水线
3. **内存复用**: UB/L1 缓存复用，减少分配
4. **计算合并**: GELU + Quant 合并为单次 UB 计算

---

## 7. 约束与要求

### 7.1 计算约束

| 约束类型 | 具体约束 | 说明 |
|---------|---------|------|
| **中间精度** | Matmul/GELU 使用 FP16/BF16 | 保证计算精度 |
| **量化精度** | MX 量化遵循 OCP 标准 | E8M0 scale 计算标准 |
| **数值范围** | FP8_E4M3FN 范围: [-448, 448] | 防止溢出 |
| **Scale 计算** | Max(abs(block)) 计算 | MX scale 计算规则 |

### 7.2 资源约束

| 资源类型 | 约束 | 说明 |
|---------|-----|------|
| **Workspace 大小** | <= 128 MB | 根据最大 tensor shape 计算 |
| **UB 大小** | arch35 UB 约 1MB | 合理规划 Buffer 分配 |
| **L1 大小** | arch35 L1 约 2MB | Matmul 数据缓存 |
| **核数** | Ascend950: 24-48 核 | 多核切分策略 |
| **对齐要求** | 32 字节对齐 | DataCopy 效率要求 |

### 7.3 确定性计算

**确定性计算要求**: ✅ 支持

**适用场景**:
- Matmul 结果需确定性（累加顺序一致）
- MX scale 计算需确定性（Max 操作顺序一致）

**实现要求**:
- 相同输入必须产生相同输出
- 并行计算需保证累加顺序一致性
- 不使用非确定性算法

### 7.4 特殊约束

1. **FP8 格式约束**:
   - 仅支持 Ascend950 (arch35) 平台
   - 不支持其他架构（arch32 系列）

2. **Batch 支持**:
   - Batch 维度支持 <= 128
   - 单 batch 场景优先优化

3. **Shape 范围**:
   - M, K, N 范围: [1, 10240]
   - 超大 shape 需 SplitK/SplitM 策略

---

## 8. 需求追溯表

### 8.1 需求项与设计映射

| 需求项 | 设计章节 | 实现文件 |
|-------|---------|---------|
| FP8 输入支持 | 架构设计-数据类型 | op_kernel/arch35/*.cpp |
| E8M0 scale 支持 | 架构设计-MX量化 | op_kernel/arch35/*fp8.h |
| GELU 激活融合 | 架构设计-流水线 | op_kernel/arch35/*gelu.h |
| 动态 MX 量化 | 架构设计-量化模块 | op_kernel/arch35/*quant.h |
| ACLNN 接口 | ACLNN API 定义 | op_api/aclnn_*.cpp |

### 8.2 性能需求映射

| 性能需求 | 实现策略 | 代码位置 |
|---------|---------|---------|
| 减少搬运开销 | UB 内流水线 | op_kernel/*_pipeline.h |
| 内存复用 | Buffer 规划 | op_kernel/*_buffer.h |
| 多核切分 | Tiling 策略 | op_host/*_tiling.cpp |

---

## 9. 可复用组件分析

### 9.1 ops-nn 现有组件

| 组件 | 可复用度 | 复用方式 |
|-----|---------|---------|
| `quant_batch_matmul_inplace_add` | 高 | 参考 FP8 Matmul 实现 |
| `gelu` | 高 | 复用 GELU DAG 定义 |
| `grouped_dynamic_mx_quant` | 高 | 复用 FP8 量化逻辑 |
| `mat_mul_v3` arch35 实现 | 中 | 参考 Tiling 策略 |

### 9.2 可复用代码

**Matmul 部分**:
- 文件: `matmul/quant_batch_matmul_inplace_add/op_kernel/arch35/*.cpp`
- 复用: FP8 Matmul 计算逻辑、L1 缓存管理

**GELU 部分**:
- 文件: `activation/gelu/op_kernel/arch35/gelu_dag.h`
- 复用: GELU DAG 定义、计算模板

**MX Quant 部分**:
- 文件: `quant/grouped_dynamic_mx_quant/op_kernel/arch35/*fp8.h`
- 复用: FP8 量化实现、E8M0 scale 计算

---

## 10. 风险评估

### 10.1 技术风险

| 风险项 | 风险等级 | 应对措施 |
|-------|---------|---------|
| **FP8 Matmul 精度** | 中 | 对标 quant_batch_matmul 实现，精度验证 |
| **融合流水线设计** | 高 | 参考 mat_mul_v3 流水线，逐步调试 |
| **UB 内存不足** | 中 | 合理 Tiling，优化 Buffer 分配 |
| **MX scale 计算正确性** | 中 | 参考 grouped_dynamic_mx_quant，严格验证 |

### 10.2 实现风险

| 风险项 | 风险等级 | 应对措施 |
|-------|---------|---------|
| **开发周期** | 高 | 分阶段实现（Matmul → GELU → Quant） |
| **测试复杂度** | 中 | 多级测试用例（8元素 → 大数据） |
| **性能调优** | 高 | 参考 mat_mul_v3 性能优化经验 |

---

## 11. 开发计划

### 11.1 阶段划分

| 阶段 | 任务 | 预估时间 |
|-----|------|---------|
| **阶段 1**: 详细设计 | 架构设计、Tiling 设计 | 3-5 天 |
| **阶段 2**: 核心实现 | Kernel 实现（Matmul + GELU + Quant） | 7-10 天 |
| **阶段 3**: Tiling 实现 | Host 侧 Tiling 策略 | 3-5 天 |
| **阶段 4**: ACLNN 接口 | aclnn 接口实现 | 2-3 天 |
| **阶段 5**: 测试验证 | UT + ST + 性能测试 | 5-7 天 |
| **阶段 6**: 性能优化 | 性能调优、流水线优化 | 3-5 天 |

**总预估周期**: 23-35 天

### 11.2 交付件清单

| 交付件 | 文件路径 |
|-------|---------|
| 需求分析文档 | `docs/qbmm_gelu_dynamicmxquant_REQUIREMENT_ANALYSIS.md` |
| 详细设计文档 | `docs/qbmm_gelu_dynamicmxquant_DETAILED_DESIGN.md` |
| Kernel 实现 | `qbmm_gelu_dynamicmxquant/op_kernel/arch35/*.cpp` |
| Tiling 实现 | `qbmm_gelu_dynamicmxquant/op_host/arch35/*_tiling.cpp` |
| ACLNN 接口 | `qbmm_gelu_dynamicmxquant/op_api/aclnn_*.cpp` |
| UT 测试 | `qbmm_gelu_dynamicmxquant/tests/ut/**/*.cpp` |
| ST 测试 | `qbmm_gelu_dynamicmxquant/tests/st/**/*.py` |
| 使用文档 | `qbmm_gelu_dynamicmxquant/README.md` |

---

## 12. 附录

### 12.1 参考资料

1. **ops-nn 算子实现**:
   - quant_batch_matmul_inplace_add: FP8 Matmul 参考
   - grouped_dynamic_mx_quant: MX 量化参考
   - mat_mul_v3: Tiling 策略参考

2. **Ascend C 文档**:
   - FP8 数据类型说明
   - arch35 特性说明
   - Regbase 编程指南

3. **MX 量化标准**:
   - OCP MX Specification
   - E8M0 scale 格式定义

### 12.2 术语表

| 术语 | 说明 |
|-----|------|
| **FP8 E4M3FN** | 4位指数、3位尾数的 FP8 格式 |
| **FP8 E8M0** | 8位指数、0位尾数的 FP8 scale 格式 |
| **MX Quant** | Microscaling Quantization，分组量化方法 |
| **block_size** | MX 量化的分组大小（默认 32） |
| **Regbase** | Ascend950 独有的寄存器编程模式 |
| **arch35** | Ascend950 架构代号 |

---

**文档结束**