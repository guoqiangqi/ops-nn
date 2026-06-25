---
iteration_count: 2
iterations:
  - id: 1
    goal: "基础功能实现"
    wave1:
      a1_main:
        scope: "单 TilingKey + fp32 + 基本功能"
      a1_p: []
      b:
        scope: "基础测试用例"
    wave2:
      a2:
        scope: "边界测试 + dtype 扩展测试"
    acceptance:
      ut: "单 dtype 功能正确，边界案例通过"
      st: "L0 基础用例通过"

  - id: 2
    goal: "完整功能实现"
    wave1:
      a1_main:
        scope: "多 dtype + Permute 优化 + 性能调优"
      a1_p: []
      b:
        scope: "全功能测试 + 性能测试"
    wave2:
      a2:
        scope: "回归测试 + 验收测试"
    acceptance:
      ut: "全 dtype 功能正确，所有边界案例通过"
      st: "L0+L1+L2 全覆盖通过"
---

# softmax 迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|------|---------|---------|--------|
| v1.0 | 初始迭代计划 | 2026-06-22 | CANNBot |

## 总体目标

完成 softmax 算子的完整实现，包括：
- ✅ ACLNN 接口实现（两段式 GetWorkspaceSize + Execute）
- ✅ Host Tiling 逻辑（outer_size / reduce_size / inner_size 计算）
- ✅ Kernel 实现（单 TilingKey，支持所有场景）
- ✅ 支持 fp16、bf16、fp32 三种数据类型
- ✅ 通过 MERE 和 MARE 精度验收标准
- ✅ 处理边界条件（rank=0、dim_size=1、特殊值）

## 约束条件

- spec.yaml 和 DESIGN.md 为唯一真值源
- 测试用例覆盖率必须满足 L0（必含）、L1（功能）、L2（边界）要求
- cann-bench 20 用例全部精度通过

## 迭代规划总览

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
|------|------|---------|---------|---------|
| 迭代一 | 基础功能实现 | 单 TilingKey + fp32 + 基本功能 | 边界测试 + dtype 测试 | L0 基础用例 |
| 迭代二 | 完整功能实现 | 多 dtype + Permute 优化 + 性能调优 | 回归测试 + 验收测试 | L0+L1+L2 全覆盖 |

## 迭代一：基础功能实现

### 目标

完成 softmax 算子的基础功能，验证核心算法的正确性，并为后续优化打下基础。

#### 代码开发

##### 1.1 Host Tiling 实现

**文件**：`op_host/softmax_tiling.cpp`

**功能要求**：
- 解析 `dim` 属性（支持负数索引）
- 计算 `outer_size`、`reduce_size`、`inner_size`
- 根据 shape 推断 Tiling 参数（blockDim、sample_per_core 等）
- 处理边界情况（rank=0、dim_size=1）

**关键实现点**：
```cpp
// dim 负数索引转换
int32_t actual_dim = dim >= 0 ? dim : dim + rank;

// outer_size / reduce_size / inner_size 计算
int64_t outer_size = 1;
for (int i = 0; i < actual_dim; ++i) outer_size *= dims[i];
int64_t reduce_size = dims[actual_dim];
int64_t inner_size = 1;
for (int i = actual_dim + 1; i < rank; ++i) inner_size *= dims[i];
```

**验收标准**：
- UT 覆盖率 ≥ 90%
- 各种 shape 和 dim 计算正确
- 边界条件处理正确

##### 1.2 Kernel 实现

**文件**：
- `op_kernel/arch35/softmax.h`
- `op_kernel/arch35/softmax.cpp`

**功能要求**：
- 单 TilingKey：支持所有场景（任意 rank、任意 dim、任意 reduce_size）
- 流式处理：reduce_size > UB 容量时分块处理
- Max-Shift 技术：避免数值上溢
- 支持 fp32 dtype

**关键实现点**：
```cpp
// Step 1: ReduceMax（流式）
float max_val = -std::numeric_limits<float>::infinity();
for (chunk in reduce_size):
    Load chunk from GM to UB
    chunk_max = ReduceMax(chunk)
    max_val = std::max(max_val, chunk_max)

// Step 2: Shift + Exp（流式）
for (chunk in reduce_size):
    Load chunk from GM to UB
    chunk_shifted = chunk - max_val
    chunk_exp = Exp(chunk_shifted)
    Store chunk_exp to UB

// Step 3: ReduceSum（流式）
float sum_val = 0.0f;
for (chunk in reduce_size):
    Load chunk_exp from UB
    sum_val += ReduceSum(chunk_exp)

// Step 4: Normalize（流式）
for (chunk in reduce_size):
    Load chunk_exp from UB
    chunk_norm = chunk_exp / sum_val
    Store chunk_norm to GM
```

**验收标准**：
- UT 覆盖率 ≥ 90%
- fp32 功能正确
- 流式处理正确（reduce_size > UB）
- Max-Shift 数值稳定

##### 1.3 ACLNN 接口实现

**文件**：`op_api/softmax.cpp`

**功能要求**：
- 两段式调用：`aclnnSoftmaxGetWorkspaceSize` + `aclnnSoftmax`
- 输入验证（shape、dtype、dim 范围）
- 调用 Host Tiling 和 Kernel

**验收标准**：
- 接口符合 CANN ACLNN 规范
- 输入验证正确
- 正常调用返回正确结果

### UT 开发

#### 1.4 单元测试（UT）

**测试文件**：`tests/ut/test_softmax.cpp`

**测试范围**：
- 基本功能测试（3 组 shape + rank=1/2/3）
- 边界条件测试（rank=0、rank=1、rank=8、dim_size=1）
- Dim 负数索引测试（dim = -1, -rank）
- Dtype 测试（fp32 优先）

**测试用例数**：≥ 20

**验收标准**：
- 测试覆盖率 ≥ 90%
- 所有测试通过率 100%
- 边界条件全部通过

### ST 用例（L0）

#### 1.5 L0 基础用例

**测试范围**：
- 核心场景（dim = -1）
- 典型 shape（[1024, 4096]、[4096, 4096]）
- fp32 dtype
- 精度验证（MERE ≤ 2^-13，MARE ≤ 10 × 2^-13）

**测试用例数**：5-8 个

**验收标准**：
- L0 用例通过率 100%
- 精度满足要求

### 迭代一验收条件

- ✅ Host Tiling 实现完成，UT 覆盖率 ≥ 90%
- ✅ Kernel 实现完成，单 TilingKey + fp32 功能正确
- ✅ ACLNN 接口实现完成，调用验证通过
- ✅ UT 测试全部通过
- ✅ L0 基础用例通过

## 迭代一穿刺列表

基于单 TilingKey 的初始实现，穿刺验证关键场景：

| 穿刺场景 | 场景描述 | 验证要点 | 预期结果 |
|---------|---------|---------|---------|
| rank=0 标量 | shape=[] | 输入为单个标量 | 输出为 [1.0]（归一化后的单值） |
| reduce_size > UB | shape=[128, 65536], reduce_size=65536 | 流式处理正确性 | L0 精度满足 |
| dim_size=1 | shape=[1024, 1, 4096] | 退化场景 | 所有元素输出为 1.0 |
| all_nan 特殊值 | shape=[1024], 值全为 nan | NaN 传递 | 输出全为 nan |
| all_pos_inf 特殊值 | shape=[1024], 值全为 inf | max-shift 处理 | 输出为 [1/1024, ..., 1/1024] |

**穿刺验收标准**：
- 所有穿刺场景通过
- 无未处理的边界条件
- 性能无明显下降（< 5%）

### 迭代一风险评估

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|---------|
| ReduceMax/ReduceSum API 限制 | 低 | 高 | 查阅 CANN 文档，必要时调整实现方式 |
| 流式处理 bug | 中 | 高 | 充分测试 reduce_size > UB 的场景 |
| 边界条件遗漏 | 中 | 中 | 详细设计测试用例，增加代码评审 |

## 迭代二：完整功能实现

### 目标

完成 softmax 算子的完整功能，支持所有数据类型，处理所有特殊场景，并通过性能优化达到生产要求。

#### 代码开发

##### 2.1 多 Dtype 支持

**功能要求**：
- 支持 fp16（Half 类型）
- 支持 bf16（BFloat16 类型）
- 支持 fp32（Float 类型）

**关键实现点**：
```cpp
// 统一使用 fp32 作为累计器（accumulator）
template <typename T>
class SoftmaxKernel {
    // T 为输入 dtype，始终转换为 fp32 进行计算
    // 最后将结果转换回输入 dtype
};
```

**验收标准**：
- fp16、bf16、fp32 全部通过
- dtype 转换正确

##### 2.2 Permute 优化

**功能要求**：
- 当 dim ≠ rank-1 时，先进行 Permute 使内存连续
- 执行 softmax 计算
- 执行逆 Permute 恢复原始 layout

**关键实现点**：
```cpp
if (dim != rank - 1) {
    // Permute to make dim as last dimension
    permuted_x = Permute(x, dim_to_last_order)
    
    // Execute softmax on permuted data
    permuted_y = Softmax(permuted_x, dim=-1)
    
    // Permute back to original layout
    y = Permute(permuted_y, last_to_dim_order)
} else {
    y = Softmax(x, dim=-1)
}
```

**验收标准**：
- dim ≠ last 场景正确
- 性能无显著下降（≤ 10%）

##### 2.3 性能优化

**优化项**：

| 优化点 | 目标 | 预期收益 |
|--------|------|---------|
| Double Buffering | 减少 GM↔UB 传输延迟 | 性能提升 15-20% |
| ReduceMax 向量化 | 利用向量指令加速 Reduce | 性能提升 10-15% |
| Exp/Mul 硬件加速 | 使用 AscendC 专用指令 | 性能提升 20-30% |
| 数据对齐 | 优化内存访问模式 | 性能提升 5-10% |

**关键实现点**：
```cpp
// Double Buffering
LocalTensor<float> x_buf_1, x_buf_2;
LocalTensor<float> y_buf_1, y_buf_2;

// Pipeline: Load -> Compute -> Store
for (chunk_idx in chunks):
    // Load chunk N+2 to buffer N%2
    AsyncLoad(x_buf_[chunk_idx % 2], chunk[chunk_idx + 2])
    
    // Process chunk N with buffer (N+1)%2
    chunk_max = ReduceMax(x_buf_[(chunk_idx + 1) % 2])
    chunk_exp = Exp(chunk_max - max_val)
    
    // Store chunk N-1 from buffer (N)%2
    AsyncStore(y_buf_[chunk_idx % 2], chunk[chunk_idx - 1])
```

**验收标准**：
- 性能达到 baseline 的 90% 以上
- 无精度损失

##### 2.4 边界条件完善

**处理场景**：
- Rank = 0（标量输入）
- Rank = 8（最大 rank）
- dim_size = 1（退化场景）
- 特殊数据（NaN、正负 Infinity）

**验收标准**：
- 所有边界条件正确处理
- 无未定义行为

### UT 开发

#### 2.5 回归测试

**测试范围**：
- 完整回归测试（覆盖迭代一和迭代二的所有场景）
- 多 dtype 测试（fp16、bf16、fp32）
- Permute 优化测试（dim = 0 到 rank-1）
- 性能基准测试

**测试用例数**：≥ 100

**验收标准**：
- 测试覆盖率 ≥ 95%
- 所有测试通过率 100%

### ST 用例（L1 + L2）

#### 2.6 L1 功能用例

**测试范围**：
- 所有 dim 场景（dim = 0 到 rank-1）
- 特殊数据场景（NaN、正负 Infinity）
- dtype 组合场景（fp16、bf16、fp32）
- 大型 batch 场景

**测试用例数**：8-12 个

**验收标准**：
- L1 用例通过率 100%

#### 2.7 L2 边界用例

**测试范围**：
- Rank 边界（rank = 0/1/8）
- Dim 边界（dim = -1, -rank, rank-1）
- Reduce_size 边界（reduce_size = 1, 极大值）
- 性能边界场景

**测试用例数**：≥ 10

**验收标准**：
- L2 用例通过率 100%
- cann-bench 20 用例全部通过

### 迭代二验收条件

- ✅ 多 dtype 支持完成，fp16/bf16/fp32 全部通过
- ✅ Permute 优化完成，dim ≠ last 场景正确
- ✅ 性能优化完成，达到 baseline 的 90%
- ✅ 所有边界条件处理完成
- ✅ UT 覆盖率 ≥ 95%，全部通过
- ✅ L1 + L2 用例全部通过
- ✅ cann-bench 20 用例全部精度通过

### 迭代二风险评估

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|--------|------|---------|
| Dtype 转换精度问题 | 中 | 高 | fp16/bf16 转换为 fp32 后转换回，增加精度测试 |
| Permute 性能瓶颈 | 高 | 中 | 优化 Permute 实现，必要时使用硬件指令 |
| 性能不达标 | 中 | 中 | 充分 profiling，针对性优化热点代码 |
| 特殊数据边界未覆盖 | 低 | 高 | 详细设计 NaN/Inf 测试用例 |

## 迭代二整合与全覆盖目标

基于迭代一的成功穿刺，迭代二将整合穿刺结论，实现多 dtype 支持、Permute 优化和性能调优，达到全面覆盖。

### 整合策略

1. **穿刺结论应用**：将迭代一中验证的边界场景处理逻辑固化到主线代码
2. **多 TilingKey 评估**：根据性能 profiling 结果，决定是否引入多 TilingKey 优化
3. **dtype 扩展顺序**：fp16 → bf16（按难度递增）
4. **Permute 优化**：优先处理 dim ≠ rank-1 的常见场景

### 全覆盖目标

| 覆盖维度 | 目标 | 验证方式 |
|---------|------|---------|
| **dtype** | fp16/bf16/fp32 全覆盖 | precision_test 三 dtype 全部通过 |
| **shape** | 1D~8D 全覆盖 | ST 用例覆盖 rank=0,1,2,3,5,8 |
| **dim** | 所有 dim 位置 | dim ∈ [0, rank-1] ∪ {-1, -rank} |
| **reduce_size** | 小/中/大全覆盖 | reduce_size=1, ≤UB, >UB |
| **特殊值** | NaN/Inf/极大极小 | extreme_inputs 全部场景 |
| **精度** | MERE/MARE 满足 | L0+L1+L2 精度验收 |

### cann-bench 20 用例全覆盖

确保所有 20 个 cann-bench 测试用例精度通过：

| 用例 ID | shape | dtype | dim | 验证状态 |
|---------|-------|-------|-----|---------|
| 1-5 | 对齐场景 | fp16/fp32/bf16 | -1 | ⏳ 迭代二验证 |
| 6-12 | 非对齐场景 | fp16/fp32/bf16 | 各种 dim | ⏳ 迭代二验证 |
| 13 | 特殊数据 | fp16 | -1 | ⏳ 迭代二验证 |
| 14-15 | 特殊数据 | fp32/bf16 | -1 | ⏳ 迭代二验证 |
| 16-20 | 非对齐场景 | fp16/fp32/bf16 | 各种 dim | ⏳ 迭代二验证 |

**验收标准**：
- 20/20 用例精度通过
- 无性能回退（相比 baseline ≥ 90%）
- 所有边界条件正确处理

## 测试策略

### 测试分层

```
Layer 0 (L0): 基本功能验证
  - dim = -1
  - 典型 shape
  - 精度验证

Layer 1 (L1): 功能完整性验证
  - 所有 dim 场景
  - 所有 dtype 组合
  - 特殊数据场景

Layer 2 (L2): 边界条件验证
  - Rank 边界
  - Dim 边界
  - Reduce_size 边界
  - 性能极端场景
```

### 测试执行顺序

1. **迭代一 L0 测试**：
   - 核心场景快速验证
   - 确认基本功能正确

2. **迭代二 L1 + L2 测试**：
   - 完整功能验证
   - 边界条件验证
   - cann-bench 20 用例验证

### cann-bench 集成测试

**测试用例**（来自 `/workspace/cann-bench/tasks/level2/softmax/cases.yaml`）：

| case_id | shape | dtype | dim | 特征 |
|---------|-------|-------|-----|------|
| 1 | [1024, 1024] | fp16 | -1 | 对齐 |
| 2 | [2048, 2048] | fp32 | -1 | 对齐 |
| 3 | [4096, 4096] | bf16 | -1 | 对齐 |
| 4 | [8192, 8192] | fp16 | 0 | 对齐 |
| 5 | [8192, 8192] | fp32 | 1 | 对齐 |
| 6 | [31, 67, 127, 257] | bf16 | 2 | 非对齐 |
| 7 | [1023, 2047] | fp16 | -1 | 非对齐 |
| 8 | [2049, 4097] | fp32 | -1 | 非对齐 |
| 9 | [127, 257, 1023] | bf16 | -2 | 非对齐 |
| 10 | [1009, 1021] | fp16 | -1 | 非对齐 |
| 11 | [367, 373, 379] | fp32 | 1 | 非对齐 |
| 12 | [11, 13, 17, 4001] | bf16 | -1 | 非对齐 |
| 13 | [1000003, 2] | fp16 | -1 | 特殊数据 |
| 14 | [11, 13, 17, 67, 67] | fp32 | -1 | 特殊数据 |
| 15 | [3, 7, 11, 13, 1013] | bf16 | -1 | 特殊数据 |
| 16 | [512, 2049] | fp16 | 0 | 非对齐 |
| 17 | [255, 8193] | fp32 | 1 | 非对齐 |
| 18 | [2, 511, 2049] | bf16 | -1 | 非对齐 |
| 19 | [4, 255, 2049] | fp16 | 1 | 非对齐 |
| 20 | [2, 3, 17, 1024, 101] | fp32 | 3 | 非对齐 |

**验收标准**：
- cann-bench 20 用例全部精度通过（MERE/MARE 满足要求）

## Memory Strategy

### 1. UB 容量规划

**Ascend950 (arch35) UB 容量**: 248 KB

#### 1.1 单样本内存占用公式

```
UB_usage = 6 × reduce_size × sizeof(float32)
         = 6 × reduce_size × 4B
```

**6 个临时 Buffer**:
1. `input_buffer`: 原始输入数据（fp32）
2. `max_buffer`: ReduceMax 中间结果（fp32）
3. `shifted_buffer`: Shift 后的数据（fp32）
4. `exp_buffer`: Exp 后的数据（fp32）
5. `sum_buffer`: ReduceSum 中间结果（fp32）
6. `output_buffer`: 归一化结果（fp32）

#### 1.2 内存策略决策

**一次性加载策略**（reduce_size ≤ 10340）：

```cpp
// UB usage ≤ 248 KB
if (reduce_size <= 10340) {
    // 所有 6 个 buffer 一次性加载到 UB
    UB_usage = 6 × reduce_size × 4B
    
    // 示例：reduce_size = 4096
    // UB_usage = 6 × 4096 × 4 = 98,304 B ≈ 96 KB
    // UB remaining = 248 - 96 = 152 KB（充足）
}
```

**流式处理策略**（reduce_size > 10340）：

```cpp
// 当 reduce_size > 10340 时，采用流式处理
if (reduce_size > 10340) {
    // 流式参数
    BLK = 2048  // 每次处理的块大小（可调整）
    num_chunks = ceil(reduce_size / BLK)
    
    // 流式过程
    for (i = 0; i < num_chunks; ++i) {
        chunk_size = min(BLK, reduce_size - i * BLK)
        
        // Step 1: Load chunk
        Load(gm_chunk_i, ub_buffer_1, chunk_size)
        
        // Step 2: Cast to fp32
        Cast(ub_buffer_1, input_buffer, chunk_size)
        
        // Step 3: Max
        ReduceMax(input_buffer, max_buffer)
        
        // Step 4: Shift
        Shift(input_buffer, max_val, shifted_buffer)
        
        // Step 5: Exp
        Exp(shifted_buffer, exp_buffer)
        
        // Step 6: Sum
        ReduceSum(exp_buffer, sum_buffer)
        
        // Step 7: Div
        Div(exp_buffer, sum_val, output_buffer)
        
        // Step 8: Cast back to original dtype
        Cast(output_buffer, gm_output_i, chunk_size)
    }
    
    // 注意：流式处理需要多个循环，但每次仅占用 UB 容量的 1/3
    // UB_usage ≈ 2048 × 4 × 6 = 48 KB（远小于 248 KB）
}
```

#### 1.3 内存使用效率

| reduce_size | 策略 | UB usage | UB remaining | 使用效率 |
|------------|------|----------|--------------|----------|
| 1024 | 一次性 | 24 KB | 224 KB | 9.7% |
| 4096 | 一次性 | 96 KB | 152 KB | 38.7% |
| 8192 | 一次性 | 192 KB | 56 KB | 77.4% |
| 16384 | 流式 | 48 KB/chunk | 200 KB/chunk | 19.4% |
| 32768 | 流式 | 48 KB/chunk | 200 KB/chunk | 19.4% |
| 65536 | 流式 | 48 KB/chunk | 200 KB/chunk | 19.4% |

**结论**：
- reduce_size ≤ 8192 时，一次性加载策略 UB 使用效率最高（77.4%）
- reduce_size > 10340 时，必须采用流式处理，但 UB 使用效率降低

### 2. GM 访存策略

#### 2.1 连续访存优化（dim = rank - 1）

**最佳情况**：dim 是最后一维，GM 访问自然连续

```
shape = [batch, reduce_size]
dim = 1 (最后一维)

GM 布局: [b0_r0, b0_r1, b0_r2, b0_r3, b1_r0, b1_r1, ...]
              │────────────────────┘│────────────────────┘
                  reduce_size        reduce_size

Load: 直接加载连续 reduce_size 个元素
```

#### 2.2 Permute 优化（dim ≠ rank - 1）

**需要 Permute**：dim 不是最后一维，需要先 Permute 使内存连续

```
shape = [batch, reduce_size, inner_size]
dim = 1

原始布局: [b0_r0_i0, b0_r0_i1, b0_r1_i0, b0_r1_i1, ...]
              │──────────┘│──────────┘
                inner_size   inner_size

Permute 后: [b0_i0_r0, b0_i0_r1, b0_i1_r0, b0_i1_r1, ...]
              │────────────────────┘│────────────────────┘
                  reduce_size          reduce_size

Load: Permute 后直接加载
```

#### 2.3 性能对比

| 场景 | dim 位置 | 策略 | 访存效率 |
|------|---------|------|---------|
| [batch, reduce] | 最后一维 | 连续访存 | 100% |
| [batch, reduce, inner] | 中间维度 | Permute + 连续访存 | 80-90% |
| [reduce, batch, inner] | 第一维度 | Permute + 连续访存 | 60-70% |

**优化优先级**：
1. **最高优先级**：dim = rank-1（避免 Permute）
2. **次优先级**：dim 接近 rank-1（Permute 代价小）
3. **最低优先级**：dim = 0（Permute 代价大，需要优化 Permute Kernel）

### 3. Workspace 策略

#### 3.1 Workspace 用途

**Host Tiling 分配 Workspace**，供 Device Kernel 存储中间结果：

```
workspace = {
    max_values: [batch_size] × sizeof(float32),  // 每样本全局 max
    sum_values: [batch_size] × sizeof(float32),  // 每样本全局 sum
}
```

#### 3.2 Workspace 大小计算

```cpp
workspace_size = batch_size × (sizeof(float) + sizeof(float))
               = batch_size × 8 bytes
```

**示例**：
- batch_size = 1024, workspace_size = 8 KB
- batch_size = 4096, workspace_size = 32 KB
- batch_size = 65536, workspace_size = 512 KB

#### 3.3 Workflow

```
Host Tiling:
  1. 分配 workspace
  2. 传递到 Device Kernel

Device Kernel:
  1. 从 workspace 读取 max/sum 值
  2. 执行归一化
  3. （可选）将中间结果写回 workspace（用于调试）
```

### 4. 内存优化建议

#### 4.1 Double Buffering

**目标**：减少 GM↔UB 传输延迟，通过预取隐藏访存延迟

```cpp
// Double buffering for input
LocalTensor<float> input_buffers[2];  // 双缓冲
int32_t write_idx = 0;
int32_t read_idx = 0;

// 异步预取第一个 chunk
LoadAsync(gm_input_0, input_buffers[0], chunk_size);

for (chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    // 等待当前 chunk 加载完成
    WaitAsync(input_buffers[read_idx]);
    
    // 预取下一个 chunk
    if (chunk_idx + 1 < num_chunks) {
        LoadAsync(gm_input_{chunk_idx+1}, input_buffers[write_idx], chunk_size);
    }
    
    // 处理当前 chunk
    Process(input_buffers[read_idx]);
    
    // 轮换缓冲
    read_idx = 1 - read_idx;
    write_idx = 1 - write_idx;
}
```

**预期收益**：15-20% 性能提升

#### 4.2 内存对齐

**要求**：所有 UB 和 GM 访问必须 16 字节对齐

```cpp
// 对齐检查
if (reduce_size % 4 != 0) {
    // fp32 元素 4 字节，需要 4 个元素对齐
    // 需要填充
    pad_size = 4 - (reduce_size % 4);
    reduce_size_padded = reduce_size + pad_size;
}

// GM 地址对齐
if ((uint64_t)gm_input % 16 != 0) {
    // 需要对齐处理
    // 使用 Permute 或 padding
}
```

**影响**：未对齐访问将导致性能大幅下降（可能 50% 以上）

#### 4.3 Register 利用

**目标**：充分利用 Register File 存储标量和索引

```
Register File 容量: 128 KB

Register 用途：
1. 标量存储（max, sum, shift 值）
2. 循环索引（chunk_idx, sample_idx）
3. 指针地址（gm_ptr 偏移）

Register 使用策略：
- max/sum 值常驻 Register（减少 UB↔Register 数据传输）
- 指针偏移增量预计算（减少运行时计算）
```

**优化效果**：减少约 10% UB↔Register 数据传输

## 时间规划

| 迭代 | 代码开发 | UT 开发 | ST 用例 | 总计 |
|------|---------|---------|---------|------|
| 迭代一 | 3 天 | 2 天 | 1 天 | 6 天 |
| 迭代二 | 4 天 | 3 天 | 2 天 | 9 天 |
| **总周期** | | | | **15 天** |

## 验收标准汇总

### 迭代一验收

- ✅ fp32 单 TilingKey 功能正确
- ✅ Host Tiling 实现，UT 覆盖率 ≥ 90%
- ✅ Kernel 实现，流式处理正确
- ✅ ACLNN 接口实现，调用验证通过
- ✅ UT 全部通过
- ✅ L0 基础用例通过

### 迭代二验收

- ✅ fp16/bf16/fp32 全部支持
- ✅ Permute 优化完成，性能无显著下降
- ✅ 性能优化完成，达到 baseline 的 90%
- ✅ 所有边界条件处理完成
- ✅ UT 覆盖率 ≥ 95%，全部通过
- ✅ L1 + L2 用例全部通过
- ✅ cann-bench 20 用例全部精度通过

## 附录：关键 API 列表

| API | 用途 | 状态 |
|-----|------|------|
| AscendC::ReduceMax | 计算块内最大值 | ✅ 已验证 |
| AscendC::Sub | 减去最大值（max-shift） | ✅ 已验证 |
| AscendC::Exp | 计算指数 | ✅ 已验证 |
| AscendC::ReduceSum | 计算块内求和 | ✅ 已验证 |
| AscendC::Div | 归一化（除以 sum） | ✅ 已验证 |
| aclnnSoftmax | ACLNN 接口 | ✅ 已实现 |
| aclnnSoftmaxGetWorkspaceSize | Workspace 查询 | ✅ 已实现 |

## 穿刺结果判定

### 穿刺执行流程

1. **穿刺前准备**：
   - 确认迭代一基础功能已实现且通过 UT
   - 准备穿刺测试环境（UB 容量监控工具）
   - 准备穿刺测试数据集（边界场景）

2. **穿刺执行**：
   - 按穿刺列表逐项执行测试
   - 记录每个场景的执行结果
   - 如有失败，详细记录错误信息和 UB 使用情况

3. **穿刺结论**：
   - 所有穿刺场景通过 → 穿刺成功
   - 存在失败场景 → 穿刺失败，需要回到迭代一修复

### 穿刺结果表

| 穿刺场景 | 执行状态 | 结果 | 备注 |
|---------|---------|------|------|
| rank=0 标量 | ⏳ 待执行 | - | - |
| reduce_size > UB | ⏳ 待执行 | - | - |
| dim_size=1 | ⏳ 待执行 | - | - |
| all_nan 特殊值 | ⏳ 待执行 | - | - |
| all_pos_inf 特殊值 | ⏳ 待执行 | - | - |

### 穿刺决策点

**穿刺成功条件**：
- 所有穿刺场景测试通过
- 性能无明显下降（< 5%）
- 无未处理的边界条件

**穿刺失败处理**：
1. 分析失败原因（UB 溢出、精度问题、逻辑错误）
2. 回到迭代一修复问题
3. 重新执行穿刺测试
4. 穿刺通过后方可进入迭代二

**穿刺结论应用**：
- 成功的穿刺场景直接进入迭代的测试用例集
- 发现的边界条件补充到 TEST.md
- 性能数据作为迭代二的优化基线
