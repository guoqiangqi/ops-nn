# DESIGN_PREP: Softmax 算子设计准备

## 一、算子特征

**算子类型**: ReductionComposite  
**范式**: [Reduction, NumericalStable, FusedComposite]  
**数学语义**:
```
x_max = reduce_max(x, axis=dim, keepdims=True)
x_shift = x - x_max                    # 数值稳定 max-shift
x_exp = exp(x_shift)
denom = reduce_sum(x_exp, axis=dim, keepdims=True)
y = x_exp / denom
```

## 二、芯片与架构

| 项目 | 值 |
|------|-----|
| 目标芯片 | Ascend950PR |
| NpuArch | DAV_3510 |
| arch 简写 | arch35 |
| UB 容量 | 248 KB |
| Cube 核数 | 28 (PCIE) / 32 (Server) |
| BT 容量 | 4 KB |

## 三、路线决策

### 3.1 选型判断

| 路线 | 适用性 | 理由 |
|------|--------|------|
| **SIMD** ✓ | 推荐 | softmax 是 row-major reduction，单核处理一个或多个 slice，适合 SIMD 数据通路 |
| RegBase | 不推荐 | 无跨 slice 寄存器共享需求；softmax 操作域局限于单个 slice |

### 3.2 决策结论

**采用 SIMD 路线**
- 理由：softmax 本质是逐行（或逐元素在指定维度）的 normalization，每行独立可并行处理，SIMD 数据通路可高效利用向量指令，无需跨行寄存器共享。

## 四、模板选型

### 4.1 Paradigm 映射

| Paradigm | 对应模板 | 说明 |
|----------|----------|------|
| Reduction | `TilingTemplate_Reduction` | 按 (outer, reduce, inner) 三段分块 |
| NumericalStable | `TilingTemplate_NumericalStable` | max-shift 数值稳定 |
| FusedComposite | `TilingTemplate_FusedComposite` | 五步原语融合 |

### 4.2 Tiling 模板选择

采用 **Reduction + FusedComposite** 复合模板：
- **数据流**: 输入 → max-shift → subtract → exp → reduce_sum → divide → 输出
- **分块策略**:
  - outer_size: dim 之前所有维度乘积
  - reduce_size: dim 维度大小 (softmax 操作域)
  - inner_size: dim 之后所有维度乘积
- **内存布局转换**:
  - 若 dim != -1，先 permute 到末维度处理，后 permute 回来
  - tiling 在 permute 后的空间进行分块

## 五、关键 Ascend C API 验证

### 5.1 核心 API 清单

| API | 用途 | 验证状态 |
|-----|------|----------|
| `AscendC::ReduceMax` | 求 dim 维度最大值 (max-shift) | ✓ 已验证 |
| `AscendC::Sub` | 广播减法 (x - max) | ✓ 已验证 |
| `AscendC::Exp` | 指数运算 | ✓ 已验证 |
| `AscendC::ReduceSum` | 求 exp 后元素和 (denom) | ✓ 已验证 |
| `AscendC::Div` | 广播除法 (exp / sum) | ✓ 已验证 |
| `AscendC::Cast` | bf16 → fp32 精度提升 | ✓ 已验证 |
| `AscendC::Permute` | 非末维度 permute 转换 | ⚠ 待验证 |
| `AscendC::DataCopy` / `CopyIn` / `CopyOut` | GM ↔ UB 数据搬运 | ✓ 已验证 |

### 5.2 API 验证来源

- **CANN 官方文档**: `$ASCEND_HOME_PATH/include/ascendc/` 中的 API 头文件
- **ops-nn 仓库参考**: `activation/softmax_v2/op_kernel/` 中的已验证实现
- **aclnn_launch_example**: cann-bench 提供的 ACLNN 注册框架

### 5.3 待补充项

- **Permute API 验证**: 需确认 `AscendC::Permute` 是否支持任意维度 permutation，或需手动实现 strided access
- **ReduceMax/ReduceSum 参数**: 需确认 count 模式 vs mask 模式的适用场景

## 六、UB 容量估算

### 6.1 估算假设

| 项目 | 值 |
|------|-----|
| 数据类型 | float32 (最坏情况，4B/element) |
| reduce_size | 4096 (较大 reduce 维度) |
| UB 容量 | 248 KB = 253,952 B |
| buffer 数量 | 4 (input, max_shift_output, exp, final_output) |

### 6.2 容量计算

```
单 buffer 占用: 4096 × 4B = 16,384 B (16 KB)
4 buffer 占用: 16 KB × 4 = 64 KB
UB 利用率: 64 KB / 248 KB ≈ 25.8%
```

**结论**: ✓ UB 容量充足，无需特殊分块策略

### 6.3 特殊情况处理

若 reduce_size > 16384 (64 K elements):
- 采用流式处理：分块 reduce (streaming reduce)
- 每块 reduce_size_block = floor(UB / buffer_count / sizeof(dtype))
- 块间同步：先累积 max，再 exp 后累积 sum

## 七、设计难点与风险

### 7.1 技术难点

| 难点 | 原因 | 解决方案 |
|------|------|----------|
| 非末维度处理 | dim != -1 时内存布局不连续 | 采用 permute 转换到末维度，tiling 在 permute 后进行 |
| 数值稳定 (max-shift) | exp(x) 在 fp16/fp32 易上溢 | 先求 max，再 exp(x - max)，保证数值稳定 |
| bf16 精度 | bf16 范围窄，中间结果可能丢失精度 | 输入先 Cast 到 fp32，计算后再 Cast 回 bf16 |
| Reduce 边界 | dim_size 不为 2^n 时对齐 | 采用 count 模式 reduce，支持任意 size |

### 7.2 风险评估

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|----------|
| Permute API 不支持 | 中 | 需手动实现 strided access，增加 Kernel 复杂度 | 先验证 API；若不支持，使用循环分块 + 显式索引 |
| ReduceMax 性能瓶颈 | 低 | reduce_size 较大时影响整体性能 | 优先优化 ReduceMax：使用 double buffer，最大化向量指令利用率 |
| bf16 Cast 开销 | 中 | Cast 增加 1 次额外 UB 占用 | 在 UB 估算中预留 Cast buffer；采用 double buffer 隐藏延迟 |

## 八、设计决策记录

### 8.1 已验证决策

| # | 决策 | 理由 |
|---|------|------|
| 1 | 采用 SIMD 路线 | softmax 是逐行 normalization，无需跨行寄存器共享 |
| 2 | Reduction + FusedComposite 模板 | 对应算子的 Reduction + 数值稳定 + 多步融合 |
| 3 | 优先处理 dim = -1 情况 | cann-bench 20 用例中多数为末维度 softmax |
| 4 | bf16 采用 Cast 到 fp32 策略 | 保证中间计算精度 |

### 8.2 待验证决策

| # | 决策 | 验证项 |
|---|------|--------|
| 1 | Permute API 可用性 | 确认是否支持任意维度 permutation |
| 2 | ReduceMax/ReduceSum 性能 | 大 reduce_size 时的性能表现 |
| 3 | UB 实际利用率 | 实测确认估算是否准确 |

## 九、输入承接确认

**已完成**:
- ✓ spec.yaml 已通过 9-stage 校验
- ✓ spec.yaml 已完成 13 条 SPEC-* 评审
- ✓ REQUIREMENTS.md 需求分析完整
- ✓ cann-bench 用例需求已纳入 (20 cases, float16/float32/bfloat16)

**待补充**:
- Permute API 验证
- 实测 UB 容量验证

---

**文档类型**: DESIGN_PREP (设计准备)  
**目标**: 为 1.3b 分段切片提供路线决策、模板选型、API 验证结论  
**下一步**: 调用 `spec-to-design/slice_design_inputs.py` 创建分段输入包