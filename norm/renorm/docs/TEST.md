# renorm 算子测试设计文档

## spec.yaml 测试映射

| spec 字段 | 测试覆盖位置 | 说明 |
|-----------|-------------|------|
| dtype_policy.supported_combinations | L0 用例：FP32/FP16/BF16 单 dtype | 三种 dtype 组合均测试 |
| outputs[].shape_rule (out.shape=self.shape) | L0/L1 shape 用例 | 输出与输入同 shape |
| numerical_tolerance.per_dtype | 所有精度用例 | FP32=2^-14, FP16=2^-11, BF16=2^-9 |
| boundary_conditions | L0/L1 边界用例 | rank=0/空tensor/dim越界/maxNorm=0等 |
| extreme_inputs | L1 极端用例 | NaN/Inf/全零/上溢边界 |

## 1. 测试因子

| 因子 | 取值 | 优先级 |
|------|------|--------|
| self.dtype | float16, float32, bfloat16 | P0 |
| self.shape | [2,3], [3,4], [4,8], [2,3,4], [3,4,5], [2,3,4,5] | P0 |
| self.format | ND | P0 |
| p | 0.0, 1.0, 2.0, 3.0, inf | P0 |
| dim | 0, 1, -1, -2 | P0 |
| maxNorm | 0.0, 1.0, 5.0, 10.0, 100.0 | P0 |
| 非连续Tensor | True/False | P1 |

## 2. 约束关系

- out.dtype = self.dtype（类型一致）
- out.shape = self.shape（shape 一致）
- dim ∈ [-ndim, ndim-1]（维度合法）
- p >= 0（范数幂次非负）
- maxNorm >= 0（最大范数非负）
- self.rank ∈ [2, 8]（维度范围约束）

## 3. L0 门槛用例

| ID | self.dtype | self.shape | p | dim | maxNorm | 目标 |
|----|-----------|------------|---|-----|---------|------|
| L0-001 | float32 | [3,4] | 2.0 | 0 | 5.0 | FP32 基础功能 |
| L0-002 | float16 | [3,4] | 2.0 | 0 | 5.0 | FP16 基础功能 |
| L0-003 | bfloat16 | [3,4] | 2.0 | 0 | 5.0 | BF16 基础功能 |
| L0-004 | float32 | [3,4] | 0.0 | 0 | 2.0 | p=0（非零值计数） |
| L0-005 | float32 | [3,4] | inf | 0 | 5.0 | p=inf（绝对值最大） |
| L0-006 | float32 | [2,3] | 2.0 | -1 | 1.0 | dim=-1（最内层维） |
| L0-007 | float32 | [2,3] | 2.0 | 0 | 0.0 | maxNorm=0（输出全零） |
| L0-008 | float32 | [3,4] | 2.0 | 0 | 100.0 | norm<=maxNorm（不缩放） |
| L0-009 | float32 | [0,4] | 2.0 | 0 | 5.0 | 空 Tensor |
| L0-010 | float32 | [1,4] | 2.0 | 0 | 5.0 | reduce 轴长度=1 |

## 4. L1 功能/精度用例

### 4.1 dtype 组合覆盖

| dtype | shape | p | dim | maxNorm | 说明 |
|-------|-------|---|-----|---------|------|
| float32 | [4,8] | 1.0 | 0 | 5.0 | FP32 p=1 L1-norm |
| float32 | [4,8] | 2.0 | 0 | 5.0 | FP32 p=2 L2-norm |
| float32 | [4,8] | 3.0 | 0 | 5.0 | FP32 p=3 L3-norm |
| float16 | [4,8] | 1.0 | 0 | 5.0 | FP16 p=1 |
| float16 | [4,8] | 2.0 | 0 | 5.0 | FP16 p=2 |
| float16 | [4,8] | 3.0 | 0 | 5.0 | FP16 p=3（精度挑战） |
| bfloat16 | [4,8] | 1.0 | 0 | 5.0 | BF16 p=1 |
| bfloat16 | [4,8] | 2.0 | 0 | 5.0 | BF16 p=2 |
| bfloat16 | [4,8] | 3.0 | 0 | 5.0 | BF16 p=3 |

### 4.2 dim 位置覆盖

| shape | dim | 说明 |
|-------|-----|------|
| [4,8] | 0 | dim=0 第一维 |
| [4,8] | 1 | dim=1 第二维 |
| [4,8] | -1 | dim=-1 最内层 |
| [4,8] | -2 | dim=-2 倒数第二维 |
| [2,3,4] | 0 | 3D dim=0 |
| [2,3,4] | 1 | 3D dim=1 |
| [2,3,4] | 2 | 3D dim=2（最内层） |
| [2,3,4,5] | -1 | 4D 最内层 |

### 4.3 p 值覆盖

| p | 说明 |
|---|------|
| 0.0 | 0-范数（非零值计数） |
| 0.5 | 分数范数 |
| 1.0 | 1-范数 |
| 2.0 | 2-范数 |
| 3.0 | 3-范数 |
| 10.0 | 高次范数 |
| inf | inf-范数 |

### 4.4 maxNorm 覆盖

| maxNorm | 说明 |
|---------|------|
| 0.0 | 所有输出为零 |
| 0.01 | 极小阈值 |
| 1.0 | 常用阈值 |
| 5.0 | 中等阈值 |
| 100.0 | 大阈值（几乎不缩放） |

### 4.5 边界与极端

| 场景 | 说明 |
|------|------|
| 全零输入 | norm=0 → 不缩放 |
| 全相同值 | 均匀缩放 |
| 含 NaN | NaN 传播 |
| 含 +inf | 范数=inf → 缩放 |
| 含 -inf | 处理负无穷 |
| FP16 大值 | 上溢边界精度 |
| 非连续 Tensor | strides 处理 |
| 高维 (5D/6D) | 多维处理 |

## 5. L2 异常用例

| ID | 场景 | 预期错误 | 说明 |
|----|------|----------|------|
| L2-001 | self dtype=int32 | dtype_not_supported | 不支持的 dtype |
| L2-002 | self rank=1 | shape_mismatch | 维度不足 |
| L2-003 | self rank=9 | shape_mismatch | 维度超限 |
| L2-004 | dim 越界 | attribute_value_out_of_range | dim 超出范围 |
| L2-005 | p < 0 | attribute_value_out_of_range | 负数范数 |
| L2-006 | maxNorm < 0 | attribute_value_out_of_range | 负数 maxNorm |
| L2-007 | out shape != self shape | shape_mismatch | shape 不一致 |
| L2-008 | out dtype != self dtype | dtype_not_supported | dtype 不一致 |
| L2-009 | self 为空指针 | null_input | 空指针输入 |
| L2-010 | p 为空指针 | null_input | 空指针参数 |

## 6. 精度验证标准

| dtype | atol | rtol | metric | 参考实现 |
|-------|------|------|--------|----------|
| float32 | 2^-14 (≈6.1e-5) | 2^-14 | max_relative | torch.renorm |
| float16 | 2^-11 (≈4.9e-4) | 2^-11 | max_relative | torch.renorm |
| bfloat16 | 2^-9 (≈1.95e-3) | 2^-9 | max_relative | torch.renorm |

## 7. spec.yaml 测试映射

| spec boundary/extreme | TEST.md 覆盖位置 | 用例 ID |
|----------------------|-----------------|---------|
| reduce_axis_size_1 | L0-010 | L0-010 |
| rank_zero_scalar | L2-002 | L2-002 |
| empty_tensor | L0-009 | L0-009 |
| dim越界(负向) | L2-004 | L2-004 |
| maxNorm=0 | L0-007 | L0-007 |
| norm<=maxNorm | L0-008 | L0-008 |
| p=0 | L0-004 | L0-004 |
| p=inf | L0-005 | L0-005 |
| dtype不支持 | L2-001 | L2-001 |
| inject_nan | L1 边界用例 | - |
| single_pos_inf | L1 边界用例 | - |
| all_zero | L1 边界用例 | - |
| fp16上溢边界 | L1 边界用例 | - |
