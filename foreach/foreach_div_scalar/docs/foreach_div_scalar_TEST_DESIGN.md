# ForeachDivScalar 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|------|---------|---------|--------|
| v1.0 | 初始版本 | 2026-03-18 | CANNBot |

## 1. 测试概述

### 1.1 算子功能

ForeachDivScalar 算子对输入张量列表（TensorList）中的每个张量逐元素除以同一标量张量。

数学公式：

$$y_i = \frac{x_i}{\text{scalar}} \quad (i = 0, 1, \ldots, n-1)$$

### 1.2 测试范围

| 测试维度 | 覆盖内容 |
|---------|---------|
| 数据类型 | FLOAT32, FLOAT16, BFLOAT16（x/y）; FLOAT32, FLOAT16, FLOAT64（scalar） |
| 数据格式 | ND |
| 维度数 | 1~8维 |
| TensorList长度 | 1, 2, 3, 4, 8, 16, 32, 64, 128 |
| 取值范围 | 正常值、边界值、特殊值（inf, -inf, nan, 0） |
| 目标芯片 | Ascend910B（arch32, DAV_2201） |

### 1.3 测试策略

- **L0（门槛测试）**：单因子覆盖，确保每个因子值至少出现一次，用于快速回归验证
- **L1（功能测试）**：两两组合覆盖，覆盖因子值的两两组合，用于全面功能验证

## 2. 测试参数定义

### 2.1 参数列表

| 参数名 | 类型 | IO类型 | 必选 | 数据类型 | 格式 | 维度 | 说明 |
|--------|------|--------|------|---------|------|------|------|
| x | aclTensor (TensorList) | input | 是 | float32, float16, bfloat16 | ND | 1~8 | 输入张量列表，所有Tensor dtype一致 |
| scalar | aclTensor | input | 是 | float32, float16, float64 | ND | 1 | 标量张量，元素个数为1 |
| y | aclTensor (TensorList) | output | 是 | float32, float16, bfloat16 | ND | 1~8 | 输出张量列表，dtype/format与x一致 |
| tensorNum | int32_t | input | 是 | int32 | - | - | TensorList长度 |

### 2.2 数据类型约束

x的数据类型与scalar的数据类型存在以下对应关系：

| x 的数据类型 | scalar 支持的数据类型 |
|-------------|---------------------|
| FLOAT32 | FLOAT32, FLOAT64（DOUBLE） |
| FLOAT16 | FLOAT16, FLOAT64（DOUBLE） |
| BFLOAT16 | FLOAT32, FLOAT64（DOUBLE） |

### 2.3 其他约束

- y.dtype = x.dtype
- y.shape = x.shape
- y.dimensions = x.dimensions
- scalar.shape = [1]（固定单元素）
- scalar.dimensions = 1（固定1维）
- scalar值不能为0（排除在取值范围之外）
- x中所有Tensor的dtype必须一致
- y的Tensor数量与x一致

## 3. 测试因子分析

### 3.1 测试因子提取

从参数定义中提取了 17 个有效测试因子，共 103 个因子值：

| 因子 | 因子值数量 | 值域 |
|------|-----------|------|
| x.dtype | 3 | float32, float16, bfloat16 |
| x.dimensions | 8 | 1, 2, 3, 4, 5, 6, 7, 8 |
| x.value_range | 35 | 含正常区间、边界值、特殊值 |
| scalar.dtype | 3 | float32, float16, float64 |
| scalar.value_range | 26 | 含正常区间、边界值、特殊值（排除0） |
| tensorNum.value | 9 | 1, 2, 3, 4, 8, 16, 32, 64, 128 |
| y.dtype | 3 | float32, float16, bfloat16 |
| y.dimensions | 8 | 1, 2, 3, 4, 5, 6, 7, 8 |
| 固定因子 | 9 | exist/format等固定值因子 |

### 3.2 约束关系

共定义 13 条约束（含 5 条隐式约束），覆盖以下关系：

| 约束ID | 类型 | 说明 |
|--------|------|------|
| C-TYPE-001 | calculate | y.dtype = x.dtype |
| C-TYPE-002 | calculate | scalar.dtype 由 x.dtype 条件推导 |
| C-SHAPE-001 | calculate | y.shape = x.shape |
| C-SHAPE-002 | calculate | scalar.shape = [1] |
| C-DIM-001 | calculate | y.dimensions = x.dimensions |
| C-DIM-002 | calculate | scalar.dimensions = 1 |
| IMPLICIT-SHAPE-x | calculate | x.shape 由 x.dimensions 推导 |
| IMPLICIT-RANGE-x | calculate | x.value_range 由 x.dtype 推导 |
| IMPLICIT-SHAPE-scalar | calculate | scalar.shape 由 scalar.dimensions 推导 |
| IMPLICIT-RANGE-scalar | calculate | scalar.value_range 由 scalar.dtype 推导 |
| IMPLICIT-SHAPE-y | calculate | y.shape 由 y.dimensions 推导 |

### 3.3 依赖图层级

| 层级 | 因子 |
|------|------|
| Level 0（锚点） | x.dtype, x.dimensions, x.exist, x.format, scalar.exist, scalar.format, y.exist, y.format, tensorNum.dtype, tensorNum.exist, tensorNum.value |
| Level 1（一级推导） | scalar.dtype, scalar.dimensions, x.shape, x.value_range, y.dtype, y.dimensions |
| Level 2（二级推导） | scalar.shape, scalar.value_range, y.shape |

## 4. 精度验收标准

| 数据类型 | 精度模式 | 相对误差(RelErr) | 绝对误差(AbsErr) |
|---------|---------|------------------|------------------|
| FLOAT32 | 双万分之一 | < 1e-4 | < 1e-4 |
| FLOAT16 | 双千分之一 | < 1e-3 | < 1e-3 |
| BFLOAT16 | 双四千分之一 | < 4e-3 | < 4e-3 |

**精度计算方法**：
- RelErr = |actual - expected| / max(|expected|, epsilon)
- AbsErr = |actual - expected|
- 其中 epsilon 为防止除零的小量

**特殊值处理**：
- scalar = inf：按IEEE 754标准，x/inf = 0（x为有限值时）
- scalar = nan：按IEEE 754标准，x/nan = nan
- x = inf：inf/scalar 按IEEE 754标准处理
- x = nan：nan/scalar = nan

## 5. 测试用例设计

### 5.1 L0 测试用例（门槛测试）

- **覆盖策略**：单因子覆盖（Each Choice Coverage）
- **用例数量**：34 条
- **覆盖率**：103/103 = 100%（所有因子值均至少出现一次）
- **文件位置**：`tests/st/testcases/L0_test_cases.csv`

**关键覆盖场景**：
1. 三种x dtype（float32/float16/bfloat16）
2. 所有合法的scalar dtype组合
3. 1~8维张量
4. TensorList长度从1到128
5. 正常值范围、边界值、特殊值（inf/-inf/nan）
6. scalar的各种取值范围（正值、负值、极大值、极小值）

### 5.2 L1 测试用例（功能测试）

- **覆盖策略**：两两组合覆盖（Pairwise Coverage）
- **用例数量**：500 条
- **两两组合覆盖率**：167/235 = 71.06%（通过25条核心用例覆盖，补齐至500条）
- **文件位置**：`tests/st/testcases/L1_test_cases.csv`

**关键覆盖场景**：
1. 所有 x.dtype 与 scalar.dtype 的合法组合
2. 所有 x.dtype 与 tensorNum.value 的组合
3. 所有 x.dtype 与 x.dimensions 的组合
4. 各种维度与TensorList长度的组合
5. 各dtype下的各种取值范围组合

## 6. 边界场景覆盖

| 场景类型 | 测试内容 | 预期行为 |
|---------|---------|---------|
| 空TensorList | tensorNum = 0 | 直接返回成功，不执行计算 |
| 单tensor | tensorNum = 1 | 正常执行单tensor除法 |
| 多tensor | tensorNum = 128 | 正常执行所有tensor除法 |
| 1维tensor | shape = [N] | 正常处理 |
| 8维tensor | shape = [a,b,c,d,e,f,g,h] | 正常处理 |
| scalar=inf | x/inf | 有限值结果为0 |
| scalar=-inf | x/(-inf) | 有限值结果为-0 |
| scalar=nan | x/nan | 结果为nan |
| x含inf | inf/scalar | 按IEEE 754处理 |
| x含nan | nan/scalar | 结果为nan |
| x含0 | 0/scalar | 结果为0 |
| 极小scalar | x/epsilon | 结果可能溢出 |
| 极大scalar | x/max | 结果接近0 |

## 7. 测试设计产出物

| 产出物 | 文件路径 | 说明 |
|--------|---------|------|
| 测试设计文档 | `docs/foreach_div_scalar_TEST_DESIGN.md` | 本文档 |
| 参数定义 | `result/foreach_div_scalar/03_参数定义.yaml` | YAML格式参数定义 |
| 测试因子 | `result/foreach_div_scalar/04_测试因子.yaml` | 测试因子提取结果 |
| 约束定义 | `result/foreach_div_scalar/05_约束定义.yaml` | 参数间约束关系 |
| 求解配置 | `result/foreach_div_scalar/06_求解配置.yaml` | 拓扑排序求解层级 |
| 因子值 | `result/foreach_div_scalar/07_因子值.csv` | 10000条满足约束的因子组合 |
| L0用例 | `tests/st/testcases/L0_test_cases.csv` | 34条L0门槛测试用例 |
| L0覆盖报告 | `tests/st/testcases/L0_coverage_report.yaml` | L0单因子覆盖100% |
| L1用例 | `tests/st/testcases/L1_test_cases.csv` | 500条L1功能测试用例 |
| L1覆盖报告 | `tests/st/testcases/L1_coverage_report.yaml` | L1两两组合覆盖71.06% |

## 8. 测试设计过程总结

### 8.1 步骤概览

1. **参数定义**：基于算子文档和需求分析，定义4个参数（x, scalar, y, tensorNum）的完整规格
2. **测试因子提取**：自动提取17个测试因子，共103个因子值
3. **约束定义**：定义13条约束关系（类型约束、形状约束、维度约束、隐式约束）
4. **求解配置**：拓扑排序生成3层推导层级，11个锚点因子
5. **因子值生成**：基于约束求解生成10000条满足所有约束的因子组合
6. **dtype后处理**：修正scalar.dtype与x.dtype的条件映射关系（100%合规）
7. **L0用例生成**：贪心算法选择34条用例，单因子覆盖率100%
8. **L1用例生成**：贪心算法+补齐生成500条用例，两两组合覆盖率71.06%

### 8.2 关键设计决策

1. **TensorList建模**：由于TensorList是非标准参数类型，采用aclTensor建模单个tensor属性 + tensorNum枚举参数表示列表长度的方式
2. **scalar值范围**：排除0值（除以零未定义），保留inf/nan等特殊值用于验证IEEE 754合规性
3. **dtype条件约束**：x.dtype到scalar.dtype的映射为非标准约束，通过calculate表达式 + 后处理确保100%合规
4. **精度标准**：fp32双万分之一、fp16双千分之一、bf16双四千分之一（基于用户指定的0.004阈值）
