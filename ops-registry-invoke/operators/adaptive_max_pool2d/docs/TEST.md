# AdaptiveMaxPool2D 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|-----|---------|---------|--------|
| v1.0 | 初始版本 | 2026-05-16 | CANNBot |

## 1. 测试范围

### 1.1 算子基本信息

- **算子名称**: aclnnAdaptiveMaxPool2D
- **目标产品**: Ascend 950PR / Ascend 950DT
- **功能**: 对输入特征图进行二维自适应最大池化，输出固定大小的特征图及最大值位置的展平索引
- **输出数量**: 2 个（output: 浮点池化结果，indices: 整数展平索引）

### 1.2 测试参数

| 参数名 | 类型 | 输入/输出 | 测试因子 |
|--------|------|-----------|---------|
| input | aclTensor | 输入 | dimensions: [3, 4], dtype: [float16, bfloat16, float32], format: [ND] |
| outputSize | aclIntArray | 输入 | length: 2 (固定), value: 正整数对 (H_out, W_out) |
| indicesDtype | int64_t | 输入 | value: [int32, int64] |
| output | aclTensor | 输出 | dtype 与 input 一致, shape 由 input batch/channel + outputSize 决定 |
| indices | aclTensor | 输出 | dtype 由 indicesDtype 决定, shape 与 output 一致 |

### 1.3 关键测试场景

| 场景 ID | 场景描述 | 覆盖目标 |
|---------|---------|---------|
| C8-S1 | 下采样: H_out < H_in, W_out < W_in | 标准池化功能 |
| C8-S2 | 等大小: H_out = H_in, W_out = W_in | 恒等映射 |
| C8-S3 | 上采样: H_out > H_in, W_out > W_in | 上采样场景（窗口可能退化为 1x1） |
| C8-S4 | 混合: H_out > H_in, W_out < W_in | 混合缩放场景 |
| C8-S5 | 混合: H_out < H_in, W_out > W_in | 混合缩放场景 |
| C8-S6 | 全局池化: outputSize = (1, 1) | 全局最大池化 |
| C8-S7 | 恒等映射: outputSize = (H_in, W_in) | 输出大小等于输入大小 |
| C8-S8 | 最小输入: H_in=1, W_in=1 | 边界退化情况 |

## 2. 精度验收标准

### 2.1 output（浮点输出）-- 浮点计算类社区标准 (MERE/MARE Threshold)

本算子 output 为窗口内最大值比较操作，属于浮点计算类算子，采用社区标准。

| 数据类型 | MERE Threshold | MARE Threshold (10x) | 数值 |
|---------|----------------|---------------------|------|
| float16 | 2^-10 | 10 * 2^-10 | MERE < 0.000977, MARE < 0.00977 |
| bfloat16 | 2^-7 | 10 * 2^-7 | MERE < 0.00781, MARE < 0.0781 |
| float32 | 2^-13 | 10 * 2^-13 | MERE < 0.000122, MARE < 0.00122 |

**误差公式**:
- MERE = avg(|actual - golden| / (|golden| + 1e-7))
- MARE = max(|actual - golden| / (|golden| + 1e-7))

**通过条件**: MERE < Threshold 且 MARE < 10 * Threshold

### 2.2 indices（整数输出）-- 整数计算类标准

| 标准 | 说明 |
|------|------|
| 二进制一致 (绝对误差为 0) | indices 为精确整数索引，NPU 输出必须与 CPU Golden 结果数值一致 |

**特殊处理**: 当窗口内存在多个相同最大值时，argmax 不唯一。验证策略：
1. 检查 indices 指向的 input 值是否等于 output 值（即 input[indices] == output）
2. 若步骤 1 通过但 indices 值与 golden 不同，视为合法（多最大值场景）

### 2.3 标杆构造方法

使用 PyTorch CPU 实现作为 Golden 参考：
```python
output_golden, indices_golden = torch.nn.functional.adaptive_max_pool2d(
    input_tensor, output_size, return_indices=True
)
```

## 3. 性能验收标准

暂无明确性能指标要求（需求文档未定义具体利用率/带宽/延迟目标）。性能基线：正确性优先，对标 PyTorch CPU 实现。

## 4. 测试用例分级

### 4.1 L0 门槛用例

- **用例数量**: 10 条
- **文件**: `tests/st/testcases/aclnnAdaptiveMaxPool2D_l0_functional.csv`
- **覆盖目标**:
  - 每个离散因子值至少出现一次（dtype: float16/bfloat16/float32, dimensions: 3/4, indicesDtype: int32/int64）
  - InfNan 覆盖（浮点 inf/nan 数据范围）
  - 维度边界覆盖（3D 和 4D 输入）
  - 格式覆盖（ND）

### 4.2 L1 功能/精度用例

- **用例数量**: 37 条
- **文件**: `tests/st/testcases/aclnnAdaptiveMaxPool2D_l1_functional.csv`
- **覆盖目标**:
  - 两两因子组合（dtype x indicesDtype x dimensions 的全组合）
  - 边界覆盖（全 1 shape、小 shape）
  - 数据范围覆盖（各 dtype 的 min/max/subnormal/inf/nan）
  - 场景覆盖（下采样/上采样/全局池化/恒等映射/混合缩放）
  - 随机 shape 补充

## 5. 约束拓扑

约束依赖关系共 4 层（详见 `tests/st/design/05_topology.md`）：

```
Level 0: 中间因子 (_N, _C, _H_in, _W_in) + 锚点因子 (dtype, dimensions, format, indicesDtype, ...)
Level 1: input.shape, outputSize.value, output.dtype, output.dimensions, indices.dtype, ...
Level 2: output.shape, indices.dimensions
Level 3: indices.shape
```

- 总因子数: 35（含 8 个中间因子）
- 显式约束: 8 个 @solves 函数
- 内置推导: 4 个（value_range, length 等自动推导）
- 未覆盖因子: 0

## 6. 测试设计产物清单

| 文件 | 路径 | 说明 |
|------|------|------|
| 参数说明文档 | `tests/st/design/01_parameter_description.md` | 清洗后的参数说明（11列统一表格） |
| 测试因子 | `tests/st/design/02_test_factors.yaml` | 因子定义（含 intermediate 区段） |
| 场景枚举 | `tests/st/design/03_scenario_enumeration.md` | 约束关系清单 + 子场景枚举 |
| 约束模块 | `tests/st/design/04_constraints.py` | 8 个 @solves 约束函数 |
| 拓扑报告 | `tests/st/design/05_topology.md` | 因子依赖拓扑可视化 |
| L0 用例 | `tests/st/testcases/aclnnAdaptiveMaxPool2D_l0_functional.csv` | 10 条门槛用例 |
| L1 用例 | `tests/st/testcases/aclnnAdaptiveMaxPool2D_l1_functional.csv` | 37 条功能/精度用例 |
