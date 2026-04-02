# HardSwish 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-03-24 | CANNBot |

---

## 1. 测试概述

### 1.1 被测算子

| 项目 | 内容 |
|-----|------|
| 算子名称 | HardSwish |
| ACLNN 接口 | aclnnHardSwish |
| 算子类别 | Elementwise（逐元素单目运算） |
| 数学公式 | `y = x * max(0, min(x + 3, 6)) / 6` |
| 支持数据类型 | fp16 / fp32 / bf16 |
| 目标芯片 | Ascend910B (arch32) |

### 1.2 测试范围

本测试设计覆盖以下场景：

- **功能正确性**：验证 HardSwish 分段计算逻辑在三种数据类型下的正确性
- **边界值测试**：覆盖 HardSwish 的关键分段点（x=-3, x=3）及其临近值
- **精度验证**：验证 fp16/fp32/bf16 各自的精度标准
- **Shape 多样性**：覆盖 0-D 标量到 8 维张量的各种 shape
- **特殊值处理**：inf, -inf, nan, 0 等特殊输入的行为验证

### 1.3 测试框架

使用 ACLNN ST 测试框架，通过 C++ 实现端到端测试：
- CPU Golden 计算参考结果
- NPU 实际执行获取算子输出
- 精度比对验证正确性

---

## 2. 算子参数规格

### 2.1 参数定义

| 参数名 | 类型 | IO类型 | 必填 | Format | 维度范围 | 支持dtype |
|--------|------|--------|------|--------|---------|----------|
| self | aclTensor | input | true | ND | 0~8维 | fp16, fp32, bf16 |
| out | aclTensor | output | true | ND | 0~8维 | fp16, fp32, bf16 |

### 2.2 参数约束

| 约束ID | 类型 | 描述 |
|--------|------|------|
| C-TYPE-001 | calculate | out.dtype = self.dtype |
| C-SHAPE-001 | calculate | out.shape = self.shape |
| C-DIM-001 | calculate | out.dimensions = self.dimensions |

### 2.3 取值范围设计

针对 HardSwish 的分段特性，在标准取值范围基础上增加了以下关键范围：

| 特殊范围 | 说明 |
|---------|------|
| [-3, -3] | HardSwish 分段点：x=-3 时 y=0 |
| [3, 3] | HardSwish 分段点：x=3 时 y=x |
| [-3, 3] | 分段过渡区间：y = x*(x+3)/6 |
| [-4, -2] | 跨越 x=-3 分段点 |
| [2, 4] | 跨越 x=3 分段点 |

---

## 3. 测试因子

### 3.1 因子提取

从参数定义中自动提取的测试因子：

| 因子 | 类型 | 取值 |
|------|------|------|
| self.exist | exist | [true] |
| self.format | format | [ND] |
| self.dimensions | dimensions | [0, 1, 2, 3, 4, 5, 6, 7, 8] |
| self.dtype | dtype | [float16, float32, bfloat16] |
| self.value_range | value_range | 30个范围（含标准+HardSwish特定） |
| out.exist | exist | [true] |
| out.format | format | [ND] |
| out.dimensions | dimensions | [0, 1, 2, 3, 4, 5, 6, 7, 8] |
| out.dtype | dtype | [float16, float32, bfloat16] |

### 3.2 因子依赖图

```
Level 0（锚点，独立采样）:
  - self.dtype
  - self.dimensions
  - self.exist, self.format
  - out.exist, out.format

Level 1（由 Level 0 推导）:
  - out.dtype <- self.dtype (C-TYPE-001)
  - out.dimensions <- self.dimensions (C-DIM-001)
  - self.shape <- self.dimensions (IMPLICIT-SHAPE)
  - self.value_range <- self.dtype (IMPLICIT-RANGE)

Level 2（由 Level 1 推导）:
  - out.shape <- out.dimensions (IMPLICIT-SHAPE)
```

---

## 4. 精度验收标准

### 4.1 精度标准定义

| 数据类型 | 精度标准 | 相对误差阈值 | 达标比例 |
|---------|---------|------------|---------|
| fp16 | 双千分之一 | 0.001 | 99.9% |
| fp32 | 双万分之一 | 0.0001 | 99.99% |
| bf16 | 双千分之一 | 0.001 | 99.9% |

### 4.2 精度比对方法

- **Golden 基准**：CPU 端使用 fp64（double）计算参考结果
- **比对公式**：相对误差 = |actual - expected| / max(|expected|, epsilon)
- **判定规则**：统计满足精度阈值的元素占比，超过达标比例即通过

### 4.3 特殊值处理

| 输入值 | 预期输出 | 比对方式 |
|-------|---------|---------|
| 0 | 0 | 精确比对 |
| inf | inf | 特殊值比对 |
| -inf | 0（x<=-3 时 y=0） | 特殊值比对 |
| nan | nan | isnan 检查 |
| x >= 3 | x | 精确比对 |
| x <= -3 | 0 | 精确比对 |

---

## 5. 测试用例设计

### 5.1 L0 用例（门槛级）

- **覆盖策略**：单因子覆盖（Single Factor Coverage）
- **用例数量**：29 条
- **覆盖率**：100%（57/57 因子值全覆盖）
- **目标**：确保每个因子的每个取值至少被一个用例覆盖

**L0 覆盖的关键场景**：

| 场景类别 | 覆盖项 |
|---------|--------|
| 数据类型 | fp16, fp32, bf16 各至少覆盖一次 |
| 维度覆盖 | 0-D 标量到 8 维张量 |
| 分段边界 | x=-3, x=3, [-3,3] 过渡区, [-4,-2], [2,4] 跨界 |
| 特殊值 | inf, -inf, nan, 0 |
| 极值范围 | dtype 最大最小值、subnormal 值 |

### 5.2 L1 用例（功能级）

- **覆盖策略**：两两组合覆盖（Pairwise Coverage）
- **用例数量**：500 条
- **离散因子两两组合覆盖率**：60.61%（120/198）
- **目标**：通过更大规模采样覆盖因子间的交叉组合

**L1 增强覆盖的场景**：

| 场景类别 | 增强点 |
|---------|--------|
| dtype x dimensions | 每种 dtype 与多种维度的组合 |
| dtype x value_range | 每种 dtype 与各种取值范围的组合 |
| dimensions x value_range | 各种维度与取值范围的交叉 |

### 5.3 迭代映射

| 迭代 | 使用的用例范围 | 说明 |
|------|-------------|------|
| 迭代一 | L0 中 dtype=fp32 的用例 | 基础 shape + 单 dtype |
| 迭代二 | L0 中 dtype=fp32 的多 shape 用例 | 多 shape 覆盖 |
| 迭代三 | L0 全量 + L1 全量 | 全 dtype + 边界 + 全量覆盖 |

---

## 6. 测试场景矩阵

### 6.1 正常场景

| 场景ID | 场景描述 | dtype | shape 特征 | value_range | 预期行为 |
|--------|---------|-------|-----------|-------------|---------|
| N-001 | fp32 基础计算 | fp32 | 1-D | [-1, 1] | 过渡区正确计算 |
| N-002 | fp16 基础计算 | fp16 | 1-D | [-1, 1] | 过渡区正确计算 |
| N-003 | bf16 基础计算 | bf16 | 1-D | [-1, 1] | 通过 fp32 提升计算 |
| N-004 | 多维张量 | fp32 | 3-D | [0.01, 1] | 逐元素正确处理 |
| N-005 | 大规模张量 | fp32 | 1-D 大size | [-100, 100] | 多核并行正确 |
| N-006 | 高维张量 | fp16 | 8-D | [-3, 3] | 8维正确处理 |

### 6.2 边界场景

| 场景ID | 场景描述 | 输入特征 | 预期行为 |
|--------|---------|---------|---------|
| B-001 | 分段点 x=-3 | x = -3.0 | y = 0 |
| B-002 | 分段点 x=3 | x = 3.0 | y = 3 |
| B-003 | x < -3 区域 | x in [-4, -2] 中 x<-3 | y = 0 |
| B-004 | x > 3 区域 | x in [2, 4] 中 x>3 | y = x |
| B-005 | 0-D 标量 | shape=[] | 正常计算 |
| B-006 | 空张量 | totalNum=0 | 快速返回 |
| B-007 | fp16 极值 | x = 65504 | y = 65504（x>=3, y=x） |
| B-008 | fp16 负极值 | x = -65504 | y = 0（x<=-3, y=0） |
| B-009 | 零值 | x = 0 | y = 0 * 3/6 = 0 |
| B-010 | inf 输入 | x = inf | y = inf（x>=3, y=x） |
| B-011 | -inf 输入 | x = -inf | y = 0（x<=-3, y=0） |
| B-012 | nan 输入 | x = nan | y = nan |
| B-013 | subnormal 值 | x 接近 0 | 过渡区正确计算 |

---

## 7. 测试工程说明

### 7.1 文件结构

```
hard_swish/tests/st/
├── CMakeLists.txt              # CMake 构建配置
├── run.sh                      # 编译并执行测试脚本
├── test_aclnn_hard_swish.cpp # 测试主程序
└── testcases/                   # 测试用例数据
    ├── L0_test_cases.csv        # L0 门槛用例（29条）
    ├── L0_coverage_report.yaml  # L0 覆盖度报告
    ├── L1_test_cases.csv        # L1 功能用例（500条）
    └── L1_coverage_report.yaml  # L1 覆盖度报告
```

### 7.2 CPU Golden 实现

```cpp
// HardSwish Golden: y = x * clamp(x + 3, 0, 6) / 6
double hardswish_golden(double x) {
    if (x <= -3.0) return 0.0;
    if (x >= 3.0) return x;
    return x * (x + 3.0) / 6.0;
}
```

### 7.3 Mock/Real 模式

- **Mock 模式**：CPU 仿真运行，验证 Golden 计算和精度比对逻辑
- **Real 模式**：真实 NPU 执行，端到端精度验证

---

## 8. 测试设计过程摘要

| 步骤 | 产出物 | 说明 |
|------|--------|------|
| 1. 参数定义 | 03_参数定义.yaml | 2 个参数（self, out），3 种 dtype，含 HardSwish 特定取值范围 |
| 2. 因子提取 | 04_测试因子.yaml | 9 个因子，57 个因子值 |
| 3. 约束定义 | 05_约束定义.yaml | 3 个显式约束 + 3 个隐式约束 = 6 个约束 |
| 4. 求解配置 | 06_求解配置.yaml | 3 层推导层级，6 个锚点因子 |
| 5. 因子值生成 | 07_因子值.csv | 10000 个满足约束的因子值组合 |
| 6. L0 用例 | L0_test_cases.csv | 29 条，单因子覆盖 100% |
| 7. L1 用例 | L1_test_cases.csv | 500 条，两两组合覆盖 60.61% |

---

## 9. 附录

### 9.1 测试设计中间产物路径

所有中间产物存放在 `result/hard_swish/` 目录下：

| 文件 | 说明 |
|------|------|
| `result/hard_swish/03_参数定义.yaml` | 算子参数定义 |
| `result/hard_swish/04_测试因子.yaml` | 测试因子 |
| `result/hard_swish/05_约束定义.yaml` | 约束定义（含隐式约束） |
| `result/hard_swish/06_求解配置.yaml` | 求解配置 |
| `result/hard_swish/07_因子值.csv` | 因子值组合 |
| `result/hard_swish/L0_test_cases.csv` | L0 测试用例 |
| `result/hard_swish/L0_coverage_report.yaml` | L0 覆盖度报告 |
| `result/hard_swish/L1_test_cases.csv` | L1 测试用例 |

### 9.2 最终交付物路径

| 文件 | 路径 |
|------|------|
| 测试设计文档 | `ops/hard_swish/docs/TEST_DESIGN.md` |
| L0 测试用例 | `ops/hard_swish/tests/st/testcases/L0_test_cases.csv` |
| L1 测试用例 | `ops/hard_swish/tests/st/testcases/L1_test_cases.csv` |
| L0 覆盖度报告 | `ops/hard_swish/tests/st/testcases/L0_coverage_report.yaml` |
| L1 覆盖度报告 | `ops/hard_swish/tests/st/testcases/L1_coverage_report.yaml` |
