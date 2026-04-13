# QuantMax 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-04-02 | CANNBot |

## 1. 算子概述

### 1.1 功能描述

QuantMax 算子实现输入张量的 FP8 量化和绝对值最大值（amax）计算的融合操作：

- **量化输出**：y = Cast(x * scale, dst_type, round_mode)
- **amax 输出**：amax = max(|x|)

### 1.2 接口定义

```cpp
aclnnStatus aclnnQuantMaxGetWorkspaceSize(
    const aclTensor *x,        // 输入：待量化张量，FLOAT/FLOAT16/BFLOAT16，1-8维
    const aclTensor *scale,    // 输入：量化缩放因子，FLOAT，shape=[1]
    int64_t         dstType,   // 输入：目标FP8类型，0=HIFLOAT8/1=FLOAT8_E5M2/2=FLOAT8_E4M3
    const char      *roundMode,// 输入：舍入模式
    aclTensor       *y,        // 输出：量化结果，shape与x一致
    aclTensor       *amax,     // 输出：|x|的最大值，shape=[1]，dtype与x一致
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor);
```

### 1.3 平台约束

- 仅支持 Ascend950DT / Ascend950PR（Atlas A5 系列）
- FP8 数据类型为 arch35 独有特性

## 2. 测试策略

### 2.1 测试范围

| 测试维度 | 覆盖内容 |
|---------|---------|
| 数据类型 | x: float32/float16/bfloat16; scale: float32(固定); y: hifloat8/float8_e5m2/float8_e4m3; amax: 与x一致 |
| 维度 | x/y: 1-8维; scale/amax: 1维(固定) |
| 数值范围 | 正常值、边界值、特殊值(inf/-inf/nan/0)、极大值、极小值 |
| 属性组合 | dstType: {0, 1, 2}; roundMode: Cast API支持的舍入模式 |

### 2.2 用例分级

| 级别 | 策略 | 用例数 | 用途 |
|------|------|-------|------|
| L0 | 单因子覆盖 | 37 | 门槛测试，覆盖所有因子值至少一次 |
| L1 | 两两组合覆盖 | 500 | 功能测试，覆盖因子值两两组合 |

## 3. 精度验收标准

### 3.1 验收标准

根据需求文档要求，QuantMax 算子精度要求为**二进制一致**：

| 输出 | 精度标准 | 说明 |
|------|---------|------|
| y（量化输出） | 二进制一致 | 与参考实现逐 bit 对齐 |
| amax（绝对值最大值） | 二进制一致 | 与参考实现逐 bit 对齐 |

### 3.2 精度比对参数

由于要求二进制一致，使用严格比对：

```
precision_mode = 1 (严格比对)
precision_tolerance = ((0.001, 0.001, 999999, 0.001, 0),)
```

说明：precision_mode=1 表示使用逐元素严格比对，要求所有输出与 Golden 完全一致。

## 4. 测试设计过程

### 4.1 参数定义

基于 ACLNN 接口文档，定义了以下参数：

| 参数名 | 类型 | IO类型 | 数据类型 | 维度 | 说明 |
|--------|------|--------|---------|------|------|
| x | aclTensor | input | float32/float16/bfloat16 | 1-8 | 待量化输入张量 |
| scale | aclTensor | input | float32 | 1(固定) | 量化缩放因子 |
| dstType | int64_t | input | int64(枚举) | - | 目标FP8类型 {0,1,2} |
| roundMode | string | input | string(枚举) | - | 舍入模式 |
| y | aclTensor | output | hifloat8/float8_e5m2/float8_e4m3 | 与x一致 | 量化输出 |
| amax | aclTensor | output | 与x一致 | 1(固定) | 绝对值最大值 |

参数定义文件：`tests/st/design/03_参数定义.yaml`

### 4.2 测试因子提取

使用 `generate_test_factors.py` 脚本从参数定义中提取测试因子：

- 参数总数：6个（含 roundMode）
- 因子总数：26个（含手动添加的 roundMode 因子）
- 因子类别：exist(6), format(4), dimensions(4), dtype(6), value_range(2), value(4)

测试因子文件：`tests/st/design/04_测试因子.yaml`

### 4.3 约束关系分析

根据算子接口文档分析参数间的依赖关系：

| 约束ID | 类型 | 描述 |
|--------|------|------|
| C-TYPE-001 | calculate | amax.dtype = x.dtype |
| C-TYPE-002 | calculate | y.dtype 由 dstType 决定 |
| C-SHAPE-001 | calculate | y.shape = x.shape |
| C-SHAPE-002 | calculate | amax.shape 固定为 [1] |
| C-SHAPE-003 | calculate | scale.shape 固定为 [1] |
| C-DIM-001 | calculate | y.dimensions = x.dimensions |
| IMPLICIT-SHAPE-* | calculate | shape 由 dimensions 派生（4个） |
| IMPLICIT-RANGE-* | calculate | value_range 由 dtype 派生（2个） |

约束定义文件：`tests/st/design/05_约束定义.yaml`

### 4.4 约束求解

使用拓扑排序进行约束求解：

- 锚点因子（Level 0）：19个（独立采样）
- Level 1 推导：8个因子
- Level 2 推导：1个因子（y.shape）
- 生成因子组合：10000个

求解配置文件：`tests/st/design/06_求解配置.yaml`
因子值文件：`tests/st/design/07_因子值.csv`

### 4.5 测试用例生成

#### L0 门槛用例

- 策略：单因子值覆盖（贪心算法选择最小覆盖集）
- 用例数：37条
- 覆盖率：101/101 因子值 = 100%
- 输出文件：`tests/st/testcases/l0_test_cases.csv`
- 覆盖报告：`tests/st/testcases/l0_coverage_report.yaml`

#### L1 功能用例

- 策略：两两因子组合覆盖
- 用例数：500条
- 离散因子组合覆盖：173/235 = 73.62%（剩余为连续值/固定值因子对）
- 输出文件：`tests/st/testcases/l1_test_cases.csv`

## 5. 关键测试场景

### 5.1 数据类型组合

| 场景 | x dtype | dstType | y dtype | amax dtype |
|------|---------|---------|---------|------------|
| FP32 -> HIFLOAT8 | float32 | 0 | hifloat8 | float32 |
| FP32 -> FP8_E5M2 | float32 | 1 | float8_e5m2 | float32 |
| FP32 -> FP8_E4M3 | float32 | 2 | float8_e4m3 | float32 |
| FP16 -> HIFLOAT8 | float16 | 0 | hifloat8 | float16 |
| FP16 -> FP8_E5M2 | float16 | 1 | float8_e5m2 | float16 |
| FP16 -> FP8_E4M3 | float16 | 2 | float8_e4m3 | float16 |
| BF16 -> HIFLOAT8 | bfloat16 | 0 | hifloat8 | bfloat16 |
| BF16 -> FP8_E5M2 | bfloat16 | 1 | float8_e5m2 | bfloat16 |
| BF16 -> FP8_E4M3 | bfloat16 | 2 | float8_e4m3 | bfloat16 |

### 5.2 维度覆盖

- 1维到8维的全维度覆盖
- scale 和 amax 固定为1维

### 5.3 边界值场景

| 场景 | 描述 | 覆盖值 |
|------|------|--------|
| 零值 | x/scale 为0 | [0, 0] |
| 极小正值 | 接近最小正规数 | [1.1754943508e-38, 1.1754943508e-38] |
| 极小负值 | 接近最大负规数 | [-1.1754943508e-38, -1.1754943508e-38] |
| 极大正值 | 接近 dtype 最大值 | FP32: [3.4028235e+38], FP16: [65504.0], BF16: [3.38e+38] |
| 极大负值 | 接近 dtype 最小值 | FP32: [-3.4028235e+38], FP16: [-65504.0], BF16: [-3.38e+38] |
| 正无穷 | +inf | ["inf", "inf"] |
| 负无穷 | -inf | ["-inf", "-inf"] |
| NaN | Not a Number | ["nan", "nan"] |
| 次正规数 | FP16 最小次正规数附近 | [6.103515625e-05, 6.103515625e-05] |

## 6. 测试设计产物

```
ops/quant_max/tests/st/
├── design/                          # 测试设计中间产物
│   ├── 03_参数定义.yaml
│   ├── 04_测试因子.yaml
│   ├── 05_约束定义.yaml
│   ├── 06_求解配置.yaml
│   └── 07_因子值.csv
└── testcases/                       # 最终测试用例
    ├── l0_test_cases.csv           # L0 门槛用例 (37条)
    ├── l0_coverage_report.yaml     # L0 覆盖度报告
    └── l1_test_cases.csv           # L1 功能用例 (500条)
```
