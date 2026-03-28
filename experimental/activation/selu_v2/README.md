# SeluV2 算子

## 1. 算子功能说明

SeluV2 算子实现 SELU（Scaled Exponential Linear Unit）激活函数，对标 PyTorch `torch.nn.functional.selu`。

**计算公式**：

$$
\text{output}_i = \text{scale} \times \left[\max(0, \text{input}_i) + \min\left(0, \alpha \times \left(e^{\text{input}_i} - 1\right)\right)\right]
$$

其中：
- alpha = 1.6732632423543772848170429916717
- scale = 1.0507009873554804934193349852946

**行为说明**：
- 正数区域（x > 0）：线性变换 `output = scale * x`
- 负数区域（x < 0）：指数变换 `output = scale * alpha * (exp(x) - 1)`
- 零点（x = 0）：`output = 0`

## 2. 支持的芯片和数据类型

### 芯片平台

| 芯片 | 架构 | 支持状态 |
|------|------|---------|
| Ascend 910B | arch32 (DAV_2201) | 支持 |

### 数据类型

| 输入 dtype | 输出 dtype | 计算路径 | 精度标准 |
|-----------|-----------|---------|---------|
| FLOAT32 | FLOAT32 | 直接 FP32 计算 | diff=0.0001, pct=0.0001（双万分之一）|
| FLOAT16 | FLOAT16 | 直接 FP16 计算 | diff=0.001, pct=0.001（双千分之一）|
| BFLOAT16 | BFLOAT16 | Cast 到 FP32 计算后转回 | diff=0.001, pct=0.001（双千分之一）|
| INT32 | INT32 | Cast 到 FP32 计算后转回（CAST_TRUNC）| 零误差 |
| INT8 | INT8 | Cast 到 FP32 计算后转回（CAST_TRUNC）| 零误差 |

- 数据格式：ND
- 输出 shape 与输入 shape 一致
- 支持空 Tensor（元素数 = 0）
- 支持 1D ~ 8D 及以上维度

## 3. 接口说明

### aclnn 接口

```cpp
#include "aclnn_selu_v2.h"

// 第一阶段：计算 workspace 大小
aclnnStatus aclnnSeluV2GetWorkspaceSize(const aclTensor *x,
                                         const aclTensor *y,
                                         uint64_t *workspaceSize,
                                         aclOpExecutor **executor);

// 第二阶段：执行算子
aclnnStatus aclnnSeluV2(void *workspace,
                         uint64_t workspaceSize,
                         aclOpExecutor *executor,
                         aclrtStream stream);
```

### 参数说明

| 参数名 | 输入/输出 | 描述 |
|--------|----------|------|
| x | 输入 | SELU 函数的输入 Tensor，支持空 Tensor |
| y | 输出 | SELU 函数的输出 Tensor，shape 与输入一致 |

**说明**：SeluV2 没有额外的 Attr 参数，alpha 和 scale 为固定常量。

## 4. 编译方法

### 前提条件

- CANN Toolkit 已安装（版本 9.0.0 或兼容版本）
- 环境变量已配置：`source $ASCEND_HOME_PATH/set_env.sh`

### 编译算子包

```bash
cd ops/selu_v2
bash build.sh --pkg --soc=ascend910b -j8
```

编译产物：`build/custom_opp_ubuntu_aarch64.run`

### 安装算子包

```bash
./build/custom_opp_ubuntu_aarch64.run
```

安装后算子包位于 `$ASCEND_HOME_PATH/opp/vendors/selu_v2_custom/`。

### 其他编译选项

```bash
# 仅编译（不生成安装包）
bash build.sh --soc=ascend910b

# 清理编译产物
bash build.sh --make_clean

# 编译并运行 UT
bash build.sh --soc=ascend910b -u

# 编译并运行 ST
bash build.sh --pkg --soc=ascend910b -s

# 编译并运行全部测试
bash build.sh --pkg --soc=ascend910b -a
```

## 5. 测试方法

### 单元测试（UT）

UT 验证 Host 侧逻辑（InferShape + Tiling），无需 NPU 环境。

```bash
cd ops/selu_v2/tests/ut
bash run.sh
```

共 22 条用例：InferShape 6 条 + Tiling 16 条。

### 系统测试（ST）

#### Mock 模式（无需 NPU）

使用 CPU Golden 进行自检验证：

```bash
cd ops/selu_v2/tests/st
bash run.sh --mock
```

#### Real 模式（需要 NPU）

在真实 NPU 上执行精度验证：

```bash
cd ops/selu_v2/tests/st

# 运行 L0 门槛用例（50 条）
bash run.sh --csv testcases/L0_test_cases.csv

# 运行 L1 功能用例（150 条）
bash run.sh --csv testcases/L1_test_cases.csv

# 运行全量用例（200 条）
bash run.sh --csv testcases/L0_test_cases.csv testcases/L1_test_cases.csv
```

## 6. 精度标准

| 数据类型 | 精度标准 | 说明 |
|---------|---------|------|
| FLOAT32 | diff <= 0.0001 且 pct <= 0.0001 | 双万分之一 |
| FLOAT16 | diff <= 0.001 且 pct <= 0.001 | 双千分之一 |
| BFLOAT16 | diff <= 0.001 且 pct <= 0.001 | 双千分之一 |
| INT32 | 零误差 | 与 PyTorch 参考值完全一致 |
| INT8 | 零误差 | 与 PyTorch 参考值完全一致 |

其中：
- **diff**：绝对误差阈值，`|actual - expected| <= diff`
- **pct**：相对误差阈值，`|actual - expected| / max(|expected|, 1) <= pct`

## 7. 目录结构

```
ops/selu_v2/
├── CMakeLists.txt                  # 顶层 CMake 配置
├── build.sh                        # 编译脚本
├── README.md                       # 本文档
├── op_host/                        # Host 侧代码
│   ├── CMakeLists.txt
│   ├── selu_v2_def.cpp             # 算子定义（输入输出声明、AICore 配置）
│   ├── selu_v2_infershape.cpp      # Shape 推导
│   └── arch32/
│       └── selu_v2_tiling.cpp      # Tiling 策略（多核切分 + UB 切分）
├── op_kernel/                      # Device 侧代码
│   ├── CMakeLists.txt
│   ├── selu_v2_arch32.cpp          # Kernel 入口
│   └── arch32/
│       ├── selu_v2.h               # Kernel 实现（SELU 计算逻辑）
│       ├── selu_v2_tiling_data.h   # TilingData 结构体定义
│       └── selu_v2_tiling_key.h    # TilingKey 枚举定义
├── docs/                           # 文档
│   ├── DEVELOPMENT_LOG.md          # 开发日志
│   ├── REQUIREMENT_ANALYSIS.md     # 需求分析文档
│   ├── selu_v2_DETAILED_DESIGN.md  # 详细设计文档
│   ├── selu_v2_TEST_DESIGN.md      # 测试设计文档
│   ├── selu_v2_ITERATION_PLAN.md   # 迭代计划
│   ├── final_precision_report.md   # 最终精度验收报告
│   ├── final_performance_report.md # 性能验收报告
│   └── final_code_review_report.md # 代码检视报告
├── tests/
│   ├── ut/                         # 单元测试
│   │   ├── CMakeLists.txt
│   │   ├── common/                 # UT 框架代码
│   │   └── op_host/                # Host 侧 UT 用例
│   │       ├── test_selu_v2_infershape.cpp
│   │       └── test_selu_v2_tiling.cpp
│   ├── st/                         # 系统测试
│   │   ├── CMakeLists.txt
│   │   ├── run.sh                  # ST 执行脚本
│   │   ├── test_csv_runner.cpp     # CSV 驱动的测试执行器
│   │   ├── test_aclnn_selu_v2.cpp  # aclnn 接口测试（Golden 自检）
│   │   ├── perf_test.py            # 性能测试脚本
│   │   └── testcases/              # 测试用例表
│   │       ├── L0_test_cases.csv   # L0 门槛用例（50 条）
│   │       └── L1_test_cases.csv   # L1 功能用例（150 条）
│   └── reports/                    # 迭代验收报告
│       ├── iter1_integration_report.md
│       ├── iter1_acceptance_report.md
│       ├── iter2_integration_report.md
│       ├── iter2_acceptance_report.md
│       ├── iter3_integration_report.md
│       └── iter3_acceptance_report.md
├── probe/                          # 穿刺验证工程
└── build/                          # 编译产物（自动生成）
```
