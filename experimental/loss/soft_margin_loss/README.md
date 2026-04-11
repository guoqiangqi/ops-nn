# SoftMarginLoss 自定义算子

## 算子简介

SoftMarginLoss 是二分类场景下的逻辑回归损失函数算子，基于 Ascend C 实现，运行在昇腾 NPU 上。给定预测值 `self` 和目标值 `target`，计算 soft margin loss。

### 计算公式

逐元素损失计算：

```
L[i] = log(1 + exp(-target[i] * self[i]))
```

数值稳定实现（避免溢出）：

```
令 tx = target[i] * self[i]
L[i] = max(0, -tx) + log(1 + exp(-|tx|))
```

归约模式：

| 模式 | 公式 | 输出形状 |
|------|------|---------|
| `none` (0) | `output = L` | 与输入相同 |
| `mean` (1) | `output = sum(L) / numel` | 标量 |
| `sum` (2) | `output = sum(L)` | 标量 |

### 支持的数据类型

| 数据类型 | 说明 |
|---------|------|
| float32 | 直接计算 |
| float16 | Kernel 内部提升至 float32 计算，输出转回 float16 |

### 支持的 Reduction 模式

| 模式 | 编码值 | 说明 |
|------|--------|------|
| none | 0 | 逐元素输出，输出 shape 与输入相同 |
| mean | 1 | 对所有元素的 loss 求均值，输出标量（默认） |
| sum | 2 | 对所有元素的 loss 求和，输出标量 |

### 目标芯片与架构

| 项目 | 内容 |
|------|------|
| 目标芯片 | Ascend 910B |
| 目标架构 | arch32 (DAV_2201) |
| CANN 版本 | 9.0.0 |

---

## 目录结构

```
soft_margin_loss/
├── CMakeLists.txt                              # 算子包构建配置
├── build.sh                                    # 构建脚本（编译、打包、测试一体化）
├── README.md                                   # 本文件
├── docs/                                       # 文档
│   ├── REQUIREMENT_ANALYSIS.md                 # 需求分析文档
│   ├── DETAILED_DESIGN.md                      # 详细设计文档
│   ├── TEST_DESIGN.md                          # 测试设计文档
│   ├── PRECISION_VERIFICATION_REPORT.md        # 精度验收报告
│   └── DEVELOPMENT_LOG.md                      # 开发日志
├── op_host/                                    # Host 侧实现
│   ├── soft_margin_loss_def.cpp                # 算子原型注册（输入/输出/属性定义）
│   ├── soft_margin_loss_infershape.cpp         # 输出 Shape 推导
│   └── arch32/                                 # Ascend 910B 架构特定代码
│       └── soft_margin_loss_tiling.cpp         # Tiling 切分策略实现
├── op_kernel/                                  # Kernel 侧实现
│   ├── soft_margin_loss_arch32.cpp             # Kernel 入口函数
│   └── arch32/                                 # Ascend 910B 架构特定代码
│       ├── soft_margin_loss.h                  # Kernel 核心计算类（SoftMarginLossNone / SoftMarginLossReduce）
│       ├── soft_margin_loss_tiling_data.h      # TilingData 结构体定义
│       └── soft_margin_loss_tiling_key.h       # TilingKey 定义（4 个模板）
└── tests/                                      # 测试
    ├── ut/                                     # 单元测试（Host 侧 Tiling + InferShape）
    │   ├── run.sh                              # UT 执行脚本
    │   ├── CMakeLists.txt                      # UT 构建配置
    │   ├── common/                             # 测试公共工具（context faker 等）
    │   └── op_host/                            # Host 侧测试用例
    │       ├── test_soft_margin_loss_tiling.cpp     # Tiling 逻辑单元测试（48 个用例）
    │       ├── test_soft_margin_loss_infershape.cpp # InferShape 单元测试（7 个用例）
    │       └── test_op_host_main.cpp                # 测试主函数
    └── st/                                     # 系统测试（端到端 NPU 精度验证）
        ├── run.sh                              # ST 执行脚本（支持 Real/Mock 模式）
        ├── CMakeLists.txt                      # ST 构建配置
        └── test_aclnn_soft_margin_loss.cpp     # ST 测试用例（50 个用例）
```

---

## 编译和运行

### 前置条件

- 已安装 CANN Toolkit（推荐 9.0.0 及以上版本）
- 已配置环境变量 `ASCEND_HOME_PATH`（如 `/home/developer/Ascend/cann-9.0.0`）
- CMake >= 3.16，g++ 编译器
- 昇腾 910B NPU 设备可用（打包和 Real 模式测试需要）

### 编译算子包

```bash
# 编译算子包（含 Kernel 二进制生成和打包）
bash build.sh --pkg --soc=ascend910b

# 仅编译（不打包）
bash build.sh --soc=ascend910b

# 指定编译线程数
bash build.sh --pkg --soc=ascend910b -j8

# 清理构建产物
bash build.sh --make_clean
```

编译成功后，算子包生成于 `build/custom_opp_ubuntu_aarch64.run`。

### 安装算子包

```bash
# 安装到 CANN OPP 目录
./build/custom_opp_ubuntu_aarch64.run --install
```

安装后路径：`$ASCEND_HOME_PATH/opp/vendors/soft_margin_loss_custom/`

---

## 测试方法

### 运行全部测试

```bash
# 编译并运行全部测试（UT + ST）
bash build.sh --pkg --soc=ascend910b -a

# 或分别执行
bash build.sh --pkg --soc=ascend910b -u   # 仅 UT
bash build.sh --pkg --soc=ascend910b -s   # 仅 ST
```

### UT（单元测试）

UT 验证 Host 侧逻辑的正确性，包括 Tiling 切分参数计算和 InferShape 输出推导，无需 NPU 设备。

```bash
cd tests/ut
bash run.sh
```

**测试范围**（共 55 个用例）：
- InferShape 测试（7 个）：none/mean/sum 模式的输出 shape 推导
- Tiling 测试（48 个）：
  - FP32 none 路径（16 个）：基础 shape、边界、异常拦截
  - FP32 reduce 路径（13 个）：mean/sum workspace、TilingKey、单核行为
  - FP16 全路径（19 个）：none/mean/sum 基础、对齐、UB Factor、空张量、大 shape

### ST（系统测试）

ST 进行端到端精度验证，在真实 NPU 上执行算子并与 CPU Golden（double 精度）结果逐元素比对。

```bash
cd tests/st

# Real 模式（默认，需要 NPU + 已安装算子包）
bash run.sh

# Mock 模式（CPU Golden 自测，无需 NPU）
bash run.sh --mock
```

**测试范围**（共 50 个用例）：
- FP32 用例（25 个）：none/mean/sum 三种 reduction + 多维 shape + 特殊值 + 大数据量
- FP16 用例（21 个）：none/mean/sum 三种 reduction + 特殊值 + 软标签 + 大数据量
- 边界用例（4 个）：空张量 FP32/FP16 + none/sum

**精度标准**：
| 数据类型 | 相对误差 (rtol) | 绝对误差 (atol) | 通过比例阈值 |
|---------|----------------|----------------|------------|
| float32 | 1e-4 | 1e-6 | >= 99.99% |
| float16 | 1e-3 | 1e-4 | >= 99.9% |

---

## ACLNN 接口

调用方式采用 ACLNN 两段式接口：

```cpp
// 第一段：获取 workspace 大小
aclnnStatus aclnnSoftMarginLossGetWorkspaceSize(
    const aclTensor *self,       // 输入张量
    const aclTensor *target,     // 目标张量
    int64_t reduction,           // 归约模式: 0=none, 1=mean, 2=sum
    const aclTensor *out,        // 输出张量
    uint64_t *workspaceSize,     // [out] 所需 workspace 大小
    aclOpExecutor **executor     // [out] 执行器
);

// 第二段：执行算子
aclnnStatus aclnnSoftMarginLoss(
    void *workspace,             // workspace 内存
    uint64_t workspaceSize,      // workspace 大小
    aclOpExecutor *executor,     // 执行器
    aclrtStream stream           // 执行流
);
```

---

## 设计要点

1. **数值稳定性**：采用 softplus 变换 `max(0, -tx) + log(1 + exp(-|tx|))`，保证 `exp` 输入始终非正，避免溢出
2. **FP16 精度保障**：float16 输入在 Kernel 内部全程提升至 float32 计算，仅最终输出转回 float16
3. **多核并行**：元素沿一维展平后按核数均分，动态获取核数（`GetCoreNumAiv()`）
4. **两阶段归约**：reduce 模式使用核内 ReduceSum + 跨核 workspace 通信 + 核0 最终归约
5. **双缓冲流水线**：输入/输出 Queue 使用 depth=2 双缓冲，实现 CopyIn/Compute/CopyOut 三级流水并行
6. **确定性计算**：归约顺序固定（核内按 tile 顺序，跨核按核序号顺序），保证相同输入产生相同输出
