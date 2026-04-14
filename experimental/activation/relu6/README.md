# Relu6 算子

Relu6 激活函数算子的 Ascend C 自定义算子实现，基于 registry-invoke 方式开发，面向 Ascend 950 芯片。

## 功能简介

Relu6 算子按元素对输入张量执行 Relu6 激活函数计算，将输入张量中的每个元素值限制在 `[0, 6]` 区间内。

### 数学公式

```
y = min(max(x, 0), 6)
```

等价于分段函数：

```
y = { 0,   if x < 0
    { x,   if 0 <= x <= 6
    { 6,   if x > 6
```

## 支持特性

### 数据类型

| 数据类型 | C 类型 |
|---------|--------|
| float16 | half |
| float | float |
| int32 | int32_t |
| bfloat16 | bfloat16_t |

### Shape 约束

- 输入 x 和输出 y 的 shape 必须相同
- 最高支持 8 维张量
- 支持任意维度（1D ~ 8D），使用 FORMAT_ND（任意维度连续排布）

### 芯片支持

| 芯片 | 状态 |
|-----|------|
| Ascend 950PR | 支持 |
| Ascend 950DT | 支持 |

### 约束说明

- LocalTensor 起始地址 32 字节对齐（由 AscendC 自动保证）
- 输入和输出 GM 地址不可重叠
- 输入和输出不支持私有 format
- 输入为 0 元素张量时，直接成功返回（workspaceSize = 0）

## 工程结构

```
ops/relu6/
├── build/                          # 编译产物
├── docs/                           # 文档
│   ├── aclnn-api.md               # ACLNN API 接口文档
│   └── detailed-design.md         # 详细设计文档
├── examples/                       # 调用示例
│   └── relu6_example.cpp          # C++ 调用示例
├── ascendc/                        # Ascend C Kernel 代码
├── op_host/                        # 主机端算子注册代码
├── op_api/                         # API 封装代码
├── op_kernel/                      # Kernel 实现代码
├── tests/                          # 测试代码
│   ├── ut/                         # 单元测试
│   └── st/                         # 系统测试
├── CMakeLists.txt                  # 顶层 CMake 配置
└── build.sh                        # 构建脚本
```

## 环境要求

- **CANN 版本**: CANN 9.0.0
- **CMake 版本**: >= 3.16.0
- **编译环境**: Linux (x86_64 或 aarch64)
- **运行环境**: 安装 Ascend 驱动和 CANN 软件包

## 编译与安装

### 1. 设置环境变量

```bash
# 设置 CANN 安装路径（根据实际安装路径调整）
export DDK_PATH=/home/wwd/Ascend/ascend-toolkit/latest
export ASCEND_TOOLKIT_HOME=/home/wwd/Ascend/ascend-toolkit/latest
```

### 2. 编译算子

```bash
cd ops/relu6

# 方式一：使用构建脚本（推荐）
bash build.sh --soc=ascend950 -j8

# 方式二：使用 CMake 手动编译
mkdir -p build && cd build
cmake -DASCEND_COMPUTE_UNIT=ascend950 ..
cmake --build . --target all binary package -- -j8
```

编译成功后，会在 `build/` 目录下生成：
- Kernel 二进制文件：`build/op_kernel/ascendc_kernels/binary/ascend950/*.o`
- 算子安装包：`build/custom_opp_ubuntu_x86_64.run`（x86_64）或 `build/custom_opp_ubuntu_aarch64.run`（aarch64）

### 3. 安装算子

```bash
# 安装生成的算子包（根据实际架构选择）
./build/custom_opp_ubuntu_x86_64.run
# 或
./build/custom_opp_ubuntu_aarch64.run
```

### 4. 清理构建

```bash
bash build.sh --make_clean
```

## 测试

### 运行单元测试（UT）

```bash
bash build.sh --soc=ascend950 -u
```

### 运行系统测试（ST）

```bash
# 需要 NPU 环境
bash build.sh --soc=ascend950 -s
```

### 运行全部测试

```bash
bash build.sh --soc=ascend950 -a
```

## 快速开始

### 调用示例

完整的 C++ 调用示例请参考 `examples/relu6_example.cpp`。

核心调用流程（ACLNN 两段式调用）：

```cpp
#include "aclnn_relu6.h"

// 第一段：获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnRelu6GetWorkspaceSize(x, y, &workspaceSize, &executor);

// 分配 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 第二段：执行计算
aclnnRelu6(workspace, workspaceSize, executor, stream);

// 释放资源
if (workspace != nullptr) {
    aclrtFree(workspace);
}
```

### 编译示例代码

```bash
cd ops/relu6/examples

# 编译示例（根据实际 CANN 路径调整）
g++ -o relu6_example relu6_example.cpp \
    -I${DDK_PATH}/include \
    -I../op_api \
    -L${DDK_PATH}/lib64 \
    -lascendcl -laclnn_op \
    -Wl,-rpath=${DDK_PATH}/lib64
```

### 运行示例

```bash
# 需要 NPU 环境
./relu6_example
```

## API 接口

算子提供两段式 ACLNN 接口：

### aclnnRelu6GetWorkspaceSize

计算执行 Relu6 算子所需的 workspace 大小。

```cpp
extern "C" aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,           // 输入张量
    const aclTensor* y,           // 输出张量
    uint64_t* workspaceSize,      // 输出：workspace 大小
    aclOpExecutor** executor);    // 输出：执行器指针
```

### aclnnRelu6

执行 Relu6 算子计算。

```cpp
extern "C" aclnnStatus aclnnRelu6(
    void* workspace,              // workspace 内存地址
    uint64_t workspaceSize,       // workspace 大小
    aclOpExecutor* executor,      // 执行器指针
    aclrtStream stream);          // 运行流
```

## 实现原理

Relu6 算子在 AI Core 上通过两次矢量计算实现：

1. **Maxs 计算**：`tmp = max(x, 0)` -- 将小于 0 的值截断为 0
2. **Mins 计算**：`y = min(tmp, 6)` -- 将大于 6 的值截断为 6

内部采用多核并行 + UB 缓冲优化策略：
- 根据数据量和 AI Core 数量自动切分数据，实现多核并行处理
- UB 中使用 3 个 LocalTensor（input、tmp、output），根据 UB 大小动态计算单次循环处理量
- LocalTensor 起始地址 32 字节对齐，尾部数据通过 DataCopyPad 自动处理

## 相关文档

- [ACLNN API 文档](docs/aclnn-api.md)
- [详细设计文档](docs/detailed-design.md)
