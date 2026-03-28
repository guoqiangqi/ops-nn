# HardSigmoid 算子

## 算子说明

HardSigmoid 是一个激活函数算子，实现分段线性近似的 Sigmoid 函数。

### 算子公式

```
if x <= -3:  HardSigmoid(x) = 0
if x >= 3:   HardSigmoid(x) = 1
if -3 < x < 3: HardSigmoid(x) = (x + 3) / 6
```

### 支持的硬件平台

- Ascend 910B (arch32 架构)

### 支持的数据类型

- float32 (DT_FLOAT)
- float16 (DT_FLOAT16)

## 目录结构

```
hard_sigmoid/
├── op_kernel/              # Kernel 实现
│   ├── arch32/            # arch32 架构实现
│   │   ├── hard_sigmoid.h
│   │   ├── hard_sigmoid_tiling_data.h
│   │   └── hard_sigmoid_tiling_key.h
│   └── hard_sigmoid_arch32.cpp
├── op_host/               # Host 端实现
│   ├── arch32/
│   │   └── hard_sigmoid_tiling.cpp
│   ├── hard_sigmoid_def.cpp
│   ├── hard_sigmoid_infershape.cpp
│   ├── aclnn_hard_sigmoid.h
│   └── aclnn_hard_sigmoid.cpp
├── tests/                 # 测试代码
│   └── st/
│       └── test_aclnn_hard_sigmoid.cpp
├── CMakeLists.txt
├── build.sh
└── README.md
```

## 编译说明

### 前置条件

1. 已安装 CANN 开发套件
2. 设置环境变量 `ASCEND_TOOLKIT_PATH`（可选，默认为 `/usr/local/Ascend/ascend-toolkit/latest`）

### 编译步骤

```bash
# 执行编译脚本
./build.sh

# 编译产物位于 output 目录
# - lib/libhard_sigmoid_kernel.so
# - lib/libhard_sigmoid_host.so
# - include/aclnn_hard_sigmoid.h
```

## 使用示例

### C++ 接口调用

```cpp
#include "aclnn_hard_sigmoid.h"

// 创建输入输出 tensor
aclTensor* inputTensor = ...;
aclTensor* outputTensor = ...;

// 获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnHardSigmoidGetWorkspaceSize(inputTensor, outputTensor,
                                  &workspaceSize, &executor);

// 分配 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 执行算子
aclrtStream stream;
aclrtCreateStream(&stream);
aclnnHardSigmoid(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 清理资源
if (workspace) aclrtFree(workspace);
aclrtDestroyStream(stream);
```

## 测试说明

### 运行测试

```bash
cd build
./test_hard_sigmoid
```

### 测试用例

测试代码包含以下场景：
- 基础功能测试（正常值、边界值）
- 分段函数测试（x <= -3, x >= 3, -3 < x < 3）
- 不同数据类型测试（float32, float16）
- 不同 shape 测试

## 技术特性

### 性能优化

1. **双缓冲机制**：数据量大于 1024 时自动启用双缓冲，实现流水线并行
2. **多核并行**：支持多核并行计算，自动进行数据切分
3. **UB 优化**：根据 UB 大小自动计算最优的数据块大小

### 实现细节

- 使用 AscendC 编程语言实现
- 采用 Adds、Muls、Maxs、Mins 等向量化指令
- 支持动态 shape 和动态 rank

## 注意事项

1. 本算子适配 Ascend 910B 芯片（arch32 架构）
2. 不使用 ATVOSS 框架
3. aclnn 接口为手写实现，不使用自动生成框架
4. 输入输出 tensor 必须是连续内存（AutoContiguous）

## 版本信息

- CANN 版本：根据实际安装版本
- 算子版本：1.0.0
- 更新日期：2026-03-28
