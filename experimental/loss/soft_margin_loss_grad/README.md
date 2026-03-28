# SoftMarginLossGrad 算子

## 算子说明

SoftMarginLossGrad 是 Soft Margin Loss 损失函数的反向传播梯度算子。

### 算子公式

**前向公式:**
```
loss = sum(log(1 + exp(-target * predict))) / N
```

**反向梯度公式:**
```
grad_input = grad_output * (-target) / (1 + exp(target * predict)) / N
```

### 支持的硬件平台

- Ascend 910B (arch32 架构)

### 支持的数据类型

- float32 (DT_FLOAT)
- float16 (DT_FLOAT16)

## 目录结构

```
soft_margin_loss_grad/
├── op_kernel/              # Kernel 实现
│   ├── arch32/
│   │   ├── soft_margin_loss_grad.h
│   │   ├── soft_margin_loss_grad_tiling_data.h
│   │   └── soft_margin_loss_grad_tiling_key.h
│   └── soft_margin_loss_grad_arch32.cpp
├── op_host/               # Host 端实现
│   ├── arch32/
│   │   └── soft_margin_loss_grad_tiling.cpp
│   ├── soft_margin_loss_grad_def.cpp
│   ├── soft_margin_loss_grad_infershape.cpp
│   ├── aclnn_soft_margin_loss_grad.h
│   └── aclnn_soft_margin_loss_grad.cpp
├── tests/                 # 测试代码
│   └── st/
│       └── test_aclnn_soft_margin_loss_grad.cpp
├── CMakeLists.txt
├── build.sh
├── README.md
└── 需求分析.md
```

## 编译说明

### 前置条件

1. 已安装 CANN 开发套件
2. 设置环境变量 `ASCEND_TOOLKIT_PATH`

### 编译步骤

```bash
./build.sh
```

## 使用示例

### C++ 接口调用

```cpp
#include "aclnn_soft_margin_loss_grad.h"

// 创建输入输出 tensor
aclTensor* grad_output_tensor = ...;
aclTensor* predict_tensor = ...;
aclTensor* target_tensor = ...;
aclTensor* grad_input_tensor = ...;

// 获取 workspace 大小
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
int64_t reduction = 1;  // 0=none, 1=mean, 2=sum

aclnnSoftMarginLossGradGetWorkspaceSize(
    grad_output_tensor, predict_tensor, target_tensor,
    reduction, grad_input_tensor,
    &workspaceSize, &executor);

// 分配 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// 执行算子
aclrtStream stream;
aclrtCreateStream(&stream);
aclnnSoftMarginLossGrad(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);

// 清理资源
if (workspace) aclrtFree(workspace);
aclrtDestroyStream(stream);
```

## 测试说明

### 运行测试

```bash
cd build
./test_soft_margin_loss_grad
```

## 技术特性

### 性能优化

1. **双缓冲机制**: 数据量 > 1024 时自动启用
2. **多核并行**: 支持多核并行计算
3. **UB 优化**: 根据 UB 大小自动计算最优数据块

### 实现细节

- 使用 AscendC 编程语言
- 采用向量化指令优化
- 支持动态 shape 和动态 rank
- 数值稳定性处理

## 注意事项

1. 适配 Ascend 910B 芯片（arch32 架构）
2. 不使用 ATVOSS 框架
3. aclnn 接口为手写实现
4. 输入输出 tensor 必须是连续内存

## 版本信息

- 算子版本: 1.0.0
- 更新日期: 2026-03-28
