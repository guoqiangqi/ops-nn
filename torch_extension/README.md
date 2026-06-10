# Ascend Ops Nn
`ascend_ops_nn` 是面向 Ascend NPU 的高性能算子扩展库，通过即时编译（JIT）将 PyTorch 函数接口与 ACLNN 算子库桥接。

## 构建与安装

### 前置条件
- 操作系统：Linux
- Python：3.8+
- 编译器：GCC 9.4.0+
- 框架：
  - PyTorch>=2.6.0
  - torch_npu（需匹配 PyTorch 版本）
- 工具包：Ascend CANN Toolkit

### 安装步骤

1. 安装依赖：
    ```sh
    python3 -m pip install -r requirements.txt
    ```

2. 构建安装包：
    ```sh
    # -n：非隔离构建（使用当前环境）
    python3 -m build --wheel -n
    ```

3. 安装：
    ```sh
    python3 -m pip install dist/*.whl --force-reinstall --no-deps
    ```

## 快速入门

使用 `ascend_ops_nn` 十分便捷，可通过库的算子集直接调用 NPU 加速算子。

```python
import torch
import torch_npu
import ascend_ops_nn

# 在 NPU 上初始化数据
x = torch.randn(10, 32, dtype=torch.float32).npu()

# 调用自定义 NPU 算子
# 首次调用时触发 JIT 编译
ascend_result = ascend_ops_nn.ops.abs(x)

# 与 CPU ATen 实现对比验证
cpu_x = x.cpu()
cpu_result = torch.ops.aten.abs(cpu_x)

assert torch.allclose(cpu_result, ascend_result.cpu(), rtol=1e-6)
print("验证成功！")
```

## 开发者指南：新增算子
实现一个新算子（如 `abs`），需提供两个组件：C++ 内核封装和 Python JIT 构建器。

### 1. C++ 后端（`ops/csrc/<OP_NAME>.cpp`）
该文件将 PyTorch 张量桥接到 ACLNN C-API。

```cpp
#include <torch/extension.h>
#include "aclnn_common.h"

/**
 * @brief aclnnAbs 的 ACLNN 封装
 * @param x 输入张量（位于 NPU）
 * @return 结果张量
 */
at::Tensor ascend_abs(const at::Tensor &x)
{
    // 1. 手动分配输出张量（PyTorch 标准实践）
    at::Tensor y = at::empty_like(x);

    // 2. 使用辅助宏启动 ACLNN 内核
    ACLNN_CMD(aclnnAbs, x, y);

    return y;
}

// 将 C++ 函数绑定到 Python 模块
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("ascend_abs", &ascend_abs, "abs");
}
```

### 2. Python 前端（`ops/<OP_NAME>.py`）
该文件管理 JIT 编译逻辑，并将算子注册到 PyTorch Dispatcher。

```python
import torch
import torch_npu
from torch.library import impl
from ascend_ops_nn.op_builder.builder import OpBuilder
from ascend_ops_nn.op_builder.builder import AS_LIBRARY

class AbsOpBuilder(OpBuilder):
    def __init__(self):
        super(AbsOpBuilder, self).__init__("abs")

    def sources(self):
        """C++ 源文件路径"""
        return ['ops/csrc/abs.cpp']

    def schema(self) -> str:
        """PyTorch 算子签名"""
        return "abs(Tensor x) -> Tensor"

    def register_meta(self):
        """
        注册 Meta 实现（形状/数据类型推导）。
        对 Autograd 和 FakeTensor 支持必不可少。
        """
        @impl(AS_LIBRARY, self.name, "Meta")
        def abs_meta(x):
            return torch.empty_like(x)

# 实例化构建器
abs_op_builder = AbsOpBuilder()

@impl(AS_LIBRARY, abs_op_builder.name, "PrivateUse1")
def abs(x):
    """
    NPU Dispatcher 实现。
    'PrivateUse1' 是自定义 NPU 后端的分发键。
    """
    op_module = abs_op_builder.load()  # 编译/加载 .so 文件
    return op_module.ascend_abs(x)
```

### 技术说明

| 组件 | 职责 |
| --- | --- |
| **OpBuilder** | 使用 `ninja` 处理 C++ 源码的 JIT 编译。 |
| **Meta 分发** | 允许 PyTorch 在不运行 NPU 代码的情况下推导输出形状/类型。 |
| **PrivateUse1** | PyTorch 路由 NPU 特定操作使用的后端分发键。 |