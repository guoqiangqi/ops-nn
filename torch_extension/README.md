# cann_ops_nn

面向 Ascend NPU 的高性能算子扩展库，通过 JIT 编译将 PyTorch 接口与 ACLNN 算子库桥接。

## 构建与安装

### 前置条件
- 操作系统：Linux
- Python：3.8+
- 编译器：GCC 9.4.0+
- 框架：PyTorch>=2.6.0、torch_npu（需匹配 PyTorch 版本）
- 工具包：Ascend CANN Toolkit

### 安装步骤

```bash
# 1. 安装依赖
pip install pytest "torch>=2.6.0" torch_npu

# 2. 安装 cann_ops_nn 包（可编辑模式）
cd torch_extension
pip install -e .

# 3. 运行所有测试
pytest tests/ -v

# 4. 运行特定算子测试
pytest tests/test_mat_mul_v3.py -v

# 5. 运行性能测试（详细输出）
pytest tests/test_performance.py -v -s
```

## 快速入门

```python
import torch
import torch_npu
import cann_ops_nn

# MatMul（支持 910b/950 等芯片）
x1 = torch.randn(16, 32, dtype=torch.float16).npu()
x2 = torch.randn(32, 16, dtype=torch.float16).npu()

result = torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)

cpu_result = torch.matmul(x1.cpu(), x2.cpu())
assert torch.allclose(result.cpu(), cpu_result, rtol=1e-3)
print("验证成功！")

# FusedMatMul（仅支持 950 芯片）
result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
result = torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, fusedOpType="relu")
```

### 支持的算子

| 算子 | 调用方式 | 支持芯片 | 说明 |
| --- | --- | --- | --- |
| `mat_mul_v3` | `torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)` | 910b/950 等 | 通用矩阵乘（1D-6D） |
| `fused_mat_mul` | `torch.ops.cann_ops_nn.fused_mat_mul(x1, x2, ...)` | 仅 950 | 矩阵乘 + 融合操作 |

### cubeMathType 参数

| 值 | 名称 | 说明 |
| --- | --- | --- |
| 0 | KEEP_DTYPE | 保持输入数据类型 |
| 1 | ALLOW_FP32_DOWN_PRECISION | 允许 FP32 降精度（默认） |
| 3 | USE_HF32 | 使用 HF32 计算 |

## 开发者指南：新增算子

以添加新算子 `new_operator` 为例，需提供 C++ 绑定和 Python 构建器。

### 步骤1：创建 C++ 绑定

在 `cann_ops_nn/csrc/<op_category>/` 目录下创建 `new_operator.cpp`：

```cpp
#include <torch/extension.h>
#include "aclnnop/aclnn_new_operator.h"
#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace <op_category> {

at::Tensor new_operator(
    const at::Tensor& input1,
    const at::Tensor& input2,
    int64_t param1,
    const std::string& param2)
{
    // 1. 设备检查
    TORCH_CHECK(input1.device().type() == at::kPrivateUse1, "input1 must be on NPU device");
    TORCH_CHECK(input2.device().type() == at::kPrivateUse1, "input2 must be on NPU device");

    // 2. 形状验证
    // ...

    // 3. 输出创建
    at::Tensor out = at::empty(output_shape,
        at::TensorOptions().dtype(output_dtype).device(at::kPrivateUse1));

    // 4. ACLNN 调用（宏内部自动处理类型转换和 workspace）
    ACLNN_CMD(aclnnNewOperator, input1, input2, out);

    // 5. 返回结果
    return out;
}

}  // namespace <op_category>
}  // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("new_operator", &cann_ops_nn::<op_category>::new_operator,
          "NewOperator on NPU");
}
```

### 步骤2：创建 Python 接口

在 `cann_ops_nn/ops/<op_category>/` 目录下创建 `new_operator.py`：

```python
import torch
import torch_npu
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library

class NewOperatorOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("new_operator")

    def sources(self):
        return ['csrc/<op_category>/new_operator.cpp']

    def schema(self):
        return "new_operator(Tensor input1, Tensor input2, int param1=0, str param2=\"\") -> Tensor"

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def new_operator_meta(input1, input2, param1=0, param2=""):
            return torch.empty_like(input1)

# 实例化构建器并加载模块（导入时 JIT 编译）
builder = NewOperatorOpBuilder()
op_module = builder.load()

@impl(get_as_library(), builder.name, "PrivateUse1")
def new_operator(input1, input2, param1=0, param2=""):
    return op_module.new_operator(input1, input2, param1, param2)
```

### 步骤3：更新导出列表

在 `cann_ops_nn/ops/<op_category>/__init__.py` 中添加：
```python
from .new_operator import new_operator
```

在 `cann_ops_nn/ops/__init__.py` 中添加：
```python
from .<op_category> import new_operator
```

### 步骤4：编写测试

在 `tests/` 目录下创建 `test_new_operator.py`，然后运行：
```bash
pytest tests/test_new_operator.py -v
```

## 技术说明

| 组件 | 职责 |
| --- | --- |
| **OpBuilder** | 使用 `ninja` 处理 C++ 源码的 JIT 编译，管理编译缓存 |
| **Meta 分发** | 允许 PyTorch 在不运行 NPU 代码的情况下推导输出形状/类型 |
| **PrivateUse1** | PyTorch 路由 NPU 特定操作使用的后端分发键 |
| **cann_ops_nn** | PyTorch Dispatcher 命名空间，通过 `torch.ops.cann_ops_nn` 调用算子 |
| **ACLNN_CMD 宏** | 自动处理 at::Tensor→aclTensor* 类型转换、workspace 申请/释放、流调度 |