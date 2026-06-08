# 设计文档：ops-nn Torch接口框架方案

---

## 一、方案概述

### 1.1 背景

参考 `ops-transformer` 仓库的 PR #915，该PR为 `moe_distribute_dispatch_v2` 算子开发了完整的torch接口支持，采用 **JIT编译** + **PyTorch Dispatcher注册** 的模式，实现了算子从ACLNN C-API到Python层的高效桥接。ops-nn仓库目前已存在 `scripts/torch_extension` 目录，但功能不完整，需要设计一套完整的框架来支持算子的torch接口开发。

### 1.2 目标

- 为ops-nn算子提供PyTorch原生接口支持
- 支持Eager模式和Graph模式（torch.compile/torchair）
- 提供自动微分支持
- 降低算子接入门槛，提升开发效率
- 保持与现有ACLNN接口的兼容性

### 1.3 设计原则

1. **最小侵入原则**：不修改算子核心实现代码（op_kernel/op_host）
2. **模块化设计**：每个算子的torch接口独立管理
3. **易扩展性**：新算子接入只需添加少量代码
4. **类型安全**：完整的类型推导和校验机制
5. **性能优先**：JIT编译避免预编译开销

---

## 二、整体架构

### 2.1 目录结构设计

```
ops-nn/
├── torch_extension/                 # 新增顶层torch_extension目录
│   ├── ascend_ops_nn/              # Python包主目录
│   │   ├── __init__.py            # 包初始化，导出所有算子
│   │   ├── op_builder/            # JIT编译构建器
│   │   │   ├── builder.py        # 基础OpBuilder类
│   │   │   ├── utils.py          # 工具函数（路径、编译参数等）
│   │   │   └── __init__.py
│   │   ├── ops/                   # 算子实现目录
│   │   │   ├── __init__.py       # 导出所有算子接口
│   │   │   ├── matmul/           # matmul类算子
│   │   │   │   ├── __init__.py
│   │   │   │   ├── fused_mat_mul.py    # fused_mat_mul Python接口
│   │   │   │   └── batch_mat_mul_v3.py # 其他matmul算子
│   │   │   ├── activation/        # activation类算子
│   │   │   ├── norm/              # norm类算子
│   │   │   └── ...                # 其他算子类别
│   │   ├── csrc/                  # C++源码目录
│   │   │   ├── common/           # 公共头文件和工具
│   │   │   │   ├── aclnn_common.h  # ACLNN调用宏定义
│   │   │   │   ├── aclnn_common.cpp # 公共实现
│   │   │   │   └── types.h       # 类型转换工具
│   │   │   ├── matmul/           # matmul类算子C++绑定
│   │   │   │   ├── fused_mat_mul.cpp  # fused_mat_mul C++绑定
│   │   │   │   └── ...
│   │   │   ├── activation/       # activation类算子C++绑定
│   │   │   └── extension.cpp     # Python模块初始化
│   │   └ utils/                # Python工具模块
│   │       ├── __init__.py
│   │       ├── dtype_utils.py    # 数据类型转换
│   │       ├── shape_utils.py    # 形状推导
│   │       └── graph_convert.py  # Graph模式转换器
│   ├── setup.py                   # setuptools安装脚本
│   ├── requirements.txt           # Python依赖
│   ├── README.md                  # 使用文档
│   └── build.sh                   # 编译脚本
```

### 2.2 核心组件架构

```
┌─────────────────────────────────────────────────────────────┐
│                    用户调用层 (Python)                         │
│   import ascend_ops_nn                                        │
│   result = ascend_ops_nn.ops.fused_mat_mul(x1, x2, ...)      │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│              PyTorch Dispatcher 注册层                        │
│   torch.library.Library("ascend_ops_nn")                     │
│   - Schema注册（算子签名）                                    │
│   - Meta注册（形状/类型推导）                                 │
│   - PrivateUse1注册（NPU实现）                                │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│              Python OpBuilder层                               │
│   - JIT编译管理 (torch.utils.cpp_extension.load)             │
│   - 自动加载.so模块                                           │
│   - 编译缓存管理                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│              C++ Binding层（pybind11）                        │
│   - 张量转换（torch::Tensor -> aclTensor）                   │
│   - ACLNN调用封装                                             │
│   - 输出张量创建                                              │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│              ACLNN API层                                      │
│   - aclnnFusedMatmulGetWorkspaceSize                         │
│   - aclnnFusedMatmul                                         │
└─────────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────┐
│              算子实现层 (op_kernel/op_host)                    │
│   - Tiling计算                                                │
│   - Kernel执行                                                │
└─────────────────────────────────────────────────────────────┘
```

---

## 三、详细设计方案

### 3.1 C++ Binding层实现

**设计要点：**
- 使用 `pybind11` 考虑PyTorch C++ Extension API
- 统一的ACLNN调用封装宏（参考 `ACLNN_CMD`）
- 自动处理workspace申请和释放
- 异常处理和错误码转换

**核心文件：`torch_extension/ascend_ops_nn/csrc/common/aclnn_common.h`**

```cpp
#pragma once
#include <torch/extension.h>
#include <ATen/ATen.h>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_matmul.h"  // 根据算子引用对应头文件

namespace ascend_ops_nn {
namespace common {

// ACLNN调用辅助宏
#define ACLNN_CMD(aclnn_api, ...) \
    do { \
        uint64_t workspace_size = 0; \
        aclOpExecutor* executor = nullptr; \
        auto ret = aclnn_api##GetWorkspaceSize(__VA_ARGS__, &workspace_size, &executor); \
        TORCH_CHECK(ret == ACL_SUCCESS, "ACLNN API failed: ", #aclnn_api, " error: ", ret); \
        \
        if (workspace_size > 0) { \
            auto workspace = at::empty({workspace_size}, at::TensorOptions() \
                .dtype(at::kByte).device(at::kPrivateUse1)); \
            ret = aclnn_api(workspace.data_ptr(), workspace_size, executor, \
                c10_npu::getCurrentNPUStream().stream(false)); \
            TORCH_CHECK(ret == ACL_SUCCESS, "ACLNN execution failed: ", #aclnn_api, " error: ", ret); \
        } else { \
            ret = aclnn_api(nullptr, 0, executor, \
                c10_npu::getCurrentNPUStream().stream(false)); \
            TORCH_CHECK(ret == ACL_SUCCESS, "ACLNN execution failed: ", #aclnn_api, " error: ", ret); \
        } \
    } while(0)

// 类型转换工具：torch::Tensor -> aclTensor*
aclTensor* ConvertToAclTensor(const at::Tensor& tensor);

// 输出张量创建工具
at::Tensor CreateOutputTensor(const std::vector<int64_t>& shape, 
                               at::ScalarType dtype, 
                               at::Device device);

}  // namespace common
}  // namespace ascend_ops_nn
```

**算子绑定文件示例：`torch_extension/ascend_ops_nn/csrc/matmul/fused_mat_mul.cpp`**

```cpp
#include <torch/extension.h>
#include "aclnnop/aclnn_fused_matmul.h"
#include "../common/aclnn_common.h"

namespace ascend_ops_nn {
namespace matmul {

/**
 * @brief ACLNN Wrapper for aclnnFusedMatmul
 * 
 * 实现矩阵乘融合操作的NPU版本
 * 计算公式: y = OP((x1 @ x2 + bias), x3)
 * 
 * @param x1 第一个输入矩阵
 * @param x2 第二个输入矩阵  
 * @param bias 偏置项（可选）
 * @param x3 融合操作的第二矩阵（可选）
 * @param fusedOpType 融合操作类型："", "add", "mul", "gelu_erf", "gelu_tanh", "relu"
 * @param cubeMathType Cube计算类型：0-KEEP_DTYPE, 1-ALLOW_FP32_DOWN_PRECISION, etc.
 * @return 输出矩阵y
 */
at::Tensor npu_fused_mat_mul(
    const at::Tensor& x1,
    const at::Tensor& x2,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& x3,
    const std::string& fusedOpType,
    int64_t cubeMathType = 0)
{
    // 1. 设备检查：确保输入在NPU上
    TORCH_CHECK(x1.device().type() == at::kPrivateUse1, "x1 must be on NPU device");
    TORCH_CHECK(x2.device().type() == at::kPrivateUse1, "x2 must be on NPU device");
    
    // 2. 形状验证
    TORCH_CHECK(x1.dim() >= 2 && x1.dim() <= 6, "x1 must be 2-6 dimensional");
    TORCH_CHECK(x2.dim() >= 2 && x2.dim() <= 6, "x2 must be 2-6 dimensional");
    TORCH_CHECK(x1.size(-1) == x2.size(-2), 
                "x1 and x2 dimensions must match for matmul: ", 
                x1.size(-1), " vs ", x2.size(-2));
    
    // 3. 数据类型推导和验证
    auto output_dtype = x1.scalar_type();
    TORCH_CHECK(output_dtype == at::kHalf || output_dtype == at::kBFloat16 || output_dtype == at::kFloat,
                "Unsupported dtype: ", output_dtype);
    
    // 4. 输出形状推导
    std::vector<int64_t> output_shape;
    if (x1.dim() == 2 && x2.dim() == 2) {
        output_shape = {x1.size(0), x2.size(1)};
    } else if (x1.dim() >= 2 && x2.dim() >= 2) {
        // Batch matmul场景
        output_shape = x1.sizes().vec();
        output_shape.back() = x2.size(-1);
    }
    
    // 5. 创建输出张量
    at::Tensor y = at::empty(output_shape, 
        at::TensorOptions().dtype(output_dtype).device(at::kPrivateUse1));
    
    // 6. 准备ACLNN参数
    aclTensor* acl_x1 = common::ConvertToAclTensor(x1);
    aclTensor* acl_x2 = common::ConvertToAclTensor(x2);
    aclTensor* acl_bias = bias.has_value() ? 
        common::ConvertToAclTensor(bias.value()) : nullptr;
    aclTensor* acl_x3 = x3.has_value() ? 
        common::ConvertToAclTensor(x3.value()) : nullptr;
    aclTensor* acl_y = common::ConvertToAclTensor(y);
    
    const char* fused_op_ptr = fusedOpType.c_str();
    int8_t cube_math_type = static_cast<int8_t>(cubeMathType);
    
    // 7. 调用ACLNN API
    ACLNN_CMD(aclnnFusedMatmul, 
              acl_x1, acl_x2, acl_bias, acl_x3, 
              fused_op_ptr, cube_math_type, acl_y);
    
    return y;
}

}  // namespace matmul
}  // namespace ascend_ops_nn

// Python模块绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("npu_fused_mat_mul", &ascend_ops_nn::matmul::npu_fused_mat_mul, 
          "FusedMatmul operator on NPU");
}
```

### 3.2 Python OpBuilder层实现

**核心文件：`torch_extension/ascend_ops_nn/op_builder/builder.py`**

```python
import os
from abc import ABC, abstractmethod
from typing import List, Union
import torch
from torch.utils.cpp_extension import load
from torch.library import Library
import torch_npu
import ascend_ops_nn

ASCEND_HOME_PATH = "ASCEND_HOME_PATH"
AS_LIBRARY = Library("ascend_ops_nn", "DEF")

class OpBuilder(ABC):
    """
    算子JIT构建器的基类
    
    负责：
    1. 注册算子schema到PyTorch Dispatcher
    2. 注册Meta函数用于形状推导
    3. JIT编译C++源码生成.so模块
    4. 管理编译缓存
    """
    _cann_path = None
    _torch_npu_path = None
    _loaded_ops = {}  # 编译缓存
    
    def __init__(self, name: str):
        self.name = name
        self._cann_path = self._get_cann_path()
        self._torch_npu_path = os.path.dirname(os.path.abspath(torch_npu.__file__))
        self._package_path = os.path.dirname(os.path.abspath(ascend_ops_nn.__file__))
        
        # 注册schema和meta
        self.register_schema(self.schema())
        self.register_meta()
    
    def _get_cann_path(self) -> str:
        """获取CANN安装路径"""
        if ASCEND_HOME_PATH in os.environ:
            return os.environ[ASCEND_HOME_PATH]
        # 尝试从torch_npu推断
        return os.path.dirname(os.path.dirname(self._torch_npu_path))
    
    def get_absolute_paths(self, paths: List[str]) -> List[str]:
        """将相对路径转为绝对路径"""
        return [os.path.join(self._package_path, path) for path in paths]
    
    def register_schema(self, op_schema: Union[str, List[str]]):
        """注册算子schema到PyTorch Dispatcher"""
        if isinstance(op_schema, str):
            op_schema = [op_schema]
        for schema in op_schema:
            AS_LIBRARY.define(schema)
    
    @abstractmethod
    def sources(self) -> List[str]:
        """返回C++源码路径（相对于package根目录）"""
        pass
    
    @abstractmethod
    def schema(self) -> str:
        """返回算子schema字符串"""
        pass
    
    @abstractmethod
    def register_meta(self):
        """注册Meta函数（用于形状推导和类型推导）"""
        pass
    
    def include_paths(self) -> List[str]:
        """返回头文件包含路径"""
        paths = [
            os.path.join(self._torch_npu_path, 'include'),
            os.path.join(self._torch_npu_path, 'include/third_party/hccl/inc'),
            os.path.join(self._torch_npu_path, 'include/third_party/acl/inc'),
            os.path.join(self._cann_path, 'include'),
            os.path.join(self._package_path, 'csrc/common')
        ]
        return paths
    
    def cxx_args(self) -> List[str]:
        """返回C++编译参数"""
        args = [
            '-O3',
            '-w',
            '-std=c++17',
            '-fPIC'
        ]
        if torch._C._GLIBCXX_USE_CXX11_ABI:
            args.append('-D_GLIBCXX_USE_CXX11_ABI=1')
        else:
            args.append('-D_GLIBCXX_USE_CXX11_ABI=0')
        return args
    
    def extra_ldflags(self) -> List[str]:
        """返回链接参数"""
        flags = [
            '-L' + os.path.join(self._cann_path, 'lib64'),
            '-lascendcl',
            '-L' + os.path.join(self._torch_npu_path, 'lib'),
            '-ltorch_npu'
        ]
        return flags
    
    def load(self, verbose=True):
        """
        JIT编译并加载算子模块
        
        使用PyTorch的cpp_extension.load进行JIT编译，
        编译结果会缓存在_loaded_ops中避免重复编译
        """
        if self.name in __class__._loaded_ops:
            return __class__._loaded_ops[self.name]
        
        op_module = load(
            name=self.name,
            sources=self.get_absolute_paths(self.sources()),
            extra_include_paths=self.get_absolute_paths(self.include_paths()),
            extra_cflags=self.cxx_args(),
            extra_ldflags=self.extra_ldflags(),
            verbose=verbose
        )
        
        __class__._loaded_ops[self.name] = op_module
        return op_module
```

### 3.3 算子Python接口实现

**文件：`torch_extension/ascend_ops_nn/ops/matmul/fused_mat_mul.py`**

```python
import torch
import torch_npu
from torch.library import impl
from ascend_ops_nn.op_builder.builder import OpBuilder, AS_LIBRARY
from typing import Optional

class FusedMatMulOpBuilder(OpBuilder):
    """
    FusedMatMul算子的构建器
    
    负责：
    1. 定义算子schema
    2. 实现Meta函数（形状推导）
    3. JIT编译C++代码
    """
    
    def __init__(self):
        super().__init__("npu_fused_mat_mul")
    
    def sources(self) -> list:
        """C++源码路径"""
        return ['csrc/matmul/fused_mat_mul.cpp']
    
    def schema(self) -> str:
        """
        算子schema定义
        
        格式：算子名(参数列表) -> 返回类型
        参数类型：Tensor, int, float, str, Tensor?, etc.
        """
        return (
            "npu_fused_mat_mul("
            "Tensor x1, "
            "Tensor x2, "
            "Tensor? bias=None, "
            "Tensor? x3=None, "
            "str fusedOpType=\"\", "
            "int cubeMathType=0"
            ") -> Tensor"
        )
    
    def register_meta(self):
        """
        注册Meta函数
        
        Meta函数用于：
        1. 形状推导：根据输入形状计算输出形状
        2. 类型推导：根据输入类型计算输出类型
        3. Autograd支持：提供FakeTensor支持
        """
        @impl(AS_LIBRARY, self.name, "Meta")
        def npu_fused_mat_mul_meta(
            x1: torch.Tensor,
            x2: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            x3: Optional[torch.Tensor] = None,
            fusedOpType: str = "",
            cubeMathType: int = 0
        ) -> torch.Tensor:
            # 1. 验证维度
            torch._check(
                x1.dim() >= 2 and x1.dim() <= 6,
                lambda: f"x1 must be 2-6 dimensional, but got {x1.dim()}-d"
            )
            torch._check(
                x2.dim() >= 2 and x2.dim() <= 6,
                lambda: f"x2 must be 2-6 dimensional, but got {x2.dim()}-d"
            )
            
            # 2. 验证matmul维度匹配
            torch._check(
                x1.size(-1) == x2.size(-2),
                lambda: f"x1 and x2 dimensions must match: {x1.size(-1)} vs {x2.size(-2)}"
            )
            
            # 3. 验证融合操作类型
            valid_ops = ["", "add", "mul", "gelu_erf", "gelu_tanh", "relu"]
            torch._check(
                fusedOpType in valid_ops,
                lambda: f"fusedOpType must be one of {valid_ops}, but got '{fusedOpType}'"
            )
            
            # 4. 输出形状推导
            output_shape = x1.sizes().vec()
            output_shape[-1] = x2.size(-1)
            
            # 5. 输出类型推导
            output_dtype = x1.dtype
            
            # 6. 创建输出张量
            return torch.empty(
                output_shape,
                dtype=output_dtype,
                device="meta"  # Meta tensor，无实际数据
            )

# 实例化builder并加载模块
fused_mat_mul_builder = FusedMatMulOpBuilder()
op_module = fused_mat_mul_builder.load()

@impl(AS_LIBRARY, fused_mat_mul_builder.name, "PrivateUse1")
def npu_fused_mat_mul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    x3: Optional[torch.Tensor] = None,
    fusedOpType: str = "",
    cubeMathType: int = 0
) -> torch.Tensor:
    """
    NPU设备上的FusedMatMul实现
    
    'PrivateUse1' 是PyTorch用于自定义NPU后端的dispatch key
    当调用torch.ops.ascend_ops_nn.npu_fused_mat_mul时，
    如果输入张量在NPU设备上，会路由到此函数
    """
    # 调用JIT编译的C++模块
    return op_module.npu_fused_mat_mul(
        x1, x2, bias, x3, fusedOpType, cubeMathType
    )

# Graph模式转换器（可选，用于torch.compile/torchair支持）
try:
    import torchair
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import Tensor
    from torchair._ge_concrete_graph.fx2ge_converter import register_fx_node_ge_converter
    
    @register_fx_node_ge_converter(torch.ops.ascend_ops_nn.npu_fused_mat_mul.default)
    def convert_fused_mat_mul(
        x1: Tensor,
        x2: Tensor,
        bias: Optional[Tensor] = None,
        x3: Optional[Tensor] = None,
        fusedOpType: str = "",
        cubeMathType: int = 0,
        meta_outputs=None
    ):
        """
        Graph模式下的算子转换
        
        将PyTorch算子转换为GE算子节点
        """
        return ge.FusedMatMul(
            x1, x2,
            bias=bias,
            x3=x3,
            fusedOpType=fusedOpType,
            cubeMathType=cubeMathType
        )
except ImportError:
    pass  # torchair未安装时跳过
```

---

## 四、样例实现：fused_mat_mul算子完整示例

### 4.1 使用示例

```python
import torch
import torch_npu
import ascend_ops_nn

# 1. 基础用法
x1 = torch.randn(16, 32, dtype=torch.float16).npu()
x2 = torch.randn(32, 16, dtype=torch.float16).npu()

# 调用算子（纯矩阵乘）
result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
print(f"Result shape: {result.shape}")  # [16, 16]

# 2. 带融合操作
x3 = torch.randn(16, 16, dtype=torch.float16).npu()
bias = torch.randn(16, dtype=torch.float16).npu()

# 矩阵乘 + add融合
result_add = ascend_ops_nn.ops.fused_mat_mul(
    x1, x2, 
    bias=bias,
    x3=x3,
    fusedOpType="add"
)

# 矩阵乘 + gelu融合
result_gelu = ascend_ops_nn.ops.fused_mat_mul(
    x1, x2,
    fusedOpType="gelu_erf"
)

# 3. 支持torch.compile
@torch.compile
def model_func(x1, x2):
    return ascend_ops_nn.ops.fused_mat_mul(x1, x2, fusedOpType="relu")

compiled_result = model_func(x1, x2)

# 4. 支持Autograd（需注册反向算子）
x1_grad = torch.randn(16, 32, dtype=torch.float16, requires_grad=True).npu()
x2_grad = torch.randn(32, 16, dtype=torch.float16, requires_grad=True).npu()

output = ascend_ops_nn.ops.fused_mat_mul(x1_grad, x2_grad)
loss = output.sum()
loss.backward()

print(f"x1 gradient shape: {x1_grad.grad.shape}")  # [16, 32]
print(f"x2 gradient shape: {x2_grad.grad.shape}")  # [32, 16]
```

### 4.2 批量MatMul场景

```python
import torch
import torch_npu
import ascend_ops_nn

# 3D batch matmul: [batch, m, k] @ [batch, k, n] -> [batch, m, n]
batch_size = 8
x1_batch = torch.randn(batch_size, 16, 32, dtype=torch.float16).npu()
x2_batch = torch.randn(batch_size, 32, 16, dtype=torch.float16).npu()

result_batch = ascend_ops_nn.ops.fused_mat_mul(x1_batch, x2_batch)
print(f"Batch result shape: {result_batch.shape}")  # [8, 16, 16]

# 4D场景: [batch1, batch2, m, k] @ [batch1, batch2, k, n]
x1_4d = torch.randn(4, 8, 16, 32, dtype=torch.float16).npu()
x2_4d = torch.randn(4, 8, 32, 16, dtype=torch.float16).npu()

result_4d = ascend_ops_nn.ops.fused_mat_mul(x1_4d, x2_4d)
print(f"4D result shape: {result_4d.shape}")  # [4, 8, 16, 16]
```

### 4.3 不同数据类型

```python
import torch
import torch_npu
import ascend_ops_nn

# BF16
x1_bf16 = torch.randn(16, 32, dtype=torch.bfloat16).npu()
x2_bf16 = torch.randn(32, 16, dtype=torch.bfloat16).npu()
result_bf16 = ascend_ops_nn.ops.fused_mat_mul(x1_bf16, x2_bf16)

# FP32
x1_fp32 = torch.randn(16, 32, dtype=torch.float32).npu()
x2_fp32 = torch.randn(32, 16, dtype=torch.float32).npu()
result_fp32 = ascend_ops_nn.ops.fused_mat_mul(
    x1_fp32, x2_fp32,
    cubeMathType=3  # USE_HF32模式
)
```

---

## 五、测试方法

### 5.1 单元测试框架

**目录结构：**
```
torch_extension/tests/
├── test_fused_mat_mul.py      # 单算子功能测试
├── test_matmul_suite.py       # matmul算子套件测试
├── test_autograd.py           # 自动微分测试
├── test_compile.py            # torch.compile测试
├── test_performance.py        # 性能测试
└── conftest.py                # pytest配置
```

### 5.2 功能测试示例

**文件：`torch_extension/tests/test_fused_mat_mul.py`**

```python
import pytest
import torch
import torch_npu
import ascend_ops_nn

class TestFusedMatMul:
    """FusedMatMul算子功能测试套件"""
    
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("m,n,k", [(16, 16, 32), (32, 64, 128), (128, 256, 512)])
    def test_basic_matmul(self, dtype, m, n, k):
        """测试基础矩阵乘功能"""
        # 创建测试数据
        x1 = torch.randn(m, k, dtype=dtype).npu()
        x2 = torch.randn(k, n, dtype=dtype).npu()
        
        # NPU计算
        result_npu = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # CPU参考结果
        result_cpu = torch.matmul(x1.cpu(), x2.cpu())
        
        # 结果对比（考虑精度差异）
        if dtype == torch.float16:
            rtol, atol = 1e-3, 1e-3
        elif dtype == torch.bfloat16:
            rtol, atol = 1e-2, 1e-2
        else:
            rtol, atol = 1e-5, 1e-5
        
        assert torch.allclose(result_npu.cpu(), result_cpu, rtol=rtol, atol=atol)
        assert result_npu.shape == torch.Size([m, n])
    
    @pytest.mark.parametrize("fused_op", ["add", "mul", "gelu_erf", "gelu_tanh", "relu"])
    def test_fused_operations(self, fused_op):
        """测试融合操作"""
        m, n, k = 16, 16, 32
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        
        if fused_op in ["add", "mul"]:
            x3 = torch.randn(m, n, dtype=torch.float16).npu()
            bias = torch.randn(n, dtype=torch.float16).npu()
            result = ascend_ops_nn.ops.fused_mat_mul(
                x1, x2, bias=bias, x3=x3, fusedOpType=fused_op
            )
        else:
            result = ascend_ops_nn.ops.fused_mat_mul(
                x1, x2, fusedOpType=fused_op
            )
        
        assert result.shape == torch.Size([m, n])
        assert result.dtype == torch.float16
    
    @pytest.mark.parametrize("dims", [2, 3, 4, 5])
    def test_batch_matmul(self, dims):
        """测试批量矩阵乘"""
        # 构造不同维度的batch matmul
        batch_sizes = [8] * (dims - 2)
        m, n, k = 16, 16, 32
        
        shape1 = batch_sizes + [m, k]
        shape2 = batch_sizes + [k, n]
        
        x1 = torch.randn(*shape1, dtype=torch.float16).npu()
        x2 = torch.randn(*shape2, dtype=torch.float16).npu()
        
        result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        expected_shape = batch_sizes + [m, n]
        assert result.shape == torch.Size(expected_shape)
    
    def test_meta_inference(self):
        """测试Meta函数形状推导"""
        # 使用FakeTensor模式测试
        with torch._C._set_tracing_state(True):
            x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
            x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
            
            # 仅推导形状，不实际计算
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
            
            assert result.shape == torch.Size([16, 16])
            assert result.dtype == torch.float16
    
    def test_error_handling(self):
        """测试异常处理"""
        # 维度不匹配
        x1 = torch.randn(16, 32).npu()
        x2 = torch.randn(16, 16).npu()  # 错误：应该是32×?
        
        with pytest.raises(RuntimeError, match="dimensions must match"):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # 设备不在NPU
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        
        with pytest.raises(RuntimeError, match="must be on NPU"):
            ascend_ops_nn.ops.fused_mat_mul(x1_cpu, x2_npu)
```

### 5.3 性能测试

**文件：`torch_extension/tests/test_performance.py`**

```python
import pytest
import torch
import torch_npu
import ascend_ops_nn
import time

class TestPerformance:
    """性能测试套件"""
    
    def test_latency_comparison(self):
        """对比NPU vs CPU性能"""
        m, n, k = 1024, 1024, 1024
        x1 = torch.randn(m, k, dtype=torch.float16).npu()
        x2 = torch.randn(k, n, dtype=torch.float16).npu()
        
        # NPU性能测试
        torch_npu.npu.synchronize()
        start = time.time()
        for _ in range(100):
            result_npu = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        npu_time = time.time() - start
        
        # CPU性能测试
        x1_cpu = x1.cpu()
        x2_cpu = x2.cpu()
        start = time.time()
        for _ in range(100):
            result_cpu = torch.matmul(x1_cpu, x2_cpu)
        cpu_time = time.time() - start
        
        print(f"NPU time: {npu_time:.4f}s, CPU time: {cpu_time:.4f}s")
        print(f"Speedup: {cpu_time / npu_time:.2f}x")
        
        # 验证NPU加速效果
        assert npu_time < cpu_time  # NPU应该更快
    
    @pytest.mark.parametrize("size", [512, 1024, 2048, 4096])
    def test_scaling_performance(self, size):
        """测试不同尺寸下的性能"""
        x1 = torch.randn(size, size, dtype=torch.float16).npu()
        x2 = torch.randn(size, size, dtype=torch.float16).npu()
        
        # Warmup
        for _ in range(10):
            ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # Benchmark
        torch_npu.npu.synchronize()
        start = time.time()
        iterations = 50
        for _ in range(iterations):
            result = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        torch_npu.npu.synchronize()
        elapsed = time.time() - start
        
        avg_time = elapsed / iterations
        throughput = (size * size * size * 2) / avg_time / 1e9  # GFLOPS
        
        print(f"Size: {size}x{size}, Avg time: {avg_time:.4f}s, Throughput: {throughput:.2f} GFLOPS")
```

### 5.4 自动微分测试

**文件：`torch_extension/tests/test_autograd.py`**

```python
import pytest
import torch
import torch_npu
import ascend_ops_nn

class TestAutograd:
    """自动微分测试"""
    
    def test_gradient_computation(self):
        """测试梯度计算（需要反向算子支持）"""
        m, n, k = 16, 16, 32
        
        # 创建需要梯度的输入
        x1 = torch.randn(m, k, dtype=torch.float32, requires_grad=True).npu()
        x2 = torch.randn(k, n, dtype=torch.float32, requires_grad=True).npu()
        
        # 前向计算
        output = ascend_ops_nn.ops.fused_mat_mul(x1, x2)
        
        # 反向计算
        grad_output = torch.randn_like(output)
        output.backward(grad_output)
        
        # 验证梯度存在
        assert x1.grad is not None
        assert x2.grad is not None
        assert x1.grad.shape == x1.shape
        assert x2.grad.shape == x2.shape
    
    def test_gradient_accuracy(self):
        """测试梯度精度（对比CPU）"""
        # CPU版本
        x1_cpu = torch.randn(16, 32, dtype=torch.float32, requires_grad=True)
        x2_cpu = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
        
        output_cpu = torch.matmul(x1_cpu, x2_cpu)
        loss_cpu = output_cpu.sum()
        loss_cpu.backward()
        
        # NPU版本（如果有反向算子）
        x1_npu = x1_cpu.detach().clone().npu().requires_grad_()
        x2_npu = x2_cpu.detach().clone().npu().requires_grad_()
        
        output_npu = ascend_ops_nn.ops.fused_mat_mul(x1_npu, x2_npu)
        loss_npu = output_npu.sum()
        loss_npu.backward()
        
        # 对比梯度
        assert torch.allclose(x1_npu.grad.cpu(), x1_cpu.grad, rtol=1e-5, atol=1e-5)
        assert torch.allclose(x2_npu.grad.cpu(), x2_cpu.grad, rtol=1e-5, atol=1e-5)
```

### 5.5 测试执行

```bash
# 1. 安装依赖
pip install pytest torch torch_npu

# 2. 安装ascend_ops_nn包
cd torch_extension
pip install -e .

# 3. 运行所有测试
pytest tests/ -v

# 4. 运行特定算子测试
pytest tests/test_fused_mat_mul.py -v

# 5. 运行性能测试
pytest tests/test_performance.py -v -s

# 6. 生成测试报告
pytest tests/ --html=report.html --self-contained-html
```

---

## 六、开发指南

### 6.1 新算子接入流程

以添加新算子 `new_operator` 为例：

**步骤1：创建C++绑定**

在 `torch_extension/ascend_ops_nn/csrc/<op_category>/` 目录下创建 `new_operator.cpp`：

```cpp
#include <torch/extension.h>
#include "aclnnop/aclnn_new_operator.h"
#include "../common/aclnn_common.h"

namespace ascend_ops_nn {
namespace <op_category> {

at::Tensor npu_new_operator(
    const at::Tensor& input1,
    const at::Tensor& input2,
    int64_t param1,
    const std::string& param2)
{
    // 1. 设备检查
    // 2. 形状验证
    // 3. 输出创建
    // 4. ACLNN调用
    // 5. 返回结果
}

} // namespace <op_category>
} // namespace ascend_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("npu_new_operator", &ascend_ops_nn::<op_category>::npu_new_operator);
}
```

**步骤2：创建Python接口**

在 `torch_extension/ascend_ops_nn/ops/<op_category>/` 目录下创建 `new_operator.py`：

```python
from ascend_ops_nn.op_builder.builder import OpBuilder, AS_LIBRARY
from torch.library import impl
import torch

class NewOperatorOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("npu_new_operator")
    
    def sources(self):
        return ['csrc/<op_category>/new_operator.cpp']
    
    def schema(self):
        return "npu_new_operator(Tensor input1, Tensor input2, int param1, str param2=\"\") -> Tensor"
    
    def register_meta(self):
        @impl(AS_LIBRARY, self.name, "Meta")
        def npu_new_operator_meta(input1, input2, param1, param2=""):
            # 形状和类型推导
            return torch.empty_like(input1)

builder = NewOperatorOpBuilder()
op_module = builder.load()

@impl(AS_LIBRARY, builder.name, "PrivateUse1")
def npu_new_operator(input1, input2, param1, param2=""):
    return op_module.npu_new_operator(input1, input2, param1, param2)
```

**步骤3：更新导出列表**

在 `torch_extension/ascend_ops_nn/ops/<op_category>/__init__.py` 中添加：

```python
from .new_operator import npu_new_operator
```

在 `torch_extension/ascend_ops_nn/ops/__init__.py` 中添加：

```python
from .<op_category> import npu_new_operator
```

**步骤4：编写测试**

在 `torch_extension/tests/` 创建 `test_new_operator.py`。

**步骤5：编译和安装**

```bash
cd torch_extension
pip install -e .
pytest tests/test_new_operator.py -v
```

### 6.2 最佳实践

1. **参数命名**：保持与ACLNN接口参数名一致
2. **错误处理**：使用 `TORCH_CHECK` 提供清晰的错误信息
3. **类型安全**：在Meta函数中严格校验输入类型
4. **性能优化**：避免不必要的张量拷贝，使用Contiguous内存
5. **文档完善**：为每个函数添加详细的docstring
6. **测试覆盖**：覆盖所有参数组合、数据类型、异常场景

---

## 七、实现计划

### 7.1 分阶段实施

**Phase 1：框架搭建（1周）**
- 创建目录结构
- 实现 `OpBuilder` 基础类
- 实现 `aclnn_common.h` 工具库
- 编写 `setup.py` 和编译脚本
- 完成文档和README

**Phase 2：首批算子接入（2周）**
- fused_mat_mul（示例算子）
- batch_mat_mul_v3
- activation算子（relu, gelu等）
- norm算子（layer_norm等）

**Phase 3：完善和优化（1周）**
- 添加Graph模式支持（torchair集成）
- 实现自动微分支持（反向算子）
- 性能优化和benchmark
- 完整测试套件

**Phase 4：推广和文档（1周）**
- 开发者文档
- 接入指南
- 最佳实践文档
- 示例代码库

### 7.2 交付物清单

1. **代码交付物**
   - `torch_extension` 目录完整实现
   - 10+算子的torch接口
   - 完整测试套件
   - 编译和安装脚本

2. **文档交付物**
   - README.md（使用指南）
   - DEVELOPER_GUIDE.md（开发指南）
   - API_REFERENCE.md（API参考）
   - BEST_PRACTICES.md（最佳实践）
   - PERFORMANCE_GUIDE.md（性能指南）

3. **测试交付物**
   - 单元测试（pytest）
   - 性能测试
   - Autograd测试
   - Graph模式测试

---

## 八、风险和挑战

### 8.1 技术风险

| 风险项 | 影响程度 | 缓解措施 |
|--------|----------|----------|
| JIT编译首次调用慢 | 中 | 提供预编译选项，编译缓存 |
| 类型推导复杂 | 高 | 完善Meta函数，参考PyTorch原生算子 |
| 反向算子缺失 | 高 | 分阶段实现，优先核心算子 |
| Graph模式兼容性 | 中 | 充分测试torchair集成 |
| 多芯片适配 | 中 | 支持不同架构配置 |

### 8.2 性能风险

- JIT编译开销：首次调用编译时间长（~10-30秒）
- 张量转换开销：torch::Tensor -> aclTensor转换
- 内存管理：workspace申请和释放

**缓解措施：**
- 编译缓存避免重复编译
- 预编译模式（可选）
- 零拷贝优化（尽可能）

---

## 九、总结与展望

本设计方案参考ops-transformer PR #915的成功经验，为ops-nn仓库设计了一套完整的torch接口框架。核心特性：

1. **JIT编译**：无需预编译，动态加载
2. **PyTorch Dispatcher集成**：原生接口体验
3. **Meta函数支持**：完善的形状推导
4. **模块化设计**：易扩展，低耦合
5. **测试完备**：功能、性能、Autograd全覆盖

未来展望：
- 支持更多算子接入（100+）
- 完善反向算子支持
- 集成更多框架（如vLLM、DeepSpeed）
- 性能持续优化
- 社区生态建设

---

**文档版本：v1.0**  
**创建日期：2026-06-01**  
**作者：基于ops-transformer PR #915分析**  
**审核状态：待审核**