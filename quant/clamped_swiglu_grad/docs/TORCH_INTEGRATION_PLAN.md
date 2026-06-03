# ClampedSwigluGrad Torch/TorchAir/Torch Compile 集成方案

> 已根据决策结论确定方案：手写 C++ 适配（方案B）， all_version， exposed: all_version

> 本文档列出将 `clamped_swiglu_grad` 算子对接到 PyTorch（Eager/aclgraph/GE图）所需的全部步骤和具体配置内容。
> 每一步标注了参考算子和对应仓库路径，开发时可直接对照参考。

---

## 整体链路

```
用户调用 torch_npu.npu_clamped_swiglu_grad(grad_output, x, ...)
  ↓ [Eager模式] op-plugin → 手写C++适配 → 调用aclnn两段式接口
  ↓ [aclgraph模式] torch.compile(backend="npugraph_ex") → Meta推导 + aclgraph捕获
  ↓ [GE图模式]   torch.compile(backend=torchair) → Converter → GE IR ClampedSwigluGrad
```

涉及 **3 个仓库**：

| 仓库 | 变更量 | 路径 |
|------|-------|------|
| ops-nn | 0（已完备） | `/mnt/workspace/gitCode/cann/ops-nn/quant/clamped_swiglu_grad/` |
| op-plugin | 5个文件 | `/mnt/workspace/gitCode/cann/op-plugin/` |
| torchair | 1个文件 | `/mnt/workspace/gitCode/cann/torchair/` |

---

## torchair AscendIR 机制说明

torchair 对自定义算子的 AscendIR 处理**无需额外配置**，原因如下：

### 1. IR 定义来源：GE 引擎自动识别

torchair 的 `ge.custom_op("ClampedSwigluGrad", ...)` 在运行时调用 `_torchair.get_registered_ir_def("ClampedSwigluGrad")`，从 GE 引擎查询 IR 定义。`ClampedSwigluGrad` 通过 ops-nn 的 `REG_OP` 注册到 CANN GE 引擎，安装 ops-nn 算子包后 GE 引擎自动可识别。**无需在 torchair 侧额外注册 IR 定义**。

### 2. auto_generated_ge_raw_ops.py 不包含自定义算子

torchair 的 `auto_generated_ge_raw_ops.py` 只包含 CANN 内建算子的 Python wrapper（如 `ClippedSwiglu` 在 `experiment_ops.h` 中是 CANN 内建的）。`ClampedSwigluGrad` 来自 ops-nn（非 CANN 内建），不在 auto_generated 里，**所以必须用 `ge.custom_op` 而不能用 `ge.ClampedSwigluGrad(...)` 直接调用**。

### 3. codegen/custom_op/custom_reg_op.h（可选，不需要配置）

如果想让 `ClampedSwigluGrad` 也出现在 auto-generated raw ops 中（可用 `ge.ClampedSwigluGrad(...)` 直接调用），需要将 proto.h 内容加入 `codegen/custom_op/custom_reg_op.h` 并重新 codegen。但这对我们的场景**不是必需的**，因为 converter 用 `ge.custom_op` 就够了。

### 4. 前提条件

ops-nn 算子包必须已安装到 CANN 环境中，否则 GE 引擎无法找到 `ClampedSwigluGrad` 的 IR 定义，converter 会报 `GE_IR_NOT_REGISTERED` 错误。

---

## 已有基础（ops-nn，无需变更）

| 已有组件 | 文件 | 说明 |
|---------|------|------|
| GE IR REG_OP | `op_graph/clamped_swiglu_grad_proto.h` | 2必选输入 + 3可选输入 + 1必选输出 + 1可选输出 + 1属性 |
| aclnn 接口 | `op_api/aclnn_clamped_swiglu_grad.h` | 两段式接口，支持可选参数空指针 |
| l0op 封装 | `op_api/clamped_swiglu_grad.h` | `l0op::ClampedSwigluGrad(...)` |
| Kernel | `op_kernel/` | RegBase SIMD + SIMT 双路径 |
| Tiling | `op_host/arch35/clamped_swiglu_grad_tiling.cpp` | SIMT/SIMD dispatch + chunk模式 |

---

## 决策记录

| 决策项 | 结论 | 原因 |
|-------|------|------|
| gen_opapi vs 手写 | **手写 C++ 适配（方案B）** | gen_opapi 不支持可选输出 `(Tensor, Tensor?)`——codegen 会总是分配 grad_weight，即使 weight=None；且无法处理 `aclScalar*` 参数 |
| aclScalar\* 传递 | **需验证，优先手写两段式调用** | `EXEC_NPU_CMD` 未必能将 `double` → `aclScalar*`，手写两段式更可控 |
| op_api 版本 | **all_version** | 与最新算子惯例一致（npu_swiglu_backward 也用 all_version） |
| 是否 exposed | **exposed: all_version** | 用户需要直接调用 `torch_npu.npu_clamped_swiglu_grad()` |

---

## Step 1: op-plugin YAML 注册

**目标文件**：`op-plugin/op_plugin/config/op_plugin_functions.yaml`

**添加位置**：在 `npu_clipped_swiglu` 条目之后（约第6577行）

**参考**：`npu_swiglu_quant`（第6566行，双输出+无可选输出+无gen_opapi）

**需要添加的内容**：

```yaml
  - func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
    op_api: all_version
    exposed: all_version
```

**说明**：不使用 `gen_opapi`（原因见决策记录），C++ 适配代码手写（Step 2）。

---

## Step 2: op-plugin C++ Eager 适配

**目标文件**：`op-plugin/op_plugin/ops/opapi/ClampedSwigluGradKernelNpuOpApi.cpp`（新建）

**参考算子**：
- 双输出反向：`RmsNormBackwardKernelOpApi.cpp`（`/mnt/workspace/gitCode/cann/op-plugin/op_plugin/ops/opapi/RmsNormBackwardKernelOpApi.cpp`）
- 双输出+可选输入+手写两段式：`SwigluquantKernelNpuOpApi.cpp`（`/mnt/workspace/gitCode/cann/op-plugin/op_plugin/ops/opapi/SwigluquantKernelNpuOpApi.cpp`）

**需要添加的内容**：

```cpp
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

std::tuple<at::Tensor, c10::optional<at::Tensor>> npu_clamped_swiglu_grad(
    const at::Tensor& grad_output,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& y_origin,
    const c10::optional<at::Tensor>& group_index,
    double clamp_limit)
{
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0,
                "x last dim must be even", OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(clamp_limit >= 0.0,
                "clamp_limit must be >= 0.0", OPS_ERROR(ErrCode::PARAM));

    at::Tensor grad_x = npu_preparation::apply_tensor_without_format(
        x.sizes(), grad_output.options());

    const at::Tensor& weight_val = c10::value_or_else(weight, [] { return at::Tensor(); });
    const at::Tensor& y_origin_val = c10::value_or_else(y_origin, [] { return at::Tensor(); });
    const at::Tensor& group_index_val = c10::value_or_else(group_index, [] { return at::Tensor(); });

    c10::optional<at::Tensor> grad_weight_opt = c10::optional<at::Tensor>();

    if (weight.has_value() && weight_val.defined()) {
        at::Tensor grad_weight = npu_preparation::apply_tensor_without_format(
            weight_val.sizes(), grad_output.options().dtype(at::kFloat));
        grad_weight_opt = grad_weight;
        EXEC_NPU_CMD(aclnnClampedSwigluGrad,
                     grad_output, x, weight_val, y_origin_val,
                     group_index_val, clamp_limit,
                     grad_x, grad_weight);
    } else {
        at::Tensor empty_grad_weight;
        EXEC_NPU_CMD(aclnnClampedSwigluGrad,
                     grad_output, x, weight_val, y_origin_val,
                     group_index_val, clamp_limit,
                     grad_x, empty_grad_weight);
    }

    return std::tuple<at::Tensor, c10::optional<at::Tensor>>(grad_x, grad_weight_opt);
}

}  // namespace op_api
```

**⚠️ 陷阱**：
- `EXEC_NPU_CMD` 对 `aclScalar*` 参数的传递需实测验证——如不能正确将 `double` → `aclScalar*`，需改为手写两段式调用（`aclnnClampedSwigluGradGetWorkspaceSize` + `aclnnClampedSwigluGrad`）
- 可选 Tensor 通过 `c10::value_or_else(opt, [] { return at::Tensor(); })` 转空 Tensor，aclnn 接口期望 nullptr
- `clamp_limit` 参数类型为 `double`（YAML 中声明为 `float`），C++ 侧用 `double` 是 op-plugin 的惯例（YAML float → C++ double）

---

## Step 3: op-plugin Infershape 辅助函数

**目标文件**：
- `op-plugin/op_plugin/utils/KernelNpuOutputSize.h`（添加声明）
- `op-plugin/op_plugin/utils/KernelNpuOutputSize.cpp`（添加实现）

**参考**：`swiglu_backward_infershape`（`KernelNpuOutputSize.cpp` 第1262行）

**KernelNpuOutputSize.h 需要添加的声明**（约第254行附近）：

```cpp
OP_PLUGIN_HIDDEN std::vector<c10::SmallVector<int64_t, SIZE>> clamped_swiglu_grad_npu_output_size(
    const at::Tensor &x, const at::Tensor &weight);
```

**KernelNpuOutputSize.cpp 需要添加的实现**：

```cpp
std::vector<c10::SmallVector<int64_t, SIZE>> clamped_swiglu_grad_npu_output_size(
    const at::Tensor &x, const at::Tensor &weight)
{
    auto grad_x_shape = array_to_small_vector(x.sizes());
    auto grad_weight_shape = array_to_small_vector(weight.sizes());
    std::vector<c10::SmallVector<int64_t, SIZE>> output_size;
    output_size.push_back(grad_x_shape);
    output_size.push_back(grad_weight_shape);
    return output_size;
}
```

---

## Step 4: op-plugin Meta 推导函数

**目标文件**：`op-plugin/op_plugin/python/meta/_meta_registrations.py`

**添加位置**：在 `npu_clipped_swiglu` meta 函数之后（约第2786行）

**参考算子**：
- 单输出可选输入：`npu_clipped_swiglu_meta`（第2779行）
- 双输出返回 tuple：`npu_rms_norm_backward_meta`（第1325行）

**需要添加的内容**：

```python
@impl(m, "npu_clamped_swiglu_grad")
def npu_clamped_swiglu_grad_meta(grad_output, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=0.0):
    grad_x = torch.empty(x.size(), dtype=grad_output.dtype, device=grad_output.device)
    if weight is not None:
        grad_weight = torch.empty(weight.size(), dtype=torch.float32, device=grad_output.device)
        return (grad_x, grad_weight)
    return (grad_x, None)
```

**⚠️ 注意**：
- 参数顺序和默认值必须与 YAML Schema 完全一致（包括 `*` 之后的 kwarg 顺序）
- 双输出 `(Tensor, Tensor?)` 对应 Meta 返回 `(grad_x, None)` 或 `(grad_x, grad_weight)`
- Meta 函数必须在 torch.compile 执行前完成注册

---

## Step 5: torchair GE Converter 注册

**目标文件**：`torchair/python/torchair/_ge_concrete_graph/ge_converter/custom/npu_clamped_swiglu_grad.py`（新建）

**参考算子**：
- `ge.custom_op` 双输出+可选输入+名称不匹配：`npu_chunk_gated_delta_rule.py`（`/mnt/workspace/gitCode/cann/torchair/python/torchair/_ge_concrete_graph/ge_converter/custom/npu_chunk_gated_delta_rule.py`）
- 直接 ge 调用+双输出：`npu_rms_norm_backward.py`（同目录下）

**⚠️ 关键**：PyTorch 算子 `npu_clamped_swiglu_grad` → PascalCase 是 `NpuClampedSwigluGrad`，但 GE IR 名是 `ClampedSwigluGrad`（无 Npu 前缀），名称不匹配，**必须使用 `ge.custom_op`**。

**需要添加的内容**：

```python
from typing import List, Optional

import torch
import torchair

from torchair._ge_concrete_graph.fx2ge_converter import declare_supported, register_fx_node_ge_converter
from torchair.ge._ge_graph import Tensor, TensorSpec
from torchair.ge import attr


@declare_supported([
])
@register_fx_node_ge_converter(torch.ops.npu.npu_clamped_swiglu_grad.default)
def conveter_npu_clamped_swiglu_grad_default(
        grad_output: Tensor,
        x: Tensor,
        *,
        weight: Tensor = None,
        y_origin: Tensor = None,
        group_index: Tensor = None,
        clamp_limit: float = 0.0,
        meta_outputs: List[TensorSpec] = None):
    """
    NB: npu::npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None,
    Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)

    GE IR ClampedSwigluGrad:
      INPUT:  grad_output(required), x(required), weight(optional),
              y_origin(optional), group_index(optional)
      OUTPUT: grad_x(required), grad_weight(optional)
      ATTR:   clamp_limit(Float, default=0)
    """
    return torchair.ge.custom_op(
        "ClampedSwigluGrad",
        inputs={
            "grad_output": grad_output,
            "x": x,
            "weight": weight,
            "y_origin": y_origin,
            "group_index": group_index,
        },
        attrs={
            "clamp_limit": attr.Float(clamp_limit),
        },
        outputs=["grad_x", "grad_weight"]
    )
```

**⚠️ 注意**：
- 文件创建后自动被 `__init__.py` 的 `pkgutil.iter_modules` 扫描导入，无需手动注册
- `meta_outputs: List[TensorSpec]` 用于双输出算子
- 可选输入值为 `None` 时，`ge.custom_op` 自动处理为不传入
- 函数名惯例是 `conveter_`（torchair 的拼写惯例，不是 `converter_`）
- GE IR 输入输出名称必须与 proto.h 中的名称完全一致

**GE IR 名称映射（proto.h → converter）**：

| proto.h 名称 | 类型 | converter key |
|-------------|------|-------------|
| `grad_output` | INPUT（必选） | `"grad_output"` |
| `x` | INPUT（必选） | `"x"` |
| `weight` | OPTIONAL_INPUT | `"weight"` |
| `y_origin` | OPTIONAL_INPUT | `"y_origin"` |
| `group_index` | OPTIONAL_INPUT | `"group_index"` |
| `grad_x` | OUTPUT（必选） | `"grad_x"` |
| `grad_weight` | OPTIONAL_OUTPUT | `"grad_weight"` |
| `clamp_limit` | ATTR(Float, default=0) | `"clamp_limit"` → `attr.Float(clamp_limit)` |

---

## Step 6: 编译与安装

### 6.1 编译 op-plugin + torch_npu

```bash
cd /mnt/workspace/gitCode/cann/op-plugin
bash ci/build.sh --python=3.10
pip install dist/torch_npu-*.whl
```

### 6.2 安装 torchair

```bash
cd /mnt/workspace/gitCode/cann/torchair
pip install -e .
```

### 6.3 编译 ops-nn（如需更新算子包）

```bash
cd /mnt/workspace/gitCode/cann/ops-nn
bash build.sh --pkg --soc=ascend910b
```

---

## Step 7: 验证

### 7.1 Eager 模式验证

```python
import torch, torch_npu

grad_output = torch.randn(8, 256, dtype=torch.bfloat16).npu()
x = torch.randn(8, 512, dtype=torch.bfloat16).npu()

grad_x, grad_weight = torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=7.0)
print(f"grad_x: {grad_x.shape}, grad_weight: {grad_weight}")  # grad_weight 应为 None

weight = torch.randn(8, 1, dtype=torch.float32).npu()
y_origin = torch.randn(8, 256, dtype=torch.bfloat16).npu()
grad_x, grad_weight = torch.ops.npu.npu_clamped_swiglu_grad(
    grad_output, x, weight=weight, y_origin=y_origin, clamp_limit=7.0)
print(f"grad_x: {grad_x.shape}, grad_weight: {grad_weight.shape}")
```

### 7.2 Meta 推导验证

```python
with torch.device("meta"):
    grad_output = torch.randn(8, 256, dtype=torch.bfloat16)
    x = torch.randn(8, 512, dtype=torch.bfloat16)
    result = torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=7.0)
    print(f"grad_x: shape={result[0].shape}, dtype={result[0].dtype}")
    print(f"grad_weight: {result[1]}")  # 应为 None
```

### 7.3 aclgraph 模式验证（npugraph_ex）

```python
import torch, torch_npu

@torch.compile(backend="npugraph_ex")
def fn(grad_output, x, clamp_limit):
    return torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=clamp_limit)

grad_output = torch.randn(8, 256, dtype=torch.bfloat16).npu()
x = torch.randn(8, 512, dtype=torch.bfloat16).npu()
result = fn(grad_output, x, 7.0)
torch.npu.synchronize()
print("npugraph_ex ok")
```

### 7.4 GE 图模式验证（max-autotune）

```python
import torch, torch_npu, torchair

config = torchair.CompilerConfig()
config.mode = "max-autotune"

@torch.compile(backend=torchair.get_npu_backend(compiler_config=config))
def fn(grad_output, x, clamp_limit):
    return torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=clamp_limit)

grad_output = torch.randn(8, 256, dtype=torch.bfloat16).npu()
x = torch.randn(8, 512, dtype=torch.bfloat16).npu()
result = fn(grad_output, x, 7.0)
torch.npu.synchronize()
print("max-autotune ok")
```

---

## Step 8: op-plugin 测试代码

**目标文件**：`op-plugin/test/test_custom_ops/test_npu_clamped_swiglu_grad.py`（新建）

**参考**：`test/test_custom_ops/` 目录下已有的测试文件

**需要添加的内容**：

```python
import unittest
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices

class TestClampedSwigluGrad(TestCase):

    @SupportedDevices(['Ascend910B'])
    def test_basic(self):
        T, H = 8, 256
        grad_output = torch.randn(T, H, dtype=torch.float32)
        x = torch.randn(T, 2 * H, dtype=torch.float32)
        grad_x, grad_weight = torch_npu.npu_clamped_swiglu_grad(
            grad_output.npu(), x.npu(), clamp_limit=7.0)
        self.assertEqual(grad_x.shape, x.shape)
        self.assertIsNone(grad_weight)

    @SupportedDevices(['Ascend910B'])
    def test_with_weight(self):
        T, H = 8, 256
        grad_output = torch.randn(T, H, dtype=torch.bfloat16)
        x = torch.randn(T, 2 * H, dtype=torch.bfloat16)
        weight = torch.randn(T, 1, dtype=torch.float32)
        y_origin = torch.randn(T, H, dtype=torch.bfloat16)
        grad_x, grad_weight = torch_npu.npu_clamped_swiglu_grad(
            grad_output.npu(), x.npu(), weight=weight.npu(), y_origin=y_origin.npu(), clamp_limit=7.0)
        self.assertEqual(grad_x.shape, x.shape)
        self.assertEqual(grad_weight.shape, weight.shape)

if __name__ == "__main__":
    run_tests()
```

---

## Step 9: op-plugin API 文档

**目标文件**：`op-plugin/docs/context/torch_npu-npu_clamped_swiglu_grad.md`（新建）

**参考**：`docs/context/torch_npu-npu_swiglu_quant.md`

**需要添加的内容**（核心框架）：

```markdown
# torch\_npu.npu\_clamped\_swiglu\_grad

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 功能说明

- API功能：计算 ClampedSwiglu 的反向梯度。从上游梯度 `grad_output` 和前向输入 `x` 重算 clamp mask 与 sigmoid，输出 `grad_x` 和可选 `grad_weight`。

## 函数原型

```
torch_npu.npu_clamped_swiglu_grad(grad_output, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=0.0) -> (Tensor, Tensor?)
```

## 参数说明

- **grad_output** (`Tensor`)：必选，上游梯度，shape (T, H)，dtype BF16/FP16/FP32
- **x** (`Tensor`)：必选，前向输入，shape (T, 2H)，dtype 同 grad_output
- **\***：标记之后为可选参数
- **weight** (`Tensor`)：可选，MoE top-k 路由权重，shape (T, 1)，dtype FP32
- **y_origin** (`Tensor`)：可选，前向输出 y，shape (T, H)，dtype 同 grad_output
- **group_index** (`Tensor`)：可选，各分组 token 数，shape (G,)，dtype INT64
- **clamp_limit** (`float`)：可选，截断门限值，默认 0.0 表示不 clamp

## 返回值说明

- **grad_x** (`Tensor`)：shape (T, 2H)，dtype 同 grad_output
- **grad_weight** (`Tensor?`)：仅当 weight 非空时返回，shape (T, 1)，dtype FP32；否则返回 None

## 约束与限制

- x 最后一维必须为偶数
- clamp_limit >= 0.0
- weight 非空时 y_origin 也应非空（grad_weight 需要 y_origin）
```

---

## Step 10: 需求说明书 AtenIR 章节

需求说明书中有 3 处 AtenIR 相关章节当前为 `//todo`，需要补充：

**目标文件**：`ops-nn/quant/clamped_swiglu_grad/docs/ClampedSwigluGrad需求分析与设计说明书.md`

### 10.1 §1.5.6.1 AtenIR参考

**替换** `//todo`：

```yaml
- func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

**说明**：AtenIR 即 PyTorch 算子 Schema 定义，与 Step 1 的 YAML `func:` 条目一致。格式遵循 `torch.library.define` 规范。

### 10.2 §1.5.7 Torch NPU API 与 AtenIR定义

**替换** `//todo`：

```python
torch_npu.npu_clamped_swiglu_grad(grad_output, x, *, weight=None, y_origin=None, group_index=None, clamp_limit=0.0) -> (Tensor, Tensor?)
```

**参数映射说明**：
- `grad_output`: 必选，上游梯度
- `x`: 必选，前向输入
- `*`: 之后为可选参数（关键字传参）
- `weight`: 可选，MoE top-k 路由权重
- `y_origin`: 可选，前向输出 y
- `group_index`: 可选，各分组 token 数
- `clamp_limit`: 可选，截断门限值，默认 0.0 表示不 clamp

**返回值**：
- `grad_x` (Tensor): shape 同 x，dtype 同 grad_output
- `grad_weight` (Tensor?): 仅 weight 非空时返回，shape 同 weight，dtype FP32；否则 None

**Eager 调用方式**：
```python
import torch_npu

# 无可选参数
grad_x, grad_weight = torch_npu.npu_clamped_swiglu_grad(grad_output.npu(), x.npu(), clamp_limit=7.0)

# 有可选参数
grad_x, grad_weight = torch_npu.npu_clamped_swiglu_grad(
    grad_output.npu(), x.npu(), weight=weight.npu(), y_origin=y_origin.npu(), clamp_limit=7.0)
```

**图模式调用方式**：
```python
# aclgraph 模式
@torch.compile(backend="npugraph_ex")
def fn(grad_output, x, clamp_limit):
    return torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=clamp_limit)

# GE 图模式
@torch.compile(backend=torchair.get_npu_backend(compiler_config=config))
def fn(grad_output, x, clamp_limit):
    return torch.ops.npu.npu_clamped_swiglu_grad(grad_output, x, clamp_limit=clamp_limit)
```

### 10.3 §2.3 Torch NPU API 与 AtenIR设计

**替换** `//todo`：

**AtenIR Schema**：

```yaml
- func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
    op_api: all_version
    exposed: all_version
```

**AtenIR 参数描述**：

| 类型 | 名称 | 描述 | GPU支持的数据类型 | CPU支持的数据类型 |
|:---|:---|:---|:---|:---|
| 输入 | grad_output | 上游梯度张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | x | 前向传播输入张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | weight | MoE top-k 路由权重（可选） | FLOAT | FLOAT |
| 输入 | y_origin | 前向激活输出（可选） | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | group_index | 分组索引（可选） | INT64 | INT64 |
| 属性 | clamp_limit | 截断门限值，默认0.0 | float | float |
| 输出 | grad_x | 输入梯度张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输出 | grad_weight | 权重梯度张量（可选） | FLOAT | FLOAT |

**AtenIR 与 GE IR 映射关系**：

| AtenIR 参数 | GE IR 对应 | 说明 |
|------------|-----------|------|
| grad_output | INPUT grad_output | 必选，直接映射 |
| x | INPUT x | 必选，直接映射 |
| weight | OPTIONAL_INPUT weight | 可选，None → 不传入 |
| y_origin | OPTIONAL_INPUT y_origin | 可选，None → 不传入 |
| group_index | OPTIONAL_INPUT group_index | 可选，None → 不传入 |
| clamp_limit | ATTR clamp_limit(Float, default=0) | 属性，通过 `attr.Float()` 传递 |
| 返回值[0] grad_x | OUTPUT grad_x | 必选输出 |
| 返回值[1] grad_weight | OPTIONAL_OUTPUT grad_weight | 可选输出，仅 weight 非空时有值 |

**AtenIR 与 aclnn 接口映射关系**：

| AtenIR 参数 | aclnn 参数 | 说明 |
|------------|-----------|------|
| grad_output | gradOutput (aclTensor*) | 必选 |
| x | x (aclTensor*) | 必选 |
| weight | weightOptional (aclTensor*) | 可选，None → nullptr |
| y_origin | yOriginOptional (aclTensor*) | 可选，None → nullptr |
| group_index | groupIndexOptional (aclTensor*) | 可选，None → nullptr |
| clamp_limit | clampLimitOptional (aclScalar*) | 可选属性，0.0 → nullptr 或 aclScalar(float) |
| grad_x | gradXOut (aclTensor*) | 必选输出，需预先分配 |
| grad_weight | gradWeightOutOptional (aclTensor*) | 可选输出，weight 非空时必传非 nullptr |

**op-plugin 实现要点**：

1. **YAML 注册**（Step 1）：定义 AtenIR Schema，声明返回 `(Tensor, Tensor?)`
2. **C++ Eager 适配**（Step 2）：手写 `npu_clamped_swiglu_grad()` 函数，处理可选输出分支
3. **Meta 推导**（Step 4）：`@impl(m, "npu_clamped_swiglu_grad")` 注册 shape/dtype 推导
4. **torchair Converter**（Step 5）：`@register_fx_node_ge_converter` 将 AtenIR 映射到 GE IR
5. **关键映射**：AtenIR 名称 `npu_clamped_swiglu_grad` → GE IR 名称 `ClampedSwigluGrad`（需 `ge.custom_op` 显式指定，不能自动映射）

### 10.4 §2.2.1 插件设计（补充 torch 插件说明）

**当前内容**：`支持torch相关插件，暂不提供 ONNX/TensorFlow 插件。`

**替换为**：

```markdown
支持 torch 相关插件，暂不提供 ONNX/TensorFlow 插件。

**torch 插件组成**：

| 插件 | 仓库 | 文件 | 说明 |
|------|------|------|------|
| Eager 适配 | op-plugin | `op_plugin/ops/opapi/ClampedSwigluGradKernelNpuOpApi.cpp` | 手写 C++ Eager 调用 → aclnn |
| YAML Schema | op-plugin | `op_plugin/config/op_plugin_functions.yaml` | `npu_clamped_swiglu_grad` 条目 |
| Meta 推导 | op-plugin | `op_plugin/python/meta/_meta_registrations.py` | shape/dtype 推导，torch.compile 必需 |
| GE Converter | torchair | `ge_converter/custom/npu_clamped_swiglu_grad.py` | fx node → GE IR 映射 |
```

---

## Step 11: 设计文档.md 补充 torch 接口章节

**目标文件**：`ops-nn/quant/clamped_swiglu_grad/docs/设计文档.md`

**需要补充的内容**：

### 11.1 §6 图模式IR定义 末尾追加 AtenIR↔GE IR 映射

在 §6.8 与 ACLNN 形参的完整映射表之后，追加：

```markdown
### 6.9 AtenIR 与 GE IR 映射

算子通过 op-plugin 注册为 PyTorch 自定义算子 `torch.ops.npu.npu_clamped_swiglu_grad`，AtenIR Schema：

```
npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

**AtenIR → GE IR 名称映射**：

| AtenIR 名称 | GE IR 名称 | 说明 |
|------------|-----------|------|
| `npu_clamped_swiglu_grad` | `ClampedSwigluGrad` | 名称不匹配（AtenIR PascalCase 为 `NpuClampedSwigluGrad`），需在 torchair Converter 中用 `ge.custom_op` 显式指定 GE IR 名 |

**AtenIR → GE IR 参数映射**：

| AtenIR 参数 | GE IR 对应 | 映射说明 |
|------------|-----------|---------|
| grad_output | INPUT grad_output | 直接映射 |
| x | INPUT x | 直接映射 |
| weight=None | OPTIONAL_INPUT weight | None → 不连接输入边 |
| y_origin=None | OPTIONAL_INPUT y_origin | None → 不连接输入边 |
| group_index=None | OPTIONAL_INPUT group_index | None → 不连接输入边 |
| clamp_limit=0.0 | ATTR clamp_limit(Float, default=0) | `attr.Float(clamp_limit)` 传递 |

**AtenIR → GE IR 输出映射**：

| AtenIR 返回值 | GE IR 对应 | 映射说明 |
|-------------|-----------|---------|
| 返回值[0] grad_x | OUTPUT grad_x | 必选输出，直接映射 |
| 返回值[1] grad_weight | OPTIONAL_OUTPUT grad_weight | None → 不连接输出边；仅 weight 非空时有值 |
```

---

## Step 12: aclnn 文档补充 AtenIR 章节

**目标文件**：`ops-nn/quant/clamped_swiglu_grad/docs/aclnnClampedSwigluGrad.md`

**参考格式**：`docs/aclnnSwigluGroupQuantGrad.md` 第698-722行（`§2. Pytorch AtenIR` + `§3. AtenIR参数描述`）

**添加位置**：在 `## 调用示例` 之前（约第464行之前）

**需要添加的内容**：

```markdown
## 参考

### 1. Pytorch AtenIR

```yaml
- func: npu_clamped_swiglu_grad(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

**参数映射说明**：
- `clamp_limit`: 默认0.0，Clamp阈值
- `weight`: 可选，MoE权重张量
- `y_origin`: 可选，SwiGLU原始激活值
- `group_index`: 可选，GroupIndex张量

### 2. AtenIR参数描述

| 类型 | 名称 | 描述 | GPU支持的数据类型 | CPU支持的数据类型 |
| :--- | :--- | :--- | :--- | :--- |
| 输入 | grad_output | 上游梯度张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | x | 前向传播输入张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | weight | MoE权重张量（可选） | FLOAT | FLOAT |
| 输入 | y_origin | SwiGLU原始激活值（可选） | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | group_index | GroupIndex张量（可选） | INT64 | INT64 |
| 属性 | clamp_limit | Clamp阈值 | float | float |
| 输出 | grad_x | 输入梯度张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输出 | grad_weight | 权重梯度张量（可选） | FLOAT | FLOAT |

### 3. AtenIR 与 aclnn 接口映射

| AtenIR 参数 | aclnn 参数 | 说明 |
| :--- | :--- | :--- |
| grad_output | gradOutput (aclTensor*) | 必选 |
| x | x (aclTensor*) | 必选 |
| weight | weightOptional (aclTensor*) | 可选，None → nullptr |
| y_origin | yOriginOptional (aclTensor*) | 可选，None → nullptr |
| group_index | groupIndexOptional (aclTensor*) | 可选，None → nullptr |
| clamp_limit | clampLimitOptional (aclScalar*) | 可选属性，0.0 → nullptr 或 aclScalar(float) |
| 返回值[0] grad_x | gradXOut (aclTensor*) | 必选输出，需预先分配 |
| 返回值[1] grad_weight | gradWeightOutOptional (aclTensor*) | 可选输出，weight 非空时必传非 nullptr |
```

---

## 变更清单汇总

| # | 仓库 | 文件 | 操作 | 说明 |
|---|------|------|------|------|
| 1 | op-plugin | `op_plugin/config/op_plugin_functions.yaml` | 修改 | YAML 注册（Step 1） |
| 2 | op-plugin | `op_plugin/ops/opapi/ClampedSwigluGradKernelNpuOpApi.cpp` | 新建 | C++ Eager 适配（Step 2） |
| 3 | op-plugin | `op_plugin/utils/KernelNpuOutputSize.h` | 修改 | 声明 infershape（Step 3） |
| 4 | op-plugin | `op_plugin/utils/KernelNpuOutputSize.cpp` | 修改 | 实现 infershape（Step 3） |
| 5 | op-plugin | `op_plugin/python/meta/_meta_registrations.py` | 修改 | Meta 推导函数（Step 4） |
| 6 | torchair | `python/torchair/_ge_concrete_graph/ge_converter/custom/npu_clamped_swiglu_grad.py` | 新建 | GE Converter（Step 5） |
| 7 | op-plugin | `test/test_custom_ops/test_npu_clamped_swiglu_grad.py` | 新建 | 测试代码（Step 8） |
| 8 | op-plugin | `docs/context/torch_npu-npu_clamped_swiglu_grad.md` | 新建 | API 文档（Step 9） |
| 9 | ops-nn | `docs/ClampedSwigluGrad需求分析与设计说明书.md` | 修改 | AtenIR 章节 §1.5.6.1/§1.5.7/§2.3 + §2.2.1 插件设计（Step 10） |
| 10 | ops-nn | `docs/设计文档.md` | 修改 | 补充 AtenIR↔GE IR 映射 + torch 接口章节（Step 11） |
| 11 | ops-nn | `docs/aclnnClampedSwigluGrad.md` | 修改 | 补充 Pytorch AtenIR + AtenIR 参数描述章节（Step 12） |
| - | ops-nn | — | 无变更（代码） | Kernel/Tiling/aclnn/REG_OP 已完备 |

---

## 关键注意事项

| # | 问题 | 说明 |
|---|------|------|
| 1 | **gen_opapi 不适用** | 不支持可选输出 `(Tensor, Tensor?)` 和 `aclScalar*` 参数，已决策手写 |
| 2 | **aclScalar\* 传递** | `clampLimitOptional` 是 `aclScalar*` 类型，需实测 `EXEC_NPU_CMD` 是否能正确传递；如不能则改为手写两段式接口调用 |
| 3 | **空 Tensor → nullptr** | `c10::value_or_else(opt, [] { return at::Tensor(); })` 产生空 Tensor，aclnn 期望 nullptr |
| 4 | **GE IR 名称不匹配** | `npu_clamped_swiglu_grad` PascalCase ≠ `ClampedSwigluGrad`，必须用 `ge.custom_op` |
| 5 | **Converter 可选输入 None** | `ge.custom_op` inputs dict 中值为 None 自动处理为不传入 |
| 6 | **Meta 参数顺序** | 必须与 YAML Schema 完全一致 |
| 7 | **torch.compile 前注册 Meta** | Meta 推导必须在 compile 前完成注册 |
| 8 | **开发顺序** | Eager → Meta → aclgraph → GE图，逐步验证 |