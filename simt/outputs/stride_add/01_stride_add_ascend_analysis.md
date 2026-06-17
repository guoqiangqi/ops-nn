# stride_add Ascend 实现解析

## 现有适配框架

- **PyTorch 适配**：有，通过 op-plugin 的 `torch.npu_stride_add` 接口（aclops 路径，旧式适配）
- **TensorFlow 适配**：无（在 canndev 中未找到 tf_plugin 文件）
- **ONNX 适配**：无

## 算子原型位置

| 仓库     | 路径                                                             | REG_OP                                                                                              |
|----------|------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| canndev  | `ops/built-in/op_proto/inc/elewise_calculation_ops.h` (约第3926行) | `REG_OP(StrideAdd)` `.INPUT(x1, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))` `.INPUT(x2, ...)` `.OUTPUT(y, ...)` `.REQUIRED_ATTR(x1_c1_offset, Int)` `.REQUIRED_ATTR(x2_c1_offset, Int)` `.REQUIRED_ATTR(c1_len, Int)` |

> Ascend 原始注册名 `StrideAdd`，与规范化算子名 `stride_add` 转换的 PascalCase 一致，无差异。

## 调用链总览

```mermaid
graph TD
    L1["L1: pytorch dispatch<br/>torch_npu/csrc/aten/npu_native_functions.yaml"]
    L2["L2: op-plugin aclops<br/>op_plugin/ops/aclops/StrideAddKernelNpu.cpp"]
    L3["L3: canndev op_proto (REG_OP)<br/>ops/built-in/op_proto/inc/elewise_calculation_ops.h"]
    L4["L4: canndev tbe kernel (静态版)<br/>ops/built-in/tbe/impl/stride_add.py"]
    L4_1["L4.1: canndev tbe kernel (动态版)<br/>ops/built-in/tbe/impl/dynamic/stride_add.py"]
    L5["L5: canndev op_tiling<br/>ops/built-in/op_tiling/runtime/stride_add.cc"]
    L6["L6: canndev op_proto InferShape<br/>ops/built-in/op_proto/runtime/stride_add.cc"]
    L1 --> L2 --> L3 --> L4
    L3 --> L5
    L3 --> L6
    L4 --> L4_1
```

StrideAdd 是昇腾特有的内部算子，用于 NC1HWC0/5HD 格式的局部逐元素加法。在特定 torch_npu/op-plugin 版本和条件满足时（非连续 5D 张量 + 5d_match + same_size），`torch.add` 的 NPU 路径可能走 StrideAdd 优化。调用链从 PyTorch dispatch → op-plugin aclops 适配 → canndev REG_OP 原型 → TBE/TIK kernel 实现。**无 aclnn 接口**（使用旧式 aclops 适配路径）。

## PyTorch 适配链路

### L1：PyTorch dispatch 入口

在 op-plugin 的 `op_plugin_functions.yaml` 中注册了 `torch.npu_stride_add` 接口：

```yaml
- func: npu_stride_add(Tensor self, Tensor other, Scalar offset1, Scalar offset2, Scalar c1_len) -> Tensor
```

该接口是 Ascend 扩展算子，不在标准 PyTorch native_functions.yaml 中。由 `torch.npu_stride_add` 直接调用，而非通过标准 `torch.add` dispatch。

### L2：op-plugin aclops 适配

文件：`op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp`

```cpp
// Copyright (c) 2023 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You can obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/utils/OpAdapter.h"

namespace acl_op {
using npu_preparation = at_npu::native::OpPreparation;

namespace {
at::Tensor& stride_add_out_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    const at::Tensor& other,
    c10::Scalar offset1,
    c10::Scalar offset2,
    c10::Scalar c1_len)
{
    at_npu::native::OpCommand cmd;
    cmd.Name("StrideAdd")
        .Input(self, "x1")
        .Input(other, "x2")
        .Output(result, "y")
        .Attr("x1_c1_offset", static_cast<int64_t>(offset1.toInt()))
        .Attr("x2_c1_offset", static_cast<int64_t>(offset2.toInt()))
        .Attr("c1_len", static_cast<int64_t>(c1_len.toInt()))
        .Run();
    return result;
}
} // namespace

at::Tensor npu_stride_add(
    const at::Tensor& self,
    const at::Tensor& other,
    const c10::Scalar& offset1,
    const c10::Scalar& offset2,
    const c10::Scalar& c1_len)
{
    auto output_size = op_infer::infersize_stride_add(self.sizes(), other.sizes());
    output_size[1] = c1_len.toInt() * 16;
    at::Tensor result = npu_preparation::apply_tensor(self, output_size);
    stride_add_out_npu_nocheck(result, self, other, offset1, offset2, c1_len);
    return result;
}
}  // namespace acl_op
```

**关键设计点**：
- 使用旧式 `OpCommand`（aclops 路径），不通过 aclnn 接口调用
- 输出 shape 推导：`output_size[1] = c1_len.toInt() * 16`，即逻辑 NCHW shape 的 dim[1] = c1_len × C0。⚠️ 注意：此代码从逻辑 NCHW 视角操作，不是 NC1HWC0 物理 5D shape 的 dim[1]。
- 5个参数：self（x1）、other（x2）、offset1（x1_c1_offset）、offset2（x2_c1_offset）、c1_len

### L2.1：torch.add 的 StrideAdd 调用路径

文件：`op-plugin/op_plugin/ops/aclops/AddKernelNpu.cpp`

当 `torch.add` 的两个输入张量均为非连续且满足 5D 匹配条件时，在特定 torch_npu/op-plugin 版本下可能将 add 操作转换为 StrideAdd（非所有非连续场景都会触发，需满足特定条件）：

```cpp
at::Tensor add(const at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha)
{
    alpha_check_npu(at::native::result_type(self, other), alpha);
    if ((!(self.is_contiguous() && other.is_contiguous())) &&
        (npu_utils::check_5d_5d_match(self) || npu_utils::check_5d_5d_match(other)) && check_size(self, other)) {
        int64_t c0_len = 16;
        at::Tensor self_use = stride_add_tensor_get(self);
        TORCH_CHECK(self.numel() > 0, "self must be non-empty tensor" + OPS_ERROR(ErrCode::PARAM));
        TORCH_CHECK(other.numel() > 0, "other must be non-empty tensor" + OPS_ERROR(ErrCode::PARAM));
        at::Scalar self_c1_offset(self.storage_offset() / (self.size(2) * self.size(3) * c0_len));
        at::Tensor other_use = stride_add_tensor_get(other);
        at::Scalar other_c1_offset(other.storage_offset() / (other.size(2) * other.size(3) * c0_len));
        at::Scalar stride_len(self.size(1) / c0_len);
        at::Tensor result = acl_op::npu_stride_add(self_use, other_use, self_c1_offset, other_c1_offset, stride_len);
        return result;
    }
    // ... 否则走标准 add 路径
}
```

**关键设计点**：
- 条件判定：两个输入均为非连续 + 5D 匹配 + size 检查通过（仅在特定 torch_npu/op-plugin 版本下才会走此路径，并非所有 torch.add 非连续场景都会触发）
- `x1_c1_offset = storage_offset / (H * W * C0)`：从 storage_offset 推算 C1 偏移
- `c1_len = self.size(1) / C0`：输出 C 块数 = 输入 C 维度 / C0
- `stride_add_tensor_get`：将非连续张量转为 NC1HWC0 格式连续张量

### L2.2：infersize_stride_add 推导

文件：`op-plugin/op_plugin/utils/KernelNpuOutputSize.cpp`

```cpp
c10::SmallVector<int64_t, SIZE> infersize_stride_add(c10::IntArrayRef shape1_, c10::IntArrayRef shape2_)
{
    auto shape1 = op_infer::array_to_small_vector(shape1_);
    auto shape2 = op_infer::array_to_small_vector(shape2_);

    c10::SmallVector<int64_t, SIZE> output_shape;
    if (shape1.size() < shape2.size()) {
        c10::SmallVector<int64_t, SIZE> shapeTemp = shape1;
        shape1 = shape2;
        shape2 = shapeTemp;
    }

    uint64_t shape1_size = shape1.size();
    uint64_t shape2_size = shape2.size();
    for (uint64_t i = 0; i < shape1_size - shape2_size; i++) {
        shape2.insert(shape2.begin(), 1);
    }

    for (uint64_t i = 0; i < shape1_size; i++) {
        if (shape1[i] == 0 || shape2[i] == 0) {
            output_shape.emplace_back(static_cast<int64_t>(0));
        } else {
            output_shape.emplace_back((shape1[i] > shape2[i]) ? shape1[i] : shape2[i]);
        }
    }
    return output_shape;
}
```

**说明**：基础 shape 推导取两个输入各维度的最大值（类似 broadcast），然后在 `npu_stride_add` 中进一步修改 `output_size[1] = c1_len * 16`。⚠️ 注意：此代码从逻辑 NCHW 视角操作，`output_size[1]` 是逻辑 NCHW shape 的 dim[1]（逻辑 C 通道数），而非 NC1HWC0 物理 5D shape 的 dim[1]（物理 dim[1] = c1_len，是 C1 块数）。

### L3：canndev REG_OP 原型定义

文件：`canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h`（约第3908-3933行）

```cpp
/**
* @brief Add the partial values of two tensors.

* @par Inputs:
* @li x1: A ND Tensor in 5HD, and must be one of the following types: float16,
* float32, bfloat16. \n
* @li x2: A ND Tensor of the same dtype as "x1", and the same shape as "x1",
* except for the C1 value. \n

* @par Attributes:
* @li x1_c1_offset: A required int. Offset value of C1 in "x1". \n
* @li x2_c1_offset: A required int. Offset value of C1 in "x2". \n
* @li c1_len: A required int. C1 len of "y". The value must be less than
* the difference between C1 and offset in "x1" and "x2". \n

* @par Outputs:
* y:  A ND Tensor of the same dtype as "x1", and the same shape as "x1",
* except for the C1 value. Record the result after adding. \n
*/
REG_OP(StrideAdd)
    .INPUT(x1, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .INPUT(x2, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .OUTPUT(y, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .REQUIRED_ATTR(x1_c1_offset, Int)
    .REQUIRED_ATTR(x2_c1_offset, Int)
    .REQUIRED_ATTR(c1_len, Int)
    .OP_END_FACTORY_REG(StrideAdd)
```

**关键设计点**：
- 2个必选输入：x1（5HD格式）、x2（5HD格式，C1维度可与x1不同）
- 3个必选属性：x1_c1_offset、x2_c1_offset、c1_len
- 输出 y 与 x1 同 dtype，shape 除 C1 维度外与 x1 一致
- 支持 float16、float32、bfloat16 三种数据类型

### L4：op_proto InferShape（runtime2.0）

文件：`canndev/ops/built-in/op_proto/runtime/stride_add.cc`

```cpp
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 * ...（license省略）
 */
#include "op_const.h"
#include "op_util.h"
#include "runtime_util.h"

using namespace ge;

namespace {
const int32_t INDEX_INPUT_X1 = 0;
const int32_t INDEX_INPUT_X2 = 1;
const int32_t INDEX_OUTPUT_Y = 0;
const int32_t INDEX_ATTR_X1_C1_OFFSET = 0;
const int32_t INDEX_ATTR_X2_C1_OFFSET = 1;
const int32_t INDEX_ATTR_C1_LEN = 2;
const int64_t C0_LEN = 16;
}  // namespace

namespace ops {
static ge::graphStatus InferShape4StrideAdd(gert::InferShapeContext* context) {
  // get input & output shape ptr
  OP_LOGD(context->GetNodeName(), " StrideAdd runtime2.0 is begin");
  const auto input_x1_shape_ptr = context->GetInputShape(INDEX_INPUT_X1);
  OPS_CHECK_NULL_WITH_CONTEXT(context, input_x1_shape_ptr);
  auto output_y_shape_ptr = context->GetOutputShape(INDEX_OUTPUT_Y);
  OPS_CHECK_NULL_WITH_CONTEXT(context, output_y_shape_ptr);

  // get c1_len
  auto attrs = context->GetAttrs();
  OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const auto* attr_c1_len_ptr = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_C1_LEN);
  OPS_CHECK_NULL_WITH_CONTEXT(context, attr_c1_len_ptr);
  int64_t attr_c1_len = *attr_c1_len_ptr;
  int64_t c_len_update = attr_c1_len * C0_LEN;

  // update output shape
  const int32_t c1_len_dim_index = 1;
  *output_y_shape_ptr = *input_x1_shape_ptr;
  output_y_shape_ptr->SetDim(c1_len_dim_index, c_len_update);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(StrideAdd).InferShape(InferShape4StrideAdd);
}  // namespace ops
```

**关键设计点**：
- 输出 shape 复制 x1 的 shape，仅修改 dim[1]（C 维度）
- `output_dim[1] = c1_len * C0_LEN = c1_len * 16`
- ⚠️ **关键区分**：在 runtime2.0 的 gert::InferShapeContext 中，此处 `SetDim(1, c1_len * 16)` 设置的是逻辑 NCHW shape 的 dim[1]（即逻辑 C 通道数 = c1_len × C0），而非 NC1HWC0 物理 5D shape 的 dim[1]（物理 dim[1] = c1_len，是 C1 块数）。runtime InferShape 操作的是逻辑 NCHW shape，不是 NC1HWC0 物理 shape。
- C0_LEN = 16（当前实现固定值，C0 与微架构相关）

### L5：op_tiling（runtime2.0）

文件：`canndev/ops/built-in/op_tiling/runtime/stride_add.cc`

```cpp
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 * ...（license省略）
 */
#include "stride_add.h"
#include "op_const.h"

using namespace ge;

namespace {
const int32_t INDEX_INPUT_X1 = 0;
const int32_t INDEX_INPUT_X2 = 1;
const int32_t INDEX_INPUT_X1_C1_OFFSET = 0;
const int32_t INDEX_INPUT_X2_C1_OFFSET = 1;
const int32_t INDEX_INPUT_C1_LEN = 2;
const int32_t INDEX_OUTPUT_Y = 0;
const int32_t DIM_INDEX_0 = 0;
const int32_t DIM_INDEX_1 = 1;
const int32_t DIM_INDEX_2 = 2;
const int32_t DIM_INDEX_3 = 3;
const int32_t DIM_INDEX_4 = 4;
const int32_t TILING_MODE_DEFAULT = 0;
}  // namespace

namespace optiling {
static int32_t GetAttrValue(const gert::TilingContext* context, const int32_t attr_index) {
  auto* attrs = context->GetAttrs();
  OPS_CHECK_NULL_WITH_CONTEXT_RET(context, attrs, ge::GRAPH_FAILED);
  const auto* attr_ptr = attrs->GetAttrPointer<int64_t>(attr_index);
  OPS_CHECK_NULL_WITH_CONTEXT_RET(context, attr_ptr, ge::GRAPH_FAILED);
  return *attr_ptr;
}

static void CalCoreInfo(optiling::StrideAddTilingParams* tiling_params, int32_t core_num) {
  if (tiling_params->x1_n < core_num) {
    tiling_params->core_used = tiling_params->x1_n;
    return;
  }
  tiling_params->core_used = core_num;
  return;
}

static void PrintTilingParams(const gert::TilingContext* context,
                               const optiling::StrideAddTilingParams* tiling_params) {
  OP_LOGD(context->GetNodeName(), "PrintTilingParams is running");
  OP_LOGD(context->GetNodeName(), "PrintTilingParams starts to print param");
  OP_LOGD(context->GetNodeName(), "x1_n=%d.", tiling_params->x1_n);
  OP_LOGD(context->GetNodeName(), "x1_c1=%d.", tiling_params->x1_c1);
  OP_LOGD(context->GetNodeName(), "x1_h=%d.", tiling_params->x1_h);
  OP_LOGD(context->GetNodeName(), "x1_w=%d.", tiling_params->x1_w);
  OP_LOGD(context->GetNodeName(), "x1_c0=%d.", tiling_params->x1_c0);
  OP_LOGD(context->GetNodeName(), "x2_n=%d.", tiling_params->x2_n);
  OP_LOGD(context->GetNodeName(), "x2_c1=%d.", tiling_params->x2_c1);
  OP_LOGD(context->GetNodeName(), "x2_h=%d.", tiling_params->x2_h);
  OP_LOGD(context->GetNodeName(), "x2_w=%d.", tiling_params->x2_w);
  OP_LOGD(context->GetNodeName(), "x2_c0=%d.", tiling_params->x2_c0);
  OP_LOGD(context->GetNodeName(), "x1_c1_offset=%d.", tiling_params->x1_c1_offset);
  OP_LOGD(context->GetNodeName(), "x2_c1_offset=%d.", tiling_params->x2_c1_offset);
  OP_LOGD(context->GetNodeName(), "c1_len=%d.", tiling_params->c1_len);
  OP_LOGD(context->GetNodeName(), "tiling_mode=%d.", tiling_params->tiling_mode);
  OP_LOGD(context->GetNodeName(), "core_used=%d.", tiling_params->core_used);
  OP_LOGD(context->GetNodeName(), "tiling_core_num=%d.", tiling_params->tiling_core_num);
  OP_LOGD(context->GetNodeName(), "PrintTilingParams prints param over");
}

static ge::graphStatus StrideAddTiling(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "StrideAddTiling is running");
  const StrideAddCompileInfo* compile_info = reinterpret_cast<const StrideAddCompileInfo*>(context->GetCompileInfo());
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);

  OP_LOGD(context->GetNodeName(), "TilingPrepareForStrideAdd starts to get inputs.");
  const auto x1_shape_ptr = context->GetInputShape(INDEX_INPUT_X1);
  OPS_CHECK_NULL_WITH_CONTEXT(context, x1_shape_ptr);
  const auto x2_shape_ptr = context->GetInputShape(INDEX_INPUT_X2);
  OPS_CHECK_NULL_WITH_CONTEXT(context, x2_shape_ptr);
  const gert::Shape& x2_runtime_shape = ops::EnsureNotScalar(x2_shape_ptr->GetStorageShape());
  const gert::Shape& x1_runtime_shape = ops::EnsureNotScalar(x1_shape_ptr->GetStorageShape());

  OP_LOGD(context->GetNodeName(), "TilingPrepareForStrideAdd starts to get attr.");
  int32_t c1_len = GetAttrValue(context, INDEX_INPUT_C1_LEN);
  int32_t x2_c1_offset = GetAttrValue(context, INDEX_INPUT_X2_C1_OFFSET);
  int32_t x1_c1_offset = GetAttrValue(context, INDEX_INPUT_X1_C1_OFFSET);

  StrideAddTilingParams* tiling_params = context->GetTilingData<StrideAddTilingParams>();
  OPS_CHECK_NULL_WITH_CONTEXT(context, tiling_params);
  tiling_params->x1_n = x1_runtime_shape.GetDim(DIM_INDEX_0);
  tiling_params->x1_c1 = x1_runtime_shape.GetDim(DIM_INDEX_1);
  tiling_params->x1_h = x1_runtime_shape.GetDim(DIM_INDEX_2);
  tiling_params->x1_w = x1_runtime_shape.GetDim(DIM_INDEX_3);
  tiling_params->x1_c0 = x1_runtime_shape.GetDim(DIM_INDEX_4);
  tiling_params->x2_n = x2_runtime_shape.GetDim(DIM_INDEX_0);
  tiling_params->x2_c1 = x2_runtime_shape.GetDim(DIM_INDEX_1);
  tiling_params->x2_h = x2_runtime_shape.GetDim(DIM_INDEX_2);
  tiling_params->x2_w = x2_runtime_shape.GetDim(DIM_INDEX_3);
  tiling_params->x2_c0 = x2_runtime_shape.GetDim(DIM_INDEX_4);
  tiling_params->x1_c1_offset = x1_c1_offset;
  tiling_params->x2_c1_offset = x2_c1_offset;
  tiling_params->c1_len = c1_len;
  tiling_params->tiling_mode = TILING_MODE_DEFAULT;
  CalCoreInfo(tiling_params, compile_info->core_num);
  tiling_params->tiling_core_num = compile_info->core_num;
  PrintTilingParams(context, tiling_params);
  context->SetBlockDim(tiling_params->core_used);
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4StrideAdd(gert::TilingParseContext* context) {
  OP_LOGD(context->GetNodeName(), "TilingPrepareForStrideAdd running.");
  auto compile_info = GetCompileInfoPtr<StrideAddCompileInfo>(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  std::unique_ptr<nlohmann::json> parsed_object_cinfo = GetCompileInfoJson(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, parsed_object_cinfo);

  const nlohmann::json& vars = (*parsed_object_cinfo)["vars"];
  OP_TILING_CHECK(vars.empty(), VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "get vars failed."),
                  return ge::GRAPH_FAILED);

  uint32_t core_num_temp = 0;
  OP_TILING_CHECK(!GetTilingCoreNum(context, core_num_temp),
                  VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "get tiling core num failed."),
                  return ge::GRAPH_FAILED);
  compile_info->core_num = static_cast<int32_t>(core_num_temp);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(StrideAdd).Tiling(StrideAddTiling).TilingParse<StrideAddCompileInfo>(TilingPrepare4StrideAdd);
}  // namespace optiling
```

**Tiling 参数头文件**：`canndev/ops/built-in/op_tiling/runtime/stride_add.h`

```cpp
namespace optiling {
struct StrideAddCompileInfo {
  int32_t core_num;
};

struct StrideAddTilingParams {
  int32_t x1_n;
  int32_t x1_c1;
  int32_t x1_h;
  int32_t x1_w;
  int32_t x1_c0;
  int32_t x2_n;
  int32_t x2_c1;
  int32_t x2_h;
  int32_t x2_w;
  int32_t x2_c0;
  int32_t x1_c1_offset;
  int32_t x2_c1_offset;
  int32_t c1_len;
  int32_t tiling_mode;
  int32_t core_used;
  int32_t tiling_core_num;
};
}  // namespace optiling
```

**关键设计点**：
- **Tiling 切分策略**：TBE 旧版按 N 维度（batch）切分到不同 AI Core，每个 AI Core 处理若干 batch。⚠️ SIMT 新版实现建议优先按 total elements/block 粒度切分，N 维分核仅作为特殊优化分支，不应被 TBE 的"按N分核"策略限制。
- `core_used = min(x1_n, core_num)`：当 batch 数少于核心数时，只用 x1_n 个核心
- `tiling_mode = 0`（默认模式）：假设 UB 足够容纳输入和输出数据
- TilingParams 包含 x1/x2 的完整 5D shape 信息 + 3 个属性值
- 核心分配：均匀分配 batch + 处理尾部 batch

## 算子实现代码（TBE/TIK）

### 实现类型：TBE（静态版）

文件：`canndev/ops/built-in/tbe/impl/stride_add.py`

**核心计算逻辑分析**：

1. **输出 shape 计算**：
   ```python
   y_shape = list(self.input_dict["x1"]["shape"])
   y_shape[1] = self.input_dict["c1_len"]  # (N, C1_len, H, W, C0)
   ```
   输出 C1 维度 = c1_len，其余维度与 x1 相同。

2. **偏移计算（关键）**：
   ```python
   def compute_offset(self, batch_id, x_id):
       c1_dim_size = self.input_dict[x_id]["shape"][1]  # C1维度大小
       hwc0 = functools.reduce(lambda x, y: x * y, self.input_dict[x_id]["shape"][2:])  # H*W*C0
       c1_offset = self.input_dict[x_id + "_c1_offset"]
       offset = c1_offset * hwc0 + batch_id * c1_dim_size * hwc0
       return offset
   ```
   - 每个输入的偏移 = `c1_offset * (H*W*C0) + batch_id * C1 * (H*W*C0)`
   - 即在 NC1HWC0 格式的线性存储中，从指定的 C1 块偏移位置开始读取

3. **AI Core 分配**：
   - 按 N 维度切分，`used_aicore_num = min(batch_size, available_aicore_num)`
   - 每个 AI Core 处理若干 batch，均匀分配 + 处理尾部

4. **UB 分配与计算循环**：
   - UB 上分配 3 个缓冲区：x1_ub、x2_ub、y_ub
   - `ub_max_num = (available_ub_size // dsize // 3 // data_each_block * data_each_block)`，3 个缓冲区均分 UB
   - 每次循环搬运 ub_max_num 个元素到 UB，执行 vec_add，搬回 GM
   - 处理尾部元素（compute_num % ub_max_num）

5. **vec_add 计算**：
   - 使用 `self.tik_instance.vec_add(mask, y_ub, x1_ub, x2_ub, repeat_times, 8, 8, 8)`
   - mask 为 vector_mask_max（256 elements for fp16, 128 for fp32）
   - repeat_times 最大 255

6. **数据类型**：
   - 静态版只支持 float16 和 float32（DTYPE_BYTES = {"float16": 2, "float32": 4}）
   - 格式只支持 NC1HWC0

### 实现类型：TBE（动态版）

文件：`canndev/ops/built-in/tbe/impl/dynamic/stride_add.py`

**核心新增逻辑**：

1. **bfloat16 支持**：
    ```python
    DTYPE_BYTES = {"float16": 2, "float32": 4, "int32": 4, "bfloat16": 2}
    ```
    动态版增加了 bfloat16 数据类型支持。

2. **bfloat16 类型提升策略**：
    ```python
    if self.dtype_x1 == "bfloat16":
        self.data_type = "float32"  # bfloat16 输入内部使用 fp32 中间计算（类型提升）
        self.ub_max_num = (available_ub_size // self.dsize_x1 // 4 // self.data_each_block * self.data_each_block)
    ```
    - bfloat16 输入先转换为 float32 再计算（类型提升策略），这是单次逐元素加法，不做"累加器"或"精度优于直接bf16"的过度断言
    - UB 上需要 4 个缓冲区：x1_ub(fp32)、x2_ub(fp32)、y_ub(fp32)、tmp_bf16_ub(bf16)
    - 使用 `vconv_bf16_to_fp32` 和 `vconv_fp32_to_bf16` 进行格式转换

3. **Tiling 数据获取**：
   - 从 tiling_gm 读取运行时 tiling 参数（包括 shape 和属性）
   - tiling 数据布局：[x1_n, x1_c1, x1_h, x1_w, x1_c0, x2_n, x2_c1, x2_h, x2_w, x2_c0, x1_c1_offset, x2_c1_offset, c1_len, tiling_mode, core_used, core_num_var]

4. **偏移计算（动态版）**：
   ```python
   def compute_offset(self, batch_id, x_c1, x_h, x_w, x_c0, c1_offset):
       c1_dim_size = self.tik_instance.Scalar("int32")
       c1_dim_size.set_as(x_c1)
       hwc0 = self.tik_instance.Scalar("int32")
       hwc0.set_as(x_h * x_w * x_c0)
       offset = self.tik_instance.Scalar("int32")
       offset.set_as(c1_offset * hwc0 + batch_id * c1_dim_size * hwc0)
       return offset
   ```
   与静态版相同的偏移计算逻辑，但使用运行时 tiling 参数。

5. **vconv 转换函数**：
   ```python
   def vconv_bf16_to_fp32(self, dst, src, compute_num):
       # 将 bf16 数据从 src 转为 fp32 存入 dst
       # 使用 tik_instance.vconv(mask, "", dst, src, repeat_times, 1, 1, 8, 4)
   
   def vconv_fp32_to_bf16(self, dst, src, compute_num):
       # 将 fp32 数据从 src 转为 bf16 存入 dst
       # 使用 tik_instance.vconv(mask, "round", dst, src, repeat_times, 1, 1, 4, 8)
   ```

## aclnn 接口

**无 aclnn 接口**：StrideAdd 在 canndev 中没有 op_api 目录下的 aclnn 接口文件。当前通过旧式 aclops（OpCommand）方式调用。

> 由于该算子有 PyTorch 适配通路（torch.npu_stride_add），SIMT 开发时需设计 aclnn 接口以支持新式适配。

## binary_config（dtype 组合）

文件：`canndev/ops/built-in/kernel/binary_config/ascend910/StrideAdd/stride_add.json`

旧版 binary_config（ascend910）包含 2 种 dtype 组合：

| # | x1 dtype | x2 dtype | y dtype | format |
|---|----------|----------|---------|--------|
| 1 | float16  | float16  | float16 | NC1HWC0 |
| 2 | float32  | float32  | float32 | NC1HWC0 |

> 注：旧版 binary_config 不包含 bfloat16，但动态版 TBE 实现支持 bfloat16。REG_OP 声明中也包含 DT_BF16。因此 SIMT 开发需支持 3 种 dtype 组合。

## 交付件覆盖总览

| 序号 | 交付件类型                | 状态 | 路径                                                                  | 一句话说明                                         |
|------|---------------------------|------|-----------------------------------------------------------------------|----------------------------------------------------|
| 1    | 算子原型（REG_OP）        | ✅  | canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h           | 注册 StrideAdd，声明 x1/x2/y 及 3 个 Int 属性     |
| 2    | OpDef                     | ❌  | —                                                                     | 未找到独立 OpDef 文件（含在聚合头文件中）          |
| 3    | 信息库（binary_config）   | ✅  | canndev/ops/built-in/kernel/binary_config/ascend910/StrideAdd/stride_add.json | 配置 fp16/fp32 的 dtype/format 与二进制映射 |
| 4    | aclnn 接口                | ❌  | —                                                                     | 无 aclnn 接口（使用旧式 aclops OpCommand 调用）    |
| 5    | Shape/Dtype 推导          | ✅  | canndev/ops/built-in/op_proto/runtime/stride_add.cc                   | InferShape dim[1] = c1_len × 16（逻辑 NCHW 视角），dtype 与 x1 一致 |
| 6    | Tiling                    | ✅  | canndev/ops/built-in/op_tiling/runtime/stride_add.cc + stride_add.h   | 按 N 维度切分 AI Core，传递完整 5D shape + 属性   |
| 7    | Kernel                    | ✅  | canndev/ops/built-in/tbe/impl/stride_add.py + dynamic/stride_add.py   | TBE/TIK 实现，vec_add + bfloat16 转换              |
| 8    | TF 适配（tf_plugin）      | ❌  | —                                                                     | 无 TF 适配                                         |
| 9    | PyTorch 适配（op-plugin） | ✅  | op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp                 | aclops 旧式适配，OpCommand 调用                    |