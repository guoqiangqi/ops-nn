# upsample_linear1d Ascend 实现解析

## 现有适配框架

| 适配框架 | 是否存在 | 说明 |
|---------|---------|------|
| PyTorch 适配 | ✅ 已有 | op-plugin 中存在 `UpsampleLinear1dKernelNpuOpApi.cpp`，通过 aclnnUpsampleLinear1d 接口调用 |
| TensorFlow 适配 | ❌ 无 | canndev/ops/built-in/framework/tf_plugin/ 中无 UpsampleLinear1d 相关文件 |

## 算子原型位置

| 仓库 | 路径 | REG_OP |
|------|------|--------|
| canndev | 闭源，op_proto/inc/ 中无公开文件 | REG_OP(UpsampleLinear1d) 定义在闭源部分，无法直接查看 |
| ops-math | 无 | 未搜索到 |
| ops-nn | 无 | 未搜索到 |

> 注：REG_OP(UpsampleLinear1d) 在三个仓库的公开代码中均未找到独立的 proto 头文件。但从 aclnn 接口签名、op-plugin 适配代码和 binary_config 中可推断原型定义的输入/输出/属性结构。

## 调用链总览

```mermaid
graph TD
    P1["L1: pytorch dispatch<br/>aten/src/ATen/native/UpSampleLinear1d.cpp"]
    P2["L2: op-plugin opapi<br/>op_plugin/ops/opapi/UpsampleLinear1dKernelNpuOpApi.cpp"]
    P3["L3: canndev aclnn<br/>ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h"]
    P4["L4: canndev kernel<br/>闭源，无法查看"]
    P1 --> P2 --> P3 --> P4
```

PyTorch 适配链路：pytorch dispatch → op-plugin opapi → canndev aclnnUpsampleLinear1d → 闭源 kernel

## PyTorch 适配链路

### L1：pytorch dispatch

PyTorch 中 upsample_linear1d 通过 `native_functions.yaml` 注册，dispatch 到 CPU/CUDA/NPU 实现。

```cpp
// aten/src/ATen/native/UpSampleLinear1d.cpp
namespace at::meta {
TORCH_META_FUNC(upsample_linear1d) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales
) {
  auto full_output_size = native::upsample_1d_common_check(input.sizes(), output_size);
  TORCH_CHECK(
      (input.size(1) != 0 && input.size(2) != 0) && input.dim() == 3,
      "Non-empty 3D data tensor expected but got a tensor with sizes ",
      input.sizes());
  set_output_raw_strided(0, full_output_size, {}, input.options());
}
}
```

### L2：op-plugin opapi

op-plugin 中有两个文件实现了 NPU 适配：

#### UpsampleLinear1dKernelNpuOpApi.cpp（opapi 通路）

```cpp
// op_plugin/ops/opapi/UpsampleLinear1dKernelNpuOpApi.cpp
namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;
constexpr int DEFAULT_SCALES = -1;

at::Tensor &upsample_linear1d_out(const at::Tensor &self, at::IntArrayRef output_size, bool align_corners,
                                   c10::optional<double> scales, at::Tensor &out)
{
    DO_COMPATIBILITY(aclnnUpsampleLinear1d,
                     acl_op::upsample_linear1d_out(self, output_size, align_corners, scales, out));

    auto outsize = op_infer::upsample_linear1d_npu_output_size(self, output_size);
    npu_preparation::check_tensor({self}, out, self, outsize);
    double scales_h_attr = scales.value_or(DEFAULT_SCALES);

    EXEC_NPU_CMD(aclnnUpsampleLinear1d, self, output_size, align_corners, scales_h_attr, out);
    return out;
}

at::Tensor upsample_linear1d(const at::Tensor &self, at::IntArrayRef output_size, bool align_corners,
                              c10::optional<double> scales)
{
    DO_COMPATIBILITY(aclnnUpsampleLinear1d, acl_op::upsample_linear1d(self, output_size, align_corners, scales));

    auto outsize = op_infer::upsample_linear1d_npu_output_size(self, output_size);
    double scales_h_attr = scales.value_or(DEFAULT_SCALES);

    at::Tensor result = npu_preparation::apply_tensor_without_format(outsize, self.options());

    EXEC_NPU_CMD(aclnnUpsampleLinear1d, self, output_size, align_corners, scales_h_attr, result);
    return result;
}
} // namespace op_api
```

关键设计点：
- 当 scales 未提供时，默认值为 -1（表示使用 outputSize 计算）
- 通过 `EXEC_NPU_CMD` 宏调用 aclnnUpsampleLinear1d 接口
- 输出 shape 通过 `upsample_linear1d_npu_output_size` 推导

#### UpsampleLinear1dKernelNpu.cpp（aclops 通路，旧版兼容）

```cpp
// op_plugin/ops/aclops/UpsampleLinear1dKernelNpu.cpp
namespace acl_op {

namespace {
inline void upsample_linear1d_check(
    const at::Tensor& self,
    at::IntArrayRef output_size)
{
    TORCH_CHECK(
        output_size.size() == 1,
        "It is expected output_size equals to 1, but got size ",
        output_size.size());
    TORCH_CHECK(
        (self.size(1) != 0 && self.size(2) != 0) && self.dim() == 3,
        "Non-empty 3D data tensor expected but got a tensor with sizes ",
        self.sizes());
    int64_t input_width = self.size(2);
    int64_t output_width = output_size[0];
    TORCH_CHECK(
        input_width > 0 && output_width > 0,
        "Input and output sizes should be greater than 0");
}

at::Tensor& upsample_linear1d_out_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    at::IntArrayRef output_size,
    bool align_corners,
    c10::optional<double> scales)
{
    upsample_linear1d_check(self, output_size);
    at::Tensor selfcp = self.unsqueeze(2);
    c10::SmallVector<float, N> sc = {};
    if (scales.has_value()) {
        sc.push_back(scales.value());
    } else {
        float temp = float(output_size[0]) / float(selfcp.size(3));
        sc.push_back(temp);
    }
    string coordinate_transformation_mode = align_corners ? "align_corners" : "half_pixel";
    string mode = "linear";

    at_npu::native::OpCommand cmd;
    cmd.Name("ResizeD")
        .Input(selfcp, "X")
        .Output(result, "y")
        .Attr("sizes", output_size)
        .Attr("coordinate_transformation_mode", coordinate_transformation_mode)
        .Attr("mode", mode)
        .Attr("scales", sc)
        .Run();
    return result;
}
} // namespace
// ... upsample_linear1d_out, upsample_linear1d 函数
} // namespace acl_op
```

关键设计点：
- aclops 通路通过 `ResizeD` 算子间接实现（将3D输入扩展到4D）
- align_corners=True → coordinate_transformation_mode="align_corners"
- align_corners=False → coordinate_transformation_mode="half_pixel"

### L3：aclnn 接口

#### aclnn_upsample_linear_1d.h

```cpp
// ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d.h
ACLNN_API aclnnStatus aclnnUpsampleLinear1d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                             aclrtStream stream);

ACLNN_API aclnnStatus aclnnUpsampleLinear1dGetWorkspaceSize(const aclTensor* self, const aclIntArray* outputSize,
                                                             const bool alignCorners, const double scales,
                                                             aclTensor* out, uint64_t* workspaceSize,
                                                             aclOpExecutor** executor);
```

接口参数：
- self：输入张量（aclTensor*），3D，支持非连续
- outputSize：输出大小（aclIntArray*），size=1，取值>0
- alignCorners：bool，对齐模式
- scales：double，缩放因子（与outputSize二选一）
- out：输出张量（aclTensor*）

#### aclnn_upsample_linear_1d_backward.h

```cpp
// ops/built-in/op_api/inc/level2/aclnn_upsample_linear_1d_backward.h
ACLNN_API aclnnStatus aclnnUpsampleLinear1dBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                     aclrtStream stream);

ACLNN_API aclnnStatus aclnnUpsampleLinear1dBackwardGetWorkspaceSize(const aclTensor* gradOut,
                                                                     const aclIntArray* outputSize,
                                                                     const aclIntArray* inputSize, bool alignCorners,
                                                                     double scales, aclTensor* out,
                                                                     uint64_t* workspaceSize, aclOpExecutor** executor);
```

### L4：kernel 实现

**闭源，无法查看**。从 binary_config 和文档推断，kernel 实现位于闭源二进制中。

## 算子实现代码（AscendC）

Ascend 已有实现为闭源二进制，op_host/op_kernel 代码无法获取。从 binary_config 和测试用例推断：

- 实现类型：闭源 AscendC 二进制
- 闭源二进制文件名：
  - float32: `UpsampleLinear1d_8e4a38fbe03a205af1e81a07cc9330d4`
  - float16: `UpsampleLinear1d_9d28fbc4d6edde5d9ec696ebb3515afd`
  - bfloat16: `UpsampleLinear1d_c6c82571c09acc43bf95ccc3a3bf275b`

## 输出 Shape 推导规则

从 op-plugin 的 `upsample_linear1d_npu_output_size` 函数推断：

```cpp
c10::SmallVector<int64_t, SIZE> upsample_linear1d_npu_output_size(const at::Tensor &self, c10::IntArrayRef output_size)
{
    int64_t N_ = self.size(0);
    int64_t C = self.size(1);
    int64_t W = output_size[0];
    // 输出 shape: [N, C, W]
}
```

## 数据类型组合（从 binary_config 提取）

### ascend910_93 / ascend910b 的 dtype 组合

| # | self（输入）dtype | size dtype | out（输出）dtype | align_corners | scale |
|---|------------------|------------|------------------|--------------|-------|
| 1 | float32 | int32 | float32 | bool | float |
| 2 | float16 | int32 | float16 | bool | float |
| 3 | bfloat16 | int32 | bfloat16 | bool | float |

### ascend950 的 dtype 组合

ascend950 无 binary_config 文件，基于 ascend910_93/910b 的配置推断，应支持相同的 dtype 组合（float32, float16, bfloat16）。

## 约束说明（从 aclnn 文档提取）

- 输入必须是 3D 张量，shape 为 [N, C, L]
- 不支持空 tensor
- 支持非连续 tensor
- outputSize 的 size 大小为 1，取值大于 0
- outputSize 与 scales 二选一：
  - alignCorners=True 时：outputSize=1 且 scales=0；其他情况 scales = (L-1)/(outputSize-1)
  - alignCorners=False 时：scales<=0 使用 outputSize 计算 scales = L/outputSize；scales>0 使用 scales 计算 outputSize = floor(L * scales)
- self 和 out 的数据类型必须一致