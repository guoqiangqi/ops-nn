# stride_add 竞品源码解析

## 调用链总览

StrideAdd 是昇腾特有的内部算子，用于 NC1HWC0/5HD 格式的局部逐元素加法。PyTorch 标准接口中没有直接对应的 `torch.stride_add` 函数，只有通过 op-plugin 扩展的 `torch.npu_stride_add`。在特定 torch_npu/op-plugin 版本和条件满足时（非连续 5D 张量 + 5d_match + same_size），`torch.add` 的 NPU 路径可能走 StrideAdd 优化。TensorFlow 中也没有对应算子。

```mermaid
graph TD
    L1["L1: torch.add dispatch<br/>aten/src/ATen/native/TensorMath.cpp"]
    L2["L2: torch.add NPU 路径<br/>op-plugin AddKernelNpu.cpp"]
    L3["L3: torch.npu_stride_add<br/>op-plugin StrideAddKernelNpu.cpp"]
    L1 --> L2 --> L3
```

PyTorch 的 `torch.add` 是最接近的竞品接口，在特定 torch_npu/op-plugin 版本和条件满足时（非连续 5D 张量 + 5d_match + same_size），其 NPU 路径可能走 StrideAdd 优化路径。

## L1：PyTorch torch.add 注册入口

在 PyTorch 的 `native_functions.yaml` 中注册：

```yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

`torch.add` 是 PyTorch 标准的逐元素加法算子，支持广播、标量加法、alpha 参数等。其核心语义为：

```python
result = self + alpha * other
```

## L2：PyTorch torch.add 的 NPU 非连续路径

文件：`op-plugin/op_plugin/ops/aclops/AddKernelNpu.cpp`

当 `torch.add` 的两个输入张量均为非连续（non-contiguous）且满足 5D 匹配条件时（仅在特定 torch_npu/op-plugin 版本和条件下，并非所有非连续场景都会触发），可能走 StrideAdd 优化路径：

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
    // ... 否则走标准 add 路径（连续张量）
}
```

**关键设计点**：
- 条件判定：两个输入均为非连续 + 5D 匹配 + size 检查通过（仅在特定 torch_npu/op-plugin 版本和条件下才会走此路径）
- `x1_c1_offset = storage_offset / (H * W * C0)`：从 storage_offset 推算 C1 偏移
- `c1_len = self.size(1) / C0`：输出 C 块数 = 输入 C 维度 / C0
- `stride_add_tensor_get`：将非连续张量转为 NC1HWC0 格式连续张量

## L2.1：stride_add_tensor_get 辅助函数

```cpp
at::Tensor stride_add_tensor_get(const at::Tensor &src)
{
    if (src.is_contiguous()) {
        return src;
    } else {
        auto src_desc = torch_npu::NPUBridge::GetNpuStorageImpl(src)->npu_desc_;
        at::Tensor src_new =
            npu_preparation::apply_tensor_with_format(src_desc.base_sizes_, src.options(), ACL_FORMAT_NC1HWC0);
        src_new.set_(src.storage(), src_new.storage_offset(), src_new.sizes(), src_new.strides());
        return src_new;
    }
}
```

**说明**：如果张量已连续，直接返回；否则基于 NPU 存储描述创建 NC1HWC0 格式的新张量视图，保留原始存储但改变逻辑 shape 和 stride。

## L3：torch.npu_stride_add 直接调用接口

文件：`op-plugin/op_plugin/ops/aclops/StrideAddKernelNpu.cpp`

```cpp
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
```

**说明**：这是 Ascend 扩展接口，不在标准 PyTorch API 中。用户可通过 `torch.npu_stride_add(x1, x2, offset1, offset2, c1_len)` 直接调用。⚠️ 注意：`output_size[1] = c1_len.toInt() * 16` 是从逻辑 NCHW 视角操作的，`output_size[1]` 是逻辑 NCHW shape 的 dim[1]（逻辑 C 通道数），而非 NC1HWC0 物理 5D shape 的 dim[1]（物理 dim[1] = c1_len，是 C1 块数）。

## 竞品分析总结

StrideAdd 是昇腾特有算子，**PyTorch 标准接口中没有直接对应算子**。最接近的竞品行为是：

1. **torch.add（逐元素加法）**：标准 PyTorch 加法，支持连续和非连续张量。在 NPU 上，非连续 5D 张量的 add 自动转换为 StrideAdd 路径。
2. **torch.npu_stride_add（Ascend 扩展）**：直接调用 StrideAdd 算子的扩展接口。

**算子行为推断**：
- 从 `torch.add` 在特定条件下的非连续路径可以推断 StrideAdd 的核心功能：对两个 NC1HWC0 格式张量的 C1 维度进行带偏移的切片加法
- 从 op-plugin 的参数映射可以推断属性含义：
  - `x1_c1_offset`：x1 在 C1 维度的起始偏移（单位为 C1 块，必须 ≥ 0）
  - `x2_c1_offset`：x2 在 C1 维度的起始偏移（单位为 C1 块，必须 ≥ 0）
  - `c1_len`：输出 y 的 C1 维度长度（单位为 C1 块，必须 > 0）

**关键差异**：
- PyTorch `torch.add` 是通用逐元素加法，支持任意 shape 和广播
- StrideAdd 是专用优化路径，仅支持 NC1HWC0 格式的 5D 张量，不支持广播
- StrideAdd 的 c1_len 属性控制输出 C1 维度大小（单位为 C1 块），torch.add 的输出 C 维度由输入 shape 决定
- NC1HWC0 物理 5D shape 下，y.shape[1] = c1_len（C1 块数）；逻辑 NCHW shape 下，y.shape[1] = c1_len × C0（逻辑 C 通道数）

## TensorFlow

TensorFlow 中没有 StrideAdd 或类似算子的注册。标注"TensorFlow 无此算子注册"。