# upsample_linear1d 竞品源码解析

## 调用链总览

```mermaid
graph TD
    L1["L1: native_functions.yaml 注册<br/>aten/src/ATen/native/native_functions.yaml"]
    L2["L2: Meta/Impl dispatch<br/>aten/src/ATen/native/UpSampleLinear1d.cpp"]
    L3["L3: CUDA kernel 入口<br/>aten/src/ATen/native/cuda/UpSampleLinear1d.cu"]
    L3_1["L3.1: area_pixel_compute_source_index<br/>aten/src/ATen/native/cuda/UpSample.cuh"]
    L3_2["L3.2: area_pixel_compute_scale<br/>aten/src/ATen/native/cuda/UpSample.cuh"]
    L1 --> L2 --> L3
    L3 --> L3_1
    L3 --> L3_2
```

PyTorch 中 upsample_linear1d 的完整路径：YAML注册 → Meta函数(shape推导) + Impl函数(dispatch) → CUDA kernel(逐像素线性插值) → 辅助函数(源索引计算+缩放因子计算)

TensorFlow 中无直接对应的 upsample_linear1d 算子。

## L1：YAML 注册

PyTorch 中 `upsample_linear1d` 通过 `native_functions.yaml` 注册，有 forward 和 backward 两个变体。

关键注册信息（从 UpSampleLinear1d.cpp 推断）：
- 函数名：`upsample_linear1d`
- 输入：input(Tensor), output_size(IntArrayRef[1]), align_corners(bool), scales(Optional<double>)
- 输出：Tensor
- dispatch：CPU/CUDA/NPU 多路径

## L2：Meta/Impl dispatch

### L2.1 Meta 函数（Shape 推导）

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

关键设计点：
- 输出 shape = [N, C, output_size[0]]
- 输入必须为3D，不允许空 tensor（N维可为空但C和L不可为0）
- 输出 dtype 与输入 dtype 保持一致

### L2.2 Impl 函数（CPU 实现）

```cpp
// aten/src/ATen/native/UpSampleLinear1d.cpp
namespace at::native {
TORCH_IMPL_FUNC(upsample_linear1d_out_cpu) (
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales,
    const Tensor& output
) {
  upsample_linear1d_kernel(kCPU, output, input, align_corners, scales);
}
}
```

### L2.3 vec 变体（支持 scale_factors）

```cpp
// aten/src/ATen/native/UpSampleLinear1d.cpp
Tensor upsample_linear1d(
    const Tensor& input,
    at::OptionalIntArrayRef output_size,
    bool align_corners,
    std::optional<ArrayRef<double>> scale_factors) {
  auto osize = compute_output_size(input.sizes(), output_size, scale_factors);
  auto scale_w = get_scale_value(scale_factors, 0);
  return at::upsample_linear1d(input, osize, align_corners, scale_w);
}
```

关键设计点：
- 支持 output_size 和 scale_factors 二选一
- compute_output_size 计算：output_size 指定则直接使用；scale_factors 指定则 output_size[i+2] = floor(input_size[i+2] * scale_factors[i])

### L2.4 辅助函数 compute_output_size

```cpp
// aten/src/ATen/native/UpSample.cpp
namespace at::native::upsample {
TORCH_API c10::SmallVector<int64_t, 3> compute_output_size(
    c10::IntArrayRef input_size,
    at::OptionalIntArrayRef output_size,
    std::optional<c10::ArrayRef<double>> scale_factors) {
  const auto spatial_dimensions = static_cast<int64_t>(input_size.size()) - 2;
  if (output_size) {
    TORCH_CHECK(!scale_factors, "Must specify exactly one of output_size and scale_factors");
    TORCH_CHECK(static_cast<int64_t>(output_size->size()) == spatial_dimensions);
    return {output_size->data(), output_size->data() + output_size->size()};
  }
  if (scale_factors) {
    TORCH_CHECK(!output_size, "Must specify exactly one of output_size and scale_factors");
    TORCH_CHECK(static_cast<int64_t>(scale_factors->size()) == spatial_dimensions);
    c10::SmallVector<int64_t, 3> ret;
    for (const auto i : c++::irange(spatial_dimensions)) {
      const double odim = static_cast<double>(input_size[i+2]) * scale_factors.value()[i];
      ret.push_back(c10::checked_convert<int64_t>(odim, "int64_t"));
    }
    return ret;
  }
  TORCH_CHECK(false, "Must specify exactly one of output_size and scale_factors");
}
}
```

## L3：CUDA kernel 入口

```cpp
// aten/src/ATen/native/cuda/UpSampleLinear1d.cu

template <typename scalar_t, typename accscalar_t>
C10_LAUNCH_BOUNDS_1(512)
__global__ void upsample_linear1d_out_frame(
    const int n,
    const accscalar_t rwidth,
    const bool align_corners,
    const PackedTensorAccessor64<const scalar_t, 3> idata,
    PackedTensorAccessor64<scalar_t, 3> odata) {
  int index = threadIdx.x + blockIdx.x * blockDim.x;

  const int batchsize = idata.size(0);
  const int channels = idata.size(1);
  const int width1 = idata.size(2);
  const int width2 = odata.size(2);

  if (index < n) {
    const int w2 = index % width2;
    // special case: just copy
    if (width1 == width2) {
      const int w1 = w2;
      for (int n = 0; n < batchsize; n++) {
        for (int c = 0; c < channels; ++c) {
          const scalar_t val = idata[n][c][w1];
          odata[n][c][w2] = val;
        }
      }
      return;
    }
    // 计算源索引
    const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(
        rwidth, w2, align_corners, /*cubic=*/false);
    const int w1 = w1r;
    const int w1p = (w1 < width1 - 1) ? 1 : 0;
    const accscalar_t w1lambda = w1r - w1;
    const accscalar_t w0lambda = static_cast<accscalar_t>(1) - w1lambda;
    // 线性插值
    for (int n = 0; n < batchsize; n++) {
      for (int c = 0; c < channels; ++c) {
        const accscalar_t val =
            w0lambda * idata[n][c][w1] + w1lambda * idata[n][c][w1 + w1p];
        odata[n][c][w2] = static_cast<scalar_t>(val);
      }
    }
  }
}
```

关键设计点：
- 每个 CUDA thread 处理一个输出位置 w2
- grid 配置：num_kernels = output_width，block_size = 512
- 无 shared memory 使用
- 线性插值：output[w2] = (1 - lambda) * input[w1] + lambda * input[w1+1]
- 当 w1 在边缘时（w1 == width1-1），w1p = 0，此时 input[w1+0] = input[w1]
- 特殊情况：width1 == width2 时直接复制

### L3.1：area_pixel_compute_source_index（源索引计算）

```cpp
// aten/src/ATen/native/cuda/UpSample.cuh
template <typename accscalar_t>
__device__ __forceinline__ accscalar_t area_pixel_compute_source_index(
    accscalar_t scale,
    int dst_index,
    bool align_corners,
    bool cubic) {
  if (align_corners) {
    return scale * dst_index;
  } else {
    accscalar_t src_idx = scale * (dst_index + static_cast<accscalar_t>(0.5)) -
        static_cast<accscalar_t>(0.5);
    // See Note[Follow Opencv resize logic]
    return (!cubic && src_idx < static_cast<accscalar_t>(0))
        ? static_cast<accscalar_t>(0)
        : src_idx;
  }
}
```

关键设计点：
- align_corners=True：src_idx = scale * dst_index（即 dst_index * (L-1)/(output_size-1)）
- align_corners=False：src_idx = scale * (dst_index + 0.5) - 0.5（即半像素偏移）
  - 当 src_idx < 0 时，clamp 到 0（仅非 cubic 模式）

### L3.2：area_pixel_compute_scale（缩放因子计算）

```cpp
// aten/src/ATen/native/cuda/UpSample.cuh
template <typename accscalar_t>
__host__ __forceinline__ accscalar_t area_pixel_compute_scale(
    int input_size,
    int output_size,
    bool align_corners,
    const std::optional<double> scale) {
  if(align_corners) {
    if(output_size > 1) {
      return (accscalar_t)(input_size - 1) / (output_size - 1);
    }
    else {
      return static_cast<accscalar_t>(0);
    }
  }
  else{
    return compute_scales_value<accscalar_t>(scale, input_size, output_size);
  }
}

template <typename accscalar_t>
__host__ __forceinline__ accscalar_t compute_scales_value(
    const std::optional<double> scale,
    int64_t src_size,
    int64_t dst_size) {
  return (scale.has_value() && scale.value() > 0.) ? (accscalar_t)(1.0 / scale.value())
                                                   : (accscalar_t)src_size / dst_size;
}
```

关键设计点：
- align_corners=True：scale = (input_size - 1) / (output_size - 1)
- align_corners=False：
  - 如果用户提供了 scale 且 scale > 0：scale = 1.0 / user_scale
  - 否则：scale = input_size / output_size

### L3.3：CUDA kernel 调用配置

```cpp
// aten/src/ATen/native/cuda/UpSampleLinear1d.cu
static void upsample_linear1d_out_cuda_template(
    const Tensor& output,
    const Tensor& input,
    IntArrayRef output_size,
    bool align_corners,
    std::optional<double> scales) {
  int output_width = output_size[0];
  int input_width = input.size(2);
  output.zero_();

  const int num_kernels = output_width;
  const int num_threads = 512;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16,
      input.scalar_type(), "upsample_linear1d_out_frame", [&] {
        using accscalar_t = at::acc_type<scalar_t, true>;
        auto idata = input.packed_accessor64<const scalar_t, 3>();
        auto odata = output.packed_accessor64<scalar_t, 3>();
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(
          input_width, output_width, align_corners, scales);
        upsample_linear1d_out_frame<scalar_t, accscalar_t>
            <<<ceil_div(num_kernels, num_threads),
               num_threads,
               0,
               stream>>>(num_kernels, rwidth, align_corners, idata, odata);
      });
}
```

关键设计点：
- 支持数据类型：float32, float16, bfloat16
- 中间计算使用高精度类型（accscalar_t）：float16→float32, bfloat16→float32, float32→float32
- 输出先 zero_() 初始化
- kernel launch：grid = ceil_div(output_width, 512)，block = 512

## TensorFlow 分析

TensorFlow 中无直接对应的 `upsample_linear1d` 算子。TensorFlow 中类似功能通过 `tf.image.resize` 或 `tf.compat.v1.image.resize_bilinear` 实现，但这些是2D操作。1D上采样需要用户自行组合实现。

标注：TensorFlow 无此算子注册，仅分析 PyTorch。