# cross_entropy_loss 代码走读报告（PyTorch）

## 代码调用流程图

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    L1["L1: torch.nn.functional.cross_entropy<br/>torch/nn/functional.py:3508"]
    L2["L2: cross_entropy_loss（CompositeImplicitAutograd）<br/>aten/src/ATen/native/native_functions.yaml:9445"]
    L3["L3: 组合分解 cross_entropy_loss_symint<br/>aten/src/ATen/native/LossNLL.cpp:632<br/>→ log_softmax + nll_loss 两个子算子"]
    L4a["L4a: log_softmax 子算子<br/>native_functions.yaml:3712/3724<br/>TORCH_IMPL_FUNC(log_softmax_cuda_out)<br/>aten/src/ATen/native/cuda/SoftMax.cu:1435"]
    L4b["L4b: nll_loss 子算子<br/>native_functions.yaml:11899/11913<br/>TORCH_IMPL_FUNC(nll_loss_forward_out_cuda)<br/>aten/src/ATen/native/cuda/Loss.cu:272"]
    L5a["L5a: softmax_warp_forward<br/>aten/src/ATen/native/cuda/PersistentSoftmax.cuh:74<br/>cunn_SoftMaxForward 系列<br/>aten/src/ATen/native/cuda/SoftMax.cu:730-990"]
    L5b["L5b: nll_loss_forward 系列 kernel<br/>aten/src/ATen/native/cuda/Loss.cu:165/187/223<br/>nll_loss2d 系列<br/>aten/src/ATen/native/cuda/NLLLoss2d.cu:52/84"]
    L1 -->|"torch._C._nn.cross_entropy_loss<br/>functional.py:3591"| L2 -->|"组合分发，无独立 kernel"| L3
    L3 -->|"at::log_softmax(x, 1, dtype)"| L4a --> L5a
    L3 -->|"at::nll_loss_nd_symint"| L4b --> L5b
```

**说明**：`cross_entropy_loss` 是 CompositeImplicitAutograd 算子（native_functions.yaml:9447-9448），自身无 kernel，在 ATen 层分解为 `log_softmax` 与 `nll_loss` 两个子算子（作为调用链路分析对象）。GPU kernel 为分析主对象，CPU kernel（golden 运行环境）一并给出。

---

## L1：Python API 层

```python
# 行号: 3508-3517, 文件: torch/nn/functional.py
def cross_entropy(                                     # 功能：交叉熵损失 Python 入口
    input: Tensor,
    target: Tensor,
    weight: Tensor | None = None,                      # 输入：可选的逐类权重 [C]
    size_average: bool | None = None,                  # 输入：已废弃，折算进 reduction
    ignore_index: int = -100,                          # 输入：被忽略的目标值（不计入损失/梯度）
    reduce: bool | None = None,                        # 输入：已废弃
    reduction: str = "mean",                           # 输入：none/mean/sum 归约方式
    label_smoothing: float = 0.0,                      # 输入：[0,1] 标签平滑系数
) -> Tensor:
```

实现主体仅做参数规范化后直通 C++ 绑定：

```python
# 行号: 3589-3599, 文件: torch/nn/functional.py
    if size_average is not None or reduce is not None:
        reduction = _Reduction.legacy_get_string(size_average, reduce)
        # 功能：兼容旧参数 size_average/reduce，统一为 reduction 字符串
    return torch._C._nn.cross_entropy_loss(
        input,
        target,
        weight,
        _Reduction.get_enum(reduction),                # 功能：字符串转枚举（none=0, mean=1, sum=2）
        ignore_index,
        label_smoothing,
    )                                                  # 输出：标量（mean/sum）或逐样本损失（none）
```

**调用链路**：`F.cross_entropy` → `torch._C._nn.cross_entropy_loss`（native_functions.yaml `python_module: nn` 指定的绑定路径）→ ATen `cross_entropy_loss_symint`

---

## L2：算子声明

主算子为组合算子，声明只含签名与组合分发，无 kernel dispatch：

```yaml
# 行号: 9445-9448, 文件: aten/src/ATen/native/native_functions.yaml
- func: cross_entropy_loss(Tensor self, Tensor target, Tensor? weight=None, int reduction=Mean, SymInt ignore_index=-100, float label_smoothing=0.0) -> Tensor
  python_module: nn                          # 功能：绑定暴露为 torch._C._nn.cross_entropy_loss
  dispatch:
    CompositeImplicitAutograd: cross_entropy_loss_symint
    # 注意：组合算子，无独立 CUDA/CPU kernel，自动微分公式由分解链路隐式推导
```

分解子算子声明（调用链路分析对象）：

```yaml
# 行号: 3712-3731, 文件: aten/src/ATen/native/native_functions.yaml
- func: log_softmax.int(Tensor self, int dim, ScalarType? dtype=None) -> Tensor
  variants: function, method                  # 功能：公开 log_softmax 接口
- func: _log_softmax(Tensor self, int dim, bool half_to_float) -> Tensor
  structured_delegate: _log_softmax.out       # 功能：结构化 kernel 委托到 .out 变体
- func: _log_softmax.out(Tensor self, int dim, bool half_to_float, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  dispatch:
    CUDA: log_softmax_cuda_out                # 功能：CUDA 后端映射目标（SoftMax.cu:1435）
    CPU: log_softmax_cpu_out                  # 功能：CPU 后端目标（SoftMax.cpp:330）
```

```yaml
# 行号: 11899-11925, 文件: aten/src/ATen/native/native_functions.yaml
- func: nll_loss(Tensor self, Tensor target, Tensor? weight=None, int reduction=Mean, SymInt ignore_index=-100) -> Tensor
  dispatch:
    CompositeImplicitAutograd: nll_loss_symint   # 功能：nll_loss 同为组合入口，转发 forward
- func: nll_loss_forward(Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index) -> (Tensor output, Tensor total_weight)
  structured_delegate: nll_loss_forward.output   # 功能：结构化正向，双输出（loss + total_weight）
- func: nll_loss_forward.output(...) -> (Tensor(a!), Tensor(b!))
  structured: True
  dispatch:
    CUDA: nll_loss_forward_out_cuda            # 功能：CUDA 后端目标（Loss.cu）
- func: nll_loss_backward(Tensor grad_output, Tensor self, Tensor target, Tensor? weight, int reduction, SymInt ignore_index, Tensor total_weight) -> Tensor
  structured_delegate: nll_loss_backward.grad_input   # 功能：反向独立成算子（链路说明，不展开）
```

**调用链路**：`cross_entropy_loss_symint`（组合）→ `at::log_softmax` → `_log_softmax.out`（structured，dispatch CUDA: log_softmax_cuda_out）；`at::nll_loss_nd_symint` → `nll_loss_forward.output`（structured，dispatch CUDA: nll_loss_forward_out_cuda）。

---

## L3：注册与类型

组合入口 `cross_entropy_loss_symint` 按输入形状与参数分三路（LossNLL.cpp:632-667）：

```cpp
// 行号: 632-667, 文件: aten/src/ATen/native/LossNLL.cpp
Tensor cross_entropy_loss_symint(
    const Tensor& self,
    const Tensor& target,
    const std::optional<Tensor>& weight,
    int64_t reduction,
    c10::SymInt ignore_index,
    double label_smoothing) {
  Tensor ret;
  if (self.sym_sizes() == target.sym_sizes()) {
    // 条件：输入与目标同形 → 概率软标签路径
    TORCH_CHECK(at::isFloatingType(target.scalar_type()), ...);   // 条件：target 必须为浮点
    TORCH_CHECK(ignore_index < 0, "ignore_index is not supported for floating point target");
    ret = cross_entropy_loss_prob_target(self, target, weight_, reduction, label_smoothing);
  } else if (label_smoothing > 0.0) {
    // 条件：类别索引标签 + 标签平滑路径
    TORCH_CHECK(label_smoothing <= 1.0, ...);
    ret = cross_entropy_loss_label_smoothing(self, target, weight_, reduction,
                                             std::move(ignore_index), label_smoothing);
  } else {
    // 功能：默认路径：类别索引标签 → log_softmax + nll_loss 组合
    auto class_dim = self.dim() == 1 ? 0 : 1;
    // 注意：类别维固定为 dim=1（1-D 输入为 dim=0），与 TF 的"最后一维"约定不同
    ret = at::nll_loss_nd_symint(
        at::log_softmax(self, class_dim, self.scalar_type()),
        // 功能：先算 log_softmax（dtype 保持输入类型，数值稳定性在子算子 kernel 内）
        target,
        weight,
        reduction,
        std::move(ignore_index));
  }
  return ret;
}
```

`nll_loss_nd_symint`（LossNLL.cpp:678-754）按维度路由：1D/2D → `nll_loss`；4D → `nll_loss2d`（[N,C,H,W] 语义分割场景）；3D/5D+ → view 成 4D 走 `nll_loss2d`。

类型分发在各子算子 kernel 内完成（GPU 路径）：

```cpp
// 行号: 1120-1122, 文件: aten/src/ATen/native/cuda/SoftMax.cu
AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
    input.scalar_type(), "host_softmax", [&] {
  using accscalar_t = acc_type<scalar_t, true>;
  // 功能：float/double/half/bfloat16 四类浮点实例化
  // 注意：accscalar_t 为累加类型，half/bfloat16 → float（精度提升策略）
```

```cpp
// 行号: 152-155, 文件: aten/src/ATen/native/cuda/Loss.cu
#define AT_DISPATCH_NLL_LOSS_INDEX_TYPES(TYPE, NAME, ...)                     \
  AT_DISPATCH_SWITCH(TYPE, NAME,                                              \
  AT_PRIVATE_CASE_TYPE_USING_HINT(at::ScalarType::Byte, index_t, __VA_ARGS__) \
  AT_PRIVATE_CASE_TYPE_USING_HINT(at::ScalarType::Long, index_t, __VA_ARGS__))
  // 功能：标签索引类型分发 uint8/int64 两类
```

---

## L4：OP 定义与封装

### log_softmax 子算子（structured kernel）

CUDA 实现入口 `TORCH_IMPL_FUNC(log_softmax_cuda_out)` 将模板参数注入通用 host_softmax：

```cpp
// 行号: 1435-1441, 文件: aten/src/ATen/native/cuda/SoftMax.cu
TORCH_IMPL_FUNC(log_softmax_cuda_out) (
  const Tensor &input,
  const int64_t dim,
  const bool half_to_float,
  const Tensor &output) {
  host_softmax<LogSoftMaxForwardEpilogue, LogSoftMaxForwardEpilogue, true, false>(
      input, dim, half_to_float, output);
  // 功能：is_log_softmax=true，输出=x-max-log(sum)；use_fast_softmax=false
}
```

log_softmax 输出的逐元素 epilogue（数值核心）：

```cpp
// 行号: 39-50, 文件: aten/src/ATen/native/cuda/SoftMax.cu
template<typename T, typename AccumT, typename OutT>
struct LogSoftMaxForwardEpilogue {
  __device__ __forceinline__ LogSoftMaxForwardEpilogue(AccumT max_input, AccumT sum)
    : max_input(max_input),  logsum(std::log(sum)) {}    // 功能：预计算 log(sum)，避免逐元素重复求对数

  __device__ __forceinline__ OutT operator()(T input) const {
    return static_cast<OutT>(input - max_input - logsum); // 输出：logp_ij = x_ij - m_i - log(s_i)
  }

  const AccumT max_input;
  const AccumT logsum;
};
```

CPU 侧 `TORCH_IMPL_FUNC(log_softmax_cpu_out)`（SoftMax.cpp:330-355）按 dim 位置路由到向量化 kernel：末维走 `log_softmax_lastdim_kernel`（SoftMaxKernel.cpp:986）→ `vec_host_softmax_lastdim`（SoftMaxKernel.cpp:615）→ `serial_vec_log_softmax_lastdim_range`（LogSoftmaxKernelImpl.h:45），非末维走 `log_softmax_kernel`。

### nll_loss 子算子（Meta 函数 + CPU frame）

Shape/dtype 推导（Meta）：

```cpp
// 行号: 37-89, 文件: aten/src/ATen/native/LossNLL.cpp（节选）
TORCH_META_FUNC(nll_loss_forward)
  (const Tensor& self, const Tensor& target, const OptionalTensorRef weight_opt,
   int64_t reduction, int64_t ignore_index) {
  TORCH_CHECK(self.dim() > 0 && self.dim() <= 2, "input tensor should be 1D or 2D");
  // 条件：nll_loss 仅接受 1D/2D（高维由 nll_loss_nd 转换）
  TORCH_CHECK(
      target.scalar_type() == kLong || target.scalar_type() == kByte,
      "expected target dtype to be Long or Byte, but got ", target.scalar_type());
  // 条件：标签必须 int64（CPU 额外允许 uint8）
  ...
  if (reduction == Reduction::None && n_dims == 2) {
    set_output_raw_strided(0, {batch_size}, {}, self.options());
    // 输出：reduction=none 且 2D 时输出 [batch]，其余输出标量
  } else {
    set_output_raw_strided(0, {}, {}, self.options());
  }
  set_output_raw_strided(1, {}, {}, self.options());   // 输出：total_weight 恒为标量
}
```

CPU 计算帧 `nll_loss_out_frame`（reduction 分支 + 级联求和）：

```cpp
// 行号: 165-213, 文件: aten/src/ATen/native/LossNLL.cpp（reduction=None 分支节选）
template <typename scalar_t, typename target_t>
void nll_loss_out_frame(...) {
  ...
  if (reduction == Reduction::None && n_dims == 2) {
    at::parallel_for(0, batch_size, 0, [&](int64_t start, int64_t end) {
      for (const auto i : c10::irange(start, end)) {
        const auto cur_target = target_acc[i];
        if (cur_target == ignore_index) {
          output_acc[i] = 0;                        // 输出：忽略样本 loss 记 0
          continue;
        }
        TORCH_CHECK_INDEX(cur_target >= 0 && cur_target < n_classes, ...);
        scalar_t cur_weight = weight_data != nullptr ? weight_data[cur_target]
                                                     : static_cast<scalar_t>(1);
        output_acc[i] = -input_acc[i][cur_target] * cur_weight;
        // 功能：loss_i = -w_{y_i} · logp_{i,y_i}（input 为 log_softmax 结果）
      }
    });
    return;
  }
```

```cpp
// 行号: 240-305, 文件: aten/src/ATen/native/LossNLL.cpp（归约分支节选）
  constexpr int64_t cascade_sum_num_levels = 8;      // 注意：8 级级联求和，降低长 batch 顺序累加误差
  const int64_t level_power =                        // 功能：按 batch 大小自适应每级跨度
      std::max(static_cast<int64_t>(4), utils::CeilLog2(batch_size) / cascade_sum_num_levels);
  ...
  scalar_t loss_partial_sums[cascade_sum_num_levels] = {0};
  for (const auto b : c10::irange(batch_size)) {
    const int64_t cur_target = target_data[b];
    if (cur_target == ignore_index) { ++num_ignored; continue; }   // 功能：统计被忽略样本
    const auto data = input_data[b * n_classes + cur_target];
    if (weight_data) {
      loss_partial_sums[0] -= data * weight_val;     // 功能：加权 loss 累加
      weight_partial_sums[0] += weight_val;
    } else {
      loss_partial_sums[0] -= data;
    }
    for (int64_t j = 0; j + 1 < cascade_sum_num_levels; ++j) { ... }
    // 功能：位掩码触发部分和向上一级进位（级联结构）
  }
  const scalar_t total_weight_val = !weight_data ?
    static_cast<scalar_t>(batch_size - num_ignored) : ...;   // 注意：mean 分母=非忽略样本数或权重和
  ...
  if (reduction == Reduction::Mean) {
    output_val /= total_weight_val;                  // 功能：mean = sum / total_weight
  }
```

空 batch 边界（LossNLL.cpp:218-229）：`target.numel()==0` 时 mean 归约填 NaN、sum 归约填 0。

---

## L5：Kernel 实现

### log_softmax 的 CUDA kernel（host_softmax 分派）

`host_softmax`（SoftMax.cu:1094-1262）按 `dim_size`（类别数 C）分四档，GPU 优先列出：

**档位 1（C ≤ 2048 且行字节 ≤ 8192）：warp 级 kernel（PersistentSoftmax.cuh）**

```cpp
// 行号: 1125-1134, 文件: aten/src/ATen/native/cuda/SoftMax.cu
          if (dim_size <= 2048 && dim_size*sizeof(scalar_t) <= 8192) {
            int64_t remaining = outer_size;
            int64_t chunk_size = (1L << 30L) / dim_size;
            while(remaining > 0) {
              dispatch_softmax_forward<scalar_t, scalar_t, accscalar_t, is_log_softmax, false>(
                output_ptr, input_ptr, dim_size, dim_size, std::min<int64_t>(remaining, chunk_size), nullptr);
              // 功能：warp softmax，每 chunk 最多 2^30 个样本，分批 launch
```

warp kernel 主体（一行驻留寄存器，仅 shuffle 归约）：

```cpp
// 行号: 73-118 + 121-217, 文件: aten/src/ATen/native/cuda/PersistentSoftmax.cuh（节选）
template <typename input_t, typename output_t, typename acc_t,
          int log2_elements, bool is_log_softmax, bool is_masked, int WARP_SIZE_PARAM>
__global__ void softmax_warp_forward(output_t *dst, const input_t *src,
                                     int batch_size, int stride, int element_count, ...) {
    constexpr int WARP_SIZE = ...;                  // 功能：min(next_pow2(C), warp 参数)
    constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
    constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;
    // 注意：小 C 时一个 warp 处理 2 个样本，提高占用率
    ...
    acc_t elements[WARP_BATCH][WARP_ITERATIONS];   // 功能：整行数据载入寄存器
    for (...) {
            if (element_index < batch_element_count) {
                elements[i][it] = src[i*element_count+it*WARP_SIZE];
            } else {
                elements[i][it] = -std::numeric_limits<acc_t>::infinity();
                // 注意：越界槽位填 -inf，保证 max/exp 语义正确
            }
    }
    ...
    warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Max>(max_value);
    // 功能：warp 内 max 归约（WARP_SHFL_XOR，见 PersistentSoftmax.cuh:39-51）
    ...
            if (is_log_softmax) {
                sum[i] += std::exp(elements[i][it] - max_value[i]);
                // 注意：减 max 防 exp 溢出；log 模式下 elements 保留原值
            }
    warp_reduce<acc_t, WARP_BATCH, WARP_SIZE, Add>(sum);   // 功能：warp 内 sum 归约
    ...
        if (is_log_softmax) sum[i] = std::log(sum[i]);
            dst[i*element_count+it*WARP_SIZE] = elements[i][it] - max_value[i] - sum[i];
            // 输出：logp = x - m - log(Σexp(x-m))
```

**档位 2-4（C > 2048）：block 级 kernel 家族（cunn_SoftMaxForward 系列）**

主分派逻辑（SoftMax.cu:1135-1209，同构于 half_to_float 分支 1213-1261）：

```cpp
// 行号: 1135-1208, 文件: aten/src/ATen/native/cuda/SoftMax.cu（节选）
            constexpr int ILP = sizeof(float4) / sizeof(scalar_t);   // 功能：向量化宽度（float4 对齐）
            ...
              dim3 block = SoftMaxForward_getBlockSize(dim_size);
              size_t smem_reduction_sz = block.x / at::cuda::warp_size() * sizeof(accscalar_t);
              // 功能：归约共享内存只需每 warp 一个槽位
              bool can_use_smem = static_cast<size_t>(dim_size) < max_elements_per_smem;
              can_use_smem &= !(reinterpret_cast<uintptr_t>(input_ptr) % ALIGN_BYTES);
              // 条件：行数据可完整驻留共享内存且 16 字节对齐
              int32_t potential_reg_cnt = potential_register_count(dim_size, block.x);
              if(potential_reg_cnt < 10){
                switch (potential_reg_cnt) {          // 功能：寄存器驻留版本，1-9 档展开
                  case 1: cunn_SoftMaxForwardReg<scalar_t, accscalar_t, scalar_t, Epilogue, int64_t, 1>
                            <<<grid, block, smem_reduction_sz, stream>>>(...); break;
                  ...
                }
              } else if (can_use_smem) {
                cunn_SoftMaxForwardSmem<ILP, ...><<<grid, block, smem_sz, stream>>>(...);
                // 功能：共享内存缓存整行输入
              } else {
                cunn_SoftMaxForward<ILP, ...><<<grid, block, smem_reduction_sz, stream>>>(...);
                // 功能：通用版本，直接读全局内存（ILP 向量化）
              }
```

通用版本 kernel 主体（一个 block 处理一个样本，两遍归约 + epilogue 写出）：

```cpp
// 行号: 760-794, 文件: aten/src/ATen/native/cuda/SoftMax.cu
template <int ILP, typename scalar_t, typename accscalar_t, typename outscalar_t,
          template <typename, typename, typename> class Epilogue>
__global__ void
cunn_SoftMaxForward(outscalar_t *output, const scalar_t *input, int classes)
{
  extern __shared__ unsigned char smem[];
  auto sdata = reinterpret_cast<accscalar_t*>(smem);

  // each block handles a sample in the mini-batch
  input += static_cast<int64_t>(blockIdx.x) * classes;   // 功能：blockIdx.x 对应 batch 维
  output += static_cast<int64_t>(blockIdx.x) * classes;

  const int shift = ((uint64_t)input) % ALIGN_BYTES / sizeof(scalar_t);
  // 注意：处理首地址非 16B 对齐的标量前缀（向量化对齐处理）

  // find the max
  accscalar_t threadMax = ilpReduce<MaxFloat, ILP, scalar_t, accscalar_t>(
    shift, input, classes, MaxFloat<scalar_t, accscalar_t>(),
    std::numeric_limits<accscalar_t>::lowest());        // 功能：线程束内 strided 扫描求局部 max
  accscalar_t max_k = blockReduceWarp<Max, accscalar_t>(sdata, threadMax, ...);
  // 功能：block 级 max 归约（warp 归约 + 共享内存跨 warp 归约）

  // reduce all values
  accscalar_t threadExp = ilpReduce<SumExpFloat, ILP, scalar_t, accscalar_t>(
    shift, input, classes, SumExpFloat<scalar_t, accscalar_t>(max_k),
    static_cast<accscalar_t>(0));                       // 功能：局部 Σexp(x-max)
  accscalar_t sumAll = blockReduceWarpInverse<Add, accscalar_t>(sdata, threadExp, ...);

  Epilogue<scalar_t, accscalar_t, outscalar_t> epilogue(max_k, sumAll);
  // 功能：LogSoftMaxForwardEpilogue → out = x - max - log(sum)

  if (shift == output_shift) {
    WriteFpropResultsVectorized<ILP, ...>(classes, shift, input, output, epilogue);
    // 功能：对齐时 float4 向量化写出
  } else {
    WriteFpropResults<ILP, ...>(classes, input, output, epilogue);
  }
}
```

寄存器驻留版本（cunn_SoftMaxForwardReg，SoftMax.cu:796-849）将整行元素保存在 `scalar_t reg[reg_cnt]` 中，避免第二遍全局内存读；共享内存版本（cunn_SoftMaxForwardSmem，SoftMax.cu:915 起）用 `__shared__` 缓存整行。

### nll_loss 的 CUDA kernel（Loss.cu）

reduction=none kernel（grid-stride，一线程一样本）：

```cpp
// 行号: 164-184, 文件: aten/src/ATen/native/cuda/Loss.cu
template <typename scalar_t, typename index_t>
__global__ void nll_loss_forward_no_reduce_cuda_kernel(
    int64_t batch_size, PackedTensorAccessor64<scalar_t, 2> input,
    const index_t* target, scalar_t* output, const scalar_t* weights,
    int64_t n_classes, int64_t ignore_index) {
  CUDA_KERNEL_LOOP(index, batch_size) {              // 功能：grid-stride 循环覆盖 batch
    index_t cur_target = target[index];
    if (cur_target == ignore_index) {
      output[index] = static_cast<scalar_t>(0);      // 输出：忽略样本 loss=0
      continue;
    }
    CHECK_INDEX_IN_CLASS(cur_target, n_classes);     // 安全：标签越界断言（设备侧）
    auto cur_weight = weights != nullptr ? weights[cur_target] : static_cast<scalar_t>(1);
    output[index] = -cur_weight * input[index][cur_target];
    // 功能：loss_i = -w_{y_i} · logp[i, y_i]
  }
}
```

2-D 归约 kernel（单 block，共享内存树归约，累加精度提升）：

```cpp
// 行号: 222-270, 文件: aten/src/ATen/native/cuda/Loss.cu
template <typename scalar_t, typename accscalar_t, typename index_t>
__global__ void nll_loss_forward_reduce_cuda_kernel_2d(
    scalar_t* output, scalar_t* total_weight, const scalar_t* input,
    const index_t* target, const scalar_t* weights, bool size_average,
    int64_t nframe, int64_t ndim, int64_t n_classes, int64_t ignore_index) {
  extern __shared__ unsigned char shmem[];            // 功能：动态共享内存
  accscalar_t* sh_inputs = reinterpret_cast<accscalar_t*>(shmem);
  accscalar_t* acc_weight = reinterpret_cast<accscalar_t*>(shmem + blockDim.x * sizeof(accscalar_t));

  sh_inputs[threadIdx.x] = static_cast<accscalar_t>(0);
  acc_weight[threadIdx.x] = static_cast<accscalar_t>(0);
  for (int i = threadIdx.x; i < nframe; i += blockDim.x) {
    index_t t = target[i];
    if (t != ignore_index) {
      CHECK_INDEX_IN_CLASS(t, n_classes);
      scalar_t cur_weight = weights != nullptr ? weights[t] : static_cast<scalar_t>(1);
      sh_inputs[threadIdx.x] -= input[i * ndim + t] * cur_weight;
      // 功能：线程局部累加 -w·logp（accscalar_t 高精度累加）
      acc_weight[threadIdx.x] += cur_weight;
    }
  }
  __syncthreads();                                    // 安全：barrier 确保局部和写入完成

  for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sh_inputs[threadIdx.x] += sh_inputs[threadIdx.x + stride];
      acc_weight[threadIdx.x] += acc_weight[threadIdx.x + stride];
    }                                                  // 功能：树形归约（每轮活跃线程减半）
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    *total_weight = static_cast<scalar_t>(acc_weight[0]);
    if (size_average) {
      *output = static_cast<scalar_t>(sh_inputs[0] / acc_weight[0]);
      // 输出：mean = Σ(-w·logp) / Σw
    } else {
      *output = static_cast<scalar_t>(sh_inputs[0]);  // 输出：sum = Σ(-w·logp)
    }
  }
}
```

launch 配置（线程数按 batch 自适应）：

```cpp
// 行号: 147-149, 文件: aten/src/ATen/native/cuda/Loss.cu
int nll_loss_threads(int64_t nframe){
  return std::clamp(1 << static_cast<int64_t>(std::round(std::log2(nframe/16))), 32, 1024);
  // 功能：nframe/16 取 2 的幂并夹在 [32, 1024]（每线程至少处理约 16 样本）
}

// 行号: 390-395, 文件: aten/src/ATen/native/cuda/Loss.cu
                int nthreads = nll_loss_threads(input.size(0));
                nll_loss_forward_reduce_cuda_kernel_2d<scalar_t, accscalar_t, index_t>
                    <<<1, nthreads, nthreads * sizeof(accscalar_t) * 2,
                       at::cuda::getCurrentCUDAStream()>>>(...);
                    // 功能：单 block launch，共享内存 = 2 × nthreads × sizeof(accscalar_t)
```

1-D 输入走单线程 kernel `nll_loss_forward_reduce_cuda_kernel_1d`（Loss.cu:186-220，`<<<1,1>>>`）：`output = -w_t · input[t]`，mean 时除以 `cur_weight`（weight=0 时输出 NaN）。

### nll_loss2d 的 CUDA kernel（4-D 输入，NLLLoss2d.cu）

```cpp
// 行号: 52-80, 文件: aten/src/ATen/native/cuda/NLLLoss2d.cu（no_reduce 版节选）
__global__ void nll_loss2d_forward_no_reduce_kernel(...) {
  int64_t batch_size = input.size(0);
  int64_t n_classes = input.size(1);
  int64_t H = input.size(2);
  int64_t W = input.size(3);
  CUDA_KERNEL_LOOP(index, n_threads) {
    const int64_t b = index % batch_size;             // 功能：展平索引解码 (b,h,w)
    const int64_t h = (index / batch_size) % H;
    const int64_t w = (index / (batch_size * H)) % W;
    int64_t cur_target = target[b][h][w];
    if (cur_target == ignore_index) { output[b][h][w] = 0; continue; }
    scalar_t value = input[b][cur_target][h][w];
    scalar_t cur_weight = weight != nullptr ? weight[cur_target] : 1;
    output[b][h][w] = -value * cur_weight;            // 功能：逐像素 loss = -w·logp
  }
}
```

归约版本（NLLLoss2d.cu:84-127）跨 block 用 `gpuAtomicAdd` 累加 output/total_weight，随后 `nll_loss2d_forward_size_average_kernel`（NLLLoss2d.cu:131-136）完成 `*output /= *total_weight` 的 mean 收尾。

### CPU kernel（golden 运行路径）

- log_softmax：`serial_vec_log_softmax_lastdim_range`（LogSoftmaxKernelImpl.h:45-107）——按 chunk 分三遍向量化：行 max 归约 → `log_softmax_sum`（map `exp(x-max)` + reduce sum，LogSoftmaxKernelImpl.h:20-30）→ `x - max - log(sum)` 写出；`vec_log_softmax_lastdim_chunk_size`（LogSoftmaxKernelImpl.h:33-42）以 GRAIN_SIZE/L1D 友好尺寸切块。
- nll_loss：`nll_loss_out_frame`（LossNLL.cpp:165-305，见 L4）。

### Kernel 分块与缓冲区示意

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    A["logits [N, C]"] --> B["log_softmax kernel<br/>每行：m=max → s=Σexp(x-m)<br/>logp = x - m - log(s)"]
    B --> C["logp [N, C]"]
    C --> D["nll_loss kernel<br/>gather: logp[i, y_i]"]
    D --> E["逐样本：loss_i = -w[y_i]·logp[i,y_i]<br/>y_i==ignore_index → 0"]
    E --> F{"reduction"}
    F -->|"none"| G["输出 [N]"]
    F -->|"sum"| H["Σ loss_i"]
    F -->|"mean"| I["Σ loss_i / total_weight<br/>（非忽略数或 Σw）"]
```

---

## 反向链路说明（不单独成报告）

`cross_entropy_loss` 为 CompositeImplicitAutograd，反向由子算子反向组合而成：`nll_loss_backward`（native_functions.yaml:11917-11925，dispatch CUDA: nll_loss_backward_out_cuda，Loss.cu:435 起；CPU 帧见 LossNLL.cpp:344-417，`grad_input[i][t] = -w_t · grad_output / total_weight`）与 `_log_softmax_backward_data`（native_functions.yaml:3733-3743，SoftMax.cu:1443 `host_softmax_backward<LogSoftMaxBackwardEpilogue, true>`，`gradIn = gradOut - exp(out)·Σ(gradOut·exp(out))`）。与 TF"forward 直接产出 backprop"不同，PyTorch 前向只出 loss，梯度在反向图执行时独立计算——这是两框架在算子边界划分上的核心架构差异。
