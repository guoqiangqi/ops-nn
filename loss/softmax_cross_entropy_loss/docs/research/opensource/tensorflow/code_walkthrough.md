# SparseSoftmaxCrossEntropyWithLogits 代码走读报告（TensorFlow）

## 代码调用流程图

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    L1["L1: sparse_softmax_cross_entropy_with_logits<br/>tensorflow/python/ops/nn_ops.py:4536"]
    L1b["L1 辅助: _sparse_softmax_cross_entropy_with_rank_2_logits<br/>tensorflow/python/ops/nn_ops.py:4505"]
    L1g["L1 底层绑定: gen_nn_ops.sparse_softmax_cross_entropy_with_logits<br/>（构建时自动生成，仓库未检出，见降级说明）"]
    L2["L2: REGISTER_OP(SparseSoftmaxCrossEntropyWithLogits)<br/>tensorflow/core/ops/nn_ops.cc:1336"]
    L3["L3: REGISTER_KERNEL_BUILDER<br/>CPU: float/double/half/bfloat16 × int32/int64<br/>GPU: float/half/bfloat16 × int32/int64<br/>tensorflow/core/kernels/sparse_xent_op.cc:129"]
    L4["L4: SparseSoftmaxXentWithLogitsOp::Compute()<br/>tensorflow/core/kernels/sparse_xent_op.cc:59"]
    L5["L5: SparseXentEigenImpl::Compute（Eigen kernel）<br/>tensorflow/core/kernels/sparse_xent_op.h:168<br/>GPU 行最大值: RowMaxReduction CUB 实现<br/>tensorflow/core/kernels/sparse_xent_op_gpu.cu.cc:36"]
    L1 --> L1b --> L1g --> L2 --> L3 --> L4 -->|"functor::SparseXentFunctor"| L5
```

**说明**：本报告以 `SparseSoftmaxCrossEntropyWithLogits`（labels 为类别索引，与 CANN SoftmaxCrossEntropyLoss 算子的 labels 语义最接近）为主要分析对象；稠密 one-hot 标签变体 `SoftmaxCrossEntropyWithLogits` 作为对照在末节给出关键差异。

**降级说明**：`tensorflow/python/ops/gen_nn_ops.py` 为 Bazel 构建时由 `nn_ops.cc` 的 REGISTER_OP 定义自动生成的绑定文件，源码仓中不存在该文件（检索确认 `tensorflow/python/ops/` 下无 `def sparse_softmax_cross_entropy_with_logits(` 的生成版本）。L1→L2 的桥接按 nn_ops.py:4529 的调用点与 TF 标准生成规则推定，不影响后续 L2→L5 分析。

---

## L1：Python API 层

v2 入口（`tf.nn.sparse_softmax_cross_entropy_with_logits`）与 v1 入口共用同一实现，v2 仅改签名为位置参数：

```python
# 行号: 4534-4536, 文件: tensorflow/python/ops/nn_ops.py
@tf_export(v1=["nn.sparse_softmax_cross_entropy_with_logits"])   # 功能：v1 API 导出
@dispatch.add_dispatch_support                                     # 功能：支持 dispatch 机制（TFE/编译器路径分发）
def sparse_softmax_cross_entropy_with_logits(                      # 输入：labels 类别索引、logits 未缩放分数
    labels=None,
    logits=None,
    name=None):
```

```python
# 行号: 4657-4659, 文件: tensorflow/python/ops/nn_ops.py
@tf_export("nn.sparse_softmax_cross_entropy_with_logits", v1=[])  # 功能：v2 API 导出（同名覆盖 v1）
@dispatch.add_dispatch_support
def sparse_softmax_cross_entropy_with_logits_v2(labels, logits, name=None):
    ...
    return sparse_softmax_cross_entropy_with_logits(              # 功能：直接复用 v1 实现
        labels=labels, logits=logits, name=name)
```

v1 实现主体（两入口共同路径）：非 2-D 输入先展平为 2-D，float16 提升为 float32 计算，最后恢复原形状：

```python
# 行号: 4588-4654, 文件: tensorflow/python/ops/nn_ops.py（节选关键行）
  _ensure_xent_args("sparse_softmax_cross_entropy_with_logits", labels, logits)
    # 功能：强制 labels/logits 以命名参数传入

    labels = ops.convert_to_tensor(labels)
    logits = ops.convert_to_tensor(logits)
    precise_logits = math_ops.cast(logits, dtypes.float32) if (dtypes.as_dtype(
        logits.dtype) == dtypes.float16) else logits
    # 注意：float16 输入提升为 float32 计算（混合精度路径），结果再 cast 回 float16

    if logits.get_shape().ndims == 2:                              # 条件：2-D 快速路径，免 reshape
      cost = _sparse_softmax_cross_entropy_with_rank_2_logits(
          precise_logits, labels, name=name)
      if logits.dtype == dtypes.float16:
        return math_ops.cast(cost, dtypes.float16)                 # 输出：float32 loss 转回 float16
      else:
        return cost

      # 以下为高维路径（>2 维）
      num_classes = array_ops.shape(logits)[array_ops.rank(logits) - 1]
      precise_logits = array_ops.reshape(precise_logits, [-1, num_classes])
      # 功能：logits 展平为 [batch', num_classes]
      labels = array_ops.reshape(labels, [-1])                     # 功能：labels 展平为 [batch']
      cost = _sparse_softmax_cross_entropy_with_rank_2_logits(
          precise_logits, labels, name=name)
      cost = array_ops.reshape(cost, labels_shape)                  # 输出：恢复原始 batch 形状
```

rank-2 快速路径内部按"确定性开关"二选一：

```python
# 行号: 4505-4531, 文件: tensorflow/python/ops/nn_ops.py
def _sparse_softmax_cross_entropy_with_rank_2_logits(logits, labels, name):
  if config.is_op_determinism_enabled():
    # 条件：开启 TF_DETERMINISTIC_OPS 时走组合确定性路径
    log_probs = log_softmax_v2(logits)                             # 功能：log_softmax 单独成算子（数值稳定）
    cost = math_ops.negative(array_ops.gather(log_probs, labels, batch_dims=1))
    # 功能：loss_i = -log_softmax(x_i)[y_i]（gather 按行取标签位置）
    nan_tensor = constant_op.constant(float("Nan"), dtype=logits.dtype)
    cost_all_nans = array_ops.broadcast_to(nan_tensor, array_ops.shape(cost))
    class_count = math_ops.cast(array_ops.shape(logits)[-1], labels.dtype)
    cost = array_ops.where(
        math_ops.logical_or(
            math_ops.less(labels, 0),
            math_ops.greater_equal(labels, class_count)), cost_all_nans, cost)
    # 注意：非法标签置 NaN，模拟 GPU kernel 行为（见 L5）
  else:
    cost, _ = gen_nn_ops.sparse_softmax_cross_entropy_with_logits(  # 功能：默认路径，调用原生算子
        logits, labels, name=name)
    # 注意：第二个输出 backprop 在前向 API 中被丢弃，仅供反向注册函数使用
  return cost
```

**调用链路**：`tf.nn.sparse_softmax_cross_entropy_with_logits` → `_sparse_softmax_cross_entropy_with_rank_2_logits` → `gen_nn_ops.sparse_softmax_cross_entropy_with_logits`（生成绑定）→ C++ Op `SparseSoftmaxCrossEntropyWithLogits`

---

## L2：算子声明

```cpp
// 行号: 1336-1357, 文件: tensorflow/core/ops/nn_ops.cc
REGISTER_OP("SparseSoftmaxCrossEntropyWithLogits")   // 功能：声明稀疏交叉熵算子接口
    .Input("features: T")                           // 输入：logits，形状 [batch_size, num_classes]
    .Input("labels: Tlabels")                       // 输入：类别索引，形状 [batch_size]，非 one-hot
    .Output("loss: T")                               // 输出：每样本损失，形状 [batch_size]
    .Output("backprop: T")                           // 输出：梯度（softmax(x)-onehot(y)），形状同 features
    .Attr("T: {half, bfloat16, float, double}")      // 条件：logits 支持的浮点类型集合
    .Attr("Tlabels: {int32, int64} = DT_INT64")      // 条件：标签索引类型，默认 int64
    .SetShapeFn([](InferenceContext* c) {
      ShapeHandle features;
      ShapeHandle labels;
      TF_RETURN_IF_ERROR(c->WithRank(c->input(0), 2, &features));  // 条件：features 必须为 2-D
      TF_RETURN_IF_ERROR(c->WithRank(c->input(1), 1, &labels));     // 条件：labels 必须为 1-D
      DimensionHandle batch_size;
      TF_RETURN_IF_ERROR(
          c->Merge(c->Dim(features, 0), c->Dim(labels, 0), &batch_size));
      // 条件：两输入第 0 维必须一致
      TF_RETURN_IF_ERROR(c->ReplaceDim(features, 0, batch_size, &features));
      c->set_output(0, c->Vector(batch_size));       // 输出：loss 形状 [batch_size]
      c->set_output(1, features);                    // 输出：backprop 形状 [batch_size, num_classes]
      return absl::OkStatus();
    });
```

与 CANN SoftmaxCrossEntropyLoss 的语义对齐要点：`features` ↔ `scores`，`labels` ↔ `labels`（INT32/INT64 类别索引），`loss` ↔ `loss`，`backprop` ↔ `log_prop` 语义不同（backprop 是 dL/dx，CANN 的 log_prop 是 log_softmax 中间结果）。TF 无 `ignore_index`/`reduction`/`weights` 属性：reduction 由上层 Python（如 `tf.reduce_mean`）完成，非法标签处理见 L4/L5。

---

## L3：注册与类型

kernel 注册位于实现文件底部（REGISTER 宏展开为 REGISTER_KERNEL_BUILDER）：

```cpp
// 行号: 129-152, 文件: tensorflow/core/kernels/sparse_xent_op.cc
#define REGISTER(Dev, T, Index)                        \
  REGISTER_KERNEL_BUILDER(                            \
      Name("SparseSoftmaxCrossEntropyWithLogits")     \  // 功能：绑定算子名
          .Device(DEVICE_##Dev)                       \  // 条件：CPU 或 GPU 设备
          .TypeConstraint<T>("T")                      \  // 条件：浮点类型实例化
          .TypeConstraint<Index>("Tlabels"),           \  // 条件：标签索引类型实例化
      SparseSoftmaxXentWithLogitsOp<Dev##Device, T, Index>);  // 输出：关联 OpKernel 模板实例
REGISTER(CPU, float, int32_t)          // 功能：CPU float × int32
REGISTER(CPU, float, int64_t)
REGISTER(CPU, double, int32_t)
REGISTER(CPU, double, int64_t)
REGISTER(CPU, Eigen::half, int32_t)
REGISTER(CPU, Eigen::half, int64_t)
REGISTER(CPU, bfloat16, int32_t)
REGISTER(CPU, bfloat16, int64_t)

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
REGISTER(GPU, float, int32_t)          // 功能：GPU float × int32
REGISTER(GPU, float, int64_t)
REGISTER(GPU, Eigen::half, int32_t)
REGISTER(GPU, Eigen::half, int64_t)
REGISTER(GPU, Eigen::bfloat16, int32_t)
REGISTER(GPU, Eigen::bfloat16, int64_t)
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
```

类型差异：CPU 额外注册 `double`；GPU 不支持 `double`。TF 这里未用 `TF_CALL_*` 批量宏而是手写 8+8 条注册（与稠密版 xent_op.cc 使用 `TF_CALL_half/float/double/bfloat16` 宏不同）。

GPU 侧模板显式实例化（生成绑定之外，CUDA 编译单元单独实例化 functor/generator 模板）：

```cpp
// 行号: 73-83, 文件: tensorflow/core/kernels/sparse_xent_op_gpu.cu.cc
#define REGISTER(Index)                                                      \
  template struct functor::SparseXentFunctor<GPUDevice, float, Index>;       \  // 功能：实例化 GPU functor（float）
  template class generator::SparseXentGradGenerator<float, Index>;           \
  template struct functor::SparseXentFunctor<GPUDevice, Eigen::half, Index>; \  // 功能：实例化 GPU functor（half）
  template class generator::SparseXentGradGenerator<Eigen::half, Index>;     \
  template struct functor::SparseXentFunctor<GPUDevice, Eigen::bfloat16,     \
                                             Index>;                         \
  template class generator::SparseXentGradGenerator<Eigen::bfloat16, Index>;    // 输出：float/half/bf16 三类浮点
REGISTER(int32_t)
REGISTER(int64_t)
```

---

## L4：OP 定义与封装

OpKernel 子类，负责输入校验、输出内存规划、调用 functor：

```cpp
// 行号: 53-112, 文件: tensorflow/core/kernels/sparse_xent_op.cc
template <typename Device, typename T, typename Index>
class SparseSoftmaxXentWithLogitsOp : public OpKernel {      // 功能：算子 Kernel 类
 public:
  explicit SparseSoftmaxXentWithLogitsOp(OpKernelConstruction* context)
      : OpKernel(context) {}                                 // 注意：无额外属性需提取

  void Compute(OpKernelContext* context) override {
    const Tensor& logits = context->input(0);                // 输入：features（logits）
    const Tensor& labels = context->input(1);                // 输入：labels（类别索引）
    OP_REQUIRES(context, TensorShapeUtils::IsMatrix(logits.shape()),
                absl::InvalidArgumentError(...));            // 条件：logits 必须 2-D
    OP_REQUIRES(context, TensorShapeUtils::IsVector(labels.shape()),
                absl::InvalidArgumentError(...));            // 条件：labels 必须 1-D
    OP_REQUIRES(context, logits.dim_size(0) == labels.dim_size(0),
                absl::InvalidArgumentError(...));           // 条件：batch 维一致
    OP_REQUIRES(context, logits.dim_size(1) > 0,
                absl::InvalidArgumentError(...));           // 条件：num_classes >= 1

    if (std::is_same<Device, GPUDevice>::value) {
      OP_REQUIRES(
          context, !OpDeterminismRequired(),
          absl::UnimplementedError(...));                   // 条件：GPU 路径非确定性，开启确定性要求时报错
    }

    Tensor scratch;
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   labels.shape(), &scratch));
    // 功能：分配 [batch] 临时张量（存行最大值/行和），不占输出位

    Tensor* loss_out = nullptr;
    OP_REQUIRES_OK(context, context->forward_input_or_allocate_output(
                                {1}, 0, labels.shape(), &loss_out));
    // 注意：loss 输出可复用 labels 输入内存（labels 用完即弃）
    Tensor* back_out = nullptr;
    OP_REQUIRES_OK(context, context->forward_input_or_allocate_output(
                                {0}, 1, logits.shape(), &back_out));
    // 注意：backprop 输出可复用 logits 输入内存（in-place 化）

    if (logits.dim_size(0) > 0) {                            // 条件：空 batch 时跳过计算
      if (std::is_same<Device, CPUDevice>::value) {
        OP_REQUIRES_OK(
            context, CheckInvalidLabelIndex<Index>(labels, logits.dim_size(1)));
        // 注意：CPU 预检非法标签（负数或 >= num_classes 直接报错）
      }
      functor::SparseXentFunctor<Device, T, Index> functor;
      functor(context, logits.matrix<T>(), labels.vec<Index>(),
              scratch.vec<T>(), loss_out->vec<T>(), back_out->matrix<T>());
      // 功能：进入 L5 kernel（Eigen 表达式实现）
    }
  }
};
```

CPU 非法标签检查（GPU 不做前置检查，由 kernel 产生 NaN）：

```cpp
// 行号: 35-51, 文件: tensorflow/core/kernels/sparse_xent_op.cc
template <typename Index>
absl::Status CheckInvalidLabelIndex(const Tensor& labels, int64_t max_index) {
  if (labels.NumElements() == 0) return absl::OkStatus();    // 条件：空标签直接通过
  const auto label_values = labels.vec<Index>();
  int64_t bad_index;
  auto min_max_dim_value = std::minmax_element(
      label_values.data(), label_values.data() + label_values.size());
  if (*min_max_dim_value.first < 0 || *min_max_dim_value.second >= max_index) {
    bad_index = (*min_max_dim_value.first < 0) ? *min_max_dim_value.first
                                               : *min_max_dim_value.second;
    return absl::InvalidArgumentError(absl::StrCat(
        "Received a label value of ", bad_index,
        " which is outside the valid range of [0, ", max_index, ").  ..."));
    // 输出：CPU 抛 InvalidArgument，含越界值详情
  }
  return absl::OkStatus();
}
```

CPU functor 特化仅做转发：

```cpp
// 行号: 116-127, 文件: tensorflow/core/kernels/sparse_xent_op.cc
namespace functor {
template <typename T, typename Index>
struct SparseXentFunctor<CPUDevice, T, Index> {
  void operator()(OpKernelContext* ctx, ...) {
    SparseXentEigenImpl<CPUDevice, T, Index>::Compute(ctx, logits, labels,
                                                      scratch, loss, backprop);
    // 功能：转发到 Eigen 实现（与 GPU 共用同一份，见 L5）
  }
};
}
```

---

## L5：Kernel 实现

### kernel 总体结构（Eigen 表达式，CPU/GPU 同源）

核心实现为 `SparseXentEigenImpl::Compute`，CPU 与 GPU 共用（GPU 仅行最大值归约替换为 CUB 实现）：

```cpp
// 行号: 166-226, 文件: tensorflow/core/kernels/sparse_xent_op.h
template <typename Device, typename T, typename Index>
struct SparseXentEigenImpl {
  static void Compute(OpKernelContext* ctx,
                      typename TTypes<T>::ConstMatrix logits,
                      typename TTypes<Index>::ConstVec labels,
                      typename TTypes<T>::Vec scratch,
                      typename TTypes<T>::Vec loss,
                      typename TTypes<T>::Matrix backprop) {
    // NOTE(touts): This duplicates some of the computations in softmax_op
    // because we need the intermediate (logits -max(logits)) values to
    // avoid a log(exp()) in the computation of the loss.
    // 注意：刻意复用 (logits - max) 中间量，避免 loss 中出现 log(exp(...))

    const int batch_size = logits.dimension(kBatchDim);   // 功能：batch 维大小
    const int num_classes = logits.dimension(kClassDim);  // 功能：类别维大小

    // scratch = max_logits along classes.
    RowMaxReduction<Device, T>::Compute(ctx, logits, scratch);
    // 功能：第 1 步，行最大值 m_i = max_j x_ij，写入 scratch

    Device d = ctx->eigen_device<Device>();
    // backprop = logits - max_logits.
    To32Bit(backprop).device(d) =
        To32Bit(logits) -
        To32Bit(scratch).reshape(batch_by_one).broadcast(one_by_class);
    // 功能：第 2 步，z_ij = x_ij - m_i（减最大值防 exp 溢出），写入 backprop 缓冲

    // scratch = sum(exp(logits - max_logits)) along classes.
    To32Bit(scratch).device(d) = To32Bit(backprop).exp().sum(along_class);
    // 功能：第 3 步，s_i = Σ_j exp(z_ij)，覆盖 scratch

    generator::SparseXentLossGenerator<T, Index> sparse_xent_loss_gen(
        sparse_xent_helpers::To32BitConst<T>(backprop),
        sparse_xent_helpers::To32BitConst<T>(scratch), To32Bit(labels),
        backprop.dimension(1) /* max_depth */);
    To32Bit(loss).device(d) =
        To32Bit(backprop).generate(sparse_xent_loss_gen).sum(along_class);
    // 功能：第 4 步，逐元素生成 loss 分量并沿类别维求和：
    //   loss_i = Σ_j (log(s_i) - z_{i,y_i}) * 1{j == y_i} = log(s_i) - z_{i,y_i}

    // backprop: prob - labels, where
    //   prob = exp(logits - max_logits) / sum(exp(logits - max_logits))
    To32Bit(backprop).device(d) = To32Bit(backprop).exp();
    // 功能：第 5 步，backprop 就地转换为 e_ij = exp(z_ij)
    generator::SparseXentGradGenerator<T, Index> sparse_xent_grad_gen(
        sparse_xent_helpers::To32BitConst<T>(backprop),
        sparse_xent_helpers::To32BitConst<T>(scratch), To32Bit(labels),
        backprop.dimension(1) /* max_depth */);
    To32Bit(backprop).device(d) =
        To32Bit(backprop).generate(sparse_xent_grad_gen);
    // 功能：第 6 步，backprop_ij = e_ij / s_i - 1{j == y_i} = softmax(x_i)_j - 1{j==y_i}
  }
};
```

### 逐元素生成器（loss 与梯度）

```cpp
// 行号: 56-87, 文件: tensorflow/core/kernels/sparse_xent_op.h
template <typename T, typename Index>
class SparseXentLossGenerator {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE T
  operator()(const Eigen::array<int, 2>& coords) const {
    const int batch = coords[0];                          // 功能：当前行号
    const int depth = coords[1];                          // 功能：当前列号
    const Index label = tensorflow::internal::SubtleMustCopy(labels_(batch));
    if (!FastBoundsCheck(label, max_depth_)) {
      return Eigen::NumTraits<T>::quiet_NaN();           // 注意：GPU 上非法标签产生 NaN（不报错）
    }
    return TF_PREDICT_FALSE(label == depth)
               ? (Eigen::numext::log(sum_exp_logits_(batch)) - logits_(coords))
               : T(0.0);                                  // 功能：仅 j==y_i 处贡献 (log s_i - z_{i,y_i})
  };
};

// 行号: 96-126, 文件: tensorflow/core/kernels/sparse_xent_op.h
template <typename T, typename Index>
class SparseXentGradGenerator {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE T
  operator()(const Eigen::array<int, 2>& coords) const {
    const int batch = coords[0];
    const int depth = coords[1];
    const Index label = tensorflow::internal::SubtleMustCopy(labels_(batch));
    if (!FastBoundsCheck(label, max_depth_)) {
      return Eigen::NumTraits<T>::quiet_NaN();           // 注意：非法标签梯度同样置 NaN
    }
    T subtract = TF_PREDICT_FALSE(depth == label) ? T(1.0) : T(0.0);
    return exp_logits_(coords) / sum_exp_logits_(batch) - subtract;
    // 功能：softmax 分子/分母 - one-hot 指示
  };
};
```

注意：两个 generator 的构造入参 `logits_`/`exp_logits_` 此时实际持有的是 `z = x - max`（第 4/6 步传入的 backprop 缓冲），因此 loss 分量精确等于 `log(s_i) - z_{i,y_i}`。

### GPU 行最大值归约（CUB 实现）

GPU 侧唯一的差异点是行最大值由 CUB 归约原语完成（其余表达式 Eigen 自动生成 CUDA kernel）：

```cpp
// 行号: 35-56, 文件: tensorflow/core/kernels/sparse_xent_op_gpu.cu.cc
template <typename T>
struct RowMaxReduction<GPUDevice, T> {
  static inline void Compute(OpKernelContext* ctx,
                             typename TTypes<T>::ConstMatrix logits,
                             typename TTypes<T>::Vec maximum) {
    const int rows = logits.dimension(kBatchDim);        // 功能：batch 行数
    const int cols = logits.dimension(kClassDim);        // 功能：类别列数
    typedef const Eigen::array<TTypes<float>::Tensor::Index, 1>& ReductionAxes;
    Constants<GPUDevice> constants;
    gpuprim::Max op;                                      // 功能：CUB Max 归约算子
    functor::ReduceImpl<T, gpuprim::Max, T*, const T*, ReductionAxes>(
        ctx, maximum.data(), logits.data(), 2, rows, cols, 1, 1, constants.kOne,
        op);                                              // 输出：[rows,1] 行最大值
  }
};

// 行号: 60-69, 文件: tensorflow/core/kernels/sparse_xent_op_gpu.cu.cc
template <typename T, typename Index>
struct SparseXentFunctor<GPUDevice, T, Index> {
  void operator()(...) {
    SparseXentEigenImpl<GPUDevice, T, Index>::Compute(ctx, logits, labels,
                                                      scratch, loss, backprop);
    // 功能：GPU 也复用同一份 Eigen 实现（表达式模板在 GPU 上下文编译）
  }
};
```

### Kernel 分块与缓冲区示意

无显式 `<<<grid, block>>>` 配置（Eigen 表达式模板自动生成并 launch kernel），数据按行划分：

```mermaid
%%{init: { 'htmlLabels': true} }%%
graph TD
    A["logits [B, C]"] --> B["RowMaxReduction<br/>每行求 max → scratch[B]"]
    B --> C["z = logits - max 广播<br/>backprop[B,C] 就地写入"]
    C --> D["exp(z) 沿列求和 → s[B]<br/>覆盖 scratch"]
    D --> E["LossGenerator 逐元素<br/>(log s - z[i,y_i])·1{j==y_i}<br/>沿列归约 → loss[B]"]
    C --> F["backprop 就地 = exp(z)"]
    F --> G["GradGenerator 逐元素<br/>exp(z)/s - 1{j==y_i}<br/>backprop[B,C]"]
```

缓冲区复用要点：`scratch`（[B]）先存行最大值再存行和；`backprop`（[B,C]）依次存 z、exp(z)、最终梯度，全程 in-place。

---

## 对照：稠密变体 SoftmaxCrossEntropyWithLogits（one-hot 标签）

```cpp
// 行号: 1304-1334, 文件: tensorflow/core/ops/nn_ops.cc
REGISTER_OP("SoftmaxCrossEntropyWithLogits")
    .Input("features: T")                 // 输入：logits
    .Input("labels: T")                   // 输入：one-hot/概率分布标签，类型同 T
    .Output("loss: T")                    // 输出：每样本损失
    .Output("backprop: T")                // 输出：softmax(x) - labels
    .Attr("T: {half, bfloat16, float, double}")
    .SetShapeFn([](InferenceContext* c) {
      ...
      TF_RETURN_IF_ERROR(BroadcastBinaryOpOutputShapeFn(c, 1));
      // 注意：允许 logits/labels 广播对齐（稀疏版不允许，两输入形状关系更强）
    });
```

稠密版 kernel `XentEigenImpl::Compute`（行号: 51-110, 文件: tensorflow/core/kernels/xent_op.h）与稀疏版同构，仅 loss 生成方式不同——标签是完整概率分布而非索引：

```cpp
// 行号: 82-108, 文件: tensorflow/core/kernels/xent_op.h（节选）
    // max_logits along classes.
    scratch.reshape(batch_only).device(d) =
        logits.broadcast(logits_bcast).maximum(along_class);   // 功能：行最大值
    // logits - max_logits.
    backprop.device(d) =
        logits.broadcast(logits_bcast) - scratch.broadcast(one_by_class);
    // sum(exp(logits - max_logits)) along classes.
    scratch.reshape(batch_only).device(d) = backprop.exp().sum(along_class);
    // 功能：行和 s_i
    loss.device(d) = (labels.broadcast(labels_bcast) *
                      (scratch.log().eval().broadcast(one_by_class) - backprop))
                         .eval()
                         .sum(along_class);
    // 功能：loss_i = Σ_j l_ij · (log s_i - z_ij)，支持软标签加权
    backprop.device(d) = (backprop.exp() / scratch.broadcast(one_by_class)) -
                         labels.broadcast(labels_bcast);
    // 功能：backprop_ij = softmax(x_i)_j - l_ij
```

Python 封装对照：`softmax_cross_entropy_with_logits`（nn_ops.py:4442，v1 已废弃，对 labels 做 stop_gradient）、`softmax_cross_entropy_with_logits_v2`（nn_ops.py:4246 声明、实现体在 nn_ops.py:4310 `softmax_cross_entropy_with_logits_v2_helper`，labels 参与反传；float16/bfloat16 提升为 float32 计算后转回，见 nn_ops.py:4372-4377、4425-4426）。

OpKernel 注册与入口：`SoftmaxXentWithLogitsOp::Compute`（xent_op.cc:41-106），CPU 用 `TF_CALL_half/float/double/bfloat16` 宏注册（xent_op.cc:135-143），GPU 用 `TF_CALL_GPU_NUMBER_TYPES`（xent_op.cc:148-154），并支持 logits/labels 广播（BCast，xent_op.cc:52-62）。

---

## 与自动微分的关系：forward 返回 backprop 的设计

TF 这两个算子 forward 同时输出 `loss` 和 `backprop`（局部梯度），是因为 softmax 交叉熵的解析梯度形式极简（`softmax(x) - onehot(y)`），前向计算中必然会得到 softmax 概率，顺势输出可直接省去反向阶段的整次重算。反向注册函数（nn_grad.py:591 `_SparseSoftmaxCrossEntropyWithLogitsGrad`、nn_grad.py:566 `_SoftmaxCrossEntropyWithLogitsGrad`）直接消费该输出：

```python
# 行号: 591-603, 文件: tensorflow/python/ops/nn_grad.py
@ops.RegisterGradient("SparseSoftmaxCrossEntropyWithLogits")
def _SparseSoftmaxCrossEntropyWithLogitsGrad(op: ops.Operation,
                                             grad_loss,
                                             grad_grad):
  """Gradient function for SparseSoftmaxCrossEntropyWithLogits."""
  # grad_loss is the backprop for cost, and we multiply it with the gradients
  # (which is output[1])
  # grad_grad is the backprop for softmax gradient.
  # There is no gradient for the labels
  #
  # Second derivative is just softmax derivative w.r.t. logits.
  softmax_grad = op.outputs[1]                     # 输入：复用 forward 第二输出 backprop
  grad = _BroadcastMul(grad_loss, softmax_grad)    # 功能：链式法则 grad_loss × (softmax - onehot)
```

即反向图中的乘法节点直接引用 forward 节点的 `backprop` 输出，labels 无梯度。这一设计与 PyTorch"前向只出 loss、反向独立成算子（nll_loss_backward）"形成架构对照（详见 pytorch 框架报告）。
