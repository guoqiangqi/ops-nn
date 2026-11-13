# torch foreach_clamp_max 到 aclnn 的路由说明

## 1. 结论速查

`torch._foreach_clamp_max` / `torch._foreach_clamp_max_` 本身不直接调用 aclnn，而是由
op-plugin 的 `ForeachClampMaxKernelNpuOpApi.cpp` 转发到 `op_api::_foreach_minimum`。

语义对应关系：

```text
torch._foreach_clamp_max(x, scalar)      -> min(x, scalar) -> ForeachMinimum*
torch._foreach_clamp_min(x, scalar)      -> max(x, scalar) -> ForeachMaximum*
```

因此本文所有路径都落在 `ForeachMinimum*` 系列。

## 2. 快路径 aclnn

| torch API | op-plugin 入口 | 快路径 aclnn |
|---|---|---|
| `_foreach_clamp_max(list, Tensor[])` | `ForeachClampMaxKernelNpuOpApi.cpp:23` -> `_foreach_minimum` (`ForeachMinimumKernelNpuOpApi.cpp:83`) | `aclnnForeachMinimumList` |
| `_foreach_clamp_max_(list, Tensor[])` | `ForeachClampMaxKernelNpuOpApi.cpp:27` -> `_foreach_minimum_` (`:117`) | `aclnnForeachMinimumList` |
| `_foreach_clamp_max(list, Scalar)` | `ForeachClampMaxKernelNpuOpApi.cpp:32` -> `_foreach_minimum` (`:200`) | `aclnnForeachMinimumScalarV2` |
| `_foreach_clamp_max_(list, Scalar)` | `ForeachClampMaxKernelNpuOpApi.cpp:36` -> `_foreach_minimum_` (`:234`) | `aclnnForeachMinimumScalarV2` |
| `_foreach_clamp_max(list, Scalar[])` | `ForeachClampMaxKernelNpuOpApi.cpp:41` -> `_foreach_minimum` (`:262`) | `aclnnForeachMinimumScalarList` |
| `_foreach_clamp_max_(list, Scalar[])` | `ForeachClampMaxKernelNpuOpApi.cpp:45` -> `_foreach_minimum_` (`:300`) | `aclnnForeachMinimumScalarList` |

Scalar 重载的 V1/V2 关系：

```cpp
// ForeachMinimumKernelNpuOpApi.cpp:218 / :253
DO_COMPATIBILITY(aclnnForeachMinimumScalarV2, _foreach_minimum_v1(tensors, scalar));
```

- 正常情况下走 `aclnnForeachMinimumScalarV2`
- 只有 V2 符号不存在时，才回退到 `aclnnForeachMinimumScalar`
- `DO_COMPATIBILITY` 定义见 `op_plugin/utils/op_api_common.h:92`

## 3. 快路径门控

快路径不是无条件进入的，依次检查：

1. `is_support_nd_out`（SoC 门控）
2. `check_dtype_foreach`（dtype 门控）
3. `can_use_fast_route`（布局/设备/dtype 门控）

### 3.1 SoC 门控

`ForeachMinimumKernelNpuOpApi.cpp` 中：

- Scalar 重载（`:202` / `:237`）：

  ```cpp
  is_support_nd_out =
      SocVersion >= Ascend910B1 && SocVersion < Ascend310B1;
  ```

- List / ScalarList 重载（`:85` / `:119` / `:265` / `:303`）：

  ```cpp
  is_support_nd_out =
      (SocVersion >= Ascend910B1 && SocVersion < Ascend310B1) ||
      (SocVersion > Ascend310B4);
  ```

`NpuVariables.h` 中 `Ascend910B1 = 220`、`Ascend310B1 = 240`、`Ascend310B4 = 243`、`Ascend950 = 260`。

因此在 Ascend950 上：

- Scalar 重载：**不满足**，直接 slow fallback
- List / ScalarList 重载：**满足**，可继续走快路径判断

### 3.2 `can_use_fast_route`

定义在 PyTorch `ATen/native/ForeachUtils.h`：

- `can_use_fast_route`：`:245` / `:254`
- `check_fast_path_restrictions`：`:193`
- `_check_tensors_share_device_and_dtype`：`:95`
- 关键判断：`:104`

  ```cpp
  tensor.is_non_overlapping_and_dense()
  ```

所以：

- 连续 tensor：可能通过
- 非连续 view（如 `x[:, ::2]`）：一定不通过，走 slow fallback

### 3.3 dtype 门控

`check_dtype_foreach` 不满足时也会走 slow fallback，例如不支持的 dtype 或 scalar dtype 映射不匹配。

## 4. slow path 走哪个 aclnn

slow fallback 调用 PyTorch `foreach_tensor_clamp_max_*_kernel_slow`，其实现编译在
`libtorch_cpu.so` 中（源码为 `aten/src/ATen/native/ForeachOpsKernels.cpp`）。

反汇编确认的内部 dispatch：

| slow kernel | 内部 dispatch |
|---|---|
| `foreach_tensor_clamp_max_scalar_kernel_slow` | `at::_ops::clamp_max::call(Tensor, Scalar)` |
| `foreach_tensor_clamp_max_scalar_kernel_slow_` | `at::_ops::clamp_max_::call(Tensor&, Scalar)` |
| `foreach_tensor_clamp_max_scalarlist_kernel_slow` | `at::_ops::clamp_max::call` |
| `foreach_tensor_clamp_max_scalarlist_kernel_slow_` | `at::_ops::clamp_max_::call` |
| `foreach_tensor_clamp_max_list_kernel_slow` | `at::_ops::clamp_max_Tensor::call(Tensor, Tensor)` |
| `foreach_tensor_clamp_max_list_kernel_slow_` | `at::_ops::clamp_max_.Tensor` |

这些 `clamp_max` 在 NPU 上由 op-plugin 生成实现，映射见
`op_plugin/config/op_plugin_functions.yaml:1689-1736`：

| aten 调用 | aclnn |
|---|---|
| `clamp_max(Tensor, Scalar)` | `aclnnClampMax` |
| `clamp_max_(Tensor, Scalar)` | `aclnnInplaceClampMax` |
| `clamp_max.Tensor` | `aclnnClampMaxTensor` |
| `clamp_max_.Tensor` | `aclnnInplaceClampMaxTensor` |

所以 slow path 最终是：

| torch API slow path | 最终 aclnn |
|---|---|
| `_foreach_clamp_max(list, Scalar)` | 逐 tensor `aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar)` | 逐 tensor `aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Scalar[])` | 逐 tensor `aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar[])` | 逐 tensor `aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Tensor[])` | 逐 tensor `aclnnClampMaxTensor` |
| `_foreach_clamp_max_(list, Tensor[])` | 逐 tensor `aclnnInplaceClampMaxTensor` |

## 5. 连续/非连续完整矩阵

### 5.1 Ascend950（当前环境）

| torch API | 连续输入 | 非连续输入 |
|---|---|---|
| `_foreach_clamp_max(list, Scalar)` | slow：`aclnnClampMax` | slow：`aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar)` | slow：`aclnnInplaceClampMax` | slow：`aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Scalar[])` | **fast：`aclnnForeachMinimumScalarList`** | slow：`aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar[])` | **fast：`aclnnForeachMinimumScalarList`** | slow：`aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Tensor[])` | **fast：`aclnnForeachMinimumList`** | slow：`aclnnClampMaxTensor` |
| `_foreach_clamp_max_(list, Tensor[])` | **fast：`aclnnForeachMinimumList`** | slow：`aclnnInplaceClampMaxTensor` |

### 5.2 Ascend910B / A2 / A3（SoC 门控满足）

| torch API | 连续输入 | 非连续输入 |
|---|---|---|
| `_foreach_clamp_max(list, Scalar)` | **fast：`aclnnForeachMinimumScalarV2`** | slow：`aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar)` | **fast：`aclnnForeachMinimumScalarV2`** | slow：`aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Scalar[])` | **fast：`aclnnForeachMinimumScalarList`** | slow：`aclnnClampMax` |
| `_foreach_clamp_max_(list, Scalar[])` | **fast：`aclnnForeachMinimumScalarList`** | slow：`aclnnInplaceClampMax` |
| `_foreach_clamp_max(list, Tensor[])` | **fast：`aclnnForeachMinimumList`** | slow：`aclnnClampMaxTensor` |
| `_foreach_clamp_max_(list, Tensor[])` | **fast：`aclnnForeachMinimumList`** | slow：`aclnnInplaceClampMaxTensor` |

> 注意：V2 不存在时，Scalar 快路径回退到 `aclnnForeachMinimumScalar`（V1）。
> ScalarList 的 `scalars` 为空时也会走 slow path。

## 6. 验证证据

### 6.1 aclnn 直接验证

从当前 ops-nn 源码构建自定义包后，直接调用四个 aclnn，使用：

- view shape `{2,4}`
- stride `{8,2}`
- storage shape `{2,8}`
- 输出 storage 预填 `999`

结果：

```text
aclnnForeachMinimumScalar      non-contiguous in/out: PASS
aclnnForeachMinimumScalarV2    non-contiguous in/out: PASS
aclnnForeachMinimumList        non-contiguous in/out: PASS
aclnnForeachMinimumScalarList  non-contiguous in/out: PASS
```

说明四个 aclnn 本身都已支持非连续输入/输出。

### 6.2 torch gdb 追踪

在 `dlsym` 和 aclnn 符号上打断点：

```text
连续 scalarlist  -> HIT aclnnForeachMinimumScalarList
连续 list        -> HIT aclnnForeachMinimumList
非连续 scalarlist/list -> 无 HIT，走 fallback
scalar（连续/非连续）  -> 无 HIT，走 aclnnClampMax
```

### 6.3 torch 精度验证

`torch._foreach_clamp_max` / `_foreach_clamp_max_` 的 Scalar、ScalarList、List 三种重载，
inplace/outplace × fp32/fp16/bf16/int32 × 连续/非连续，共 64 组全部 PASS。

## 7. 如何让 torch 非连续输入也走 foreach aclnn

当前 aclnn 已支持非连续，但 torch 侧被 `can_use_fast_route` 拦住。可选方案：

1. 修改 op-plugin 的 `can_use_fast_route` 门控，允许非连续 tensor 进入快路径，重新编译 torch_npu。
2. 使用自定义 torch extension，直接调用 `aclnnForeachMinimumScalarV2` / `ScalarList` / `List`。
3. 直接调用 aclnn C API 验证或集成。

## 8. 源码索引

| 内容 | 路径 |
|---|---|
| torch clamp_max 转发 | `op-plugin/op_plugin/ops/opapi/ForeachClampMaxKernelNpuOpApi.cpp` |
| foreach minimum 实现 | `op-plugin/op_plugin/ops/opapi/ForeachMinimumKernelNpuOpApi.cpp` |
| aten -> aclnn 映射 | `op-plugin/op_plugin/config/op_plugin_functions.yaml:1689-1736` |
| `can_use_fast_route` | `torch/include/ATen/native/ForeachUtils.h:193-260` |
| `DO_COMPATIBILITY` | `op-plugin/op_plugin/utils/op_api_common.h:92` |
| slow kernel 声明 | `torch/include/ATen/ops/_foreach_clamp_max_native.h:20-32` |
