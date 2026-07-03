# SwigluGroupGrad 算子 IR 定义汇总

## 1. PyTorch ATen IR（op-plugin yaml）

```
func: swiglu_group_backward(Tensor grad_output, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)
```

- 命名空间：`torch.ops.npu.swiglu_group_backward`
- 来源：op-plugin 仓 `op_plugin_functions.yaml`

## 2. Torch Custom IR（torch_extension JIT / experimental AOT）

```
swiglu_group_backward(Tensor grad_y, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor)
```

- 命名空间（JIT）：`torch.ops.cann_ops_nn.swiglu_group_backward`
- 命名空间（AOT）：`torch.ops.ascend_ops_nn.swiglu_group_backward`

## 3. GE 算子原型（op_graph REG_OP）

```cpp
REG_OP(SwigluGroupGrad)
    .INPUT(grad_y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(y_origin, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OUTPUT(grad_x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(grad_weight, TensorType({DT_FLOAT}))
    .ATTR(clamp_limit, Float, 0)
    .OP_END_FACTORY_REG(SwigluGroupGrad)
```

- 来源：`quant/swiglu_group_grad/op_graph/swiglu_group_grad_proto.h`
- 编译：`build.sh --opgraph` → `libproto_nn.so`

## 4. ACLNN C 接口

```c
aclnnStatus aclnnSwigluGroupGradGetWorkspaceSize(
    const aclTensor* gradY,
    const aclTensor* x,
    const aclTensor* weightOptional,
    const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional,
    const aclScalar* clampLimitOptional,
    const aclTensor* gradXOut,
    const aclTensor* gradWeightOutOptional,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSwigluGroupGrad(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

- 来源：`quant/swiglu_group_grad/op_api/aclnn_swiglu_group_grad.h`
- 编译：`build.sh --opapi` → `libopapi_nn.so`

## 5. 输入输出说明

| 参数 | 方向 | 类型 | 形状 | 必选 | 说明 |
|------|------|------|------|------|------|
| grad_y | 输入 | BF16/FP16/FP32 | (T, H) | 是 | 上游梯度 |
| x | 输入 | BF16/FP16/FP32 | (T, 2H) | 是 | 前向输入 |
| weight | 输入 | FP32 | (T, 1) | 否 | MoE 路由权重 |
| y_origin | 输入 | BF16/FP16/FP32 | (T, H) | 否 | 前向输出 |
| group_index | 输入 | INT64 | (G,) | 否 | 分组索引 |
| clamp_limit | 属性 | Float | 标量 | 否 | clamp 阈值，0=不 clamp |
| grad_x | 输出 | BF16/FP16/FP32 | (T, 2H) | 是 | x 的梯度 |
| grad_weight | 输出 | FP32 | (T, 1) | 否 | weight 的梯度 |

## 6. 各层 IR 对应关系

| 层 | 算子名 | 参数名差异 | 返回值差异 |
|----|--------|----------|----------|
| ATen IR (op-plugin) | `swiglu_group_backward` | `grad_output` | `(Tensor, Tensor?)` |
| Custom IR (JIT) | `swiglu_group_backward` | `grad_y` | `(Tensor, Tensor)` |
| Custom IR (AOT) | `swiglu_group_backward` | `grad_y` | `(Tensor, Tensor)` |
| GE 原型 (REG_OP) | `SwigluGroupGrad` | `grad_y` | 两个 OUTPUT |
| ACLNN C 接口 | `aclnnSwigluGroupGrad` | `gradY` / `gradXOut` | 输出参数 |

> 注：ATen IR 返回 `Tensor?`（可选），Custom IR 返回 `Tensor`（非可选）。实际无 weight 时返回空 tensor。
