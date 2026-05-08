# ApplyAdamWithAmsgradV2

AMSGrad 变种 Adam 优化器的单步参数更新算子（in-place）。

## 算法

```
m_new   = beta1 * m + (1 - beta1) * grad
v_new   = beta2 * v + (1 - beta2) * grad^2
vhat_new = max(vhat, v_new)
var_new = var - lr * m_new / (sqrt(vhat_new) + epsilon)
```

参考：Reddi et al., *On the Convergence of Adam and Beyond*, ICLR 2018。

`V2` 与 `V1` 的差别在于把 `lr / beta1 / beta2 / epsilon` 全部改成张量参数（而非编译期常量），
更适合 graph-level optimizer 调度。

## 接口

ACLNN 入口签名（5 Tensor + 6 aclScalar，3 个 Tensor 输出 inplace 共享 var/m/v/vhat 内存）：

```cpp
aclnnStatus aclnnApplyAdamWithAmsgradV2GetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *m,
    const aclTensor *v,
    const aclTensor *vhat,
    const aclScalar *beta1Power,
    const aclScalar *beta2Power,
    const aclScalar *lr,
    const aclScalar *beta1,
    const aclScalar *beta2,
    const aclScalar *epsilon,
    const aclTensor *grad,
    aclTensor *varOut,
    aclTensor *mOut,
    aclTensor *vOut,
    aclTensor *vhatOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnApplyAdamWithAmsgradV2(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

| 名称 | 类型 | shape | dtype | 说明 |
|------|------|-------|-------|------|
| var | Tensor | (P,) | float32 | 待更新参数（inplace） |
| m | Tensor | (P,) | float32 | 一阶矩（inplace） |
| v | Tensor | (P,) | float32 | 二阶矩（inplace） |
| vhat | Tensor | (P,) | float32 | 历史最大二阶矩（inplace） |
| beta1Power | Scalar | — | float | $\beta_1^t$（spec-required，本算子内不使用，由 graph 上层完成 bias correction） |
| beta2Power | Scalar | — | float | $\beta_2^t$（spec-required，本算子内不使用） |
| lr | Scalar | — | float | 学习率，必须 ≥ 0 |
| beta1 | Scalar | — | float | 一阶矩衰减系数，[0, 1) |
| beta2 | Scalar | — | float | 二阶矩衰减系数，[0, 1) |
| epsilon | Scalar | — | float | 数值稳定项，≥ 0 |
| grad | Tensor | (P,) | float32 | 当前梯度 |
| varOut | Tensor | (P,) | float32 | 更新后参数（inplace 共享 var 内存） |
| mOut | Tensor | (P,) | float32 | 更新后一阶矩（inplace） |
| vOut | Tensor | (P,) | float32 | 更新后二阶矩（inplace） |
| vhatOut | Tensor | (P,) | float32 | 更新后历史最大二阶矩（inplace） |

## 支持矩阵

| 项 | 取值 |
|----|------|
| dtype | DT_FLOAT |
| format | ND |
| 平台 | ascend950（arch35） |
| ParamType | REQUIRED |
| Inplace | varOut/mOut/vOut/vhatOut ↔ var/m/v/vhat |

## 实现要点

- **TilingKey**: `D_T x K_ALIGN`（`D_T=C_DT_FLOAT`，`K_ALIGN ∈ {0, 1}`）
- **多核切分**: 按 `var` 元素总数均分，per-core 元素数对齐到 32B/sizeof(T)
- **UB 切分**: `ubFactor` 由 platform UB size 减去保留量后按每元素字节数除得，对齐 256
- **DoubleBuffer**: input/output queues 均 `BUFFER_NUM=2`
- **Scalar prologue**: 6 个标量从 TilingData 直接读取（非 Kernel GM 加载）
- **epsilon floor**: Kernel 入口对 `epsilon < FLT_MIN` 兜底为 `FLT_MIN`，避免 0/0 → NaN
