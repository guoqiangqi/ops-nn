# aclnnLambApplyOptimizerAssign

> 与 `<workdir>/docs/REQUIREMENTS.md` 等价对齐；dtype 矩阵 / shape 约束 / 精度阈值字段值与需求文档**完全一致**。

---

## 产品支持情况

| 产品 | 是否支持 | 备注 |
|------|---------|------|
| Atlas A5 推理系列 / Ascend 950PR (arch35 / DAV_3510)        | ✅ 主目标   | 本算子目标平台 |
| Atlas A5 训练系列 / Ascend 950DT (arch35 / DAV_3510)        | ⚠️ 待评估   | 同 arch35 架构，预计兼容；§-2 阶段不锁定，留待 §0 环境探测后确认 |
| Atlas A2 / A3 训练推理系列 / Ascend 910B / 910_93 (DAV_2201) | ❌ 不支持 | 本算子按 arch35 RegBase VF 链设计；如需 A2/A3 支持，需走非本 skill 路线另行设计 |
| Ascend 310P / 310B / 910 (旧代际)                            | ❌ 不支持 | 同上 |

---

## 功能说明

- **算子功能**：LAMB（Layer-wise Adaptive Moments optimizer for Batch training）优化器的单步融合算子；融合 12 输入 / 3 输出的优化器状态更新（一阶动量 next_m、二阶动量 next_v）+ bias correction + 带 weight_decay 的更新方向计算。

- **计算公式**：

```
next_v = beta_2 * inputv + (1 - beta_2) * grad * grad
next_m = beta_1 * inputm + (1 - beta_1) * grad

beta1_correction = 1 - exp(steps * log(beta_1))
beta2_correction = 1 - exp(steps * log(beta_2))

next_m_unbiased = next_m / beta1_correction
next_v_unbiased = next_v / beta2_correction

update = next_m_unbiased / (sqrt(next_v_unbiased) + epsilon)
       + do_use_weight * weight_decay_rate * input_param

m_out  = next_m
v_out  = next_v
```

- **NumPy 广播规则**：4 个主张量 `grad / inputv / inputm / input_param` 同 shape；8 个 scalar 张量 shape=(1,)，广播到主张量 shape 后逐元素计算。

---

## 函数原型

```c
aclnnStatus aclnnLambApplyOptimizerAssignGetWorkspaceSize(
    const aclTensor* grad,
    const aclTensor* inputv,
    const aclTensor* inputm,
    const aclTensor* input3,
    const aclTensor* mul0_x,
    const aclTensor* mul1_x,
    const aclTensor* mul2_x,
    const aclTensor* mul3_x,
    const aclTensor* add2_y,
    const aclTensor* steps,
    const aclTensor* do_use_weight,
    const aclTensor* weight_decay_rate,
    aclTensor*       output0,
    aclTensor*       inputvOut,
    aclTensor*       inputmOut,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

aclnnStatus aclnnLambApplyOptimizerAssign(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

---

## 参数说明

### 输入参数（12 个）

| 参数 | 方向 | 类型 | shape | dtype | format | 含义 |
|------|------|------|-------|-------|--------|------|
| `grad`              | in | aclTensor* | (d0, d1, ..., d_{R-1})，1 ≤ R ≤ 8 | fp16 / fp32 | ND | 梯度，主张量坐标系 `M` |
| `inputv`            | in | aclTensor* | 同 `grad`         | 同 `grad`  | ND | 上一步二阶动量 |
| `inputm`            | in | aclTensor* | 同 `grad`         | 同 `grad`  | ND | 上一步一阶动量 |
| `input3`            | in | aclTensor* | 同 `grad`         | 同 `grad`  | ND | 当前参数张量 input_param（weight_decay 分支用） |
| `mul0_x`            | in | aclTensor* | (1,)              | 同 `grad`  | ND | 一阶动量衰减率 β₁ ∈ (0,1) |
| `mul1_x`            | in | aclTensor* | (1,)              | 同 `grad`  | ND | 1 - β₁（调用方预算） |
| `mul2_x`            | in | aclTensor* | (1,)              | 同 `grad`  | ND | 二阶动量衰减率 β₂ ∈ (0,1) |
| `mul3_x`            | in | aclTensor* | (1,)              | 同 `grad`  | ND | 1 - β₂ |
| `add2_y`            | in | aclTensor* | (1,)              | 同 `grad`  | ND | 防除零小量 ε > 0 |
| `steps`             | in | aclTensor* | (1,)              | 同 `grad`  | ND | 当前步数（注：与 TBE 一致采用 fp16/fp32 而非 int32） |
| `do_use_weight`     | in | aclTensor* | (1,)              | 同 `grad`  | ND | 是否启用 weight_decay 的浮点 0/1 开关 |
| `weight_decay_rate` | in | aclTensor* | (1,)              | 同 `grad`  | ND | 权重衰减率 |

### 输出参数（3 个）

| 参数 | 方向 | 类型 | shape | dtype | format | 含义 |
|------|------|------|-------|-------|--------|------|
| `output0`   | out | aclTensor* | 同 `grad` | 同 `grad` | ND | LAMB 更新方向 update（后续由 `LambApplyWeightAssign` 消费） |
| `inputvOut` | out | aclTensor* | 同 `grad` | 同 `grad` | ND | 更新后的二阶动量（= next_v，IR 输出名 inputv，与输入同名 in-place）|
| `inputmOut` | out | aclTensor* | 同 `grad` | 同 `grad` | ND | 更新后的一阶动量（= next_m，IR 输出名 inputm，与输入同名 in-place）|

### 工作空间与 executor

| 参数 | 方向 | 类型 | 含义 |
|------|------|------|------|
| `workspaceSize` | out | uint64_t*       | 框架填写，调用方按返回值分配 workspace |
| `executor`      | out | aclOpExecutor** | 框架填写，第二段调用 `aclnnLambApplyOptimizerAssign` 时传入 |
| `workspace`     | in  | void*           | 调用方按 `workspaceSize` 分配的设备内存 |
| `stream`        | in  | aclrtStream     | 异步执行流 |

---

## 返回值

| 返回值 | 含义 |
|--------|------|
| `ACLNN_SUCCESS`                     | 成功 |
| `ACLNN_ERR_PARAM_NULLPTR`           | 任意必填指针参数为 nullptr |
| `ACLNN_ERR_PARAM_INVALID`           | 参数不合法（dtype 不在支持矩阵 / shape 非法 / rank 越界 / 0-size tensor / 主张量 shape 不一致 / scalar 张量 shape ≠ (1,) 等） |
| `ACLNN_ERR_INNER`                   | 内部错误（Tiling/Kernel 启动失败等，详见 plog） |

---

## 约束说明

### Shape 约束

- 主张量 `grad / inputv / inputm / input3` 必须 **shape 完全一致**，rank 范围 `1 ≤ R ≤ 8`（按 RANK=4 / RANK=8 两档模板分档编译）
- 8 个标量张量 `mul0_x / mul1_x / mul2_x / mul3_x / add2_y / steps / do_use_weight / weight_decay_rate` 必须 shape = `(1,)`
- 3 个输出张量 `output0 / inputv / inputm` shape 与主张量一致
- 不支持 0-size tensor（任意维度 = 0 时返回 `ACLNN_ERR_PARAM_INVALID`）
- 元素总量上限 `prod(shape) ≤ INT32_MAX`

### Dtype 约束

- 12 个输入 + 3 个输出 dtype 必须**完全一致**（同为 fp16 或同为 fp32）
- 支持 dtype 矩阵：

| dtype | 是否支持 | 内部计算路径 |
|-------|---------|-------------|
| fp32 (DT_FLOAT)   | ✅ | 原 dtype 直算 |
| fp16 (DT_FLOAT16) | ✅ | CopyIn 后 Cast 到 fp32 计算（含 sqrt/log/exp/div 必须升精度），CopyOut 前 Cast 回 fp16 |
| bf16 (DT_BF16)    | ❌ | arch35 数学 intrinsic 不支持 bf16，且 TBE 参考实现无 bf16 路径 |
| 其他              | ❌ | 不在支持矩阵内 |

### 精度阈值

| dtype | atol | rtol |
|-------|------|------|
| fp32  | 1e-5 | 1e-5 |
| fp16  | 1e-3 | 1e-3 |

### Inplace / 别名约束

- v1 默认 **不声明 inplace**：`v_out / m_out / update` 与任意 input 不共用 GM 地址（默认 3 个独立输出 GM）
- 调用方若需 `v_out` 复用 `inputv` GM / `m_out` 复用 `inputm` GM 的 inplace 行为，需在框架层（ge graph）显式申明 input/output 地址相同；本算子 Kernel 不依赖也不假设地址重合
- 12 个 input 之间互不共用 GM

### 数学约束

- `beta_1 ∈ (0, 1)`、`beta_2 ∈ (0, 1)`：因 `pow_compute(beta, steps) = exp(steps * log(beta))` 要求 `beta > 0`；上界 1 避免 `log(beta) = 0` 退化
- `epsilon > 0`：防除零（虽 fp32 路径下 `sqrt(next_v_unbiased) ≥ 0` 不保证 > 0）
- `steps ≥ 1`：步数语义自然约束（v1 不在 Kernel 内强校验）

### 平台约束

- 仅在 Ascend 950PR (arch35 / DAV_3510) 验证；A2/A3 / 910B / 910_93 / 310 系列不支持
- CANN 版本要求：待 `<workdir>/env_status.md` §0 环境探测后回填

---

## 调用示例

<TODO: ops-math 框架自动生成 aclnn C API 后回填；本 skill 不提供 PyTorch binding>

---

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
|------|------|--------|----------|
| v1.0 | 2026-05-28 | distillate_brocast architect subagent | 首版（与 REQUIREMENTS.md v1.0 字段值一一对齐） |
