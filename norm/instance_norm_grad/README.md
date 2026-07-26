# InstanceNormGrad

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：Instance Normalization 的反向传播。给定上游梯度 `dy` 与前向的 `x / variance / mean / gamma`，求 `pd_x / pd_gamma / pd_beta`。
- 归约几何：布局为 NDHWC，逐 `(N, C)` instance 在空间维 `(D, H, W)` 上归约求 `pd_x`；`pd_gamma / pd_beta` 在空间维之外再对 `N` 归约，只保留 `C` 维。
- `variance` 为**原始方差**（非 rstd），kernel 内部以固定 `eps = 1e-6` 计算 `rstd = (variance + eps)^(-1/2)`。算子**无任何属性**。

- 计算公式（设 `m = D*H*W`，`R = {D,H,W}`，`x_hat = (x - mean) * rstd`）：

  $$
  pd\_xl = dy \cdot gamma
  $$

  $$
  pd\_var = \sum_{R} \left( -0.5 \cdot pd\_xl \cdot (x - mean) \cdot (variance + eps)^{-3/2} \right)
  $$

  $$
  pd\_mean = \sum_{R} \left( -1.0 \cdot pd\_xl \cdot rstd \right)
  $$

  $$
  pd\_x = pd\_xl \cdot rstd + pd\_var \cdot \frac{2}{m} \cdot (x - mean) + pd\_mean \cdot \frac{1}{m}
  $$

  $$
  pd\_gamma = \sum_{N,R} (dy \cdot x\_hat), \quad pd\_beta = \sum_{N,R} (dy)
  $$

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| dy | 输入 | 上游梯度，与 `x` 同 shape `[N,D,H,W,C]`。 | FLOAT16、FLOAT | NDHWC |
| x | 输入 | 前向输入 `[N,D,H,W,C]`。 | FLOAT16、FLOAT | NDHWC |
| variance | 输入 | 逐 instance 原始方差 `[N,1,1,1,C]`。 | FLOAT16、FLOAT | NDHWC |
| mean | 输入 | 逐 instance 均值，shape 同 `variance`。 | FLOAT16、FLOAT | NDHWC |
| gamma | 输入 | 逐通道 scale，1-D `[C]`。 | FLOAT16、FLOAT | NDHWC |
| pd_x | 输出 | 对 `x` 的梯度，shape/dtype 同 `x`。 | FLOAT16、FLOAT | NDHWC |
| pd_gamma | 输出 | 对 `gamma` 的梯度，shape/dtype 同 `gamma`。 | FLOAT16、FLOAT | NDHWC |
| pd_beta | 输出 | 对 `beta` 的梯度，shape/dtype 同 `gamma`。 | FLOAT16、FLOAT | NDHWC |

## 约束说明

- 仅支持 dtype 为 FLOAT16、FLOAT（**不支持 bfloat16**）；format 功能上仅 NDHWC 5D。
- `epsilon` 硬编码为 `1e-6`，不作为输入/属性暴露。
- 三个输出恒产出；无 `*_is_require` 开关。
- 确定性输出：`pd_gamma/pd_beta` 的跨 N 归约走 workspace + SyncAll + stage2 固定折叠顺序（非原子加）。

## 调用说明

| 调用方式 | 说明 |
|---|---|
| GE 图 | 通过 REG_OP(InstanceNormGrad) + infershape 走图执行。 |
| tf | 通过 tf_plugin 走 TensorFlow 通路（与 A2 一致）。 |
