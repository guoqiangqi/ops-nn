# InstanceNormGrad

## 产品支持情况

| 产品 | 是否支持 |
|:---|:---:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：Instance Normalization的反向传播。给定上游梯度`dy`与前向的`x/variance/mean/gamma`，求`pd_x/pd_gamma/pd_beta`。
- 归约几何：布局为NDHWC，逐`(N, C)` instance在空间维`(D, H, W)`上归约求`pd_x`；`pd_gamma/pd_beta`在空间维之外再对`N`归约，只保留`C`维。
- `variance`为**原始方差**（非rstd），kernel内部以固定`eps = 1e-6`计算`rstd = (variance + eps)^(-1/2)`。算子**无任何属性**。

- 计算公式（设`m = D*H*W`，`R = {D,H,W}`，`x_hat = (x - mean) * rstd`）：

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
| dy | 输入 | 上游梯度，与`x`同shape `[N,D,H,W,C]`。 | FLOAT16、FLOAT32 | NDHWC |
| x | 输入 | 前向输入`[N,D,H,W,C]`。 | FLOAT16、FLOAT32 | NDHWC |
| variance | 输入 | 逐instance原始方差`[N,1,1,1,C]`。 | FLOAT16、FLOAT32 | NDHWC |
| mean | 输入 | 逐instance均值，shape同`variance`。 | FLOAT16、FLOAT32 | NDHWC |
| gamma | 输入 | 逐通道scale，1-D `[C]`。 | FLOAT16、FLOAT32 | NDHWC |
| pd_x | 输出 | 对`x`的梯度，shape/dtype同`x`。 | FLOAT16、FLOAT32 | NDHWC |
| pd_gamma | 输出 | 对`gamma`的梯度，shape/dtype同`gamma`。 | FLOAT16、FLOAT32 | NDHWC |
| pd_beta | 输出 | 对`beta`的梯度，shape/dtype同`gamma`。 | FLOAT16、FLOAT32 | NDHWC |

## 约束说明

- 仅支持dtype为FLOAT16、FLOAT32（**不支持bfloat16**）；format功能上仅NDHWC 5D。
- `epsilon`硬编码为`1e-6`，不作为输入/属性暴露。
- 三个输出恒产出；无`*_is_require`开关。
- 确定性输出：`pd_gamma/pd_beta`的跨N归约走workspace + SyncAll + stage2固定折叠顺序（非原子加）。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| 图模式调用 | [test_geir_instance_norm_grad](./examples/test_geir_instance_norm_grad.cpp) | 通过[算子IR](op_graph/instance_norm_grad_proto.h)构图方式调用InstanceNormGrad算子。 |
