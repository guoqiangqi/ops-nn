# add\_rms\_norm\_hi\_f4\_quant

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| Ascend960DT | √ |
| Ascend 950PR/Ascend 950DT | × |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |
| Atlas 200I/500 A2 推理产品 | × |
| Atlas 推理系列产品 | × |
| Atlas 训练系列产品 | × |

## 功能说明

- 接口功能：`add_rms_norm_hi_f4_quant` 是 Add、RMSNorm 归一化与 HiF4 动态量化三者的融合算子。先将 x1 与 x2 逐元素相加得到 s，对 s 做 RMSNorm 归一化，随后按 HiF4 三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4）量化，在 4-bit 超低精度场景下显著优于传统 INT4。
- 计算公式：

  Add 计算公式：

  $$
  s = x1 + x2
  $$

  RMSNorm 计算公式：

  $$
  variance = \frac{1}{N} \sum_{i=1}^{N} s_i^2
  $$

  $$
  rstd = \frac{1}{\sqrt{variance + epsilon}}
  $$

  $$
  y_{norm} = s \times rstd \times gamma + beta
  $$

  HiF4 三层缩放量化：

  $$
  E_a = \text{E6M2Encode}(Vmax_{64} \times \frac{1}{7})
  $$

  $$
  E_b = \begin{cases} 1 & \text{if } Vmax_8 \times E_a^{-1} \geq thd_{Eb} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  E_c = \begin{cases} 1 & \text{if } Vmax_4 \times E_a^{-1} \times 2^{-E_b} \geq thd_{Ec} \\ 0 & \text{otherwise} \end{cases}
  $$

  $$
  y = \text{S1P2Encode}(y_{norm} \times E_a^{-1} \times 2^{-E_b} \times 2^{-E_c})
  $$

  其中，当 `scale_alg=0`（mse\_first）时：

  $$
  thd_{Eb} = 4; \quad thd_{Ec} = 2
  $$

  否则（`scale_alg=1`，unbiased）：

  $$
  thd_{Eb} = 3.75; \quad thd_{Ec} = 1.875
  $$

## 函数原型

```python
add_rms_norm_hi_f4_quant(x1, x2, gamma, *, beta_optional=None, epsilon=1e-6, output_rstd=False, scale_alg=0)
    -> (Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

| 参数 | 必选/可选 | 描述 | shape | dtype | 取值范围 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| x1 | 必选 | 输入张量 | 2~7 维（尾轴为量化轴） | FP16、BF16 | 尾轴需为 64 的倍数 |
| x2 | 必选 | 输入张量 | 与 x1 一致 | 与 x1 一致 | 与 x1 一致 |
| gamma | 必选 | RMSNorm 缩放参数 | [N] | FP16、BF16、FP32 | N 与 x1 尾轴一致 |
| beta_optional | 可选 | RMSNorm 偏置参数 | [N] | FP16、BF16、FP32 | 与 gamma 一致，可为 None |
| epsilon | 可选 | 防止除零的小常数 | - | Float | 建议 1e-6 |
| output_rstd | 可选 | 是否计算并输出 rstd 真实值（RMS 倒数）；False 时返回全零占位 Tensor | - | Bool | True/False，默认 False |
| scale_alg | 可选 | HiF4 Eb/Ec 门限策略 | - | INT64 | {0, 1}，默认 0 |

## 输出说明

| 输出 | 描述 | shape | dtype |
| :--- | :--- | :--- | :--- |
| yOut | RMSNorm 归一化并 HiF4 量化结果（S1P2 编码，4-bit 打包） | x1.shape[:-1] + [ceil(x1 尾轴 / 2)] | uint8 |
| xOut | x1 与 x2 的逐元素和 | 与 x1 一致 | 与 x1 一致 |
| scaleOut | 三层缩放因子（Ea/Eb/Ec）打包输出 | x1.shape[:-1] + [ceil(x1 尾轴 / 64), 1] | float32 |
| rstdOut | RMS 倒数 | x1.shape[:-1] + [1] | float32 |

> `rstdOut` 恒为有效输出的 Tensor。当 `output_rstd=False` 时算子不计算 rstd，该输出保持全零。

## 约束说明

- 确定性计算：支持确定性。
- 量化轴需为 64 的倍数（HiF4 Block size 要求）。
- x1 尾轴维度需与 gamma/beta 维度一致。
- 仅支持尾轴量化（axis=-1）。
- 输出格式固定为 S1P2（HiF4 4-bit 元素格式），不支持可配置。
- `scale_alg` 取值范围为 {0, 1}：0=mse\_first（mse 最小门限，建议 PTQ 推理场景使用），1=unbiased（无偏门限，建议训练场景使用）。

## 调用示例

```python
import torch
import cann_ops_nn

x1 = torch.randn(2, 128, dtype=torch.float16).npu()
x2 = torch.randn(2, 128, dtype=torch.float16).npu()
gamma = torch.ones(128, dtype=torch.float16).npu()
beta = torch.zeros(128, dtype=torch.float16).npu()

y, x, scale, rstd = cann_ops_nn.add_rms_norm_hi_f4_quant(
    x1, x2, gamma,
    beta_optional=beta, epsilon=1e-6, output_rstd=True, scale_alg=0,
)
print(y.shape, x.shape, scale.shape, rstd.shape)
```
