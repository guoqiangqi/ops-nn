# aclnnLpNormUpdate

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/lp_norm_update)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

- 接口功能：计算 Lp 范数的"开 p 次根"步骤。输入self为 LpNormReduce 的输出（即 $\sum|x_i|^p$），输出为 Lp 范数归一化因子，通常作为分母用于输入除法归一化，或直接作为 Lp 范数值输出。
- 计算公式：

  $$
  y = \max\left(x^{\frac{1}{p}},\ \varepsilon_{\text{eff}}\right)
  $$

  根据 $p$ 值不同，采用不同计算路径：
  - $p \in \{0, 1, +\infty, -\infty\}$：$y = \max(x,\ \varepsilon_{\text{eff}})$（恒等）
  - $p = 2$：$y = \max\left(\sqrt{x},\ \varepsilon_{\text{eff}}\right)$
  - 其他 $p > 0$：$y = \max\left(x^{1/p},\ \varepsilon_{\text{eff}}\right)$（Power 路径）

  eps 语义为 root 后夹紧：先对 $x$ 开 $p$ 次根号，再夹紧 $\max(x^{1/p}, \varepsilon_{\text{eff}})$。

## 函数原型

本算子经 L2（l0op）执行器接口调用：

```Cpp
const aclTensor* l0op::LpNormUpdate(const aclTensor* self, int64_t p, float eps, op::DataType relType,
                                    aclOpExecutor* executor);
```

## 参数说明

| 参数名 | 输入/输出 | 描述 |
| ----- | ----- | ----- |
| self | 输入 | LpNormReduce 的输出 $\sum\|x_i\|^p$，ND，数据类型与计算路径：FLOAT16、FLOAT（均走 AICore kernel）。 |
| p | 输入 | 属性，范数阶数（INT 类型，默认 2）。有效取值 $p \geq 0$ 或 $\pm\infty$（$\pm\infty$ 经 INT_MAX/INT_MIN 映射传入）；有限负 p 返回错误。p∈{0,1,±∞} 走恒等路径，p=2 走 Sqrt 快速路径，其他 p>0 走 Power 路径。 |
| eps | 输入 | 属性，数值稳定常数（FLOAT 类型，默认 1e-12）。有效取值 $\geq 0$；FP16 下 $\leq 10^{-7}$ 时自适应夹紧至 $10^{-7}$ 防止下溢。 |
| relType | 输入 | 数据关系类型（执行器框架参数，业务逻辑不使用）。 |
| executor | 输入 | 算子执行器。 |
| 返回值 | 输出 | 输出 Tensor：$\max(x^{1/p}, \varepsilon_{\text{eff}})$，shape 与 dtype 与 self 一致。 |

## 约束说明

- self 的 DataType 必须为 `FLOAT16` 或 `FLOAT`，Format 为 ND；输入为连续 Tensor。
- self 支持 0-8 维（rank ∈ [0, 8]），维度数超过 8 或输入输出 shape 尺寸不一致时返回错误。
- p 为整数（INT 类型），有效取值 $p \geq 0$ 或 $\pm\infty$；有限负 p 返回错误。
- eps 有效取值 $\geq 0$；NaN 或负值返回错误。
- self 为 LpNormReduce 的输出（理论非负）；对负值输入在 Sqrt/Power 前夹紧至 0 兜底，避免产生 NaN。
- 空 Tensor 支持：输入 self 为空 Tensor 时，输出同样为空 Tensor（kernel 直接返回）。
