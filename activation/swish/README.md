# Swish

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：计算Swish激活函数值。

- 计算公式：
  $$
  y = \frac{x}{1 + e^{-\text{scale} \times x}}
  $$
  其中：
  - $x$表示输入张量
  - $\text{scale}$表示缩放参数，默认值为1.0
  - $e$表示自然对数的底数
  - $y$表示输出张量

## 参数说明

<table style="undefined;table-layout: fixed; width: 1480px">
  <colgroup>
    <col style="width: 177px">
    <col style="width: 120px">
    <col style="width: 273px">
    <col style="width: 292px">
    <col style="width: 152px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>表示输入张量，支持1D-8D维度。</td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示输出张量，与输入x具有相同的类型、形状和格式。</td>
      <td>与x一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale</td>
      <td>属性</td>
      <td>表示缩放参数，用于调整Swish函数的形状。默认值为1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## 约束说明

- BF16/FP16输出保留Inf/NaN（输出转换非饱和语义），限scale不为0的计算路径；scale=0（SwishZero路径）的输出转换未做饱和保证，其行为受运行时全局饱和配置影响。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_swish](./examples/test_aclnn_swish.cpp) | 通过[aclnnSwish](./docs/aclnnSwish.md)接口方式调用Swish算子。    |


## 标杆回归

ACLNN 标杆按 [aclnnSwish 接口说明](./docs/aclnnSwish.md) 计算
`x * sigmoid(beta * x)`。`betaOptional` 未提供或为 `None` 时使用 1.0；
显式传入 0 时结果为 `x / 2`。FLOAT16 和 BFLOAT16 的非单位 beta
先用 FLOAT 计算，再转回输入类型；返回列表中的单个 Tensor 与输入同形、同类型。

安装 NumPy 和 PyTorch CPU 后，在仓库根目录执行：

```sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 activation/swish/tests/assets/test_swish_aclnn_beta.py
```

Host 回归通过实际注册入口检查 beta 数值与标量表示、缺省值、零维与八维张量、
空张量和非连续输入；Kernel 注册入口作为控制检查。输入和输出占位张量均检查不变。
这些检查验证 Python 标杆，不代表已执行 ACLNN 或设备 Kernel。
