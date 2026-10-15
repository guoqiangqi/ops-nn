# SiluGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     ×    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：[aclnnSilu](../swish/docs/aclnnSilu.md)的反向传播，根据silu反向传播梯度与正向输出计算silu的梯度输入。
- 计算公式：

  $$
  \sigma(x) = {\frac{1} {1+{e}^{-x}}}
  $$

  $$
  s(x) = x\sigma(x)
  $$

  $$
  s^\prime(x) = \sigma(x)(1+x-x\sigma(x))
  $$

  $$
  gradInput = gradOutput * s^\prime(x)
  $$

其中$\sigma(x)$为sigmoid函数，$s(x)$为silu函数，$s^\prime(x)$为silu函数的导数。

## 数值计算

FP16、BF16 输入先转换为 FP32。令

$$
a = \exp(\min(x, 0)/4), \quad d = 1 + \exp(-|x|), \quad f = 1 + x(1-a^4/d).
$$

梯度按以下等价形式计算：

$$
dx = (dy \cdot a \cdot a) \cdot ((f \cdot a \cdot a)/d).
$$

对于有限输入，两个指数的参数均不大于零，避免直接计算 `exp(-x)` 时大负输入引起的中间溢出。
将指数因子分别与上游梯度、导数因子相乘，可避免先计算极小导数时的中间下溢；最终乘法前先除以 `d`，
避免最终结果可表示时提前溢出。该计算复用原有缓冲区，在同一个 kernel 内完成，不改变接口、类型组合或广播规则，
也不屏蔽最终梯度超出输出类型范围时的溢出。

## 参数说明

  <table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradOutput</td>
      <td>输入</td>
      <td>表示输入梯度。公式中的gradOutput。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>self</td>
      <td>输入</td>
      <td>表示输入数据。公式中的x，且对应正向的输入参数。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
      <tr>
      <td>gradInput</td>
      <td>输出</td>
      <td>表示对输入数据self求的梯度。公式中的gradInput。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
    </tr>
   </tbody>
  </table>

 - <term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                                                |
| ---------------- | --------------------------- |-------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_silu_grad.cpp](examples/test_aclnn_silu_grad.cpp) | 通过[aclnnSiluBackward](docs/aclnnSiluBackward.md)接口方式调用SiluGrad算子。 |
