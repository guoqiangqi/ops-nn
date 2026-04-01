# SoftShrinkGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
| &lt;term&gt;Ascend 950PR/Ascend 950DT&lt;/term&gt; |    √     |
| &lt;term&gt;Atlas A3 训练系列产品/Atlas A3 推理系列产品&lt;/term&gt;   |     √    |
| &lt;term&gt;Atlas A2 训练系列产品/Atlas A2 推理系列产品&lt;/term&gt;     |     √    |
| &lt;term&gt;Atlas 200I/500 A2 推理产品&lt;/term&gt;    |     √    |
| &lt;term&gt;Atlas 推理系列产品&lt;/term&gt;    |     √    |
| &lt;term&gt;Atlas 训练系列产品&lt;/term&gt;    |     √    |

## 功能说明

- 算子功能：SoftShrink激活函数的反向传播，用于计算SoftShrink激活函数的梯度。  
- 计算公式：
  
  - SoftShrink函数公式

  $$
  \text{SoftShrink}(x, \lambda) = 
  \begin{cases} 
  x - \lambda &amp; \text{if } x &gt; \lambda \\
  x + \lambda &amp; \text{if } x &lt; -\lambda \\
  0 &amp; \text{otherwise}
  \end{cases}
  $$

  - SoftShrink函数公式的导数实现

  $$
  \text{SoftShrink}^\prime(x, \lambda) = 
  \begin{cases} 
  1 &amp; \text{if } |x| &gt; \lambda \\
  0 &amp; \text{otherwise}
  \end{cases}
  $$

  $$
  gradInput = gradOutput * \text{SoftShrink}^\prime(x, \lambda)
  $$

  其中$\lambda$为阈值参数，$x$为输入，$gradOutput$为输出梯度，$gradInput$为输入梯度。

## 参数说明

  &lt;table style="undefined;table-layout: fixed; width: 1005px"&gt;&lt;colgroup&gt;
  &lt;col style="width: 170px"&gt;
  &lt;col style="width: 170px"&gt;
  &lt;col style="width: 352px"&gt;
  &lt;col style="width: 213px"&gt;
  &lt;col style="width: 100px"&gt;
  &lt;/colgroup&gt;
  &lt;thead&gt;
    &lt;tr&gt;
      &lt;th&gt;参数名&lt;/th&gt;
      &lt;th&gt;输入/输出/属性&lt;/th&gt;
      &lt;th&gt;描述&lt;/th&gt;
      &lt;th&gt;数据类型&lt;/th&gt;
      &lt;th&gt;数据格式&lt;/th&gt;
    &lt;/tr&gt;&lt;/thead&gt;
  &lt;tbody&gt;
    &lt;tr&gt;
      &lt;td&gt;grad_output&lt;/td&gt;
      &lt;td&gt;输入&lt;/td&gt;
      &lt;td&gt;表示SoftShrink激活函数正向输出的梯度，公式中的gradOutput。&lt;/td&gt;
      &lt;td&gt;BFLOAT16、FLOAT16、FLOAT&lt;/td&gt;
      &lt;td&gt;ND&lt;/td&gt;
    &lt;/tr&gt;
    &lt;tr&gt;
      &lt;td&gt;self&lt;/td&gt;
      &lt;td&gt;输入&lt;/td&gt;
      &lt;td&gt;表示用于计算激活函数的张量，公式中的x。&lt;/td&gt;
      &lt;td&gt;BFLOAT16、FLOAT16、FLOAT&lt;/td&gt;
      &lt;td&gt;ND&lt;/td&gt;
    &lt;/tr&gt;
    &lt;tr&gt;
      &lt;td&gt;grad_input&lt;/td&gt;
      &lt;td&gt;输出&lt;/td&gt;
      &lt;td&gt;表示SoftShrink正向输入的梯度值，即对输入进行求导后的结果。&lt;/td&gt;
      &lt;td&gt;BFLOAT16、FLOAT16、FLOAT&lt;/td&gt;
      &lt;td&gt;ND&lt;/td&gt;
    &lt;/tr&gt;
    &lt;tr&gt;
      &lt;td&gt;lambd&lt;/td&gt;
      &lt;td&gt;属性&lt;/td&gt;
      &lt;td&gt;表示阈值参数，用于控制SoftShrink函数的形状，公式中的λ。&lt;/td&gt;
      &lt;td&gt;FLOAT32&lt;/td&gt;
      &lt;td&gt;-&lt;/td&gt;
    &lt;/tr&gt;
  &lt;/tbody&gt;&lt;/table&gt;

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_softshrink_grad](examples/test_aclnn_softshrink_grad.cpp) | 通过[aclnnSoftshrinkBackward](docs/aclnnSoftshrinkBackward.md)接口方式调用SoftShrinkGrad算子。 |
| 图模式 | - | 通过[算子IR](op_graph/softshrink_grad_proto.h)构图方式调用SoftShrinkGrad算子。 |
