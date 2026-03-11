# LogSigmoidGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |    √     |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 接口功能：[aclnnLogSigmoid](../../logsigmoid/docs/aclnnLogSigmoid.md)的反向传播，根据上一层传播的梯度与LogSigmoid正向输入计算其梯度输入。

- 计算公式：

  $$
  \sigma(x) = LogSigmoid(x) = \log(\frac{1}{1+e^{-x}})
  $$

  $$
  gradInput = gradOutput * \sigma^\prime(x) = gradOutput * \frac{1}{1+e^{x}}
  $$

  其中$x$为LogSigmoid函数的正向输入，$\sigma(x)$为LogSigmoid函数，$\sigma^\prime(x)$为LogSigmoid函数的导数。

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1497px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 247px">
  <col style="width: 300px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
      <tr>
      <td>gradOutput（aclTensor*）</td>
      <td>输入</td>
      <td>表示LogSigmoid激活函数正向输出的梯度，公式中的gradOutput。</td>
      <td><ul><li>支持空Tensor。</li><li>gradOutput、self、buffer与gradInput的shape一致。</li><li>gradOutput、self、buffer与gradInput的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
      <td>self（aclTensor*）</td>
      <td>输入</td>
      <td>待进行LogSigmoidBackward计算的入参，公式中的x。</td>
      <td><ul><li>支持空Tensor。</li><li>gradOutput、self、buffer与gradInput的shape一致。</li><li>gradOutput、self、buffer与gradInput的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
       <td>buffer（aclTensor*）</td>
      <td>输入</td>
      <td>正向计算的中间结果，暂不使用。</td>
      <td><ul><li>支持空Tensor。</li><li>gradOutput、self、buffer与gradInput的shape一致。</li><li>gradOutput、self、buffer与gradInput的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradInput（aclTensor*）</td>
      <td>输出</td>
      <td>出参，公式中的gradInput。</td>
      <td><ul><li>支持空Tensor。</li><li>gradOutput、self、buffer与gradInput的shape一致。</li><li>gradOutput、self、buffer与gradInput的数据类型一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
      <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
  
   - <term>Atlas 推理系列产品</term>、<term>Atlas 训练系列产品</term>：数据类型支持FLOAT、FLOAT16。

## 约束说明

- 确定性计算：
  - aclnnLogSigmoidBackward默认确定性实现。

## 调用示例
| 调用方式   | 样例代码                                                                         | 说明                                                                               |
| ---------------- |------------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| aclnn接口  | [test_aclnn_logsigmoid_grad.cpp](examples/test_aclnn_logsigmoid_grad.cpp) | 通过[aclnnLogSigmoidBackward](docs/aclnnLogSigmoidBackward.md)接口方式调用LogSigmoidGrad算子。 |
