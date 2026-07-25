# Conv3dBackpropInputVec

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    √     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：三维卷积反向传播的输入梯度计算算子。如果输入out_backprop的shape为(N, D, H, W, Co)，卷积核ilter的shape为(Co, Ci, Dk, Hk, Wk)，则输出y的shape由input_size指定为(N, Ci, Di, Hi, Wi)。

- 计算公式：

  给定输出梯度gradOutput（对应公式中的out_backprop）和卷积核weight（对应公式中的ilter），输入梯度gradInput（对应公式中的y）的计算公式为：

  
  {gradInput(n, c_{in}, d, h, w)} = \sum_{c_{out}=0}^{Co-1}\sum_{r=0}^{Dk-1}\sum_{p=0}^{Hk-1}\sum_{q=0}^{Wk-1} {gradOutput(n, c_{out}, d', h', w')} \cdot {weight(c_{out}, c_{in}, r, p, q)}
  

  其中：
  - ' = (d - r \times dilationD + pad\_h\_dx) / strideD$
  - ' = (h - p \times dilationH + pad\_u\_dx) / strideH$
  - ' = (w - q \times dilationW + pad\_l\_dx) / strideW$
  - \_h\_dx = (Dk - 1) \times dilationD - pad\_front$
  - \_u\_dx = (Hk - 1) \times dilationH - pad\_top$
  - \_l\_dx = (Wk - 1) \times dilationW - pad\_left$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1005px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 352px">
  <col style="width: 213px">
  <col style="width: 100px">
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
      <td>input_size</td>
      <td>输入</td>
      <td>描述输出y的shape信息，对应公式中的input_size。为1维常量Tensor，元素个数为5。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>filter</td>
      <td>输入</td>
      <td>表示卷积核权重，对应公式中的weight。数据类型与out_backprop保持一致。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out_backprop</td>
      <td>输入</td>
      <td>表示反向计算的梯度Tensor，对应公式中的gradOutput。数据类型与输出y保持一致。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>属性</td>
      <td>表示卷积核在D、H、W维度上的步长，对应公式中的strideD、strideH、strideW。size为5，各元素均大于零。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads</td>
      <td>属性</td>
      <td>表示D、H、W维度前后上下的填充数，对应公式中的pad_front、pad_back、pad_top、pad_bottom、pad_left、pad_right。size为6，各元素均为非负整数。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dilations</td>
      <td>可选属性</td>
      <td><ul><li>表示卷积核在D、H、W维度上的膨胀系数，对应公式中的dilationD、dilationH、dilationW。</li><li>默认值为[1,1,1,1,1]。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groups</td>
      <td>可选属性</td>
      <td><ul><li>表示分组卷积的组数，对应公式中的groups。</li><li>默认值为1。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format</td>
      <td>可选属性</td>
      <td><ul><li>表示输入输出的数据格式。</li><li>取值仅支持"NDHWC"和"NCDHW"。</li><li>默认值为"NDHWC"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>表示反向计算的输入梯度，对应公式中的gradInput。数据类型与输入out_backprop保持一致。shape由input_size指定。</td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 参数out_backprop、ilter、y的shape约束：
  - 每个维度的取值需满足硬件资源限制。
  - 输出y的N轴和C轴与out_backprop保持一致。
  - groups必须能整除输入和输出的通道数。
  - 输出y的D、H、W轴与input_size中指定的D、H、W一致。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_conv3d_backprop_input_vec](examples/test_aclnn_conv3d_backprop_input_vec.cpp) | 通过[aclnnConv3dBackpropInputVec](docs/aclnnConv3dBackpropInputVec.md)接口方式调用Conv3dBackpropInputVec算子。 |

