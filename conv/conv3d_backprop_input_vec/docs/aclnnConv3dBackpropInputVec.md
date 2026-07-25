# aclnnConv3dBackpropInputVec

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

- 接口功能：[Conv3dBackpropInput]的反向传播。如果输入张量的shape为(N, D, H, W, C)，则输出张量的shape由input_size指定。

- 计算公式：

  对于三维卷积的反向传播，给定输出梯度gradOutput（对应公式中的out_backprop）和卷积核weight（对应公式中的ilter），输入梯度gradInput（对应公式中的y）的计算公式为：

  
  {gradInput(n, c_{in}, d, h, w)} = \sum_{c_{out}=0}^{Co-1}\sum_{r=0}^{Dk-1}\sum_{p=0}^{Hk-1}\sum_{q=0}^{Wk-1} {gradOutput(n, c_{out}, d', h', w')} \cdot {weight(c_{out}, c_{in}, r, p, q)}
  

  其中：
  - ' = (d - r \times dilationD + pad\_h\_dx) / strideD$
  - ' = (h - p \times dilationH + pad\_u\_dx) / strideH$
  - ' = (w - q \times dilationW + pad\_l\_dx) / strideW$
  - \_h\_dx = (Dk - 1) \times dilationD - pad\_front$
  - \_u\_dx = (Hk - 1) \times dilationH - pad\_top$
  - \_l\_dx = (Wk - 1) \times dilationW - pad\_left$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnConv3dBackpropInputVecGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnConv3dBackpropInputVec"接口执行计算。

`cpp
aclnnStatus aclnnConv3dBackpropInputVecGetWorkspaceSize(
  const aclTensor    *input_size,
  const aclTensor    *filter,
  const aclTensor    *out_backprop,
  const aclIntArray  *strides,
  const aclIntArray  *pads,
  const aclIntArray  *dilations,
  int64_t             groups,
  const char         *data_format,
  aclTensor          *y,
  uint64_t           *workspaceSize,
  aclOpExecutor     **executor)
`

`cpp
aclnnStatus aclnnConv3dBackpropInputVec(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
`

## aclnnConv3dBackpropInputVecGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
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
      <td>input_size（aclTensor*）</td>
      <td>输入</td>
      <td>描述输出y的shape信息，对应公式中的input_size。</td>
      <td><ul><li>不支持空Tensor。</li><li>为1维常量Tensor，元素个数为5。</li></ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>filter（aclTensor*）</td>
      <td>输入</td>
      <td>表示卷积核权重，对应公式中的weight。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型与out_backprop保持一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>5</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out_backprop（aclTensor*）</td>
      <td>输入</td>
      <td>表示输出的梯度Tensor，对应公式中的gradOutput。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型与输出y保持一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>5</td>
      <td>√</td>
    </tr>
    <tr>
      <td>strides（aclIntArray*）</td>
      <td>输入</td>
      <td>表示卷积核在D、H、W维度上的步长，对应公式中的strideD、strideH、strideW。</td>
      <td>size为5，元素分别对应N、D、H、W、C维度的步长，各元素均大于零。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>pads（aclIntArray*）</td>
      <td>输入</td>
      <td>表示D、H、W维度前后上下的填充数。</td>
      <td>size为6，各元素均为非负整数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dilations（aclIntArray*）</td>
      <td>可选输入</td>
      <td>表示卷积核在D、H、W维度上的膨胀系数。</td>
      <td><ul><li>size为5，元素分别对应N、D、H、W、C维度的膨胀系数，各元素均大于零。</li><li>默认值为[1,1,1,1,1]。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groups（int64_t）</td>
      <td>可选输入</td>
      <td>表示分组卷积的组数，对应公式中的groups。</td>
      <td><ul><li>groups必须大于0。</li><li>默认值为1。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>data_format（char*）</td>
      <td>可选输入</td>
      <td>表示输入输出的数据格式。</td>
      <td><ul><li>取值仅支持"NDHWC"和"NCDHW"。</li><li>默认值为"NDHWC"。</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>表示反向计算的输入梯度，对应公式中的gradInput。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型与输入out_backprop保持一致。</li><li>shape由input_size指定。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>5</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的input_size、ilter、out_backprop或y是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>out_backprop或y的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>input_size的shape不是1维。</td>
    </tr>
    <tr>
      <td>strides的size不为5。</td>
    </tr>
    <tr>
      <td>pads的size不为6。</td>
    </tr>
    <tr>
      <td>groups的取值小于等于0。</td>
    </tr>
  </tbody></table>

## aclnnConv3dBackpropInputVec

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 参数out_backprop、ilter、y的shape约束：
  - 每个维度的取值需满足硬件资源限制。
  - 输出y的N轴和C轴与out_backprop保持一致。
  - 输出y的D、H、W轴与input_size中指定的D、H、W一致。
- 参数input_size为1维常量Tensor，元素个数为5，依次指定输出y的[N, D, H, W, C]或[N, C, D, H, W]（由data_format决定）。
- groups必须能整除输入和输出的通道数。
- 确定性计算：
  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas 推理系列产品</term>：aclnnConv3dBackpropInputVec默认确定性实现。

