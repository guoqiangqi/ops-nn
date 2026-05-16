# aclnnAdaptiveMaxPool2D

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | x |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | x |
| <term>Atlas 200I/500 A2 推理产品</term> | x |
| <term>Atlas 推理系列产品</term> | x |
| <term>Atlas 训练系列产品</term> | x |

## 功能说明

对输入信号（由多个输入通道组成的特征图）进行二维自适应最大池化操作。给定目标输出空间大小 $(H_{out}, W_{out})$，该接口能够将任意大小的输入特征图转换为固定大小的输出特征图，同时输出每个最大值在输入 $H_{in} \times W_{in}$ 平面上的展平索引。输出大小可以大于、小于或等于输入大小。

计算公式：

对于每个输出位置 $(oh, ow)$，先计算对应的输入窗口边界：

  $$
  startH = \lfloor oh \times H_{in} / H_{out} \rfloor, \quad endH = \lceil (oh + 1) \times H_{in} / H_{out} \rceil
  $$

  $$
  startW = \lfloor ow \times W_{in} / W_{out} \rfloor, \quad endW = \lceil (ow + 1) \times W_{in} / W_{out} \rceil
  $$

然后在窗口内求最大值及其索引：

  $$
  output[n][c][oh][ow] = \max_{startH \le h < endH, \, startW \le w < endW} input[n][c][h][w]
  $$

  $$
  indices[n][c][oh][ow] = h^* \times W_{in} + w^*
  $$

其中 $(h^*, w^*)$ 是使 $input[n][c][h][w]$ 取最大值的位置坐标，$H_{in}$、$W_{in}$ 为输入空间维度的高和宽，$H_{out}$、$W_{out}$ 为目标输出空间维度的高和宽。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnAdaptiveMaxPool2DGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnAdaptiveMaxPool2D"接口执行计算。

```cpp
aclnnStatus aclnnAdaptiveMaxPool2DGetWorkspaceSize(
  const aclTensor  *input,
  const aclIntArray *outputSize,
  const int64_t     indicesDtype,
  aclTensor        *output,
  aclTensor        *indices,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnAdaptiveMaxPool2D(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnAdaptiveMaxPool2DGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>input（aclTensor*）</td>
      <td>输入</td>
      <td>输入特征图，对应公式中input。</td>
      <td><ul><li>不支持空Tensor（N=0或C=0时为空Tensor，输出对应空Tensor）。</li><li>维度必须为3或4。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>3-4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outputSize（aclIntArray*）</td>
      <td>输入</td>
      <td>目标输出空间大小(H_out, W_out)。</td>
      <td><ul><li>数组长度必须为2。</li><li>两个值必须为正整数。</li><li>支持输出大小大于、小于或等于输入空间大小。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>indicesDtype（int64_t）</td>
      <td>输入</td>
      <td>指定输出indices的数据类型。</td>
      <td><ul><li>取值为ACL_INT32或ACL_INT64。</li><li>当H_in*W_in可能超过INT32_MAX时建议使用ACL_INT64。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output（aclTensor*）</td>
      <td>输出</td>
      <td>池化结果，对应公式中output。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型与input保持一致。</li><li>空间维度为(H_out, W_out)，batch和channel维度与input一致。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>3-4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>indices（aclTensor*）</td>
      <td>输出</td>
      <td>最大值位置的展平索引，对应公式中indices。</td>
      <td><ul><li>不支持空Tensor。</li><li>数据类型由indicesDtype参数指定。</li><li>shape与output一致。</li><li>索引值为H_in*W_in平面的展平索引。</li></ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>3-4</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>input、outputSize、output、indices存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>input的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>input的维度不为3或4。</td>
    </tr>
    <tr>
      <td>outputSize的长度不为2或包含非正整数。</td>
    </tr>
    <tr>
      <td>indicesDtype的取值不为ACL_INT32或ACL_INT64。</td>
    </tr>
    <tr>
      <td>output或indices的数据类型与预期不匹配。</td>
    </tr>
  </tbody></table>

## aclnnAdaptiveMaxPool2D

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnAdaptiveMaxPool2DGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- aclnnAdaptiveMaxPool2D默认确定性实现（output值确定；当窗口内存在多个相同最大值时，indices在相同硬件、相同输入条件下输出一致）。
- 输出空间大小(H_out, W_out)支持大于、小于或等于输入空间大小(H_in, W_in)。
- indices输出为H_in * W_in平面上的展平索引，值域范围为[0, H_in * W_in - 1]。

## 调用示例

<!-- 占位：待开发阶段代码完成后补充 -->

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
// 待补充
```
