# InplaceAddRmsNorm

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    ×     |
| <term>Kirin X90处理器系列产品</term> | √ |
| <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- 算子功能：RmsNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。AddRmsNorm算子将RmsNorm前的Add算子融合起来，减少搬入搬出操作。InplaceAddRmsNorm是一种结合了原位加法和RMS归一化的操作。
- 计算公式：

  $$
  x_i=x1_{i}+x2_{i}
  $$

  $$
  \operatorname{RmsNorm}(x_i)= g_i * (x_i * \operatorname{rstd}(\mathbf{x})), \quad \text { where } \operatorname{rstd}(\mathbf{x})=\frac{1}{\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}}
  $$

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
      <td>x1</td>
      <td>输入</td>
      <td>用于Add计算的第一个输入，对应公式中的`x1`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>用于Add计算的第二个输入，对应公式中的`x2`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>表示RmsNorm的缩放因子（权重），对应公式中的`g`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>epsilon</td>
      <td>可选属性</td>
      <td><ul><li>添加到分母中的值，以确保数值稳定，用于防止除0错误，对应公式中的`eps`。</li><li>默认值为1e-6。</li><li>取值须大于等于0，不支持负值。</li></ul></td>
      <td>FLOAT32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>输出</td>
      <td>表示最后的输出，Device侧的aclTensor，对应公式中的`RmsNorm(x)`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输出</td>
      <td>表示归一化后的标准差倒数，对应公式中的`rstd`。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输出</td>
      <td>表示Add计算的结果，对应公式中的`x`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - 输入参数`x1`、`x2`、`gamma`与输出参数`x1`、`x2`的数据类型必须一致（五方dtype相等）；输出参数`rstd`的数据类型固定为FLOAT32。

  - <term>Atlas推理系列产品</term>：
    - 所有输入参数和输出参数`x1`、`x2`的数据类型不支持BFLOAT16。
    - 在当前产品下的使用场景下，输出参数`rstd`为无效参数，输出的值不生效。

  - <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>：所有输入、输出的数据类型不支持BFLOAT16。

## 约束说明

- 维度与shape：
  - `x1`、`x2`的维度数须大于等于`gamma`的维度数；ACLNN接口要求非空指针Tensor的rank为1-8。
  - `x2`的shape须与`x1`一致；`gamma`的shape须与`x1`的后几维（需要归一化的维度）一致。
  - 各参数shape中每一维大小都不大于INT32的最大值2147483647。
- 空Tensor：外维（非归一化维）元素总数为0时不支持该输入；归一化维元素总数为0（空归约）场景不在公开支持范围内，其行为未定义，不应依赖其数值结果。
- `epsilon`须大于等于0，负值在Host Tiling阶段校验失败并返回`GRAPH_FAILED`。
- 数据类型：`x1`、`x2`、`gamma`与`x1`、`x2`输出的数据类型必须一致；`rstd`输出固定为FLOAT32。
- 非连续Tensor：输入支持非连续Tensor（OpDef声明AutoContiguous，由框架自动连续化）；输出不支持非连续Tensor。
- 确定性计算：默认确定性实现。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_inplace_add_rms_norm](examples/test_aclnn_inplace_add_rms_norm.cpp) | 通过[aclnnInplaceAddRmsNorm](docs/aclnnInplaceAddRmsNorm.md)接口方式调用InplaceAddRmsNorm算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/inplace_add_rms_norm_proto.h)构图方式调用InplaceAddRmsNorm算子。         |
