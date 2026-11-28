# AddLayerNormGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：LayerNorm是一种归一化方法，可以将网络层输入数据归一化为均值为0、方差为1的分布。LayerNormGrad算子是深度学习中用于反向传播阶段的一个关键算子，主要用于计算LayerNorm操作的梯度。AddLayerNormGrad算子是将Add和LayerNormGrad融合起来，减少搬入搬出操作。

- 计算公式：

  - 正向公式：（D为reduce轴大小）

    $$
    x= inputx1 + inputx2
    $$

    $$
    \operatorname{LayerNorm}(x_i)=\frac{x_i−\operatorname{E}(x)}{\sqrt{\operatorname{Var}(x)+ eps}}*\gamma + \beta
    $$

    $$
    其中\operatorname{E}(x)=\frac{1}{D}\sum_{i=1}^{D}{x_i}
    $$

    $$
    \operatorname{Var}(x)=\frac{1}{D}\sum_{i=1}^{D}{(x_i-\operatorname{E}(x))^2}
    $$

  - 反向公式：

    将 `inputx1 + inputx2` 按非归一化维度展成 $N$ 行，每行包含 $D$ 个归一化元素。$r$ 为行索引，$i$ 为行内元素索引。`mean` 和 `rstd` 取自正向计算，`eps` 为正向使用的值。未传入 `dsumOptional` 时，式中对应项为 0。

    $$
    \mathrm{rstd}_r=\frac{1}{\sqrt{\operatorname{Var}(x_r)+\mathrm{eps}}},\qquad
    \hat{x}_{r,i}=(x_{r,i}-\mathrm{mean}_r)\,\mathrm{rstd}_r,\qquad
    u_{r,i}=\mathrm{inputdy}_{r,i}\,\gamma_i
    $$

    $$
    \frac{\partial\operatorname{Var}(x_r)}{\partial x_{r,i}}
    =\frac{2}{D}(x_{r,i}-\mathrm{mean}_r)
    $$

    $$
    \mathrm{dxOut}_{r,i}=\mathrm{rstd}_r
    \left(
    u_{r,i}-\frac{1}{D}\sum_{j=1}^{D}u_{r,j}
    -\frac{\hat{x}_{r,i}}{D}\sum_{j=1}^{D}u_{r,j}\hat{x}_{r,j}
    \right)+\mathrm{dsumOptional}_{r,i}
    $$

    $$
    \mathrm{dgammaOut}_i=\sum_{r=1}^{N}\mathrm{inputdy}_{r,i}\,\hat{x}_{r,i},\qquad
    \mathrm{dbetaOut}_i=\sum_{r=1}^{N}\mathrm{inputdy}_{r,i}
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
      <td>dy</td>
      <td>输入</td>
      <td>主要的grad输入，对应公式中的`inputdy`。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>为正向融合算子的输入x1，对应公式中的`inputx1`。shape、数据类型与`dy`的shape、数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>为正向融合算子的输入x2，对应公式中的`inputx2`。shape、数据类型与`dy`的shape、数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>rstd</td>
      <td>输入</td>
      <td>表示正向输入x1、x2之和的标准差的倒数，对应公式中的`rstd`。shape需要与`dy`满足broadcast关系（前几维的维度和`dy`前几维的维度相同，前几维指`dy`的维度减去`gamma`的维度，表示不需要norm的维度）。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mean</td>
      <td>输入</td>
      <td>表示正向输入x1、x2之和的均值，对应公式中的`E(x)`。shape需要与`dy`满足broadcast关系（前几维的维度和`dy`前几维的维度相同，前几维指`dy`的维度减去`gamma`的维度，表示不需要norm的维度）。</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gamma</td>
      <td>输入</td>
      <td>表示需要norm的维度，对应公式中的`γ`。shape维度和`dy`后几维的维度相同。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dsum</td>
      <td>可选输入</td>
      <td>额外的反向梯度累加输入，对应公式中的输入`dsumOptional`。shape、数据类型与`dy`的shape、数据类型保持一致。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dx</td>
      <td>输出</td>
      <td>
        <ul>
          <li>表示输入x1+x2之和的梯度，对应公式中的`dxOut`。shape、数据类型与`dy`的shape、数据类型保持一致。</li>
          <li>数据类型、shape与输入x1的保持一致。</li>
        </ul>
      </td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dgamma</td>
      <td>输出</td>
      <td>
        <ul>
          <li>表示入参gamma的梯度，对应公式中的`dgammaOut`。shape与输入`gamma`一致。</li>
          <li>数据类型固定为FLOAT32，shape与输入gamma保持一致。</li>
        </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dbeta</td>
      <td>输出</td>
      <td>
        <ul>
          <li>表示正向入参beta的反向梯度，对应公式中的`dbetaOut`。shape与输入`gamma`一致。</li>
          <li>数据类型固定为FLOAT32，shape与输入gamma保持一致。</li>
        </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

  - <term>Atlas推理系列产品</term>、<term>Atlas训练系列产品</term>：输入参数`dy`、`x1`、`x2`和输出参数`dsum`、`dx`的数据类型不支持BFLOAT16。

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_add_layer_norm_grad](examples/test_aclnn_add_layer_norm_grad.cpp) | 通过[aclnnAddLayerNormGrad](docs/aclnnAddLayerNormGrad.md)接口方式调用AddLayerNormGrad算子。 |
| 图模式 | -  | 通过[算子IR](op_graph/add_layer_norm_grad_proto.h)构图方式调用AddLayerNormGrad算子。         |
