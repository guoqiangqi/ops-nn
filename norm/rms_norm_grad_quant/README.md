# aclnnRmsNormGrad

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    x     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    x     |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×     |
| <term>Atlas 推理系列产品</term>                          |    x     |
| <term>Atlas 训练系列产品</term>                          |    ×     |

## 功能说明

- 接口功能：RmsNormGrad是用于计算RmsNorm的梯度，即在反向传播过程中计算输入张量的梯度的算子。RmsNormGradQuant算子将RmsNormGrad和Quantize两个算子融合，RmsNormGrad计算完dx后进行quant计算，减少搬入搬出操作。
- 算子公式：
  $$
  dx_i= (dy_i * g_i - \frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * \operatorname{Mean}(\mathbf{y})) * \frac{1} {\operatorname{Rms}(\mathbf{x})},  \quad \text { where } \operatorname{Mean}(\mathbf{y}) = \frac{1}{n}\sum_{i=1}^n (dy_i * g_i * x_i * \frac{1}{\operatorname{Rms}(\mathbf{x})})
  $$
  - divMode为True时:
  $$
  dx_i\_quant=round((dx_i/scales\_x)+offset\_x)
  $$
  - divMode为False时：
  $$
  dx_i\_quant=round((dx_i*scales\_x)+offset\_x)
  $$
  $$
  dg_i = \frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * dy_i
  $$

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
      <td>dy（aclTensor*）</td>
      <td>输入</td>
      <td>表示反向传回的梯度，对应公式中的`dy`。</td>
      <td>支持空Tensor。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>表示正向算子的输入，表示被标准化的数据，对应公式中的`x`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape和dtype与dy保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstd（aclTensor*）</td>
      <td>输入</td>
      <td>表示正向算子的中间计算结果，对应公式中的`Rms(x)`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需要满足rstd_shape = x_shape[0:n]，n < x_shape.dims()，n与`gamma`的n一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma（aclTensor*）</td>
      <td>输入</td>
      <td>表示正向算子进行归一化计算的缩放因子（权重），对应公式中的`gamma`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape需要满足gamma_shape = x_shape[n:], n < x_shape.dims()。</li><li>dtype与dy相同或为FLOAT32。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalesX（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入梯度量化缩放因子，对应公式中的`scales_x`。</td>
      <td><ul><li>支持空Tensor。</li><li>固定为标量Tensor，shape为[1]。</li><li>dtype与dy相同或为FLOAT32。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>offsetXOptional（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入梯度量化零点，对应公式中的`offset_x`。</td>
      <td><ul><li>支持空Tensor。</li><li>固定为标量Tensor，shape为[1]。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>quantMode（char*）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td><ul><li>仅支持”static”，静态量化。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>divModeOptional（bool）</td>
      <td>输入</td>
      <td>公式中决定量化公式是否使用除法的参数，数据类型为bool。</td>
      <td><ul><li>支持True和False, 默认为True</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dxOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入`x`的梯度，对应公式中的`dx`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape与入参`dy`的shape保持一致。</li></ul></td>
      <td>HiF8、INT8</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dgammaOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示`gamma`的梯度，对应公式中的`dg`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape与入参`gamma`的shape保持一致。</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
  </tbody>
  </table>

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_rms_norm_grad_quant](examples/test_aclnn_rms_norm_grad_quant.cpp) | 通过[aclnnRmsNormGradQuant](docs/aclnnRmsNormGradQuant.md)接口方式调用RmsNormQuant算子。 |