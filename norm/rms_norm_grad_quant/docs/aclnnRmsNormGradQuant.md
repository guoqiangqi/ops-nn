# aclnnRmsNormGrad

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/norm/rms_norm_grad_quant)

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

- 接口功能：RmsNormGrad是用于计算RmsNorm的梯度，即在反向传播过程中计算输入张量的梯度的算子。Quant算子则是在尾轴上按blocksize分组进行量化的算子。RmsNormGradQuant算子将两个算子融合，RmsNormGrad计算完dx后输出给到Quant算子，减少搬入搬出操作。
- 算子公式：

  - 正向公式：

  $$
  \operatorname{y_i}=\frac{x_i}{\operatorname{Rms}(\mathbf{x})}*g_i+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  - divMode为True时:
  $$
  \operatorname{y\_quant}=round((y_i/scales)+zero\_points)
  $$
  - divMode为False时:
  $$
  \operatorname{y\_quant}=round((y_i*scales)+zero\_points)
  $$
  - 反向推导：

  $$
  dx_i= (dy_i * g_i - \frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * \operatorname{Mean}(\mathbf{y})) * \frac{1} {\operatorname{Rms}(\mathbf{x})},  \quad \text { where } \operatorname{Mean}(\mathbf{y}) = \frac{1}{n}\sum_{i=1}^n (dy_i * g_i * x_i * \frac{1}{\operatorname{Rms}(\mathbf{x})})
  $$
  - divMode为True时:
  $$
  dx_i\_quant=round((dx_i/scales\_x)+zero\_points\_x)
  $$
  - divMode为False时：
  $$
  dx_i\_quant=round((dx_i*scales\_x)+zero\_points\_x)
  $$
  $$
  dg_i = \frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * dy_i
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用`aclnnRmsNormGradQuantGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnRmsNormGradQuant`接口执行计算。

```Cpp
aclnnStatus aclnnRmsNormGradQuantGetWorkspaceSize(
  const aclTensor *dy,
  const aclTensor *x,
  const aclTensor *rstd,
  const aclTensor *gamma,
  const aclTensor *scalesXOptional,
  const aclTensor *zeroPointXOptional,
  const bool divModeOptional,
  const aclTensor *dxOut,
  const aclTensor *dgammaOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnRmsNormGradQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnRmsNormGradQuantGetWorkspaceSize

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
      <td><ul><li>支持空Tensor。</li><li>shape与入参`dy`的shape保持一致。</li></ul></td>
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
      <td><ul><li>支持空Tensor。</li><li>shape需要满足gamma_shape = x_shape[n:], n < x_shape.dims()。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalesXOptional（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入梯度量化缩放因子，对应公式中的`scales_x`。</td>
      <td><ul><li>支持空Tensor。</li><li>固定为标量Tensor，shape为[1]</li><li>若为None，则不作量化</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>zeroPointXOptional（aclTensor*）</td>
      <td>输入</td>
      <td>表示输入梯度量化零点，对应公式中的`zero_point_x`。</td>
      <td><ul><li>支持空Tensor。</li><li>固定为标量Tensor，shape为[1]。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>divMode（bool）</td>
      <td>输入</td>
      <td>公式中决定量化公式是否使用除法的参数，数据类型为bool。</td>
      <td><ul><li>支持True和False, 默认为True</li></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
    <tr>
      <td>dxOut（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入`x`的梯度，对应公式中的`dx`。</td>
      <td><ul><li>支持空Tensor。</li><li>shape与入参`dy`的shape保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16、HiF8、INT8</td>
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
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回用户需要在Device侧申请的workspace大小。</td>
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
      <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
    </tr>
    <tr>
      <td rowspan="1">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="1">161002</td>
      <td>输入或输出的数据类型不在支持范围之内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>参数不满足参数说明中的要求。</td>
    </tr>
  </tbody></table>

## aclnnRmsNormGradQuan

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnRmsNormGradGetWorkspaceSize获取。</td>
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

- 各产品支持数据类型说明：
  - <term>Ascend 950PR/Ascend 950DT</term>：
    
    | `dy`数据类型 | `x`数据类型 | `rstd`数据类型 | `gamma`数据类型 | `scalesXOptional`数据类型 | `zeroPointXOptional`数据类型 | `dxOut`数据类型 | `dgammaOut`数据类型 |
    | ------------ | ----------- | -------------- | --------------- | ------------------------- | ---------------------------- | --------------- | ------------------- |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT32         | -                         | -                            | FLOAT16         | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | FLOAT32         | -                         | -                            | BFLOAT16        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT16         | -                         | -                            | FLOAT16         | FLOAT32             |
    | FLOAT32      | FLOAT32     | FLOAT32        | FLOAT32         | -                         | -                            | FLOAT32         | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | BFLOAT16        | -                         | -                            | BFLOAT16        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT16         | FLOAT32                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | FLOAT32      | FLOAT32     | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | BFLOAT16        | FLOAT32                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT16         | FLOAT16                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | BFLOAT16        | BFLOAT16                  | INT32                        | HIFLOAT8        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT32         | FLOAT16                   | INT32                        | HIFLOAT8        | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | FLOAT32         | BFLOAT16                  | INT32                        | HIFLOAT8        | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | INT8            | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | INT8            | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT16         | FLOAT32                   | INT32                        | INT8            | FLOAT32             |
    | FLOAT32      | FLOAT32     | FLOAT32        | FLOAT32         | FLOAT32                   | INT32                        | INT8            | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | BFLOAT16        | FLOAT32                   | INT32                        | INT8            | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT16         | FLOAT16                   | INT32                        | INT8            | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | BFLOAT16        | BFLOAT16                  | INT32                        | INT8            | FLOAT32             |
    | FLOAT16      | FLOAT16     | FLOAT32        | FLOAT32         | FLOAT16                   | INT32                        | INT8            | FLOAT32             |
    | BFLOAT16     | BFLOAT16    | FLOAT32        | FLOAT32         | BFLOAT16                  | INT32                        | INT8            | FLOAT32             |

- 确定性计算：
  - aclnnRmsNormGradQuant默认非确定性实现，支持通过aclrtCtxSetSysParamOpt开启确定性。

