# AntiMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：将调用`DynamicMxQuant`量化得到的FLOAT4/FLOAT8的Tensor反量化为FLOAT16/BFLOAT16/FLOAT32格式。

- 反量化公式：

  $$
  X_{dq} = X_q \times scale
  $$

  - 其中$scale$由输入mxscale提供；$X_q$是量化得到的FLOAT4/FLOAT8张量；$X_{dq}$是反量化得到的FLOAT16/BFLOAT16/FLOAT32张量。
  - mxscale为FLOAT8_E8M0时（OCP MX，块大小32），$scale = 2^{sf - bias}$，其中$sf$是scale字节，$bias=127$。
  - mxscale为FLOAT8_E4M3FN时（NVFP4，块大小16），$scale$即E4M3FN字节表示的浮点数值，仅支持与FLOAT4_E2M1输入配合使用。

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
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
      <td>x</td>
      <td>输入</td>
      <td>待反量化的数据。由DynamicMxQuant量化得到的FLOAT4/FLOAT8张量。</td>
      <td>FLOAT4_E2M1、FLOAT4_E1M2、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mxscale</td>
      <td>输入</td>
      <td>调用DynamicMxQuant计算得到的量化尺度。</td>
      <td>FLOAT8_E8M0、FLOAT8_E4M3FN（仅FLOAT4_E2M1输入）</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>axis</td>
      <td>属性</td>
      <td>指定反量化轴，当前仅支持尾轴（-1 或 rank(x)-1）。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dst_type</td>
      <td>属性</td>
      <td>指定反量化后输出y的类型。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输入x反量化后的对应结果。shape与x一致。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 关于x、mxscale的shape约束说明如下：
  - 如果输入x的数据类型是float4_e2m1或float4_e1m2，x.shape[-1]必须是偶数。
  - axis仅支持尾轴：axis = -1或等价的axis = rank(x) - 1；传入其它轴时Host侧tiling返回失败。
  - mxscale.shape[rank(x) - 1] = (ceil(x.shape[-1] / 32) + 2 - 1) / 2。
  - mxscale.shape[-1] = 2。
  - rank(mxscale) = rank(x) + 1。
  - 其它维度与输入x一致。
  - axis 当前仅支持尾轴（-1 或 rank(x)-1），其它取值在 tiling 阶段返回错误。
  - 动态维度（-1/-2）当前未作为支持能力承诺：-2 仅表示 UnknownRank，-1 原样传递并由 tiling 校验；接入方应使用静态 shape。
  - 空 Tensor：x、y、mxscale 必须同时为空；kernel 对空输入直接返回，不执行 CopyIn/Compute/CopyOut。

### 输入组合（x 与 mxscale）

| 场景 | x dtype | mxscale dtype | blocksize |
| ---- | ------- | ------------- | --------- |
| MXFP8 E4M3 | FLOAT8_E4M3FN | FLOAT8_E8M0 | 32 / 64 |
| MXFP8 E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | 32 / 64 |
| MXFP4 E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | 32 |
| MXFP4 E1M2 | FLOAT4_E1M2 | FLOAT8_E8M0 | 32 |
| NVFP4 | FLOAT4_E2M1 | FLOAT8_E4M3FN | 16 |

FLOAT8_E4M3FN 仅能与 FLOAT4_E2M1 组合；其它 x 与 E4M3FN scale 组合返回 161002。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_anti_mx_quant](./examples/arch35/test_aclnn_anti_mx_quant.cpp) | 通过[aclnnAntiMxQuant](./docs/aclnnAntiMxQuant.md)接口方式调用AntiMxQuant算子。 |
| aclnn V2调用 | [test_aclnn_anti_mx_quant_v2](./examples/arch35/test_aclnn_anti_mx_quant_v2.cpp) | 通过[aclnnAntiMxQuantV2](./docs/aclnnAntiMxQuantV2.md)显式指定 blocksize（FP8 32/64，NVFP4 16）。 |
| torch接口 | [test_torch_anti_mx_quant](./examples/arch35/test_torch_anti_mx_quant.py) | 通过[anti_mx_quant](./docs/torchapi_anti_mx_quant.md)（`cann_ops_nn.anti_mx_quant`）调用AntiMxQuant算子。 |
