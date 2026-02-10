# FakeMxQuant

##  产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：目的数据类型为FLOAT4类、FLOAT8类的MX量化后再反量化，模拟量化过程中带来的误差。在尾轴上，根据每blocksize个数，计算出这组数对应的量化尺度mxscale，然后对这组数每一个数都除以mxscale，根据round_mode转换到对应的quantDataType。再对量化结果进行反量化，将反量化结果y作为输出。根据scaleAlg的取值来指定计算mxscale的不同算法。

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
      <td>待量化数据。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>round_mode</td>
      <td>可选属性</td>
      <td>数据转换的模式</td>
      <td>STRING</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>quant_data_type</td>
      <td>可选属性</td>
      <td>指定量化结果的数据类型</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scale_alg</td>
      <td>可选属性</td>
      <td>mxscale的计算方法</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    </tr>
      <td>dst_max_value</td>
      <td>可选属性</td>
      <td>指示mxscale计算过程中max_type的取值</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    </tr>
      <td>y</td>
      <td>输出</td>
      <td>输入x量化+反量化后的结果</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 关于参数的约束说明如下：
  - x/y：rank(x) = rank(y) = 2/3，输入输出数据类型保持一致。
  - round_mode：量化结果数据类型为FLOAT4时，支持"rint"、"round"、"floor"；量化结果数据类型为FLOAT8时，仅支持"rint"。
  - quant_data_type：若量化结果数据类型为FLOAT4_E2M1，取值为40；若量化结果数据类型为FLOAT4_E1M2，取值为41；若量化结果数据类型为FLOAT8_E5M2，取值为35；若量化结果数据类型为FLOAT8_E4M3FN，取值为36。
  - scale_alg：若量化结果数据类型为FLOAT4_E1M2，取值仅支持0（OCP实现）;若量化结果数据类型为FLOAT4_E2M1，取值仅支持0或2（Dynamic Dtype Range实现）；若量化结果数据类型为FLOAT8，取值仅支持0或1（cuBLAS实现）。
  - dst_max_value：取值仅支持0.0或6.0-12.0，在scale_alg=2时生效。默认值0.0代表maxType为目标数据类型的最大值，若传入其它数值则按照传入的数值计算mxscale。仅支持在FLOAT4_E2M1场景设置该值。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_fake_mx_quant](./examples/test_aclnn_dynamic_mx_quant.cpp) | 通过[aclnnfakeMxQuant](./docs/aclnnFakeMxQuant.md)接口方式调用FakeMxQuant算子。 |