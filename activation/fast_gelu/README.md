# FastGelu

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT9</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √      |

## 功能说明

- 算子功能：
    根据seed、seed1和offset，计算随机数输入参数key和counter，其次调用philox_random算法生成随机数，在调用uniform算法完成uint32类型随机数的归一化，最后调用compare_scalar比较函数完成mask结果输出。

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
      <td>获取输入shape的大小。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>u</td>
      <td>输出</td>
      <td>获取输出的tensor。</td>
      <td>UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明
| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [aclnn_dropout_gen_mask](../dsa_gen_bit_mask/op_host/op_api/aclnn_dropout_gen_mask.cpp) | 通过[StatelessDropoutGenMask](../dsa_gen_bit_mask/docs/aclnnDropoutGenMask.md)接口方式调用stateless_drop_out_gen_mask算子。 |
