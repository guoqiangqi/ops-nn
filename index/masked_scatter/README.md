# MaskedScatter

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/index/masked_scatter)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |

## 功能说明

根据掩码(mask)张量中元素为True的位置，复制(source)中的元素到(selfRef)对应的位置上。

## 参数说明


  <table style="undefined;table-layout: fixed; width: 1477px"><colgroup>
    <col style="width: 147px">
    <col style="width: 120px">
    <col style="width: 233px">
    <col style="width: 255px">
    <col style="width: 270px">
    <col style="width: 143px">
    <col style="width: 164px">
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
        <td>selfRef</td>
        <td>输入</td>
        <td>输入Tensor。</td>
        <td>-</td>
        <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、BOOL、BFLOAT16</td>
        <td>ND</td>
        <td>-</td>
        <td>√</td>
      </tr>
      <tr>
        <td>mask</td>
        <td>输入</td>
        <td>输入Tensor。</td>
        <td>shape不能大于selfRef，且需要和selfRef满足<a href="../../docs/zh/context/broadcast关系.md">broadcast关系</a>。</td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>source</td>
        <td>输入</td>
        <td>输入Tensor。</td>
        <td>元素数量需要大于等于mask中元素为true的数量。</td>
        <td>与selfRef相同</td>
        <td>ND</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
  </table>

## 约束说明

无

## 调用示例

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_masked_scatter](./examples/test_aclnn_masked_scatter.cpp) | 通过[aclnnInplaceMaskedScatter](docs/aclnnInplaceMaskedScatter.md)接口方式调用MaskedScatter算子。 |