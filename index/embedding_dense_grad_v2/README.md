# EmbeddingDenseGradV2简介

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|昇腾910_95 AI处理器|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|
|Atlas 200I/500 A2推理产品|×|
|Atlas 推理系列产品|x|
|Atlas 训练系列产品|x|
|Atlas 200/300/500 推理产品|×|

## 功能说明

算子功能：实现 aclnnEmbedding 的反向计算, 将相同索引`indices`对应grad的一行累加到out上。

## 算子规格

  <table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
    <col style="width: 170px">
    <col style="width: 170px">
    <col style="width: 310px">
    <col style="width: 212px">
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
        <td>grad</td>
        <td>输入</td>
        <td>数据的原始梯度，Device侧的aclTensor。</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>grad输入对应的索引值，Device侧的aclTensor</td>
        <td>INT32、INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>numWeights</td>
        <td>属性</td>
        <td>输出tensor的首轴大小。</td>
        <td>uint64_t</td>
        <td>-</td>
      </tr>
      <tr>
        <td>paddingIdx</td>
        <td>属性</td>
        <td>将输出tensor中第paddingIdx行填充成0，如果paddingIdx为负数则不进行处理。</td>
        <td>uint64_t</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleGradByFreq</td>
        <td>属性</td>
        <td>根据单词出现的频率，是否对梯度进行缩放。若为true，对结果按词频进行缩放，若为false，不进行处理。</td>
        <td>bool</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>梯度求和的结果输出，Device侧的aclTensor</td>
        <td>FLOAT、FLOAT16、BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody></table>

  - <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>：grad不支持BFLOAT16、FLOAT16,indices不支持INT64。

## 约束说明

- 昇腾910B AI处理器、昇腾910_93 AI处理器：
  - 在参数shape超过以下限制时，输出无法保证高精度，若开启了确定性计算，也无法保证高性能
    - grad合轴成二维shape后，第一个维度超过INT32_MAX(2147483647)
    - numWeights超过INT32_MAX(2147483647)
  - indices合轴后维度超过INT32_INF(2139095040)时，无法保证高性能

## 算子调用

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_embedding_dense_grad_v2](./examples/eager_mode/test_aclnn_embedding_dense_grad_v2.cpp) | 通过[aclnnEmbeddingDenseBackward](./docs/aclnnEmbeddingDenseBackward.md)接口方式调用EmbeddingDenseGradV2算子。 |
| 图模式调用 | [test_geir_embedding_dense_grad_v2](./examples/op_graph/test_geir_embedding_dense_grad_v2.cpp)   | 通过[算子IR](./op_graph/embedding_dense_grad_v2_proto.h)构图方式调用EmbeddingDenseGradV2算子。 |
