# GatherElementsV2

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|昇腾910_95 AI处理器|×|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|
|Atlas 200I/500 A2推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|
|Atlas 200/300/500 推理产品|×|

## 功能说明

- 算子功能：对输入tensor中指定的维度dim进行数据聚集。

- 计算公式：
  给定张量$self$，维度$d$，和一个索引张量$index$，定义$n$是$self$的维度，$i_d$表示维度$d$的索引，$index_{i_d}$表示索引张量$index$在维度$d$上的第$i_d$个索引值。对指定维度d的gather功能可以用如下的数学公式表示：

  $$
  gather(X,index,d)_{i_0,i_1,\cdots,i_{d-1},i_{d+1},\cdots,i_{n-1}} = self_{i_0,i_1,\cdots,i_{d-1},index_{i_d},i_{d+1},\cdots,i_{n-1}}
  $$

- 示例：
  - 示例1：
    假设输入张量$self=\begin{bmatrix}1 & 2 & 3\\ 4 & 5 & 6\\ 7 & 8 & 9\end{bmatrix}$，索引张量$index=\begin{bmatrix}0 & 2\\ 1 & 0\end{bmatrix}$，$dim = 0$，那么输出张量$out=\begin{bmatrix}1 & 8\\ 4 & 2\end{bmatrix}$，具体计算过程如下：
    $$
    \begin{aligned} out_{0,0}&=self_{index_{0,0}, 0}=self_{0,0}=1 \\
    out_{0,1}&=self_{index_{0,1}, 1}=self_{2,1}=8 \\
    out_{1,0}&=self_{index_{1,0}, 0}=self_{1,0}=4 \\
    out_{1,1}&=self_{index_{1,1}, 1}=self_{0,1}=2 \end{aligned}
    $$
  - 示例2：
    假设输入张量$self=\begin{bmatrix}1 & 2 & 3\\ 4 & 5 & 6\\ 7 & 8 & 9\end{bmatrix}$，索引张量$index=\begin{bmatrix}0 & 2\\ 1 & 0\end{bmatrix}$，$dim = 1$，那么输出张量$out=\begin{bmatrix}1 & 3\\ 5 & 4\end{bmatrix}$，具体计算过程如下：
    $$
    \begin{aligned} out_{0,0}&=self_{0, index_{0,0}}=self_{0,0}=1 \\
    out_{0,1}&=self_{0, index_{0,1}}=self_{0,2}=3 \\
    out_{1,0}&=self_{1, index_{1,0}}=self_{1,1}=5 \\
    out_{1,1}&=self_{1, index_{1,1}}=self_{1,0}=4 \end{aligned}
    $$

## 参数说明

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
      <td>self</td>
      <td>输入</td>
      <td>公式中的self，Device侧的aclTensor。</td>
      <td>FLOAT、FLOAT16、BFLOAT1、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>属性</td>
      <td>公式中的d，Host侧的整型。</td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输入</td>
      <td>公式中的index，Device侧的aclTensor。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>待进行abs计算的出参，公式中的out_i。</td>
      <td>FLOAT、FLOAT16、BFLOAT1、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_gather](./examples/test_aclnn_gather.cpp) | 通过[aclnnGather](./docs/aclnnGather.md)接口方式调用GatherElementsV2算子。 |
