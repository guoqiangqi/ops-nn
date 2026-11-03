# ScatterElementsV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                          |    √  |
| <term>Atlas A3系列产品</term>    |    √    |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能: 将tensor src中的值按指定的轴和方向以及对应的位置关系逐个替换/累加/累乘至tensor self中。

- 示例：
  对于一个3D tensor，self会按照如下的规则进行更新：

  ```bash
  self[index[i][j][k]][j][k] += src[i][j][k] # 如果dim == 0 && reduction == 1
  self[i][index[i][j][k]][k] *= src[i][j][k] # 如果dim == 1 && reduction == 2
  self[i][j][index[i][j][k]] = src[i][j][k]  # 如果dim == 2 && reduction == 0
  ```

  在计算时需要满足以下要求：
  - self、index和src的维度数量必须相同。
  - 对于每一个维度d，有index.size(d) <= src.size(d)的限制。
  - 对于每一个维度d，如果d != dim,有index.size(d) <= self.size(d)的限制。
  - dim的值的大小必须在 [-self的维度数量, self的维度数量-1] 之间。
  - self的维度数应该小于等于8。
  - index中对应维度dim的值的大小必须在[0, self.size(dim)-1]之间。

在 Ascend 950（arch35）上，非 scalar updates、非确定性 `none` 模式在有效 rank 为 1～8、
`0 < indices.numel <= 8192` 且 self/src 元素数均不超过 INT32_MAX 时使用小更新量路径。
所有维度统一使用 128B tiling、`3xxxxxx` key 和同一启动入口，分别保留三个输入的 stride，
将 scatter 轴的目标 stride 置零后统一计算地址，不要求前几维为 1。
kernel 内部按 rank 做编译期地址计算特化；一维、二维每核最多 1024 线程，三至八维最多 512 线程。
按更新量分核，通过步进循环覆盖剩余元素，无需参数 UB buffer 或全核同步。
超出门限、确定性、scalar updates 和其他 reduction 使用原路径；重复索引仍不保证最后一次写入生效。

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
      <td>公式中的`self`，Device侧的aclTensor。</td>
      <td>UINT8、INT8、INT16、INT32、INT64、BOOL、FLOAT16、FLOAT32、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>dim</td>
      <td>输入</td>
      <td>用来scatter的维度，数据类型为INT64。</td>
      <td>int64_t</td>
      <td>-</td>
    </tr>
    <tr>
      <td>index</td>
      <td>输入</td>
      <td>公式中的`index`，Device侧的aclTensor。</td>
      <td>INT32、INT64。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>src</td>
      <td>输入</td>
      <td>公式中的`src`，Device侧的aclTensor。</td>
      <td>UINT8、INT8、INT16、INT32、INT64、BOOL、FLOAT16、FLOAT32、DOUBLE、COMPLEX64、COMPLEX128、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>reduction</td>
      <td>输入</td>
      <td>Host侧的字符串，选择应用的reduction操作。</td>
      <td>string</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的输出。</td>
      <td>FLOAT、FLOAT16、DOUBLE、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、BOOL</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_scatter](./examples/test_aclnn_scatter.cpp) | 通过[aclnnScatter&aclnnInplaceScatter](./docs/aclnnScatter&aclnnInplaceScatter.md)接口方式调用ScatterElementsV2算子。 |
