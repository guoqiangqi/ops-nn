# TensorScatterSub

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                     |     √    |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term>    |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                               |    ×     |

> 说明：Ascend 950PR/950DT 由本目录 kernel 直接支持；Atlas A2/A3 系列产品（含 200I/500 A2 推理产品）通过图模式融合规则（TensorScatterSubFusionPass，融合为 TensorMove + ScatterNdSub）支持，无独立 kernel。

各产品支持的dtype存在差异：

- <term>Ascend 950PR&950DT系列产品</term>：x、updates、y支持FLOAT16、FLOAT、INT32、INT8、UINT8。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas 200I/500 A2推理产品</term>：x、updates、y支持FLOAT16、FLOAT、INT32。

## 功能说明

- 算子功能：将x拷贝到输出y，再按照indices指定的位置，逐条将updates中对应的slice从y中减去。重复索引按输入顺序串行累减，结果确定。

- 计算公式：

$$
y = copy(x)\\
for\ i \in [0, N):\ y[indices_i] \mathrel{-}= updates_i
$$

其中N为indices.shape[:-1]的乘积，即slice条数。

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
      <td>待进行tensor_scatter_sub计算的源tensor，公式中的x。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>索引tensor，最后一维长度K表示每条索引覆盖x的前K个维度。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>待减去的slice数据，公式中的updates。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>计算结果tensor，shape与x相同。</td>
      <td>FLOAT16、FLOAT、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- x、updates、y的dtype必须一致；indices的dtype为INT32或INT64。
- y的shape与x的shape完全相同。
- x的维度范围为1D~8D。
- indices、updates为ND张量，维度上限为8维；超出维度上限时，图编译期由编译基座拒绝（实测错误码E80012，属编译基座行为，以实测为准，可能随版本变化）。
- 记K=indices.shape[-1]，必须满足1<=K<=x的维度数；updates的shape必须等于indices.shape[:-1]拼接x.shape[K:]。
- kernel按加权扁平偏移判定索引条目是否执行：将一条索引的各分量与其覆盖维度的步长加权求和得到扁平偏移，仅当该偏移落在y的数据范围内时，才在该偏移对应的位置执行减法，不逐分量检查各索引分量是否越界。因此，分量越界但加权偏移仍落在数据范围内的条目，会在对应位置执行减法。调用方须自行保证索引合法（第j个索引分量的取值在x第j维的[0,x.shape[j])范围内），越界索引属于非法输入，不保证其行为。
- indices存在重复索引时，按输入顺序逐条串行累减，结果确定。
- x、indices、updates允许为空tensor（元素数为0），此时y为x的拷贝。其中空indices指形状为(0, K)（K>=1，即indices.shape[:-1]的乘积为0且末维长度不为0）的形态；末维长度为0的形态（如(0,)）不支持，会在编译期被tiling校验拒绝。
- 支持动态shape/动态rank：图编译期用`-1`表示未知维度、`[-2]`表示未知rank；输出`y`继承`x`的shape。`x`或`indices`为未知rank（`[-2]`）时，shape推导跳过校验直接透传；`indices`末维为未知维度（`-1`）时，shape推导阶段跳过K与x维度数的上界检查，待维度具体化后再校验；`updates`含未知维度时，tiling的shape匹配校验对其宽容放行，以具体化后的形状为准。执行期各维度应先解析为具体非负值再进入tiling编译期校验：tiling显式拒绝的负值形态仅两类，即indices末维为负值（报EZ0012）与x的元素总数（各维乘积，含int64溢出哨兵）为负值（报EZ0009）；其余含负维度的形态（如x偶数个负维且乘积非负、indices前缀维为负）不被tiling拒绝，其中推导出的切片大小（x.shape[K:]的乘积）或条目数（indices.shape[:-1]的乘积）为负时，kernel跳过全部减法条目（y不受影响），此外不保证对这类形态的校验。

## 约束校验与错误码

上述约束在算子图编译期（tiling）校验，违反时算子编译失败并输出对应错误码：

| 违反约束 | 错误码 |
| :--- | :--- |
| x的dtype不属于{FLOAT16, FLOAT, INT32, INT8, UINT8} | EZ0019 |
| indices的dtype不属于{INT32, INT64} | EZ0019 |
| updates的dtype与x不一致 | EZ0020 |
| x的维度数不在1D~8D范围内 | EZ0011 |
| indices的维度数小于1 | EZ0011 |
| K大于x的维度数 | EZ0012 |
| indices末维长度为0（如(0,)形态） | EZ0012 |
| indices末维为未知维度（负值，未具体化即到达tiling） | EZ0012 |
| updates的shape不等于indices.shape[:-1]拼接x.shape[K:] | EZ0009 |
| 规模超出int64可表示范围（x的元素总数、indices.shape[:-1]的乘积、x.shape[K:]的乘积或x的步长计算溢出） | EZ0009 |

- 空tensor（元素数为0）不属于规模溢出，校验放行。
- indices、updates超出ND张量维度上限（8维）时由编译基座在图编译期拒绝，实测错误码E80012；该行为属编译基座，以实测为准，可能随版本变化。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td><a href="./examples/test_geir_tensor_scatter_sub.cpp">test_geir_tensor_scatter_sub</a></td>
    <td>通过<a href="./op_graph/tensor_scatter_sub_proto.h">算子IR</a>构图方式调用TensorScatterSub算子。</td>
  </tr>
</tbody>
</table>
