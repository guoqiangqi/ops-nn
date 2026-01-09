# OptimizedTransducer

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 算子功能：完成计算输入音频序列与输出文本序列之间的损失。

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
      <td>logits</td>
      <td>输入</td>
      <td>输入序列</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>targets</td>
      <td>输入</td>
      <td>目标序列</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>logit_lengths</td>
      <td>输入</td>
      <td>每个输入序列的长度</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>logit_lengths</td>
      <td>输入</td>
      <td>每个目标序列的长度</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>loss</td>
      <td>输出</td>
      <td>损失结果</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad</td>
      <td>输出</td>
      <td>输入logits的梯度结果</td>
      <td>FLOAT32、FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr> 
      <td>blank</td> 
      <td>属性</td> 
      <td>blank的索引位置，默认为-1</td> 
      <td>INT</td> 
      <td>-</td> 
    </tr>
    <tr> 
      <td>clamp</td> 
      <td>属性</td> 
      <td>梯度的范围，默认为-1表示不限制梯度</td> 
      <td>DOUBLE</td> 
      <td>-</td> 
    </tr>
    <tr> 
      <td>reduction</td> 
      <td>属性</td> 
      <td>归约模式：none（无归约），sum（求和），mean（平均）。</td> 
      <td>STRING</td> 
      <td>-</td> 
    </tr>
    <tr> 
      <td>fused_log_softmax</td> 
      <td>属性</td> 
      <td>输入是否经过log_softmax，默认为true</td> 
      <td>BOOL</td> 
      <td>-</td> 
    </tr>
    <tr> 
      <td>requires_grad</td> 
      <td>属性</td> 
      <td>是否需要计算梯度，默认为true</td> 
      <td>BOOL</td> 
      <td>-</td> 
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_optimized_transducer](./examples/test_aclnn_optimized_transducer.cpp) | 通过aclnnOptimizedTransducer接口方式调用OptimizedTransducer算子。 |

## aclnn算子使用
logits为输入序列，数据类型是float32或者float16，shape为(B, T, U, V)。

targets为目标序列，数据类型是int32，shape为(B, U - 1)，取值范围是[0, V - 1]，不包括blank取值，例如blank为0，取值范围为[1, V - 1]。

logit_lengths为输入序列中每个batch对应的有效T值，数据类型是int32，shape为(B)，取值范围是[1, T]，其中最大值需要取到T。

target_lengths为输入序列中每个batch对应的有效U值，数据类型是int32，shape为(B)，取值范围是[1, U - 1]，其中最大值需要取到U - 1。

blank为输入参数，参数类型为int32，代表空操作的索引，取值范围是[-V, V - 1]，例如当blank为-1时代表索引是最后一维。

clamp为输入参数，参数类型为float32，代表输入序列的梯度的取值范围，只有当clamp为非负数时有效，例如clamp为0.1梯度的最小值为-0.1，最大值为0.1。

reduction为输入参数，类型为string，代表规约类型，取值范围是["none", "mean", "sum"]。

fused_log_softmax为输入参数，类型为bool，代表输入序列是否是log_softmax后的结果，如果为True，输入序列是原序列，否则输入需要对最后一维进行log_softmax。

requires_grad为输入参数，类型为bool，代表输入序列是否需要计算梯度。

loss为损失输出序列，数据类型是float32或者float16，shape为(B)。

grad为logits的梯度输出序列，数据类型是float32或者float16，shape为(B, T, U, V)，grad输出只有当requires_grad为True时才会返回结果。

在kernel侧计算时按照规约类型为none进行处理，aclnnOptimizedTransducer接口计算时没有根据reduction进行计算，而是按照none类型处理，返回的loss和grad都是none类型结果，需要在host侧根据reduction处理loss和grad。

## pybind算子使用
pybind侧先调用aclnnOptimizedTransducer核函数得到2个结果张量loss和tensor，注意loss和tensor都是按照none类型计算结果。

接着判断reduction，如果reduction为sum，那么返回{loss.sum(), grad}，如果reduction为mean，那么返回{loss.mean(), grad / logits.size(0)}，如果reduction为none，那么直接返回{loss, grad}。