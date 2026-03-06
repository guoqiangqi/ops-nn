# TfScatterAdd

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                          |    ×  |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×   |


## 功能说明

- 算子功能：将tensor updates中的值按指定的索引tensor indices加到tensor varRef的切片上。若有多于一个updates值被填入到varRef的同一个切片，那么这些值将会在这一切片上进行累加。

    输入shape需要满足以下约束：$updates.shape = indices.shape + varRef.shape[1:]$

- 计算公式：$varRef[indices[i,...,j],...] += updates[i,...,j,...]$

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
      <td>varRef</td>
      <td>输入 | 输出</td>
      <td>公式中的输入`varRef`，要进行更新的初始张量。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>公式中的输入`indices`，要更新的索引位置。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>update</td>
      <td>输入</td>
      <td>公式中的输入`updates`，要添加到`varRef`中的更新值。</td>
      <td>FLOAT32、FLOAT16、BFLOAT16、INT32、INT8、UINT8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口 | [test_aclnn_tf_scatter_add](examples/test_aclnn_tf_scatter_add.cpp) | 通过[aclnnTfScatterAdd](docs/aclnnTfScatterAdd.md)接口方式调用TfScatterAdd算子。 |