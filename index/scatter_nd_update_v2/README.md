# ScatterNdUpdateV2

##  产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                          |    ×  |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×   |

## 功能说明

- 算子功能：将`updates`数据按`indices`指定的多维坐标写入`var`的对应位置。

- Shape约束：
  - indices.shape[-1] ≤ var.ndim
  - updates.shape = indices.shape[:-1] + var.shape[indices.shape[-1]:]

- 计算公式：

  ```
  var[indices[..., 0], indices[..., 1], ..., indices[..., K-1]] = updates[...]
  # 其中 K = indices.shape[-1]
  ```

- 示例：

  ```
  var.shape = [2, 2, 2], indices.shape = [2, 2], updates.shape = [2, 2]
  # K = 2, updates.shape = [2] + var.shape[2:] = [2, 2]
  var[indices[0, 0], indices[0, 1]] = updates[0]
  var[indices[1, 0], indices[1, 1]] = updates[1]
  ```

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
      <td>varRef</td>
      <td>输入</td>
      <td>待更新的tensor，Device侧的aclTensor。</td>
      <td>INT8、INT16、INT32、INT64、BOOL、FLOAT16、FLOAT32、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>多维坐标索引，Device侧的aclTensor。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>updates</td>
      <td>输入</td>
      <td>更新数据，Device侧的aclTensor。</td>
      <td>与varRef一致</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>varRef</td>
      <td>输出</td>
      <td>更新后的tensor，与输入varRef共享内存。</td>
      <td>与输入varRef一致</td>
      <td>ND</td>
    </tr>
  </tbody></table>


## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | - | 通过aclnnInplaceScatterNdUpdateV2接口方式调用ScatterNdUpdateV2算子。 |
