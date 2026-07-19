# aclnnNonZeroWithValue

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/index/non_zero_with_value)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

> 说明：本 aclnn 接口为 arch35（<term>Ascend 950</term>）新增。<term>Atlas A2</term> 等既有产品的 NonZeroWithValue 由既有 TIK 实现负责，不在本接口范围内。

## 功能说明

- 算子功能：找出 2D 输入 `x` 中的非零元素，一次返回三个输出：非零元素的值 `value`、非零元素坐标 `index`（坐标主序 [2, numel]）、非零元素个数 `count`。
- 静态 max-size 语义：`value`/`index`/`count` 均按最坏情况（全部非零）**静态申请**，不是数据依赖 shape。有效长度统一由 `count` 给出，`value`/`index` 的前 `count` 段为有效数据，其余为无效预留区。
- 非零判定遵循 IEEE 语义：`nan != 0` 为真（nan 计非零）；±inf 计非零；-0.0 视为零（排除）。遍历顺序为行主序，结果确定性稳定。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用 “aclnnNonZeroWithValueGetWorkspaceSize” 接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用 “aclnnNonZeroWithValue” 接口执行计算。

```cpp
aclnnStatus aclnnNonZeroWithValueGetWorkspaceSize(
  const aclTensor *x,
  bool             transpose,
  int64_t          dtype,
  aclTensor       *valueOut,
  aclTensor       *indexOut,
  aclTensor       *countOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnNonZeroWithValue(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnNonZeroWithValueGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
  <col style="width: 130px">
  <col style="width: 110px">
  <col style="width: 380px">
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度（shape）</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待计算的目标张量，严格 2D。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2</td>
    </tr>
    <tr>
      <td>transpose</td>
      <td>输入（属性）</td>
      <td>标识 index 排布。当前仅支持 <b>true</b>（坐标主序）；false 不支持。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dtype</td>
      <td>输入（属性）</td>
      <td>控制 index 输出的数据类型。当前仅支持 int32（DT_INT32=3）。</td>
      <td>INT64（枚举值）</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>valueOut</td>
      <td>输出</td>
      <td>非零元素的值，静态 max-size，有效长度 = count。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1，shape = [row*col]</td>
    </tr>
    <tr>
      <td>indexOut</td>
      <td>输出</td>
      <td>非零元素坐标，坐标主序 [2, numel] 展平：前半段行号、后半段列号。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1，shape = [2*row*col]</td>
    </tr>
    <tr>
      <td>countOut</td>
      <td>输出</td>
      <td>非零元素个数（有效长度）。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1，shape = [1]</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在 Device 侧申请的 workspace 大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回 op 执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：
  <table style="undefined;table-layout: fixed; width: 1071px"><colgroup>
  <col style="width: 265px">
  <col style="width: 149px">
  <col style="width: 657px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的 x / valueOut / indexOut / countOut 是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>x 的数据类型不是 float32，或输出 dtype 不匹配。</td>
    </tr>
    <tr>
      <td>x 不是 2D。</td>
    </tr>
    <tr>
      <td>transpose 不为 true。</td>
    </tr>
    <tr>
      <td>dtype 不为 int32（3）。</td>
    </tr>
  </tbody>
  </table>

## aclnnNonZeroWithValue

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1042px"><colgroup>
  <col style="width: 141px">
  <col style="width: 110px">
  <col style="width: 791px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在 Device 侧申请的 workspace 内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在 Device 侧申请的 workspace 大小，由第一段接口获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op 执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的 Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 仅支持 <term>Ascend 950</term>（arch35）。
- 仅支持 float32 输入、严格 2D、`transpose=true`（坐标主序）、`dtype=int32`。
- 输出为静态 max-size：`value`/`index` 按最坏情况（全非零）申请，有效长度由 `count` 给出。使用方需按 `value=[row*col]`、`index=[2*row*col]`、`count=[1]` 申请输出内存。
- 确定性计算：本接口为确定性实现（多核前缀和 + SyncAll，与核调度无关）。
