# IndexPut

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    ×    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    √    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √    |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×    |
| <term>Atlas 推理系列产品</term>                          |    ×    |
| <term>Atlas 训练系列产品</term>                          |    ×    |

## 功能说明

- 接口功能：根据索引indices将输入self对应坐标的数据与输入values进行替换或累加。
- 计算公式：

  - accumulate = False:

    $$
    self[indices] = values
    $$

  - accumulate = True:

    $$
    self[indices]  = self[indices]  + values
    $$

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
        <td>selfRef</td>
        <td>输入</td>
        <td>公式中的self。数据类型和values一致。</td>
        <td>FLOAT、FLOAT16、INT8、BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>indices</td>
        <td>输入</td>
        <td>公式中的indices。BOOL 掩码索引由框架层（torch_npu）在调用本接口前转换为整型索引后下发，本接口的索引数据类型为 INT32/INT64。列表元素为nullptr表示该维为None；shapeSize为0的非空整型张量表示空索引，本次写入为no-op。</td>
        <td>INT32、INT64</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>values</td>
        <td>输入</td>
        <td>公式中的values。</td>
        <td>和selfRef一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>accumulate</td>
        <td>输入</td>
        <td>累加或更新的操作类型标志位，Host侧的布尔值。<ul><li>accumulate为True时为累加；</li><li>accumulate为False时为更新。</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>unsafe</td>
        <td>输入</td>
        <td>检查索引是否在有效范围内标志位。<ul><li>unsafe为True时，索引越界会直接报错退出执行；</li><li>当unsafe为False时，如果出现了索引越界，就可能出现运行时异常。</li></ul></td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

## 约束说明

- 输入参数selfRef, indices, values一般有以下约束：
  - indices中的Tensor个数不能超过selfRef的维度（最大8维）。
  - 当indices数据类型为BOOL时，各Tensor作为掩码输入，按顺序依次对应selfRef的维度，每个掩码Tensor的各维度大小必须与selfRef中对应位置的维度大小完全一致（BOOL 掩码由框架层转换为整型索引后调用本接口）。
  - values的维度需满足以下公式或广播后满足以下公式：
    - values.Dims() = indices[i].Dims() + (selfRef.Dims() - indices.size())
- accumulate为True时，FLOAT16/BFLOAT16/INT8 累加为逐元素按自身 dtype 累加，语义与 `torch.index_put` 一致（910B3 上已验证与 CPU 参考逐位对齐）。
- 默认使用多核原子累加。调用方可通过aclrtCtxSetSysParamOpt(ACL_OPT_DETERMINISTIC, 1)开启确定性计算；开启后固定单核按索引输入顺序累加，保证重复索引场景多次运行结果一致。
- 非连续Tensor支持：selfRef、indices、values均支持非连续Tensor。

## 调用说明

| 调用方式  | 调用样例                                                   | 说明                                                                          |
| --------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------- |
| aclnn调用 | [test_aclnn_index_put_experimental](./examples/test_aclnn_index_put_experimental.cpp) | 通过[aclnnIndexPutExperimental](./docs/aclnnIndexPutExperimental.md)接口方式调用IndexPut算子。 |
