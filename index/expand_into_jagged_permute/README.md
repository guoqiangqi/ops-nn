# ExpandIntoJaggedPermute

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √   |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：将稀疏数据置换索引从表维度扩展到批次维度，适用于稀疏特征在不同rank中具有不同批次大小的情况。
- 计算公式：

$$
len = outputOffset[i+1] - outputOffset[i]
$$

$$
outputPermuteOut[outputOffset[i]:outputOffset[i+1]] = arange(inputOffset[permute[i]],inputOffset[permute[i]]+len)
$$

公式中的 `inputOffset`、`outputOffset` 和 `outputPermuteOut` 分别对应公开ACLNN参数
`inputOffsets`、`outputOffsets` 和 `out`；单数写法表示公式中的单个张量变量。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 150px">
  <col style="width: 150px">
  <col style="width: 500px">
  <col style="width: 250px">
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
      <td>permute</td>
      <td>输入</td>
      <td>表示表级别的置换索引。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>inputOffsets</td>
      <td>输入</td>
      <td>表示表级别长度的互斥偏移量。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>outputOffsets</td>
      <td>输入</td>
      <td>表示表级别置换长度的互斥偏移量。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>表示公式中的输出。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
        <tr>
      <td>outputSize</td>
      <td>属性</td>
      <td><ul><li>输出结果的长度。</li></ul></td>
      <td>INT64_t</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

设P为permute的长度。inputOffset、outputOffset均为一维[P+1]，outputPermuteOut为一维[outputSize]；
P=0时outputSize必须为0，P>0时P<=outputSize<=INT32_MAX。inputOffset和outputOffset首值为0且严格递增，
其中outputOffset末值等于outputSize，inputOffset末值表示源数据空间长度，不要求等于outputSize。
对每个目标段i，还必须满足
`inputOffset[permute[i]] + (outputOffset[i+1] - outputOffset[i]) - 1 <= INT32_MAX`，保证每个生成索引
都能由int32输出表示；该条件不要求目标段长度小于所选源段长度。
outputPermuteOut支持一维非连续view；view stride必须为非负元素步长，outputSize>1时不能为0，且物理访问范围必须有效。

这些元素值关系是调用方的合法输入前提。当前 arch35 Host Tiling 只校验 Tensor descriptor、属性、
shape 和输出 view，不读取 `permute`、`inputOffset` 或 `outputOffset` 的元素值；非法元素值不保证在
第一段接口被拒绝，也不承诺输出内容。Kernel 的防御性边界检查只用于避免非法数据导致未受保护的访问。

OpDef 配置标记支持动态Shape/动态Rank，但当前算子目录没有公开 REG_OP/proto 或 op_graph
InferShape/ShapeRange 实现。进入 arch35 Tiling 和两段式 ACLNN 调用前，四个 Tensor 必须
具体化为一维、长度关系明确的实际 shape；动态未知维度或未知 rank 不能直接作为当前执行输入。
第二段接口通过stream异步执行，必须在对应stream同步或等待事件完成后读取outputPermuteOut；
在执行完成前保持workspace、executor、stream和相关Tensor有效。

## 参数命名映射

不同接口层使用以下等价参数名：

| ACLNN 公开接口 | OpDef/IR 注册名 | 说明 |
| --- | --- | --- |
| `permute` | `permute` | 表级置换索引 |
| `inputOffsets` | `input_offsets` | 源段偏移 |
| `outputOffsets` | `output_offsets` | 目标段偏移 |
| `out` | `output_permute` | 展平后的输出索引 |
| `outputSize` | `output_size` | 输出长度属性 |

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_expand_into_jagged_permute.cpp](examples/test_aclnn_expand_into_jagged_permute.cpp) | 通过[aclnnExpandIntoJaggedPermute](docs/aclnnExpandIntoJaggedPermute.md)接口方式调用ExpandIntoJaggedPermute算子。 |
