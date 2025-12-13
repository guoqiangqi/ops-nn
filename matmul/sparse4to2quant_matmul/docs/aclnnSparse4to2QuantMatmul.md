# aclnnSparse4to2QuantMatmul

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |

## 功能说明

- 算子功能：

  完成稀疏4:2量化的矩阵乘计算。

- 计算公式：

    $$
    out = x@sparseWeight * sparseWeightScale * xScale + bias
    $$

## 函数原型

每个算子分为[两段式接口](../../../docs/context/两段式接口.md)，必须先调用“aclnnSparse4to2QuantMatmulGetWorkspaceSize”接口获取入参并根据计算流程计算所需workspace大小，再调用“aclnnSparse4to2QuantMatmul”接口执行计算。
```Cpp
aclnnStatus aclnnSparse4to2QuantMatmulGetWorkspaceSize(
    const aclTensor* x, const aclTensor* sparseWeight, const aclTensor* index, const aclTensor* xScale,
    const aclTensor* sparseWeightScale, const aclTensor* bias, aclTensor* out, uint64_t* workspaceSize,
    aclOpExecutor** executor)
```

```Cpp
aclnnStatus aclnnSparse4to2QuantMatmul(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
```

## aclnnSparse4to2QuantMatmulGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1320px"><colgroup>
  <col style="width: 101px">
  <col style="width: 115px">
  <col style="width: 200px">
  <col style="width: 240px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
   <tbody>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>矩阵乘运算中的左矩阵。</td>
        <td><ul><li>仅支持2维输入，shape可表达为（m，k）。</li></ul></td>
        <td>INT8</td>
        <td>ND</td>
        <td>2</td>
        <td>×</td>
      </tr>
      <tr>
        <td>sparseWeight</td>
        <td>输入</td>
        <td>矩阵乘运算中的右矩阵，经过aclnnTransSparse4to2Para接口处理后的稀疏矩阵。</td>
        <td><ul><li>仅支持2维输入，ViewShape可表达为（n，k_half），其中k_half=(k + 7) / 8 * 8 / 2。</li><li>StorageShape从aclnnTransSparse4to2Para接口出参sparseWeightDims和sparseWeightDimsNum获取，获取的值为4维，与ViewShape的关系为(ceil(k_half / 32)，ceil(n / 16)，16，32)。</li></ul></td>
        <td>INT8</td>
        <td>FRACTAL_NZ</td>
        <td>4</td>
        <td>×</td>
      </tr>
      <tr>
        <td>index</td>
        <td>输入</td>
        <td>经过aclnnTransSparse4to2Para接口压缩后计算得到的索引矩阵。</td>
        <td><ul><li>4维输入，ViewShape可表达为(n，k_half)。</li><li>StorageShape从aclnnTransSparse4to2Para接口出参indexDims和indexDimsNum获取, 获取的值为4维，与ViewShape的关系为(ceil(k_half / 32)，ceil(n / 16)，16，8)。</li></ul></td>
        <td>UINT8</td>
        <td>ND</td>
        <td>4</td>
        <td>×</td>
      </tr>
      <tr>
        <td>xScale</td>
        <td>输入</td>
        <td>可选量化参数，缩放因子。</td>
        <td><ul><li>shape可表达为（m，）。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
      </tr>
      <tr>
        <td>sparseWeightScale</td>
        <td>输入</td>
        <td>可选量化参数，缩放因子。</td>
        <td><ul><li>shape可表达为（n，）。</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>输入</td>
        <td>可选偏置。</td>
        <td><ul><li>shape可表达为（n，）。</li></ul></td>
        <td>BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>×</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>输出的张量，公式中的out。</td>
        <td><ul><li>shape可表达为（m，n）。</li></ul></td>
        <td>BFLOAT16</td>
        <td>ND</td>
        <td>2</td>
        <td>×</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
    </tr>
  </tbody>
  </table>


- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。
  第一段接口会完成入参校验，出现以下场景时报错：
  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的必选输入x，sparseWeight，index或out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>输入输出的数据类型，shape，format, dtype不在支持的范围之内。</td>
    </tr>
  </tbody></table>

## aclnnSparse4to2QuantMatmul

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSparse4to2QuantMatmulGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明
1. x的最后一维即shape的描述中k的值不能超过65535。
2. 当前只支持sparseWeightScale，xScale均不是nullptr的场景。

## 调用示例

示例代码请参见[test_aclnn_sparse4to2quant_matmul](../examples/test_aclnn_sparse4to2quant_matmul.cpp)。

