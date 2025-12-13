# aclnnTransSparse4to2Para

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |

## 功能说明

- 算子功能：

  对结构化稀疏的weight矩阵进行压缩预处理，输出压缩后的稀疏矩阵以及对应的索引矩阵。


## 函数原型

```Cpp
aclnnStatus aclnnTransSparse4to2Para(
    const int8_t* weight, aclIntArray* shape, int8_t** sparseWeight, int64_t** sparseWeightDims,
    uint64_t* sparseWeightDimsNum, uint8_t** index, int64_t** indexDims, uint64_t* indexDimsNum)
```

## aclnnTransSparse4to2Para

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
        <td>weight</td>
        <td>输入</td>
        <td>矩阵乘运算中未压缩的稀疏右矩阵。</td>
        <td><ul><li>shape可表达为（n，k）。</li><li>满足每4个元素至少2个零。</li></ul></td>
        <td>INT8</td>
        <td>ND</td>
        <td>2</td>
        <td>×</td>
      </tr>
      <tr>
        <td>shape</td>
        <td>输入</td>
        <td>矩阵乘运算中未压缩的稀疏右矩阵shape。</td>
        <td><ul><li>通过aclCreateIntArray接口创建。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>sparseWeight</td>
        <td>输出</td>
        <td>矩阵乘运算中压缩后的右矩阵。</td>
        <td><ul><li>内存由调用者释放。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>sparseWeightDims</td>
        <td>输出</td>
        <td>矩阵乘运算中压缩后右矩阵StorageShape数组指针首地址。</td>
        <td><ul><li>内存由调用者释放。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>sparseWeightDimsNum</td>
        <td>输出</td>
        <td>矩阵乘运算中压缩后右矩阵StorageShape数组维度。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>index</td>
        <td>输出</td>
        <td>矩阵乘运算中的压缩后右矩阵对应的索引矩阵。</td>
        <td><ul><li>内存由调用者释放。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>indexDims</td>
        <td>输出</td>
        <td>矩阵乘运算中的压缩后右矩阵对应的索引矩阵StorageShape数组指针首地址。</td>
        <td><ul><li>内存由调用者释放。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>indexDimsNum</td>
        <td>输出</td>
        <td>矩阵乘运算中的压缩后右矩阵对应的索引矩阵StorageShape数组维度。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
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
      <td>传入的weight是空指针。</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>weight的shape、format和数据类型不满足要求；数据不满足每4个元素至少2个为零。</td>
    </tr>
  </tbody></table>


## 调用示例

示例代码请参见[test_aclnn_sparse4to2quant_matmul](../examples/test_aclnn_sparse4to2quant_matmul.cpp)。
