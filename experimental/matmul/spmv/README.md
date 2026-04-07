# SPMV算子

## 概述

本样例的spmv算子实现使用自定义算子工程，其kernel支持float和int32两种数据类型，example的用例分别测试两种数据类型精度均正常。

## 支持的AI处理器

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A2 训练系列产品|√|

## 目录结构介绍

```
├── spmv
│   ├── examples           // 样例工程
│   ├── op_host            // tiling && 算子定义
│   └── op_kernel          // 算子kernel实现
```

## 功能说明

- 算子功能：
本样例算子实现的是csr格式稀疏矩阵与向量乘法，其数学表达式为：

$$y[i] = \sum_{j=rowPtr[i]}^{rowPtr[i+1]-1} vals[j] * x[colIdx[j]]$$

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|-----|-----------|----|---------|------|
|rowPtr|输入|表示矩阵中每一行的第一个非零元素在vals中的位置，即公式中`rowPtr`。|UINT32|ND|
|colIdx|输入|表示vals中的每一个元素在矩阵中的列标，即公式中`colIdx`。|UINT32|ND|
|vals|输入|表示稀疏矩阵中所有非零元素，即公式中`vals`。|FLOAT、INT32|ND|
|x|输入|表示，即公式中`x`。|数据类型与vals保持一致|ND|
|y| 输出           | 表示spmv计算结果张量，即公式中`y`。 |数据类型与vals保持一致|ND|

## 约束说明

- 数据类型：当前稀疏矩阵支持float和int32类型。
- 数据量：由于UB限制，稀疏矩阵每一行的有效元素需要小于10000个。

## 调用说明

- 调用方式：支持aclnn调用方式
- 样例代码：参考examples目录中提供的代码
<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="examples/test_aclnn_spmv.cpp">test_aclnn_spmv</a></td>
    <td>参见<a href="../../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>


