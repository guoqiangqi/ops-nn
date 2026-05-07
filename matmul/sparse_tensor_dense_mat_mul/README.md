# SparseTensorDenseMatMul

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|×|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|×|
|Atlas 200I/500 A2推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|
|Kirin X90 处理器系列产品|×|
|Kirin 9030 处理器系列产品|×|

## 功能说明

- 算子功能：稀疏矩阵与稠密矩阵的乘法运算，兼容TensorFlow的SparseTensorDenseMatMul算子。
- 计算公式：

  $$
  y = op(A) \times op(B)
  $$

  其中，$A$ 为秩为2的稀疏矩阵（由 `x1_indices`、`x1_values`、`x1_shape` 表示），$B$ 为稠密矩阵（`x2`）。$op(A)$ 和 $op(B)$ 根据 `adjoint_a` 和 `adjoint_b` 属性决定是否进行转置。

## 参数说明

<table>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x1_indices</td>
      <td>输入</td>
      <td>稀疏矩阵中非零元素的索引，形状为 [nnz, 2]，其中 nnz 为非零元素个数。</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1_values</td>
      <td>输入</td>
      <td>稀疏矩阵中非零元素的值，形状为 [nnz]。</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x1_shape</td>
      <td>输入</td>
      <td>稀疏矩阵的稠密形状，形状为 [2]，值为 [m, n]。</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>稠密矩阵，形状为 [n, p]（不转置时）。</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>输出稠密矩阵，形状为 [m, p]（不转置时），数据类型与 x1_values 一致。</td>
      <td>FLOAT16, FLOAT, INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>adjoint_a</td>
      <td>属性</td>
      <td>是否对稀疏矩阵 A 取转置（共轭转置），默认为 False。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>adjoint_b</td>
      <td>属性</td>
      <td>是否对稠密矩阵 B 取转置（共轭转置），默认为 False。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

- x1_values 和 x2 的数据类型必须一致。
- x1_indices 支持 INT32 和 INT64 两种类型，与 x1_values 的类型自由组合。

## 约束说明

- 仅支持连续tensor。
- 稀疏矩阵 A 的秩必须为2。
- 稠密矩阵 x2 的维度必须为2。
- adjoint_a/adjoint_b 为 True 时，A/B 的内维必须与对应矩阵的内维匹配。
- 仅支持动态Shape。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| 图模式调用  | [test_geir_sparse_tensor_dense_mat_mul](./tests/ut/op_host/test_sparse_tensor_dense_mat_mul_tiling.cpp) | 通过[算子IR](op_graph/sparse_tensor_dense_mat_mul_proto.h)等方式调用SparseTensorDenseMatMul算子。 |
