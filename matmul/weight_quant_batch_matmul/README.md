# WeightQuantBatchMatmul


##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|×|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|

## 功能说明

- 算子功能：伪量化用于对self * mat2（matmul/batchmatmul）中的mat2进行量化。
- 计算公式：

  $$
  result = self@mat2+bias
  $$

## 参数说明

<table class="tg"><thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1</td>
      <td>输入</td>
      <td>公式中的输入self。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>经处理能得到公式中的输入mat2。</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>diagonalMatrix</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2。</td>
      <td>INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>deqOffset</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2，由addOffset、antiquantOffset、antiquantScale计算得到，计算方式见示例代码。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>deqScale</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2，由接口 <a href="../../quant/trans_quant_param/docs/aclnnTransQuantParam.md">aclnnTransQuantParam</a> 计算得到，计算方式见示例代码。</td>
      <td>UINT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>addOffset</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>mulScale</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2。</td>
      <td>FLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>bias</td>
      <td>输入</td>
      <td>公式中的输入bias。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>transposeX1</td>
      <td>输入</td>
      <td>用于描述x1是否转置。</td>
      <td>bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeX2</td>
      <td>输入</td>
      <td>用于描述x2是否转置。</td>
      <td>bool</td>
      <td>-</td>
    </tr>
    <tr>
      <td>antiquantScale</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2。</td>
      <td>float</td>
      <td>-</td>
    </tr>
    <tr>
      <td>antiquantOffset</td>
      <td>输入</td>
      <td>对x2反量化得到公式中的输入mat2。</td>
      <td>float</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>公式中的result。</td>
      <td>FLOAT16,INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>出参</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>出参</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../docs/zh/context/非连续的Tensor.md)只支持转置场景。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_weight_quant_batch_mat_mul](examples/test_aclnn_weight_quant_batch_mat_mul.cpp) | 通过<br>[aclnnWeightQuantBatchMatmul](docs/aclnnWeightQuantBatchMatmul.md)<br> 调用WeightQuantBatchMatmul算子。 |