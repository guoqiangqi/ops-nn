# aclnnTransposeQuantBatchMatMulWeightNZ

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/matmul/transpose_quant_batch_mat_mul)

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 接口功能：完成量化矩阵乘 `x1 @ x2`，本页描述 `x2` 为 NZ（`FRACTAL_NZ`）格式场景。
- 本场景属于 `aclnnTransposeQuantBatchMatMul` 的同一接口能力，不是独立新 API。
- 当前仅支持纯 Cube 路径，且 NZ 场景仅支持 MX 量化（通过 `x1Scale/x2Scale` 为 `FLOAT8_E8M0` 判定）。

示例（以 view shape 视角）：
- `x1.shape = (M, B, K)`，`x2.shape = (B, K, N)`，`permX1=[1,0,2]`，`permX2=[0,2,1]`，`permY=[1,0,2]`，输出 `out.shape=(M,B,N)`。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用 `aclnnTransposeQuantBatchMatMulGetWorkspaceSize` 获取 workspace 大小，再调用 `aclnnTransposeQuantBatchMatMul` 执行计算。

```cpp
aclnnStatus aclnnTransposeQuantBatchMatMulGetWorkspaceSize(
    const aclTensor*   x1,
    const aclTensor*   x2,
    const aclTensor*   bias,
    const aclTensor*   x1Scale,
    const aclTensor*   x2Scale,
    const int32_t      dtype,
    const int64_t      groupSize,
    const aclIntArray* permX1,
    const aclIntArray* permX2,
    const aclIntArray* permY,
    const int32_t      batchSplitFactor,
    aclTensor*         out,
    uint64_t*          workspaceSize,
    aclOpExecutor**    executor);
```

```cpp
aclnnStatus aclnnTransposeQuantBatchMatMul(
    void*              workspace,
    uint64_t           workspaceSize,
    aclOpExecutor*     executor,
    const aclrtStream  stream);
```

## aclnnTransposeQuantBatchMatMulGetWorkspaceSize

- 参数说明（NZ 场景重点）：

  <table style="undefined;table-layout: fixed;width: 1500px"><colgroup>
    <col style="width: 180px">
    <col style="width: 110px">
    <col style="width: 300px">
    <col style="width: 360px">
    <col style="width: 200px">
    <col style="width: 100px">
    <col style="width: 120px">
    <col style="width: 130px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度</th>
        <th>非连续Tensor</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x1</td>
        <td>输入</td>
        <td>左矩阵。</td>
        <td>仅支持与x2同为FLOAT8_E4M3FN（NZ路径）。</td>
        <td>FLOAT8_E4M3FN</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2</td>
        <td>输入</td>
        <td>右矩阵。</td>
        <td>
          <ul>
            <li>NZ场景要求storage format为FRACTAL_NZ。</li>
            <li>view shape为3维，storage shape为5维。</li>
            <li>k轴与n轴不能为1。</li>
          </ul>
        </td>
        <td>FLOAT8_E4M3FN</td>
        <td>NZ</td>
        <td>view:3 / storage:5</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x1Scale</td>
        <td>输入</td>
        <td>左矩阵量化系数。</td>
        <td>NZ场景仅支持MX量化：shape=(M,B,K/64,2)。</td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2Scale</td>
        <td>输入</td>
        <td>右矩阵量化系数。</td>
        <td>NZ场景仅支持MX量化：shape=(B,N,K/64,2)（permX2=[0,2,1]）或等价排列。</td>
        <td>FLOAT8_E8M0</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>permX1</td>
        <td>输入</td>
        <td>x1转置序列。</td>
        <td>仅支持[1,0,2]。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX2</td>
        <td>输入</td>
        <td>x2转置序列。</td>
        <td>MX量化支持[0,1,2]或[0,2,1]；NZ场景建议使用[0,2,1]。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permY</td>
        <td>输入</td>
        <td>输出转置序列。</td>
        <td>仅支持[1,0,2]。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dtype</td>
        <td>输入</td>
        <td>输出dtype。</td>
        <td>支持1(FLOAT16)或27(BFLOAT16)，且需与out保持一致。</td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>groupSize</td>
        <td>输入</td>
        <td>分组参数。</td>
        <td>MX场景下groupSizeM/groupSizeN仅支持0或1，groupSizeK仅支持32。</td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>batchSplitFactor</td>
        <td>输入</td>
        <td>Batch切分。</td>
        <td>当前仅支持1。</td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>输出矩阵。</td>
        <td>不支持空Tensor。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>3</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

- 返回值：

  `aclnnStatus`，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口在以下场景返回 `ACLNN_ERR_PARAM_INVALID (161002)`：
  - `x2` 为 NZ 但 `x1Scale/x2Scale` 不是 `FLOAT8_E8M0`（即非 MX 量化）。
  - `x2` 为 NZ 且 storage shape 维度不为5，或 view shape 的 K/N 轴为1。
  - `perm`、`shape`、`dtype`、`groupSize`、`batchSplitFactor` 不满足约束。

## aclnnTransposeQuantBatchMatMul

- 参数说明：
  - `workspace`：Device 侧 workspace 地址。
  - `workspaceSize`：第一段接口返回的 workspace 大小。
  - `executor`：第一段接口返回的执行器。
  - `stream`：执行流。

- 返回值：
  - `aclnnStatus`，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：默认确定性实现。
- NZ场景仅支持 <term>Ascend 950PR/Ascend 950DT</term>。
- NZ场景仅支持 MX 量化：
  - `x1/x2` dtype 必须为 `FLOAT8_E4M3FN`；
  - `x1Scale/x2Scale` dtype 必须为 `FLOAT8_E8M0`。
- K 需为64对齐（`K % 64 == 0`）。
- `permX1=[1,0,2]`，`permY=[1,0,2]`；`permX2` 支持 `[0,1,2]` 或 `[0,2,1]`。
- `bias` 预留，当前不支持。

## 调用示例

示例代码与 `aclnnTransposeQuantBatchMatMul` 基础文档一致，差异点如下：
- `x2` 需以 `FRACTAL_NZ` 格式传入（保留合法storage shape）；
- `x1Scale/x2Scale` 需使用 `FLOAT8_E8M0`，并满足 MX 四维 shape 约束；
- 推荐 `permX2=[0,2,1]` 与 `x2Scale` 形状配套使用。

完整样例可参考：
- `matmul/transpose_quant_batch_mat_mul/docs/aclnnTransposeQuantBatchMatMul.md`

