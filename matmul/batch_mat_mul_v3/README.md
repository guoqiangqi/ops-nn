# BatchMatMulV3

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|√|
|Atlas 训练系列产品|√|
|Kirin X90 处理器系列产品|√|
|Kirin 9030 处理器系列产品|√|

## 功能说明

- 算子功能：完成带batch的矩阵乘计算。
- 计算公式：

  $$
  out = self@mat2 + bias
  $$

  其中，$self$，$mat2$ 输入维度支持2~6维，最后两维做矩阵乘计算。例如，$self$，$mat2$ 输入维度分别为$(B, M, K)$，$(B, K, N)$ 时，$out$ 维度为 $(B, M, N)$。$bias$ 是维度为$(B, 1, N)$的向量。其中，B为矩阵乘法的batch数，M为第一个张量$self$的行数和输出张量$out$的行数，N为第二个张量$mat2$的列数和输出张量$out$的列数，K为第一个张量$self$的列数和第二个张量$mat2$的行数。

## 参数说明

<table class="tg" style="undefined;table-layout: fixed; width: 885px"><colgroup>
<col style="width: 83px">
<col style="width: 126px">
<col style="width: 302px">
<col style="width: 226px">
<col style="width: 148px">
</colgroup>
<thead>
  <tr>
    <th class="tg-85j1"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">参数名</span></th>
    <th class="tg-85j1"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">输入/输出/属性</span></th>
    <th class="tg-85j1"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">描述</span></th>
    <th class="tg-85j1"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据类型</span></th>
    <th class="tg-85j1"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据格式</span></th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">self</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算中的左矩阵。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT16、BFLOAT16、FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND、FRACTAL_NZ</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">mat2</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘运算中的右矩阵。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT16、BFLOAT16、FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND、FRACTAL_NZ</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">bias</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算后累加的偏置，对应公式中的bias。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT16、BFLOAT16、FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">out</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输出</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">通用矩阵乘运算的计算结果。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT16、BFLOAT16、FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND、FRACTAL_NZ</span></td>
  </tr>
</tbody></table>

- Atlas A2 训练系列产品/Atlas A2 推理系列产品、Atlas A3 训练系列产品/Atlas A3 推理系列产品：bias不支持BFLOAT16数据格式。
- Atlas 推理系列产品：只支持FLOAT16数据格式，输入mat2只支持FRACTAL_NZ格式。
- Ascend 950PR/Ascend 950DT：只有输入mat2支持FRACTAL_NZ格式。
- Kirin X90/Kirin 9030 处理器系列产品：不支持BFLOAT16、FLOAT32。

## 约束说明

- 支持空tensor，空tensor场景下不支持bias。
- 支持连续tensor，[非连续tensor](../../docs/zh/context/non_contiguous_tensor.md)只支持转置场景。

## BatchMatMul/BatchMatMulV2 切换 BatchMatMulV3 说明

<!-- npu="A3,910b" id1 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：aclnn 与图融合将 BatchMatMul/BatchMatMulV2 路由到 BatchMatMulV3 时，支持通过环境变量控制，全量切 V3 开关默认关闭。
  - 未设置或未开启 `ASCEND_MATMUL_FORCE_V3` 时，按原有白名单与启发式条件选择走 BatchMatMul/BatchMatMulV2 或 BatchMatMulV3。
  - 设置 `ASCEND_MATMUL_FORCE_V3` 为 `1`、`true`、`on` 或 `yes`（大小写不敏感）后，符合条件的 BatchMatMul/BatchMatMulV2 全量切换为 BatchMatMulV3。
  - 全量开关关闭时，可通过 `ASCEND_MATMUL_V3_WHITELIST_PATH` 指定额外白名单 JSON 文件，将自定义 shape 加入白名单，命中后走 BatchMatMulV3。JSON 按路径缓存，路径不变时不重复读取文件。BatchMatMul 条目格式为 `[bA0, bA1, bA2, bA3, bB0, bB1, bB2, bB3, m, k, n, adjX1, adjX2, hasBias, dtypeFlag]`，其中 batch 维不足 4 维时高维补 `1`；`adjX1`/`adjX2`/`hasBias` 取 `0` 或 `1`；`dtypeFlag` 为 `0` 表示 FLOAT32，为 `1` 表示 FLOAT16/BFLOAT16。例如 shape `[2, 8, 8] x [2, 8, 8]`、不转置、无 bias、FLOAT16 对应：

    ```json
    {
      "batch_matmul": [[1, 1, 1, 2, 1, 1, 1, 2, 8, 8, 8, 0, 0, 0, 1]]
    }
    ```

    图融合侧的完整说明见 [MatMulToMatmulV3FusionPass](../mat_mul_v3/docs/MatMulToMatmulV3FusionPass.md)。
<!-- end id1 -->

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_batchmatmul](examples/test_aclnn_batchmatmul.cpp) | 通过<br>[aclnnAddbmm&aclnnInplaceAddbmm](./docs/aclnnAddbmm&aclnnInplaceAddbmm.md)<br>[aclnnBaddbmm&aclnnInplaceBaddbmm](./docs/aclnnBaddbmm&aclnnInplaceBaddbmm.md)<br>[aclnnBatchMatMul](docs/aclnnBatchMatMul.md)<br>[aclnnBatchMatMulWeightNz](docs/aclnnBatchMatMulWeightNz.md)<br>等方式调用BatchMatMulV3算子。 |
