# MatMulToMatmulV3FusionPass

## 融合模式

该融合将符合图融合pattern的MatMulV2/MatMul、BatchMatMulV2/BatchMatMul的算子转换为MatMulV3/BatchMatMulV3算子。

![](../../../docs/zh/figures/matmul_to_matmul_v3_fusion_pass_1.png)

## 使用约束

- 输入x1、x2支持的数据类型：FLOAT16、BFLOAT16、FLOAT32、INT8。
- 当x1、x2中一方为INT8，另一方为FLOAT16、BFLOAT16、FLOAT32时，在INT8一侧插入Cast算子，将INT8输入转换为另一侧的数据类型后再接入MatMulV3/BatchMatMulV3，输出y的数据类型与另一侧保持一致。
<!-- npu="950" id4 -->
- <term>Ascend 950PR/Ascend 950DT</term>：默认将符合条件的MatMul/MatMulV2、BatchMatMul/BatchMatMulV2全量转换为MatMulV3/BatchMatMulV3。
<!-- end id4 -->
<!-- npu="A3,910b" id5 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：MatMul/MatMulV2、BatchMatMul/BatchMatMulV2 与 V3 的路由由环境变量控制，全量切 V3 开关默认关闭。
  - 未设置或未开启 `ASCEND_MATMUL_FORCE_V3` 时，按原有白名单与启发式条件选择走 V2 或 V3。
  - 设置 `ASCEND_MATMUL_FORCE_V3` 为 `1`、`true`、`on` 或 `yes`（大小写不敏感）后，符合条件的 MatMul/MatMulV2、BatchMatMul/BatchMatMulV2 全量切换为 MatMulV3/BatchMatMulV3。
  - 全量开关关闭时，可通过 `ASCEND_MATMUL_V3_WHITELIST_PATH` 指定额外白名单 JSON 文件，将自定义 shape 加入白名单，命中后走 V3。JSON 按路径缓存，路径不变时不重复读取文件。格式如下：

    ```json
    {
      "matmul": [[m, k, n, transposeX1, transposeX2, hasBias, dtypeFlag]],
      "batch_matmul": [[bA0, bA1, bA2, bA3, bB0, bB1, bB2, bB3, m, k, n, adjX1, adjX2, hasBias, dtypeFlag]]
    }
    ```

    其中 `transposeX1`/`transposeX2`/`adjX1`/`adjX2`/`hasBias` 取 `0` 或 `1`；`dtypeFlag` 为 `0` 表示 FLOAT32，为 `1` 表示 FLOAT16/BFLOAT16。Batch 维不足 4 维时高维补 `1`。例如 MatMul shape `[16, 32] x [32, 16]`、不转置、无 bias、FLOAT16 对应 `"matmul": [[16, 32, 16, 0, 0, 0, 1]]`；BatchMatMul shape `[2, 8, 8] x [2, 8, 8]` 对应 `"batch_matmul": [[1, 1, 1, 2, 1, 1, 1, 2, 8, 8, 8, 0, 0, 0, 1]]`。
<!-- end id5 -->

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR/Ascend 950DT
<!-- end id1 -->
<!-- npu="910b" id2 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id2 -->
<!-- npu="A3" id3 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id3 -->
