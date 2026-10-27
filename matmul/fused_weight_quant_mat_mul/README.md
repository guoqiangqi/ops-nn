# FusedWeightQuantMatMul

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
| Ascend 950PR&950DT系列产品 | √ |
| Atlas A3系列产品 | × |
| Atlas A2系列产品 | × |
| Atlas 200I/500 A2推理产品 | × |
| Atlas推理系列产品 | × |
| Atlas训练系列产品 | × |

## 功能说明

- 算子功能：完成伪量化矩阵乘与 Relu 的融合计算（WeightQuantBatchMatmulV2 + Relu 融合算子），
  支持将后续的 AscendQuant/AscendQuantV2 输出量化一并折叠进反量化 scale，输出 INT8。
- 计算公式：

  - y 为 FLOAT16（不融合输出量化）：

    $$
    y = relu(x @ (weight * antiquantScale) + bias)
    $$

  - y 为 INT8（融合输出量化，scale 合并编码由融合 pass 常量折叠生成）：

    $$
    y = QUANT(relu(x @ (weight * antiquantScale) + bias))
    $$

- 由图模式融合 pass（`FusedWeightQuantMatMulFusionPass`）在原图优化后阶段将
  `WeightQuantBatchMatmulV2 + Relu [+ AscendQuant/AscendQuantV2]` 图模式替换生成，
  保守准入：任一条件不满足时保持原独立节点，不影响原语义。
- 支持非对称量化：AscendQuant 的整数零点 offset（[-128, 127]）编入
  antiquant_scale 的 uint64 高位（bits 37-44 值 + bit45 符号 + bit46 signed 标志），
  与 scale 除法合并正交；对称量化（offset 为 0）高位全零。
- ONNX 导入：注册 `npu::1::NPUFusedWeightQuantMatMul` 等 OpType 的解析插件
  （属性 transpose_x/transpose_weight 固定 false，antiquant_group_size/dtype/fused_op_type 透传）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| ---- | ---- | ---- | ---- | ---- |
| x | 输入 | 矩阵乘运算中的左矩阵，shape为(…, m, k)，2-6维；transpose_x为true时为(…, k, m)。 | FLOAT16 | ND |
| weight | 输入 | 矩阵乘运算中的右矩阵，shape为(…, n, k)；transpose_weight为true时为(…, k, n)。 | INT8 | ND |
| antiquant_scale | 输入 | 反量化参数中的缩放因子，per-channel，shape为(n)。UINT64 编码为 fixpipe deq scale（fp32 位模式截断高19位）；y 为 INT8 时为"反量化 ÷ 输出量化"合并编码，非对称 offset 编入 bits 37-44 + bit45 符号 + bit46 signed 标志（由融合 pass 折叠生成）。 | UINT64 | ND |
| antiquant_offset | 可选输入 | 反量化参数的偏置因子，当前不支持（须为空，为后续预留）。 | FLOAT | ND |
| quant_scale | 可选输入 | 输出量化参数的缩放因子，当前不支持（须为空，输出量化由 antiquant_scale 合并编码承载）。 | UINT64 | ND |
| quant_offset | 可选输入 | 输出量化参数的偏置因子，当前不支持（须为空）。 | UINT64 | ND |
| bias | 可选输入 | 矩阵乘运算后累加的偏置，shape为(n)。 | FLOAT16, INT32 | ND |
| y | 输出 | 融合计算结果，shape为(…, m, n)。 | FLOAT16, INT8 | ND |
| transpose_x | 属性 | 为true时按转置布局解读x。 | BOOL | - |
| transpose_weight | 属性 | 为true时按转置布局解读weight。 | BOOL | - |
| antiquant_group_size | 属性 | 反量化分组大小，当前仅支持0（per-channel）。 | INT | - |
| dtype | 属性 | 预留字段。 | INT | - |
| fused_op_type | 属性 | 融合的激活类型，当前仅支持"relu"（预留gelu等扩展）。 | STRING | - |

## 约束说明

- 仅支持 Ascend 950PR&950DT 系列产品（1952/mc62），仅图模式（由融合 pass 生成，无 aclnn 接口）。
- A16W8 组合：x 仅 FLOAT16、weight 仅 INT8、antiquant_scale 仅 UINT64（A16W4 等组合为后续阶段预留）。
- antiquant 仅支持 per-channel（antiquant_group_size 为 0，scale shape 为 (n)/(1,n)/(n,1)）。
- bias 仅支持 FLOAT16/INT32 且 shape 为 (n)。
- antiquant_offset/quant_scale/quant_offset 必须为空。
- 输入维度为2-6维，不支持空tensor。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>图模式调用</td>
    <td>-</td>
    <td>由融合 pass 自动触发：图中 WeightQuantBatchMatmulV2 的唯一 consumer 为 Relu（其后继 AscendQuant/AscendQuantV2 输出 INT8 且 scale/offset 为常量时一并折叠）时替换为 FusedWeightQuantMatMul；平台、dtype、shape 等准入条件不满足时保持原图。ONNX 图经 npu::NPUFusedWeightQuantMatMul OpType 导入。</td>
  </tr>
  <tr>
    <td>aclnn调用</td>
    <td>-</td>
    <td>不支持（aclnn_exclude）。</td>
  </tr>
</tbody>
</table>

## 目录结构

```
fused_weight_quant_mat_mul/
├── CMakeLists.txt
├── framework/npu_fused_weight_quant_mat_mul_onnx_plugin.cpp  # ONNX 导入插件
├── op_graph/
│   ├── fused_weight_quant_mat_mul_proto.h                    # IR 定义（输入布局与 WQBMMV2 对齐）
│   └── fusion_pass/fused_weight_quant_mat_mul_fusion_pass.cpp # 融合 pass（含输出量化常量折叠）
├── op_host/
│   ├── fused_weight_quant_mat_mul_def.cpp                    # OpDef 注册（mc62，已实现 dtype 组合）
│   ├── fused_weight_quant_mat_mul_infershape.cpp             # shape 推导（复用底座 + fused_op_type 校验）
│   └── op_tiling/
│       ├── fused_weight_quant_mat_mul_checker.cpp/.h         # tiling 参数校验（一期收紧）
│       ├── fused_weight_quant_mat_mul_tiling.cpp/.h          # tiling 入口 + TilingParse
│       └── arch35/                                           # ASW/IterBatch tiling（继承底座，追加 FUSED_OPTYPE key 位）
├── op_kernel/arch35/                                         # kernel 分发壳（复用底座 ASW/IterBatch，注入 relu）
└── tests/ut/                                                 # UT（pass/tiling/infershape/onnx plugin）
```
