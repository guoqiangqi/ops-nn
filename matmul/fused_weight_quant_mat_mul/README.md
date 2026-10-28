# FusedWeightQuantMatMul

## 产品支持情况

|产品|是否支持|
|----|:----:|
|<term>Ascend 950PR&950DT系列产品</term>|x|
|<term>Atlas A3系列产品</term>|×|
|<term>Atlas A2系列产品</term>|×|
|<term>Atlas 200I/500 A2推理产品</term>|×|
|<term>Atlas推理系列产品</term>|×|
|<term>Atlas训练系列产品</term>|×|

## 功能说明

- 算子功能：完成伪量化矩阵乘与ReLU的融合计算，即融合WeightQuantBatchMatmulV2与Relu；支持将后续的AscendQuant/AscendQuantV2输出量化一并折叠进反量化scale，输出INT8。
- 计算公式：
  - y为FLOAT16（不融合输出量化）：

    $$
    y = relu(x @ (weight * antiquantScale) + bias)
    $$

  - y为INT8（融合输出量化，scale合并编码由融合pass常量折叠生成）：

    $$
    y = QUANT(relu(x @ (weight * antiquantScale) + bias))
    $$

- 由图模式融合pass（`FusedWeightQuantMatMulFusionPass`）在原图优化后阶段将`WeightQuantBatchMatmulV2 + Relu [+ AscendQuant/AscendQuantV2]`替换为融合节点；任一准入条件不满足时保持原独立节点。
- 支持非对称量化：AscendQuant的整数零点offset（[-128,127]）编入antiquant_scale的UINT64高位（bits 37-44值+bit45符号+bit46 signed标志），对称量化（offset为0）高位全零。

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|----|----|----|----|----|
|x|输入|矩阵乘运算中的左矩阵，shape为(…,m,k)，2～6维；transpose_x为true时为(…,k,m)。|FLOAT16|ND|
|weight|输入|矩阵乘运算中的右矩阵，shape为(…,k,n)；transpose_weight为true时为(…,n,k)。|INT8|ND|
|antiquant_scale|输入|反量化参数中的缩放因子，采用per-channel方式，shape为(n)。UINT64编码为fixpipe deq scale（FP32位模式截断高19位）；y为INT8时为“反量化×输出量化”合并编码，非对称offset编入bits 37-44、bit45符号位及bit46 signed标志位。|UINT64|ND|
|antiquant_offset|可选输入|反量化参数的偏置因子，当前不支持，须为空。|FLOAT|ND|
|quant_scale|可选输入|输出量化参数的缩放因子，当前不支持，须为空；输出量化由antiquant_scale合并编码承载。|UINT64|ND|
|quant_offset|可选输入|输出量化参数的偏置因子，当前不支持，须为空。|UINT64|ND|
|bias|可选输入|矩阵乘运算后累加的偏置，shape为(n)。|FLOAT16、INT32|ND|
|y|输出|融合计算结果，shape为(…,m,n)。|FLOAT16、INT8|ND|
|transpose_x|可选属性|为true时按转置布局解读x，默认值为false。|BOOL|-|
|transpose_weight|可选属性|为true时按转置布局解读weight，默认值为false。|BOOL|-|
|antiquant_group_size|可选属性|反量化分组大小，当前仅支持0（per-channel），默认值为0。|INT|-|
|dtype|可选属性|输出y的数据类型，默认值为-1，此时输出与x一致；量化折叠场景由融合pass设置为INT8。|INT|-|
|fused_op_type|可选属性|融合的激活类型，当前仅支持"relu"，默认值为"relu"。|STRING|-|

## 约束说明

- 仅支持<term>Ascend 950PR&950DT系列产品</term>和GE图模式，由融合pass生成，不支持aclnn接口。
- 仅支持A16W8组合：x仅支持FLOAT16，weight仅支持INT8，antiquant_scale仅支持UINT64。
- antiquant仅支持per-channel，即antiquant_group_size为0，scale shape为(n)、(1,n)或(n,1)。
- bias仅支持FLOAT16、INT32，且shape为(n)。
- antiquant_offset、quant_scale和quant_offset必须为空。
- 输入仅支持2～6维，不支持空tensor。

## 调用说明

|调用方式|调用样例|说明|
|----|----|----|
|GE图模式|-|[FusedWeightQuantMatMul IR定义](op_graph/fused_weight_quant_mat_mul_proto.h)。由融合pass自动触发：图中WeightQuantBatchMatmulV2的唯一consumer为Relu时替换为FusedWeightQuantMatMul；其后继AscendQuant/AscendQuantV2输出INT8且scale、offset为常量时一并折叠。平台、dtype、shape等准入条件不满足时保持原图。ONNX图可通过`npu::1::NPUFusedWeightQuantMatMul`等OpType导入。|
