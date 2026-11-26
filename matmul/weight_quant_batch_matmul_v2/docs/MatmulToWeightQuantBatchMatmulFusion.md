# MatmulToWeightQuantBatchMatmulFusion

## 融合模式

该融合规则将AscendAntiQuantV2与MatMul/BatchMatMul及其可选的Transpose、Add、AscendQuant/AscendQuantV2节点融合为A16W4 per-group WeightQuantBatchMatmulV2算子。其中，x为FLOAT16，weight为INT4，融合输出为FLOAT16或INT8。

融合前的子图结构如下，括号中的节点为可选节点：

```text
                         antiquant_scale、antiquant_offset
                                      |
int4_weight --- AscendAntiQuantV2 --- (Transpose/TransposeD)
                                      |
fp16_x --- (Transpose/TransposeD) --- MatMul/BatchMatMul
                                      |
                                   (Add + const_bias)
                                      |
                         (AscendQuant/AscendQuantV2)
                                      |
                               fp16/int8输出
```

融合后：

```text
fp16_x、int4_weight、antiquant_scale、antiquant_offset、
quant_scale、bias
        |
WeightQuantBatchMatmulV2
        |
 fp16/int8输出
```

融合规则完成以下转换：

- 将AscendAntiQuantV2的per-group反量化和矩阵乘合并到WeightQuantBatchMatmulV2中，antiquant_scale和可选的antiquant_offset在编译期转换为FLOAT16常量。
- x前的Transpose/TransposeD转换为融合节点的`transpose_x=true`；weight的转置通过常量重排消除，融合节点的`transpose_weight`固定为`false`。
- ND、NCHW、NHWC格式的常量weight在编译期打包为未转置的FRACTAL_NZ常量；转置的FRACTAL_NZ常量weight也会重排为未转置的FRACTAL_NZ常量。未转置的FRACTAL_NZ weight直接复用，支持运行时输入的动态weight。
- MatMul/BatchMatMul已有的bias输入直接传递给融合节点。没有已有bias时，可将后续Add的`(N,)`常量输入折叠为FLOAT16 bias常量。
- 满足条件时，将后续AscendQuant/AscendQuantV2折叠到融合节点中，输出改为INT8，量化scale和整数offset编码为UINT64类型的`quant_scale`常量，不再单独保留`quant_offset`输入。
- Add或输出量化不满足折叠条件时，不阻断前置AscendAntiQuantV2与矩阵乘的融合。未折叠的节点继续保留在原图中，此时融合节点输出FLOAT16；Add未折叠时，不会跨该Add继续折叠后续量化节点。

融合后的主要参数映射如下。

| 融合节点参数 | 来源或取值 |
| --- | --- |
| x | 原MatMul/BatchMatMul的x输入；存在可融合Transpose/TransposeD时，取该节点之前的输入。 |
| weight | 未转置的INT4 FRACTAL_NZ weight，原始shape为`(K, N)`，存储shape为`(⌈N/16⌉, ⌈K/16⌉, 16, 16)`。 |
| antiquant_scale | 原AscendAntiQuantV2的scale转换得到的FLOAT16常量，shape为`(K/group_size, N)`。 |
| antiquant_offset | 原AscendAntiQuantV2的可选offset转换得到的FLOAT16常量，shape与antiquant_scale相同。 |
| quant_scale | 可选UINT64常量，元素数为1或N，编码输出量化scale和offset。 |
| bias | 原矩阵乘的bias输入，或Add常量转换得到的FLOAT16 bias，shape为`(N,)`。 |
| transpose_x | 继承矩阵乘的`transpose_x1`/`adj_x1`，或由x前的Transpose/TransposeD置为`true`。 |
| transpose_weight | 固定为`false`。 |
| antiquant_group_size | `K / antiquant_scale.shape[0]`。 |
| dtype | 折叠输出量化时为INT8，否则为`-1`，输出数据类型与x一致。 |

## 使用约束

### 基本约束

- 支持的矩阵乘算子为MatMul、MatMulV2、MatMulV3、BatchMatMul、BatchMatMulV2、BatchMatMulV3。
- 目标平台需支持`mmad s8s4`，且SoC为MC62或架构类型为5102，否则不触发融合。
- AscendAntiQuantV2的输出只能有一个数据下游节点。可融合的Transpose/TransposeD只能有一个数据下游节点，且不能有控制边输出。
- AscendAntiQuantV2的`sqrt_mode`必须为`false`，`dst_type`必须为FLOAT16，其输出及矩阵乘的weight输入描述也必须为FLOAT16。
- x仅支持FLOAT16，格式仅支持ND、NCHW，原始shape维度数为2～6且各维必须大于0。
- 量化前的矩阵乘或已折叠Add输出必须为FLOAT16，且其原始shape的最后一维必须为N。

### weight与转置约束

- weight必须为INT4，原始shape为二维且各维大于0。未转置时原始shape为`(K, N)`，转置时为`(N, K)`，并需与x的K维及输出的N维匹配。
- ND、NCHW、NHWC格式的weight必须为Const节点，且存储shape与原始shape一致。
- 未转置的FRACTAL_NZ weight支持Const或运行时输入，存储shape必须为`(⌈N/16⌉, ⌈K/16⌉, 16, 16)`。
- 转置weight仅支持Const节点，不支持动态weight。转置的FRACTAL_NZ常量weight存储shape必须为`(⌈K/16⌉, ⌈N/16⌉, 16, 16)`。
- 显式Transpose/TransposeD的`perm`必须为`[1, 0]`。Transpose的perm输入必须为INT32或INT64常量，TransposeD的perm从属性读取。
- 同一输入不能同时通过矩阵乘属性和显式Transpose/TransposeD表示转置。即存在显式转置节点时，对应的`transpose_x1`/`adj_x1`或`transpose_x2`/`adj_x2`必须为`false`。

### 反量化参数约束

- antiquant_scale必须为可读取的FLOAT16或FLOAT32 Const节点，原始shape为`(group_num, N)`，其中`group_num > 0`且K能被`group_num`整除。
- `group_size = K / group_num`，必须大于等于32、小于K且为32的倍数。
- antiquant_offset为可选输入；存在时，必须为可读取的FLOAT16或FLOAT32 Const节点，且shape与antiquant_scale一致。
- antiquant_scale和antiquant_offset在编译期按FLOAT16转换规则生成新的常量。

### bias与Add约束

- 矩阵乘已有bias输入时，bias必须为FLOAT16且shape为`(N,)`，该输入直接传递给融合节点，后续Add不再折叠。
- 仅当矩阵乘没有已有bias、输出只有Add一个数据下游，且Add另一输入为Const节点时，才尝试折叠Add。矩阵乘可连接Add的任一数据输入。
- Add的常量bias必须为FLOAT16或FLOAT32，shape为`(N,)`，Add输出必须为FLOAT16。折叠后bias转换为FLOAT16常量。

### 输出量化约束

- 仅当MatMul/BatchMatMul或已折叠Add的输出只有AscendQuant/AscendQuantV2一个数据下游时，才尝试折叠输出量化。
- 量化节点输出必须为INT8，原始shape必须与量化前输出一致；`sqrt_mode`必须为`false`，`round_mode`缺省、为空或为`round`（不区分大小写）。
- AscendQuant的`scale`和`offset`必须从属性读取，仅支持per-tensor量化。
- AscendQuantV2的scale必须从Const输入读取，offset为可选Const输入，数据类型仅支持FLOAT32或UINT64。scale和offset的元素数分别只能为1或N；shape最后一维只能为1或N，其余维度必须均为1。
- AscendQuantV2执行per-channel量化时，`axis`必须为`-1`或输出最后一维；per-tensor量化不检查`axis`。
- 量化scale必须为有限正数；offset必须为`[-128, 127]`内的整数，缺省offset按0处理。per-tensor参数可与per-channel参数组合，单元素参数会扩展到N个元素。
- 不满足上述条件时，仅保留原量化节点，前置融合仍然执行，融合节点不连接`quant_scale`并输出FLOAT16。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
