# QuantBatchMatmulV4ToV3FusionPass

## 融合模式

该融合将符合条件的QuantBatchMatmulV4节点替换为QuantBatchMatmulV3节点，按两种算子的输入定义重排连接，并迁移输出描述和相关属性，使可由QuantBatchMatmulV3承接的量化矩阵乘图进入对应实现。如下图所示。

![QuantBatchMatmulV4转换为QuantBatchMatmulV3](../../../docs/zh/figures/QuantBatchMatmulV4ToV3FusionPass_1.png)

图中展示参与映射的输入，V3的可选输入未连接时保持缺省。`x2_scale`虽然在V4中为可选输入，但映射到V3的必选输入scale，因此可转换的输入图需要提供合法的`x2_scale`。输入映射如下，索引为算子IR定义中的索引。

| QuantBatchMatmulV4输入 | V4索引 | QuantBatchMatmulV3输入 | V3索引 |
| ---- | ---- | ---- | ---- |
| x1 | 0 | x1 | 0 |
| x2 | 1 | x2 | 1 |
| bias | 2 | bias | 4 |
| `x1_scale` | 3 | `pertoken_scale` | 5 |
| `x2_scale` | 4 | scale | 2 |
| `x2_offset` | 7 | offset | 3 |

转换时保留各映射输入的TensorDesc以及输出y的TensorDesc，不插入Cast或其他数据转换节点；映射输入的数据类型必须同时满足V3对应端口的要求。属性处理如下。

| 属性 | 转换规则 |
| ---- | ---- |
| dtype | 传递V4的属性值 |
| `transpose_x1` | 传递V4的属性值，不取反 |
| `transpose_x2` | 传递V4的属性值，不取反 |
| `group_size` | V4值为-1时改为V3默认值0，其他值保持不变 |

V4特有的`compute_type`属性不传递给V3。

## 使用约束

- 该规则在kCompatibleInherited阶段执行，匹配QuantBatchMatmulV4节点。
- 实现构造9种pattern，依次将V4从IR索引2开始的0至8个可选输入置空；不能据此推断覆盖任意可选输入组合。替换图只创建能够读取到输入描述的映射输入。
- x1、x2的输入描述及y的输出描述必须能够读取，否则不触发融合。
- 输入图应属于QuantBatchMatmulV3能够承接的量化场景，并满足其数据类型、shape和格式约束，参见[QuantBatchMatmulV3算子说明](../../quant_batch_matmul_v3/README.md)。
- V4的`y_scale`、`x1_offset`、`y_offset`和`x2_table`不在输入映射表中，当前替换逻辑不迁移这些输入，也没有对它们统一进行缺省检查。因此不能将本规则理解为任意V4输入组合都可以等价转换为V3。

以下两类场景保留QuantBatchMatmulV4，不执行转换。同一行中的条件需同时满足。

| 保留V4的场景 | 数据类型条件 | shape条件 |
| ---- | ---- | ---- |
| V4原生支持场景 | x1为`FLOAT8_E4M3FN`，x2为`FLOAT4_E2M1`或FLOAT32，y为BF16或FLOAT16 | 此分支不额外检查shape |
| A8W8 G-B量化识别场景 | x1、x2均为INT8，`x1_scale`、`x2_scale`均存在且为FLOAT32，y为BF16 | x1与`x1_scale`的原始shape维数相同，且x2与`x2_scale`的原始shape维数相同 |

A8W8 G-B分支比较的是维数，不要求各维长度相等；该分支不以`group_size`属性作为判断条件。当前准入逻辑没有统一的静态shape要求，也没有额外的格式白名单，仍需遵循被替换算子的使用约束。

## 支持的型号

产品支持范围需同时满足[QuantBatchMatmulV4算子说明](../README.md)和[QuantBatchMatmulV3算子说明](../../quant_batch_matmul_v3/README.md)。该pass自身没有按芯片型号进行分支判断，是否转换由上述输入条件决定。

<!-- npu="910b" id1 -->
Atlas A2 训练系列产品/Atlas A2 推理系列产品
<!-- end id1 -->

<!-- npu="A3" id2 -->
Atlas A3 训练系列产品/Atlas A3 推理系列产品
<!-- end id2 -->

<!-- npu="950" id3 -->
Ascend 950PR/Ascend 950DT
<!-- end id3 -->
