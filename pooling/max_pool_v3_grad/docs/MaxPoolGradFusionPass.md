# MaxPoolGradFusionPass

## 融合模式

<!-- npu="950" id1 -->
网络中的MaxPoolGrad算子在Ascend 950PR/Ascend 950DT上没有对应的算子二进制实现。该融合规则将图中符合条件的MaxPoolGrad算子整体替换为MaxPoolV3Grad算子，输入、输出保持一一对应，属性按等价语义改写。MaxPoolGradFusionPass采用的属性转换规则，与MaxPoolFusionPass将MaxPool转换为MaxPoolV3时采用的属性转换规则保持一致。如下图所示。

![](../../../docs/zh/figures/MaxPoolGradFusionPass_1.png)

<!-- end id1 -->

融合前后的输入输出对应关系如下。

| 融合前MaxPoolGrad | 融合后MaxPoolV3Grad | 说明 |
| ---------------- | ------------------ | ---- |
| x1（输入0） | orig_input（输入0） | 前向池化的原始输入。 |
| x2（输入1） | orig_output（输入1） | 前向池化的原始输出。 |
| grad（输入2） | grad（输入2） | 反向传入的梯度。 |
| y（输出0） | out_grad（输出0） | 反向输出的梯度，输出描述沿用融合前节点的输出描述。 |

融合前后的属性对应关系如下。

| 融合后MaxPoolV3Grad属性 | 取值来源 | 说明 |
| ---------------------- | -------- | ---- |
| ksize | MaxPoolGrad的ksize属性 | 原样透传，长度必须为4。 |
| strides | MaxPoolGrad的strides属性 | 原样透传，长度必须为4。 |
| padding_mode | MaxPoolGrad的padding属性 | 由padding改名为padding_mode，取值透传，仅支持SAME和VALID。 |
| pads | 固定值`{0, 0, 0, 0}` | MaxPoolGrad无该属性，padding_mode为SAME或VALID时pads不生效。 |
| data_format | MaxPoolGrad的data_format属性 | 原样透传，仅支持NCHW和NHWC。 |
| global_pooling | 固定值`false` | MaxPoolGrad无该属性，按非全局池化语义取默认值。 |
| ceil_mode | 固定值`false` | MaxPoolGrad无该属性，按向下取整语义取默认值。 |

>[!NOTE]说明
>data_format以MaxPoolGrad节点的属性为准。节点输入描述中的物理Format可能为ND，不以该物理Format判断数据排布，也不会因其为ND而拒绝融合。

## 使用约束

- 融合在InferShape之后的阶段执行，匹配的源算子类型为MaxPoolGrad，替换后的目标算子类型为MaxPoolV3Grad。
- 融合规则按平台型号判断是否执行替换，仅在Ascend 950PR/Ascend 950DT上生效，其余平台不做替换，避免改写后得到无算子二进制实现的节点。
- 融合规则的数据类型准入检查仅作用于第一个输入，允许的数据类型为FLOAT32、FLOAT16、BFLOAT16、INT8、INT16、INT32、INT64、UINT8、UINT16，其余数据类型不融合。
- 完整链路实际支持的数据类型为FLOAT16、FLOAT32、BFLOAT16。源算子MaxPoolGrad与Ascend 950PR/Ascend 950DT上的MaxPoolV3Grad算子二进制均只支持这三种数据类型。
- 其余两个输入的数据类型一致性由源算子MaxPoolGrad自身的校验规则保证，融合规则不重复校验。
- ksize属性必须存在，且元素个数必须为4，否则不融合。
- strides属性必须存在，且元素个数必须为4，否则不融合。
- padding属性必须存在，且取值必须为SAME或VALID，否则不融合。取值为CALCULATED等其他字符串时不融合。
- data_format属性必须存在，且取值必须为NCHW或NHWC，否则不融合。
- 匹配的图结构为单个MaxPoolGrad节点，具有x1、x2、grad三个输入和y一个输出，输入输出个数不满足时不匹配。
- 该融合规则默认开启，不支持通过配置项关闭。

## 支持的型号

<!-- npu="950" id2 -->
Ascend 950PR/Ascend 950DT
<!-- end id2 -->
