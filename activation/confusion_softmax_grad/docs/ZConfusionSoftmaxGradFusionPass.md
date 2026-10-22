# ZConfusionSoftmaxGradFusionPass

## 融合模式

该融合规则将Mul、ReduceSum、Sub组成的子图识别并融合为ConfusionSoftmaxGrad算子，计算公式为：

```text
mul = grad * x
sum = ReduceSum(mul, axes=[-1], keep_dims=true)
y = grad - sum
```

- 融合前：

  ![Mul、ReduceSum、Sub子图](../../../docs/zh/figures/confusion_softmax_grad_fusion_pass_1.png)

  **融合为**

  ![ConfusionSoftmaxGrad替换子图](../../../docs/zh/figures/confusion_softmax_grad_fusion_pass_2.png)

融合后，原Mul的第一个输入映射到ConfusionSoftmaxGrad的`grad`，第二个输入映射到`x`，融合节点的`y`输出替换原Sub的输出。融合节点沿用原Sub输出的数据类型、格式、shape、原始格式和原始shape。

## 使用约束

- `grad`与`x`的shape必须完全相同，不能通过广播匹配不同shape的输入；输入必须为非标量。
- Mul的输入和输出必须具有已知shape；维度包含`-1`或未知rank（`{-2}`）时跳过融合。
- Mul的第一个输入必须与Sub的第一个输入复用同一张量`grad`；Sub的第二个输入必须为ReduceSum的结果，不能交换。当前模式按`Mul(grad, x)`构建。
- ReduceSum的`axes`必须是第1号输入上的单元素INT32或INT64常量，归约轴为最后一维，支持`-1`及`rank-1`的写法。axes常量允许被子图外其他节点共享，融合后保留这些外部连接；运行时输入的axes不支持融合。`keep_dims`属性必须存在且为true。使用时应提供合法轴；当前实现通过取模判断末轴，没有单独检查轴的取值范围，不能据此将越界轴视为受支持的输入。
- Mul输出的数据类型仅支持FLOAT16、FLOAT32、BFLOAT16。根据[ConfusionSoftmaxGrad算子定义](../op_graph/confusion_softmax_grad_proto.h)，`grad`与`x`还必须具有相同的数据类型，格式为ND；当前pass显式检查的是Mul输出的数据类型，没有额外检查两个输入的数据类型是否相同或格式是否为ND。
- Mul输出的最后一维长度不能超过30000；超过该长度时跳过融合。
- 原Sub的输出数据边数量必须为1，否则跳过融合。Mul、ReduceSum等内部节点的连接应符合上述模式，不能在融合后丢失子图外部依赖。
- 替换图必须能够完成shape推导；推导失败时，`Replacement()`返回空指针，不能将其视为已由前置条件正常过滤的场景。

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->

运行时通过`NpuArch`判断平台，当前允许值为`3510`、`5102`；平台信息获取失败或架构不匹配时跳过。规则注册在`CustomPassStage::kAfterBuiltinFusionPass`阶段。

迁移部署时，Ascend 950平台需配套canndev侧的白名单调整，避免内置旧规则与ops-nn规则重复生效。对应[canndev MR !82557](https://gitcode.com/cann/canndev/merge_requests/82557)仅调整`3510`配置；该配置移除`3510`上的内置ZConfusionSoftmaxGradFusionPass，`5102`原有白名单未列入此规则且保持不变。架构检查允许`5102`本身不构成该平台已完成部署验证的依据。
