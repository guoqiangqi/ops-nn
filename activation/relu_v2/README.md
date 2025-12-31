# ReluV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>昇腾910_95 AI处理器</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×   |
|  <term>Atlas 推理系列产品</term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas 200/300/500 推理产品</term>       |     ×    |

## 功能说明

- 算子功能：激活函数，返回与输入tensor shape相同的tensor，tensor中value大于等于0时，取该value，小于0，取0。
- 计算公式：
$$
relu(self) = \begin{cases} self, & self\gt 0 \\ 0, & self\le 0 \end{cases}
$$


## 参数说明

- self（aclTensor\*，计算输入）：待进行Relu计算的入参，公式中的输入`self`，Device侧的aclTensor。支持[非连续的Tensor](./common/非连续的Tensor.md)，且shape需要与out一致，[数据格式](./common/数据格式.md)支持ND。支持空Tensor。
  - <term>Atlas 训练系列产品</term>：数据类型支持FLOAT、FLOAT16、INT8、INT32、UINT8。
  - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT、FLOAT16、INT8、INT32、BFLOAT16、UINT8。
- out（aclTensor\*，计算输出）：Device侧的aclTensor。支持[非连续的Tensor](./common/非连续的Tensor.md)，且shape需要与self一致，[数据格式](./common/数据格式.md)支持ND。
  - <term>Atlas 训练系列产品</term>：数据类型支持FLOAT、FLOAT16、INT8、INT32、UINT8。
  - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT、FLOAT16、INT8、INT32、BFLOAT16、UINT8。
- workspaceSize（uint64_t\*，出参）：返回用户需要在Device侧申请的workspace大小。
- executor（aclOpExecutor\**，出参）：返回op执行器，包含了算子计算流程。

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式调用 | [test_geir_relu_v2](./examples/test_geir_relu_v2.cpp)   | 通过[算子IR](./op_graph/relu_v2_proto.h)构图方式调用ReluV2算子。 |