# Assert

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                         |    √     |
| <term>Atlas A3系列产品</term>    |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    √     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：断言给定条件为true，如果输入张量input_condition判定为false，则打印input_data中的张量列表。

## 参数说明

下表中 `input_data` 的数据类型列列出 [AI CPU 算子定义](./op_kernel_aicpu/assert_aicpu_def.cpp)中注册的类型。

| 参数名             | 输入/输出/属性 | 描述                                                         | 数据类型                                                                             | 数据格式 |
|-----------------|----------|------------------------------------------------------------|----------------------------------------------------------------------------------|------|
| input_condition | 输入       | 输入Tensor，要检查的条件。                                           | BOOL                                                                             | ND   |
| input_data      | 输入       | 动态输入Tensor（数量可变），表示当条件为false时要打印的Tensor集合。             | INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、BOOL | ND   |
| summarize       | 可选属性     | • 可选整型，指定打印每个Tensor的前summarize个元素。<br>• 默认值为3。 | INT                                                                              | -    |

## 约束说明

- 图模式[算子 IR](./op_graph/assert_proto.h)还声明了 FLOAT、FLOAT16、DOUBLE、STRING，这四种类型未在上述 AI CPU 算子定义中注册。它们在图模式下的实际可用性及 GE 层的处理行为尚待验证。

- `input_condition` 必须为标量（秩为 0，shape 为 `[]`）；形状为 `[1]` 的一维单元素 Tensor 不符合要求。

## 调用说明

| 调用方式 | 调用样例                                                         | 说明                                                 |
|--------------|--------------------------------------------------------------|----------------------------------------------------|
| 图模式调用 | [test_geir_assert](./examples/test_geir_assert.cpp) | 通过[算子IR](./op_graph/assert_proto.h)构图方式调用Assert算子。 |
