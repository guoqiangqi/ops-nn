# AscendQuant

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>昇腾910_95 AI处理器</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品 </term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas 200/300/500 推理产品</term>       |     ×    |

## 功能说明

- 算子功能：对输入x进行量化操作，且scale和offset的size需要是x的最后一维或1。
- 计算公式：
  - sqrtMode为false时，计算公式为:
    
    $$
    y = round((x * scale) + offset)
    $$

  - sqrtMode为true时，计算公式为:
    
    $$
    y = round((x * scale * scale) + offset)
    $$

- **参数说明：**

  - x（aclTensor*，计算输入）：Device侧的aclTensor，对应公式中的`x`，需要做量化的输入。支持[非连续的Tensor](common/非连续的Tensor.md)，[数据格式](common/数据格式.md)支持ND。如果dstType为3，Shape的最后一维需要能被8整除；如果dstType为29，Shape的最后一维需要能被2整除。
    - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
    - <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
  - scale（aclTensor*，计算输入）：Device侧的aclTensor，对应公式中的`scale`，量化中的scale值。scale支持1维张量或多维张量（当shape为1维张量时，scale的第0维需要等于x的最后一维或等于1；当shape为多维张量时，scale的维度需要和x保持一致，最后一个维度的值需要和x保持一致，其他维度为1）。支持[非连续的Tensor](common/非连续的Tensor.md)，[数据格式](common/数据格式.md)支持ND。如果x的dtype不是FLOAT32，需要和x的dtype一致。
    - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
    - <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
  - offset（aclTensor*，计算输入）：可选参数，对应公式中的`offset`，Device侧的aclTensor，反向量化中的offset值。offset支持1维张量或多维张量（当shape为1维张量时，scale的第0维需要等于x的最后一维或等于1；当shape为多维张量时，scale的维度需要和x保持一致，最后一个维度的值需要和x保持一致，其他维度为1）。数据类型和shape需要与scale保持一致。支持[非连续的Tensor](common/非连续的Tensor.md)，[数据格式](common/数据格式.md)支持ND。
    - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
    - <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
  - sqrtMode（bool，计算输入）：host侧的bool，对应公式中的`sqrtMode`，指定scale参与计算的逻辑，数据类型支持BOOL。当取值为true时，公式为y = round((x * scale * scale) + offset)；当取值为false时，公式为y = round((x * scale) + offset)。
  - roundMode（char\*，计算输入）：host侧的string，指定cast到int8输出的转换方式，支持取值round/ceil/trunc/floor。
  - dstType（int32_t，计算输入）：host侧的int32_t，指定输出的数据类型，该属性数据类型支持INT。
    - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持取值2、3、29，分别表示INT8、INT32、INT4。
    - <term>Atlas 推理系列产品</term>：支持取值2，表示INT8。
  - y（aclTensor\*，计算输出）：Device侧的aclTensor。对应公式中的`y`，类型为INT32时，Shape的最后一维是x最后一维的1/8，其余维度和x一致；其他类型时，Shape与x一致。支持空Tensor，支持[非连续的Tensor](common/非连续的Tensor.md)。[数据格式](common/数据格式.md)支持ND。
    - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：数据类型支持INT8、INT32、INT4。
    - <term>Atlas 推理系列产品</term>：数据类型支持INT8。
  - workspaceSize（uint64_t*，出参）：返回需要在Device侧申请的workspace大小。
  - executor（aclOpExecutor**，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，出现以下场景时报错：
  161001 (ACLNN_ERR_PARAM_NULLPTR):  1. 传入的x、scale、y是空指针。
  161002 (ACLNN_ERR_PARAM_INVALID):  1. x、scale、offset、y的数据类型或数据格式不在支持的范围之内。
                                     2. x、scale、offset、y的shape不满足限制条件。
                                     3. roundMode不在有效取值范围。
                                     4. dstType不在有效取值范围。
                                     5. y的数据类型为INT4时，x的shape尾轴大小不是偶数。
                                     6. y的数据类型为INT32时，y的shape尾轴不是x的shape尾轴大小的8倍，或者x与y的shape的非尾轴的大小不一致。
  ```

## 约束说明

无

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_ascend_quant](examples/test_aclnn_ascend_quant.cpp) | 通过[aclnnAscendQuant](docs/aclnnAscendQuant.md)接口方式调用AscendQuant算子。 |
