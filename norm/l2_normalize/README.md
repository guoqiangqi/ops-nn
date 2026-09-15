# L2Normalize

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | √ |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：对输入张量`x`沿`axis`指定的轴列表做L2归一化，输出`y`与`x`同shape、同dtype。
- 计算公式：

  $$
  s = \sum_{i \in axis} x_i^2 \quad (keepdims)
  $$

  $$
  y = x / \sqrt{\max(s, eps)}
  $$

  其中`eps`为平方和的下限，先max后sqrt；当`eps > 0`时可避免全零/极小向量除零。
  公开契约不限制`eps`的符号，`eps <= 0`时按上述公式直接计算。

## 参数说明

|参数名|输入/输出/属性|描述|数据类型|数据格式|
|-----|-----------|----|---------|------|
|x|输入|表示被归一化的输入特征张量，即公式中的`x`。|FLOAT16、FLOAT32|ND|
|y|输出|表示L2归一化结果张量，即公式中的`y`，shape和数据类型与`x`一致。|FLOAT16、FLOAT32|ND|
|axis|可选属性|表示归一化轴列表，即公式中的`axis`，支持多轴联合归约与负索引折算，默认值为`{}`；省略或传入空列表时不做跨元素归约，逐元素计算。|LIST_INT|-|
|eps|可选属性|表示平方和的下限，即公式中的`eps`，默认值为1e-4。|FLOAT|-|

### 产品差异说明

- <term>Ascend 950PR/Ascend 950DT</term>支持aclnn API和GE图模式调用，本仓库提供对应的Ascend 950实现。
- 其他支持产品通过GE图模式调用，由CANN存量实现提供能力，不提供本算子新增的aclnn接口。

## 约束说明

- `x`、`y`仅支持FLOAT16、FLOAT32（数据类型一致），数据格式仅支持ND，维度为1-8，`y.shape = x.shape`，不支持0维标量输入。
- `axis`省略或为空列表时不归约，此时逐元素计算`y = x / sqrt(max(x * x, eps))`；非空时每个元素的取值范围为`[-rank(x), rank(x))`，支持负索引折算，折算到同一维的重复项按一个归约轴处理。
- 支持空Tensor（某维为0时输出为同维空Tensor）、动态shape（-1维）与非连续Tensor。aclnn接口不支持某维长度大于1且stride为0的重叠输出view。
- FLOAT16输入在算子内部提升为FLOAT32计算后回转FLOAT16输出。
- 本算子默认确定性实现。

## 调用说明

| 调用方式 | 调用样例                                             | 说明                                                                                         |
|---------|----------------------------------------------------|----------------------------------------------------------------------------------------------|
| aclnn API | - | 通过[aclnnL2Normalize](docs/aclnnL2Normalize.md)接口调用L2Normalize算子。 |
| GE图模式 | [test_geir_l2_normalize](examples/test_geir_l2_normalize.cpp) | 通过[公共算子IR](../../common/inc/op_graph/op_nn_proto_extend.h)构图方式调用L2Normalize算子。 |
