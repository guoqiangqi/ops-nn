# aclnnApplyAdamV2

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_adam_v2)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="IPV350" id2 -->
- IPV350：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

本表描述本仓提供的ACLNN接口。其他调用通路的产品支持情况参见[ApplyAdamV2](../README.md)。

## 功能说明

- **接口功能：** 实现Adam优化器的参数更新，支持`adam`和`mbart_adam`两种模式。`varRef`、`mRef`、`vRef`均原地更新，分别保存更新后的模型参数、一阶矩和二阶矩。
- **计算公式：** 记输入模型参数、一阶矩、二阶矩和梯度分别为$var$、$m$、$v$、$g$，学习率为$lr$，权重衰减系数为$wd$。

  `adam`模式下，仅当提供`maxGradNormOptional`、其值大于0，且`globalGradNorm`为有效的有限值并大于1时，使用$\tilde g=g/globalGradNorm$；其他情况使用$\tilde g=g$。`globalGradNorm`为NaN、Inf或小于`1e-10`时不缩放梯度。`maxGradNormOptional`用作裁剪开关，其数值不作为缩放分子。

  `mbart_adam`模式下，使用$\tilde g=g$，不进行上述梯度缩放。

  两种模式均先计算：

  $$
  m_{new}=\beta_1m+(1-\beta_1)\tilde g
  $$

  $$
  v_{new}=\beta_2v+(1-\beta_2)\tilde g^2
  $$

  $$
  u=\frac{m_{new}}{\sqrt{v_{new}}+\epsilon}
  $$

  `adam`模式更新为：

  $$
  var_{new}=var-lr\left(u+wd\cdot var\right)
  $$

  `mbart_adam`模式更新为：

  $$
  var_{new}=var-stepSize\cdot u-wd\cdot(lr\cdot var)
  $$

  `weightDecay`为0时跳过衰减项。`stepSizeOptional`仅在`mbart_adam`模式使用，缺省时取`lr`；在`adam`模式不参与计算。接口不在内部计算beta幂次的偏差修正，需要时由调用方计算相应的更新系数。

## 函数原型

本算子采用[两段式接口](../../../docs/zh/context/two_phase_api.md)：先调用`aclnnApplyAdamV2GetWorkspaceSize`获取workspace大小和执行器，再调用`aclnnApplyAdamV2`提交计算。

头文件为`aclnnop/aclnn_apply_adam_v2.h`，也可使用算子仓总头文件`aclnnop/aclnn_ops_nn.h`；链接库为`libopapi_nn.so`。

```cpp
aclnnStatus aclnnApplyAdamV2GetWorkspaceSize(
    aclTensor *varRef,
    aclTensor *mRef,
    aclTensor *vRef,
    const aclTensor *lr,
    const aclTensor *beta1,
    const aclTensor *beta2,
    const aclTensor *epsilon,
    const aclTensor *grad,
    const aclTensor *maxGradNormOptional,
    const aclTensor *globalGradNorm,
    const aclTensor *weightDecay,
    const aclTensor *stepSizeOptional,
    char *adamModeOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnApplyAdamV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnApplyAdamV2GetWorkspaceSize

### 参数说明

下列Tensor均位于Device侧，格式为ND。所有已提供的Tensor数据类型须与`varRef`一致，支持FLOAT16和FLOAT32；标量参数以Tensor传入，shape为`[]`或`[1]`。

| 参数名 | 输入/输出 | 描述与约束 |
|:-------|:----------|:-----------|
| varRef（aclTensor*） | 输入/输出 | 待更新的模型参数。支持0～8维，计算后原地保存$var_{new}$。 |
| mRef（aclTensor*） | 输入/输出 | 一阶矩，与`varRef`的shape、dtype一致，计算后原地保存$m_{new}$。 |
| vRef（aclTensor*） | 输入/输出 | 二阶矩，与`varRef`的shape、dtype一致，计算后原地保存$v_{new}$。 |
| lr（const aclTensor*） | 输入 | 学习率标量。 |
| beta1（const aclTensor*） | 输入 | 一阶矩衰减率标量。 |
| beta2（const aclTensor*） | 输入 | 二阶矩衰减率标量。 |
| epsilon（const aclTensor*） | 输入 | 数值稳定性常数标量。 |
| grad（const aclTensor*） | 输入 | 梯度，与`varRef`的shape、dtype一致。 |
| maxGradNormOptional（const aclTensor*） | 输入 | 可选的梯度裁剪控制标量。传`nullptr`时不进行梯度缩放，仅在`adam`模式使用。 |
| globalGradNorm（const aclTensor*） | 输入 | 全局梯度范数标量。必选输入，仅在`adam`模式启用裁剪时参与计算。 |
| weightDecay（const aclTensor*） | 输入 | 权重衰减系数标量。 |
| stepSizeOptional（const aclTensor*） | 输入 | 可选的更新步长标量。`mbart_adam`模式下传`nullptr`时使用`lr`；`adam`模式忽略其数值。 |
| adamModeOptional（char*） | 输入 | 以空字符结尾的模式字符串，仅支持`"adam"`、`"mbart_adam"`；传`nullptr`时默认`"adam"`。 |
| workspaceSize（uint64_t*） | 输出 | 返回计算所需的Device侧workspace字节数，不能为`nullptr`。 |
| executor（aclOpExecutor**） | 输出 | 返回包含算子计算流程的执行器，不能为`nullptr`。 |

### 返回值

返回`aclnnStatus`，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

- `ACLNN_SUCCESS`（0）：第一段接口执行成功。
- `ACLNN_ERR_PARAM_NULLPTR`（161001）：必选计算输入或执行器输出指针为空。
- 其他非零返回值：参数校验、算子匹配或tiling等阶段执行失败，按返回码和错误日志定位。第一段接口成功不代表Device计算已完成。

## aclnnApplyAdamV2

### 参数说明

| 参数名 | 输入/输出 | 描述 |
|:-------|:----------|:-----|
| workspace（void*） | 输入 | Device侧workspace地址。第一段返回的大小为0时可传`nullptr`；否则须分配不少于`workspaceSize`字节的内存。 |
| workspaceSize（uint64_t） | 输入 | 第一段接口返回的workspace大小。 |
| executor（aclOpExecutor*） | 输入 | 第一段接口返回的执行器。 |
| stream（aclrtStream） | 输入 | 执行计算的Stream。 |

### 返回值

返回`aclnnStatus`，0表示任务提交成功。接口采用异步执行方式，读取更新后的`varRef`、`mRef`、`vRef`之前须等待对应Stream完成；计算完成前须保持Tensor数据和workspace有效。

## 约束说明

- `varRef`、`mRef`、`vRef`和`grad`的shape、dtype必须完全一致，不支持这四个Tensor之间的广播。
- 支持FLOAT16和FLOAT32，不支持BFLOAT16。所有已提供的标量Tensor均使用与`varRef`相同的dtype。
- 所有输入位于同一Device。调用ACLNN时须提供已确定的非负shape，不能将GE图中的未知维度`-1`或未知rank`-2`直接传入本接口。
- 支持合法元数据的空Tensor，三个状态Tensor的shape保持不变，不进行数值计算。
- `maxGradNormOptional`和`stepSizeOptional`均可缺省，但`globalGradNorm`和`weightDecay`仍为必选Tensor。
- `varRef`、`mRef`、`vRef`是三个独立的状态量，调用方应提供独立的存储，避免与其他计算输入发生存储重叠。
- 数值范围遵循[ApplyAdamV2约束说明](../README.md#数值范围)。其中`vRef`表示非负二阶矩，`mRef`和`grad`允许为负值；调用方应保证参数和中间结果符合Adam更新的数值定义域。
- 本接口默认采用确定性实现。

## 调用示例

完整示例见[test_aclnn_apply_adam_v2.cpp](../examples/test_aclnn_apply_adam_v2.cpp)。编译和运行方式参见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)，使用上述头文件和`libopapi_nn.so`。

示例使用FLOAT32、`adam`模式，输入为`var=[2,-4]`、`m=[0,0]`、`v=[4,16]`、`grad=[2,-4]`，`lr=0.25`、`beta1=beta2=0.5`、`epsilon=0.5`，不启用梯度缩放和权重衰减。三个状态Tensor的更新结果约为：

```text
var = [1.900000, -3.888889]
m = [1.000000, -2.000000]
v = [4.000000, 16.000000]
```

示例显式提供两个可选标量Tensor；`adam`模式下`stepSizeOptional`的值不影响上述结果。需要使用mBART模式时，将模式字符串改为`"mbart_adam"`，并按需设置`stepSizeOptional`和`weightDecay`。
