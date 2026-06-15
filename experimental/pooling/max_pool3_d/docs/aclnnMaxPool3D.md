# aclnnMaxPool3D

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----: |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 | √ |

## 功能说明

- 算子功能：对 5D 输入张量执行三维最大池化。
- `data_format` 为 `NDHWC` 时，输入 shape 解释为 `[N,D,H,W,C]`，输出 shape 为 `[N,outD,outH,outW,C]`。
- `data_format` 为 `NCDHW` 时，输入 shape 解释为 `[N,C,D,H,W]`，输出 shape 为 `[N,C,outD,outH,outW]`。
- 当调用方传入 6D 输出时，输出 shape 按 `[N,outD,C1,outH,outW,C0]` 校验，其中 `C1*C0` 需要覆盖输入 C，storage format 仍为 `ND`；输出数据按逻辑结果紧凑写入，6D 容量尾部补 0。
- 每个输出元素为对应 `D/H/W` 池化窗口内的最大值。

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnMaxPool3DGetWorkspaceSize` 获取计算所需 workspace 大小以及包含算子计算流程的执行器，再调用 `aclnnMaxPool3D` 执行计算。

- `aclnnStatus aclnnMaxPool3DGetWorkspaceSize(const aclTensor *x, const aclIntArray *ksize, const aclIntArray *strides, const char *padding, const aclIntArray *pads, const aclIntArray *dilation, int64_t ceilMode, const char *dataFormat, aclTensor *y, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnMaxPool3D(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnMaxPool3DGetWorkspaceSize

- **参数说明：**

  - x(aclTensor*, 计算输入)：待进行 MaxPool3D 计算的输入张量。数据类型支持 `FLOAT16`、`FLOAT`、`BFLOAT16`。支持非连续 Tensor，接口内部会转连续；当前算子按 `ND` storage format 适配；维度必须为 5。
  - ksize(aclIntArray*, 属性)：池化窗口大小。支持长度 1、3 或 5；长度为 1 时复制到 D/H/W；长度为 3 时按 `[kD,kH,kW]` 解释；长度为 5 时按照 `dataFormat` 取 D/H/W 三个值，N/C 位置必须为 1。实际 D/H/W 值必须大于 0，且 `kD*kH*kW <= 255`。
  - strides(aclIntArray*, 属性)：滑窗步长。支持长度 1、3 或 5，取值规则同 `ksize`。实际 D/H/W 值必须大于 0 且小于 64。
  - padding(char*, 属性)：padding 模式，支持 `VALID`、`SAME`、`CALCULATED`。
  - pads(aclIntArray*, 属性)：手工 padding 参数，长度必须为 6，顺序为 `[front,back,top,bottom,left,right]`，所有值必须大于等于 0 并小于对应窗口大小。该参数在 `CALCULATED` 模式下参与输出尺寸计算。
  - dilation(aclIntArray*, 属性)：池化窗口内采样间隔。支持长度 1、3 或 5，取值规则同 `ksize`。实际 D/H/W 值必须大于 0。
  - ceilMode(int64_t, 属性)：输出尺寸是否向上取整，取值必须为 0 或 1。
  - dataFormat(char*, 属性)：输入张量的逻辑布局，支持 `NDHWC` 和 `NCDHW`。
  - y(aclTensor*, 计算输出)：MaxPool3D 计算结果。数据类型必须与 `x` 一致，storage format 必须为 `ND`。维度支持 5D 逻辑输出，shape 必须与输入 shape 和属性推导结果一致；也支持 6D NDC1HWC0 输出 `[N,outD,C1,outH,outW,C0]`，此时真实结果按逻辑顺序紧凑写入，6D 容量尾部补 0。
  - workspaceSize(uint64_t*, 出参)：返回需要在 Device 侧申请的 workspace 大小。
  - executor(aclOpExecutor**, 出参)：返回 op 执行器，包含算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见 aclnn 返回码。

```text
第一段接口完成入参校验，出现以下场景时报错：
161001(ACLNN_ERR_PARAM_NULLPTR)：1. x、ksize、strides、padding、pads、dilation、dataFormat、y、workspaceSize 或 executor 为空指针。
161002(ACLNN_ERR_PARAM_INVALID)：1. x 或 y 的数据类型不在支持范围内。
                                 2. x 和 y 的数据类型不一致。
                                 3. x 和 y 的 storage format 不一致、为私有格式或不是 ND。
                                 4. x 不是 5D Tensor，或 y 不是 5D/6D Tensor。
                                 5. padding 不是 VALID、SAME 或 CALCULATED。
                                 6. dataFormat 不是 NDHWC 或 NCDHW。
                                 7. ksize、strides 或 dilation 长度不是 1、3、5，长度 5 时 N/C 位置不是 1，或 D/H/W 值小于等于 0。
                                 8. ksizeD*ksizeH*ksizeW 大于 255，stridesD/H/W 大于等于 64，或 ceilMode 不是 0/1。
                                 9. pads 长度不是 6，存在小于 0 的值，或存在大于等于对应窗口大小的值。
                                 10. y shape 与推导得到的输出 shape 不一致，或 6D y 的 C1*C0 无法覆盖输入 C。
```

## aclnnMaxPool3D

- **参数说明：**

  - workspace(void*, 入参)：在 Device 侧申请的 workspace 内存地址。
  - workspaceSize(uint64_t, 入参)：在 Device 侧申请的 workspace 大小，由第一段接口 `aclnnMaxPool3DGetWorkspaceSize` 获取。
  - executor(aclOpExecutor*, 入参)：op 执行器，包含算子计算流程。
  - stream(aclrtStream, 入参)：指定执行任务的 stream。

- **返回值：**

  aclnnStatus：返回状态码，具体参见 aclnn 返回码。

## 约束说明

- 当前 Ascend C 实现支持 `float16`、`float32`、`bfloat16`，不支持 `double`。
- 当前接口支持 `NDHWC` 和 `NCDHW` 逻辑布局。
- 输出支持 5D 逻辑布局，也支持 6D NDC1HWC0 输出形态；两种形态的 storage format 都是 `ND`。
- 当前实现不支持 argmax 输出和反向计算。

## 调用示例

示例代码见 [test_aclnn_max_pool3_d.cpp](../examples/test_aclnn_max_pool3_d.cpp)。
