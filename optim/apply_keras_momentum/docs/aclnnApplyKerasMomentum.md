# aclnnApplyKerasMomentum

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：执行Keras Momentum优化器的单步参数更新。根据动量系数momentum、学习率lr和梯度grad更新动量累积量accum，并按标准模式或Nesterov模式原地更新权重参数var。

- 计算公式：

  $$
  accum_{new} = momentum \times accum - lr \times grad
  $$

  若useNesterov = false：

  $$
  var_{new} = var + accum_{new}
  $$

  若useNesterov = true：

  $$
  var_{new} = var + momentum \times accum_{new} - lr \times grad
  $$

  其中，accum的更新就地写回输入accum的内存地址（不单独作为输出返回），varRef就地更新。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnApplyKerasMomentumGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnApplyKerasMomentum"接口执行计算。

```Cpp
aclnnStatus aclnnApplyKerasMomentumGetWorkspaceSize(
    aclTensor *varRef,
    const aclTensor *accum,
    const aclTensor *lr,
    const aclTensor *grad,
    const aclTensor *momentum,
    bool useLocking,
    bool useNesterov,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```Cpp
aclnnStatus aclnnApplyKerasMomentum(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnApplyKerasMomentumGetWorkspaceSize

- **参数说明：**

  <table class="tg" style="undefined;table-layout: fixed; width: 1428px"><colgroup>
  <col style="width: 230px">
  <col style="width: 120px">
  <col style="width: 330px">
  <col style="width: 230px">
  <col style="width: 138px">
  <col style="width: 115px">
  <col style="width: 120px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">参数名</th>
      <th class="tg-0pky">输入/输出</th>
      <th class="tg-0pky">描述</th>
      <th class="tg-0pky">使用说明</th>
      <th class="tg-0pky">数据类型</th>
      <th class="tg-0pky">数据格式</th>
      <th class="tg-0pky">维度(shape)</th>
      <th class="tg-0pky">非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0lax">varRef（aclTensor*）</td>
      <td class="tg-0lax">输入/输出</td>
      <td class="tg-0lax">待更新的权重参数，公式中的var。计算结果原地写回。</td>
      <td class="tg-0lax">与accum、grad的shape和dtype保持一致。</td>
      <td class="tg-0lax">FLOAT16、BFLOAT16、FLOAT32</td>
      <td class="tg-0lax">ND</td>
      <td class="tg-0lax">0-8</td>
      <td class="tg-0lax">√</td>
    </tr>
    <tr>
      <td class="tg-0lax">accum（aclTensor*）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">动量累积量，公式中的accum。更新结果就地写回输入地址（不单独作为输出返回）。</td>
      <td class="tg-0lax">shape和dtype要求与varRef保持一致。</td>
      <td class="tg-0lax">与varRef保持一致</td>
      <td class="tg-0lax">ND</td>
      <td class="tg-0lax">0-8</td>
      <td class="tg-0lax">√</td>
    </tr>
    <tr>
      <td class="tg-0lax">lr（aclTensor*）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">学习率，公式中的lr。</td>
      <td class="tg-0lax">shape要求为[1]。</td>
      <td class="tg-0lax">FLOAT32</td>
      <td class="tg-0lax">ND</td>
      <td class="tg-0lax">1</td>
      <td class="tg-0lax">√</td>
    </tr>
    <tr>
      <td class="tg-0lax">grad（aclTensor*）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">当前梯度，公式中的grad。</td>
      <td class="tg-0lax">shape和dtype要求与varRef保持一致。</td>
      <td class="tg-0lax">与varRef保持一致</td>
      <td class="tg-0lax">ND</td>
      <td class="tg-0lax">0-8</td>
      <td class="tg-0lax">√</td>
    </tr>
    <tr>
      <td class="tg-0lax">momentum（aclTensor*）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">动量系数，公式中的momentum。</td>
      <td class="tg-0lax">shape要求为[1]。</td>
      <td class="tg-0lax">FLOAT32</td>
      <td class="tg-0lax">ND</td>
      <td class="tg-0lax">1</td>
      <td class="tg-0lax">√</td>
    </tr>
    <tr>
      <td class="tg-0lax">useLocking（bool）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">是否对更新操作加锁保护，不参与数值计算。</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
    </tr>
    <tr>
      <td class="tg-0lax">useNesterov（bool）</td>
      <td class="tg-0lax">输入</td>
      <td class="tg-0lax">是否使用Nesterov动量。true为Nesterov模式，false为标准模式。</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
    </tr>
    <tr>
      <td class="tg-0lax">workspaceSize（uint64_t*）</td>
      <td class="tg-0lax">输出</td>
      <td class="tg-0lax">返回需要在Device侧申请的workspace大小。</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
    </tr>
    <tr>
      <td class="tg-0lax">executor（aclOpExecutor**）</td>
      <td class="tg-0lax">输出</td>
      <td class="tg-0lax">返回op执行器，包含了算子计算流程。</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
      <td class="tg-0lax">-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table class="tg" style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 270px">
  <col style="width: 130px">
  <col style="width: 750px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">返回码</th>
      <th class="tg-0pky">错误码</th>
      <th class="tg-0pky">描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">ACLNN_ERR_PARAM_NULLPTR</td>
      <td class="tg-0pky">161001</td>
      <td class="tg-0pky">传入的计算输入参数是空指针时。</td>
    </tr>
    <tr>
      <td class="tg-0pky" rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td class="tg-0pky" rowspan="5">161002</td>
      <td class="tg-0pky">传入的计算输入的数据类型不在支持的范围内时。</td>
    </tr>
    <tr>
      <td class="tg-0pky">varRef、accum、grad的数据类型不一致时。</td>
    </tr>
    <tr>
      <td class="tg-0pky">varRef、accum、grad的shape不一致时。</td>
    </tr>
    <tr>
      <td class="tg-0pky">varRef、accum、grad的rank超过8时。</td>
    </tr>
    <tr>
      <td class="tg-0pky">lr、momentum的数据类型不为FLOAT32或shape不为[1]时。</td>
    </tr>
  </tbody>
  </table>

## aclnnApplyKerasMomentum

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnApplyKerasMomentumGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnApplyKerasMomentum默认确定性实现。
- varRef、accum、grad必须具有相同的数据类型和形状，rank支持0~8维。
- lr、momentum为1元素标量Tensor（shape=[1]），数据类型必须为FLOAT32。
- accum为in-place更新，计算结果直接写回输入accum的Device内存；调用方不应在调用本接口后继续使用旧的accum数据。
- 支持动态Shape（-1表示未知维度）与动态Rank（-2表示未知rank）；动态场景下varRef、accum、grad的shape需保持一致。
- 输入合法性：varRef、accum、grad、lr、momentum均必须为有限值（不含NaN/±Inf），含非有限值的输出结果未定义。
- 参数范围：lr、momentum、grad等参数的取值应保证中间计算结果落在目标数据类型的可表示范围内，溢出为Inf/NaN时输出结果未定义。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_keras_momentum.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> varShape = {2, 2};
    std::vector<int64_t> scalarShape = {1};
    void* varDeviceAddr = nullptr;
    void* accumDeviceAddr = nullptr;
    void* lrDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* momentumDeviceAddr = nullptr;
    aclTensor* var = nullptr;
    aclTensor* accum = nullptr;
    aclTensor* lr = nullptr;
    aclTensor* grad = nullptr;
    aclTensor* momentum = nullptr;
    std::vector<float> varHostData = {0, 1, 2, 3};
    std::vector<float> accumHostData = {0, 1, 2, 3};
    std::vector<float> lrHostData = {0.1f};
    std::vector<float> gradHostData = {0, 1, 2, 3};
    std::vector<float> momentumHostData = {0.9f};
    bool useLocking = false;
    bool useNesterov = false;

    ret = CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(accumHostData, varShape, &accumDeviceAddr, aclDataType::ACL_FLOAT, &accum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lrHostData, scalarShape, &lrDeviceAddr, aclDataType::ACL_FLOAT, &lr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradHostData, varShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(momentumHostData, scalarShape, &momentumDeviceAddr, aclDataType::ACL_FLOAT, &momentum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnApplyKerasMomentumGetWorkspaceSize(var, accum, lr, grad, momentum, useLocking, useNesterov,
                                                  &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnApplyKerasMomentumGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnApplyKerasMomentum(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyKerasMomentum failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto size = GetShapeSize(varShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), varDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    aclDestroyTensor(var);
    aclDestroyTensor(accum);
    aclDestroyTensor(lr);
    aclDestroyTensor(grad);
    aclDestroyTensor(momentum);

    aclrtFree(varDeviceAddr);
    aclrtFree(accumDeviceAddr);
    aclrtFree(lrDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(momentumDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
