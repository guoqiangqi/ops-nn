# aclnnEluBackward

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| <term>Atlas A2 训练系列产品 / Atlas A2 推理系列产品</term> | 支持 |

> 当前算子代码已注册 `ascend310b` 与 `ascend910b` AICore 配置，实际验收场景为 `Ascend 910B4`。

## 功能说明

- 接口功能：完成 ELU 激活函数的反向计算。
- 输入说明：
  - `gradOutput`：上游梯度。
  - `selfOrResult`：当 `isResult=false` 时表示 ELU 前向输入；当 `isResult=true` 时表示 ELU 前向输出。

- 计算公式：

当 `selfOrResult > 0` 时：

$$
gradInput = gradOutput \times scale
$$

当 `selfOrResult \le 0` 且 `isResult = false` 时：

$$
gradInput = gradOutput \times \alpha \times scale \times inputScale \times \exp(selfOrResult \times inputScale)
$$

当 `selfOrResult \le 0` 且 `isResult = true` 时：

$$
gradInput = gradOutput \times inputScale \times (selfOrResult + \alpha \times scale)
$$

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/两段式接口.md)。必须先调用 `aclnnEluBackwardGetWorkspaceSize` 获取所需 workspace 大小和执行器，再调用 `aclnnEluBackward` 执行计算。

```Cpp
aclnnStatus aclnnEluBackwardGetWorkspaceSize(
    const aclTensor* gradOutput,
    const aclScalar* alpha,
    const aclScalar* scale,
    const aclScalar* inputScale,
    bool isResult,
    const aclTensor* selfOrResult,
    aclTensor* gradInput,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```Cpp
aclnnStatus aclnnEluBackward(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## aclnnEluBackwardGetWorkspaceSize

### 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 | shape 约束 | 非连续 Tensor |
|:--|:--:|:--|:--|:--|:--|:--:|
| `gradOutput` | 输入 | ELU 反向的上游梯度 | `FLOAT`、`FLOAT16`、`BFLOAT16` | 推荐 `ND` | 与 `selfOrResult`、`gradInput` shape 完全一致，维度数不超过 8 | 支持 |
| `alpha` | 输入 | ELU 激活系数 | 可转换为 `FLOAT` 的 `aclScalar` | - | 标量 | - |
| `scale` | 输入 | 输出缩放系数 | 可转换为 `FLOAT` 的 `aclScalar` | - | 标量 | - |
| `inputScale` | 输入 | 输入缩放系数 | 可转换为 `FLOAT` 的 `aclScalar` | - | 标量 | - |
| `isResult` | 输入 | `false` 表示 `selfOrResult` 为前向输入，`true` 表示 `selfOrResult` 为前向输出 | `bool` | - | 标量 | - |
| `selfOrResult` | 输入 | ELU 前向输入或前向输出 | `FLOAT`、`FLOAT16`、`BFLOAT16`，且必须与 `gradOutput` dtype 一致 | 推荐 `ND` | 与 `gradOutput`、`gradInput` shape 完全一致，维度数不超过 8 | 支持 |
| `gradInput` | 输出 | 反向计算输出，即对前向输入的梯度 | 需为 `gradOutput` 可转换到的类型，通常与 `gradOutput` 保持一致 | 推荐 `ND` | 与 `gradOutput`、`selfOrResult` shape 完全一致，维度数不超过 8 | 支持 |
| `workspaceSize` | 输出 | 返回需要在 Device 侧申请的 workspace 大小 | `uint64_t*` | - | - | - |
| `executor` | 输出 | 返回算子执行器，包含计算流程 | `aclOpExecutor**` | - | - | - |

### 参数约束与补充说明

- `gradOutput`、`selfOrResult` 的 dtype 必须一致。
- `gradOutput`、`selfOrResult`、`gradInput` 的 shape 必须一致，不支持 broadcast。
- 输入维度数最大支持 8 维。
- 当 `isResult=true` 时，`alpha` 不能小于 0。
- 支持空 Tensor；当 `gradOutput` 为空时，接口直接成功返回，`workspaceSize=0`。
- 接口内部会对 `gradOutput` 与 `selfOrResult` 做 `Contiguous` 处理，对非连续 Tensor 可正常调用。
- 当前实现对 `FRACTAL_NZ` 仅给出精度风险告警，不建议作为常规输入格式。

### 返回值说明

`aclnnStatus`：返回状态码，具体可参考 [aclnn 返回码](../../../../docs/zh/context/aclnn返回码.md)。

第一段接口会完成参数校验，典型错误场景如下：

| 返回码 | 错误码 | 说明 |
|:--|:--:|:--|
| `ACLNN_ERR_PARAM_NULLPTR` | `161001` | `gradOutput`、`alpha`、`scale`、`inputScale`、`selfOrResult`、`gradInput`、`workspaceSize` 或 `executor` 为空指针 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `gradOutput` / `selfOrResult` dtype 不受支持 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `gradOutput` 与 `selfOrResult` dtype 不一致 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `gradOutput`、`selfOrResult`、`gradInput` shape 不一致 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | 输入维度数超过 8 |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `alpha`、`scale`、`inputScale` 不能转换为 `FLOAT` |
| `ACLNN_ERR_PARAM_INVALID` | `161002` | `isResult=true` 且 `alpha<0` |

## aclnnEluBackward

### 参数说明

| 参数名 | 输入/输出 | 描述 |
|:--|:--:|:--|
| `workspace` | 输入 | 在 Device 侧申请的 workspace 内存地址 |
| `workspaceSize` | 输入 | Device 侧申请的 workspace 大小，由 `aclnnEluBackwardGetWorkspaceSize` 返回 |
| `executor` | 输入 | 算子执行器，包含完整计算流程 |
| `stream` | 输入 | 指定执行任务的 `aclrtStream` |

### 返回值说明

`aclnnStatus`：返回状态码，具体可参考 [aclnn 返回码](../../../../docs/zh/context/aclnn返回码.md)。

## 支持芯片列表

- Ascend 310B
- Ascend 910B

## 注意事项 / 约束条件

- 推荐输入输出均使用 `ND` 格式。
- `gradOutput` 与 `selfOrResult` 必须同 dtype、同 shape。
- `gradInput` shape 必须与输入完全一致。
- `gradInput` dtype 需满足从 `gradOutput` 输出结果可转换。
- 当 `isResult=true` 时，`selfOrResult` 语义是 ELU 前向结果，不是前向输入。
- 当 `isResult=true` 时，`alpha<0` 不被支持。
- `BFLOAT16` 支持依赖芯片能力，建议在 910B/A2 类芯片上使用。

## 调用示例

以下示例仅演示基本调用流程。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_elu_backward.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType, void** deviceAddr,
    aclTensor** tensor)
{
    size_t size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> shape = {2, 4};
    std::vector<float> gradOutputHost = {1, 1, 1, 1, 1, 1, 1, 1};
    std::vector<float> selfOrResultHost = {-2, -1, -0.5, 0, 0.2, 0.5, 1, 2};
    std::vector<float> gradInputHost(8, 0);

    void* gradOutputDev = nullptr;
    void* selfOrResultDev = nullptr;
    void* gradInputDev = nullptr;
    aclTensor* gradOutput = nullptr;
    aclTensor* selfOrResult = nullptr;
    aclTensor* gradInput = nullptr;

    ret = CreateAclTensor(gradOutputHost, shape, ACL_FLOAT, &gradOutputDev, &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(selfOrResultHost, shape, ACL_FLOAT, &selfOrResultDev, &selfOrResult);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHost, shape, ACL_FLOAT, &gradInputDev, &gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    float alphaValue = 1.0f;
    float scaleValue = 1.0f;
    float inputScaleValue = 1.0f;
    aclScalar* alpha = aclCreateScalar(&alphaValue, ACL_FLOAT);
    aclScalar* scale = aclCreateScalar(&scaleValue, ACL_FLOAT);
    aclScalar* inputScale = aclCreateScalar(&inputScaleValue, ACL_FLOAT);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnEluBackwardGetWorkspaceSize(
        gradOutput, alpha, scale, inputScale, false, selfOrResult, gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnEluBackward(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(
        gradInputHost.data(), gradInputHost.size() * sizeof(float), gradInputDev,
        gradInputHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    for (size_t i = 0; i < gradInputHost.size(); ++i) {
        std::cout << "gradInput[" << i << "] = " << gradInputHost[i] << std::endl;
    }

    aclDestroyTensor(gradOutput);
    aclDestroyTensor(selfOrResult);
    aclDestroyTensor(gradInput);
    aclDestroyScalar(alpha);
    aclDestroyScalar(scale);
    aclDestroyScalar(inputScale);
    aclrtFree(gradOutputDev);
    aclrtFree(selfOrResultDev);
    aclrtFree(gradInputDev);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
