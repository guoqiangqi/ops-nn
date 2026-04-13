# aclnnFastGeluV2

## 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| Ascend 950PR / Ascend 950DT | 是 |
| Atlas A5 训练/推理系列 | 是 |

## 功能说明

实现参数化的 FastGELU V2 激活函数。该算子是 GELU 激活函数的高效近似版本，支持用户自定义标量参数 `a` 和 `b`，计算公式如下：

```
FastGeluV2(x) = x * (sgn(x) * [(a/2) * (clip(|x|, max=-b) + b)^2 + 0.5] + 0.5)
```

其中：

```
sgn(x) = (x + 1e-12) / |x + 1e-12|
```

- `clip(val, max=threshold)` 表示将 val 限制在不超过 threshold，即 `min(val, threshold)`
- `a` 为标量参数
- `b` 为标量参数（通常为负值，使得 `-b > 0` 作为 clip 上界）

### 支持的数据类型

| Tensor 数据类型 | 标量参数类型 |
|---------------|-------------|
| float32 (float) | double |
| float16 (half) | double |
| bfloat16 (bfloat16_t) | double |

## 函数原型

### 第一段接口

计算执行 aclnnFastGeluV2 所需的 workspace 大小，并创建执行器。

```cpp
aclnnStatus aclnnFastGeluV2GetWorkspaceSize(
    const aclTensor *x,
    double a,
    double b,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

### 第二段接口

执行 FastGeluV2 算子计算。

```cpp
aclnnStatus aclnnFastGeluV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## 参数说明

### aclnnFastGeluV2GetWorkspaceSize

| 参数名 | 输入/输出 | 描述 |
|--------|---------|------|
| x | 输入 | Device 侧的 aclTensor，即输入张量。数据类型支持 float32、float16、bfloat16。数据格式支持 ND。支持非连续的 Tensor。 |
| a | 输入 | 标量参数 a。数据类型为 double。 |
| b | 输入 | 标量参数 b（通常为负值）。数据类型为 double。 |
| out | 输入 | Device 侧的 aclTensor，即输出张量。数据类型和 shape 需与 x 一致。数据格式支持 ND。支持非连续的 Tensor。 |
| workspaceSize | 输出 | 返回需要在 Device 侧申请的 workspace 大小。 |
| executor | 输出 | 返回 op 执行器，包含了算子计算流程。 |

### aclnnFastGeluV2

| 参数名 | 输入/输出 | 描述 |
|--------|---------|------|
| workspace | 输入 | 在 Device 侧申请的 workspace 内存地址。 |
| workspaceSize | 输入 | 在 Device 侧申请的 workspace 大小，由第一段接口 aclnnFastGeluV2GetWorkspaceSize 获取。 |
| executor | 输入 | op 执行器，包含了算子计算流程。 |
| stream | 输入 | 指定执行任务的 AscendCL stream 流。 |

## 返回值

| 返回值 | 说明 |
|--------|------|
| ACLNN_SUCCESS | 成功 |
| ACLNN_ERR_PARAM | 失败，具体错误码请参考 aclnn 错误码说明 |
| ACLNN_ERR_INNER | 失败，内部错误 |

第一段接口完成入参校验、计算 workspace 大小并创建执行器。返回 ACLNN_SUCCESS 表示接口调用成功，否则表示失败。

第二段接口属于异步接口。返回 ACLNN_SUCCESS 表示任务已成功下发到 stream 上，但并不代表计算已完成。

## 约束说明

1. 输出 out 的 dtype 必须与输入 x 一致。
2. 输出 out 的 shape 必须与输入 x 一致。
3. 仅支持 ND 数据格式。
4. 标量参数 a、b 为 double 类型，直接传递（非 aclScalar 包装）。
5. 当输入 x 的元素数量为 0 时，直接返回成功，不执行计算。
6. 调用第一段接口 aclnnFastGeluV2GetWorkspaceSize 后，需根据返回的 workspaceSize 申请 Device 侧内存，再传入第二段接口 aclnnFastGeluV2。

## 调用示例

以下示例展示了如何通过 ACLNN 两段式接口调用 FastGeluV2 自定义算子。完整可编译代码请参考 `examples/test_aclnn_fast_gelu_v2.cpp`。

```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn_fast_gelu_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

// 辅助函数：根据 shape 计算 strides（行优先连续存储）
std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// 辅助函数：计算元素总数
int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// 辅助函数：从 host 数据创建 device 侧 aclTensor
int CreateAclTensor(const std::vector<float>& hostData,
                    const std::vector<int64_t>& shape,
                    void** deviceAddr,
                    aclDataType dataType,
                    aclTensor** tensor) {
    size_t byteSize = hostData.size() * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*deviceAddr, byteSize, hostData.data(), byteSize,
                      ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

int main() {
    // 1. 初始化 ACL 运行时
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 2. 准备输入数据
    std::vector<int64_t> shape = {2, 4};
    int64_t totalSize = GetShapeSize(shape);
    std::vector<float> inputData = {
        -2.0f, -1.0f, -0.5f, 0.0f,
         0.5f,  1.0f,  1.5f, 2.0f
    };

    // 标量参数 a 和 b（double 类型直接传递）
    double a = -0.5;
    double b = -0.7978845608;

    // 3. 创建输入/输出 aclTensor
    void* xDevAddr = nullptr;
    void* outDevAddr = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* outTensor = nullptr;

    CreateAclTensor(inputData, shape, &xDevAddr, ACL_FLOAT, &xTensor);

    std::vector<float> outputData(totalSize, 0.0f);
    CreateAclTensor(outputData, shape, &outDevAddr, ACL_FLOAT, &outTensor);

    // 4. 第一段接口：获取 workspace 大小并创建执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnFastGeluV2GetWorkspaceSize(
        xTensor, a, b, outTensor, &workspaceSize, &executor);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclnnFastGeluV2GetWorkspaceSize failed: " << aclRet << std::endl;
        return 1;
    }

    // 5. 申请 workspace 并执行第二段接口
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclRet = aclnnFastGeluV2(workspace, workspaceSize, executor, stream);
    if (aclRet != ACL_SUCCESS) {
        std::cerr << "aclnnFastGeluV2 execution failed: " << aclRet << std::endl;
        return 1;
    }

    // 6. 同步等待完成，将结果从 device 拷贝回 host
    aclrtSynchronizeStream(stream);

    std::vector<float> npuOutput(totalSize, 0.0f);
    aclrtMemcpy(npuOutput.data(), totalSize * sizeof(float),
                outDevAddr, totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // 7. 打印结果
    for (int64_t i = 0; i < totalSize; ++i) {
        std::cout << "  x[" << i << "] = " << inputData[i]
                  << " -> out[" << i << "] = " << npuOutput[i] << std::endl;
    }

    // 8. 释放资源
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(outTensor);
    if (xDevAddr) aclrtFree(xDevAddr);
    if (outDevAddr) aclrtFree(outDevAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```

**编译运行**：

```bash
cd examples && bash run.sh --eager
```
