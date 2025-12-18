# aclnnSoftmaxGradV2

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :------: |
| <term>Atlas A2 训练系列产品 / Atlas 800I A2 推理产品 / A200I A2 Box 异构组件</term> | √ |

## 功能说明

- 算子功能：计算 softmax 函数的梯度。给定 softmax 正向输出 `softmax` 和其输出梯度 `grad_softmax`，先在给定轴 `axes` 上对 `grad_softmax * softmax` 做归约，再将结果与 `softmax` 做逐元素乘法得到输入梯度 `grad_x`。
- 计算公式（省略 batch 维度，下同）：
  $$
  grad\_x = softmax \cdot \bigl(grad\_softmax - \mathrm{sum}(grad\_softmax \cdot softmax,\ \mathrm{axes})\bigr)
  $$

其中 `sum(·, axes)` 表示在指定轴（或轴集合）上进行求和。

## 函数原型

acLNN 采用[两段式接口](common/两段式接口.md)。使用本算子时，必须先调用 **aclnnSoftmaxGradV2GetWorkspaceSize** 获取执行器与 workspace 大小，再调用 **aclnnSoftmaxGradV2** 执行计算。

```Cpp
// 第一段：获取 workspace 大小并创建执行器
aclnnStatus aclnnSoftmaxGradV2GetWorkspaceSize(
    const aclTensor   *grad_softmax,
    const aclTensor   *softmax,
    const aclIntArray *axes,
    const aclTensor   *grad_x,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor);

// 第二段：执行算子
aclnnStatus aclnnSoftmaxGradV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
````

---

## aclnnSoftmaxGradV2GetWorkspaceSize

### 参数说明

* **grad_softmax**（`aclTensor*`，输入）：公式中的 `grad_softmax`，Device 侧 `aclTensor`。

  * `grad_softmax` 与 `softmax` 的数据类型需满足[互推导关系](common/互推导关系.md)，推导后的类型必须在本算子支持列表内；
  * 支持[非连续 Tensor](common/非连续的Tensor.md)；
  * [数据格式](common/数据格式.md) 支持：`NC1HWC0`、`NDC1HWC0`、`FRACTAL_NZ`、`ND`；
  * Atlas A2 / Atlas 800I A2 / A200I A2：

    * 支持数据类型：`BFLOAT16`、`FLOAT16`、`FLOAT`。

* **softmax**（`aclTensor*`，输入）：公式中的 `softmax`，Device 侧 `aclTensor`。

  * `softmax` 与 `grad_softmax` 的数据类型需满足[互推导关系](common/互推导关系.md)，推导后的类型必须在本算子支持列表内；
  * 支持[非连续 Tensor](common/非连续的Tensor.md)；
  * [数据格式](common/数据格式.md) 支持：`NC1HWC0`、`NDC1HWC0`、`FRACTAL_NZ`、`ND`；
  * Atlas A2 / Atlas 800I A2 / A200I A2：

    * 支持数据类型：`BFLOAT16`、`FLOAT16`、`FLOAT`。

* **axes**（`aclIntArray*`，输入）：softmax 归约的轴集合，Host 侧整型数组。

  * 数组元素类型为有符号整型（通常为 `int64_t`），每个元素表示一个需要归约的维度；
  * 允许使用负轴，下标范围为 `[-rank, rank-1]`，内部会转换为 `[0, rank-1]`；
  * `axes` 长度必须大于 0，且不超过输入 Tensor 的维度数；
  * 若指定的维度越界或重复，会返回参数错误。

* **grad_x**（`aclTensor*`，输出）：公式中的 `grad_x`，Device 侧 `aclTensor`。

  * `grad_x` 的 shape 必须与广播后的 `grad_softmax`、`softmax` 相同；
  * 数据类型需是由 `grad_softmax` 和 `softmax` 通过[互转换关系](common/互转换关系.md)推导后可转换到的类型；
  * 支持[非连续 Tensor](common/非连续的Tensor.md)；
  * [数据格式](common/数据格式.md) 支持：`NC1HWC0`、`NDC1HWC0`、`FRACTAL_NZ`、`ND`；
  * Atlas A2 / Atlas 800I A2 / A200I A2：

    * 支持数据类型：`BFLOAT16`、`FLOAT16`、`FLOAT`。

* **workspaceSize**（`uint64_t*`，输出）：返回需要在 Device 侧申请的 workspace 大小（字节数）。

* **executor**（`aclOpExecutor**`，输出）：返回 op 执行器句柄，内部封装了算子计算流程。

### 返回值

返回 `aclnnStatus` 状态码，具体参见 [aclnn 返回码](common/aclnn返回码.md)。

常见错误码如下：

* `161001 (ACLNN_ERR_PARAM_NULLPTR)`：

  * `grad_softmax`、`softmax` 或 `grad_x` 为 `nullptr`。
* `161002 (ACLNN_ERR_PARAM_INVALID)`：

  1. `grad_softmax` 或 `softmax` 的数据类型 / 数据格式不在支持范围内；
  2. `grad_softmax` 与 `softmax` 无法进行数据类型推导；
  3. 推导出的数据类型无法转换为指定输出 `grad_x` 的类型；
  4. 输入 Tensor 的维度数超过 8；
  5. `grad_x` 的 shape 与广播后的 `grad_softmax`、`softmax` shape 不一致；
  6. `axes` 为空、长度超过维度数，或包含越界的维度索引。

---

## aclnnSoftmaxGradV2

### 参数说明

* **workspace**（`void*`，输入）：Device 侧 workspace 内存首地址，由第一段接口返回的 `workspaceSize` 申请。
* **workspaceSize**（`uint64_t`，输入）：Device 侧 workspace 大小（字节数），必须与第一段接口返回值一致。
* **executor**（`aclOpExecutor*`，输入）：由 `aclnnSoftmaxGradV2GetWorkspaceSize` 返回的 op 执行器。
* **stream**（`aclrtStream`，输入）：执行任务的 Stream。

### 返回值

返回 `aclnnStatus` 状态码，具体参见 [aclnn 返回码](common/aclnn返回码.md)。

---

## 约束说明

* 支持的维度数范围：`0 ~ 8` 维；
* `grad_softmax` 与 `softmax` 需满足广播语义，广播规则与 Numpy/PyTorch 右对齐规则一致；
* 不支持稀疏 Tensor 与量化数据类型。

---

## 调用示例

以下示例演示了如何在 C++ 中调用 `aclnnSoftmaxGradV2`，完成一次前向计算。

> 示例仅为说明接口用法，编译与运行步骤请参考 [编译与运行样例](common/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_softmax_grad_v2.h"

int64_t GetElementCount(const std::vector<int64_t>& shape) {
  int64_t cnt = 1;
  for (auto d : shape) cnt *= d;
  return cnt;
}

template <typename T>
aclError CreateDeviceTensor(const std::vector<T>& hostData,
                            const std::vector<int64_t>& shape,
                            aclDataType dataType,
                            void** devAddr,
                            aclTensor** tensor) {
  size_t sizeBytes = GetElementCount(shape) * sizeof(T);
  aclError ret = aclrtMalloc(devAddr, sizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) return ret;
  ret = aclrtMemcpy(*devAddr, sizeBytes, hostData.data(), sizeBytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) return ret;

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; --i) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(),
                            dataType,
                            strides.data(),
                            0,
                            ACL_FORMAT_ND,
                            shape.data(),
                            shape.size(),
                            *devAddr);
  return (*tensor == nullptr) ? ACL_ERROR_BAD_ALLOC : ACL_SUCCESS;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;

  // 1. 初始化 ACL
  aclError ret = aclInit(nullptr);
  if (ret != ACL_SUCCESS) return ret;
  ret = aclrtSetDevice(deviceId);
  if (ret != ACL_SUCCESS) return ret;
  ret = aclrtCreateStream(&stream);
  if (ret != ACL_SUCCESS) return ret;

  // 2. 构造输入/输出 Tensor
  std::vector<int64_t> shape = {4, 2};
  std::vector<float> gradSoftmaxHost = {0,1,2,3,4,5,6,7};
  std::vector<float> softmaxHost     = {2,2,2,2,2,2,2,2};
  std::vector<float> gradXHost(8, 0.0f);

  void* gradSoftmaxDev = nullptr;
  void* softmaxDev     = nullptr;
  void* gradXDev       = nullptr;
  aclTensor *gradSoftmax = nullptr, *softmax = nullptr, *gradX = nullptr;

  ret = CreateDeviceTensor(gradSoftmaxHost, shape, ACL_FLOAT,
                           &gradSoftmaxDev, &gradSoftmax);
  if (ret != ACL_SUCCESS) return ret;
  ret = CreateDeviceTensor(softmaxHost, shape, ACL_FLOAT,
                           &softmaxDev, &softmax);
  if (ret != ACL_SUCCESS) return ret;
  ret = CreateDeviceTensor(gradXHost, shape, ACL_FLOAT,
                           &gradXDev, &gradX);
  if (ret != ACL_SUCCESS) return ret;

  // 3. 创建 axes
  std::vector<int64_t> axesData{1};   // 在第 1 维做归约
  aclIntArray* axes = aclCreateIntArray(axesData.data(), axesData.size());

  // 4. 第一段接口：获取 workspace 大小与 executor
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnSoftmaxGradV2GetWorkspaceSize(
          gradSoftmax, softmax, axes, gradX,
          &workspaceSize, &executor);
  if (ret != ACL_SUCCESS) return ret;

  void* workspaceDev = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
  }

  // 5. 第二段接口：执行算子
  ret = aclnnSoftmaxGradV2(workspaceDev, workspaceSize, executor, stream);
  if (ret != ACL_SUCCESS) return ret;

  // 6. 同步并拷回结果
  ret = aclrtSynchronizeStream(stream);
  if (ret != ACL_SUCCESS) return ret;

  size_t bytes = GetElementCount(shape) * sizeof(float);
  ret = aclrtMemcpy(gradXHost.data(), bytes,
                    gradXDev, bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_SUCCESS) return ret;

  for (size_t i = 0; i < gradXHost.size(); ++i) {
    std::cout << "grad_x[" << i << "] = " << gradXHost[i] << std::endl;
  }

  // 7. 释放资源
  aclDestroyTensor(gradSoftmax);
  aclDestroyTensor(softmax);
  aclDestroyTensor(gradX);
  aclDestroyIntArray(axes);

  if (workspaceDev)      aclrtFree(workspaceDev);
  if (gradSoftmaxDev)    aclrtFree(gradSoftmaxDev);
  if (softmaxDev)        aclrtFree(softmaxDev);
  if (gradXDev)          aclrtFree(gradXDev);

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}