# aclnnFakeQuantWithMinMaxArgs

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                              |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：对输入 `x` 进行 per-tensor 假量化（Fake Quantization）。先在 host 端基于 `min`/`max`/`numBits`/`narrowRange` 通过 Nudge 算法将量化范围调整为量化步长的整数倍，再在 kernel 端执行量化-反量化操作，最终返回输出 `out`。当输入 `x` 为 NaN 时，NaN 直通到输出 `out`。

- 计算公式：

  **Nudge 预计算（host 端）：**

  $$
  qMin = narrowRange\ ?\ 1 : 0
  $$

  $$
  qMax = 2^{numBits} - 1
  $$

  $$
  scale = (max - min) / (qMax - qMin)
  $$

  $$
  scaleInv = (qMax - qMin) / (max - min)
  $$

  $$
  nudgedZeroPoint = clamp(round(qMin - min / scale),\ qMin,\ qMax)
  $$

  $$
  nudgedMin = (qMin - nudgedZeroPoint) \times scale
  $$

  $$
  nudgedMax = (qMax - nudgedZeroPoint) \times scale
  $$

  $$
  quantZero = floor(-nudgedMin \times scaleInv + 0.5)
  $$

  **前向计算（kernel 端）：**

  $$
  clamped = clamp(x,\ nudgedMin,\ nudgedMax)
  $$

  $$
  q\_offset = floor((clamped - nudgedMin) \times scaleInv + (0.5 - quantZero))
  $$

  $$
  y = q\_offset \times scale
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize”接口获取入参并根据流程计算所需workspace大小，再调用“aclnnFakeQuantWithMinMaxArgs”接口执行计算。

```Cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(
  const aclTensor   *x,
  const float       *min,
  const float       *max,
  const int64_t     *numBits,
  const bool        *narrowRange,
  aclTensor         *out,
  uint64_t          *workspaceSize,
  aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnFakeQuantWithMinMaxArgs(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1478px"><colgroup>
    <col style="width: 149px">
    <col style="width: 121px">
    <col style="width: 304px">
    <col style="width: 253px">
    <col style="width: 222px">
    <col style="width: 148px">
    <col style="width: 135px">
    <col style="width: 146px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
        <th>使用说明</th>
        <th>数据类型</th>
        <th>数据格式</th>
        <th>维度(shape)</th>
        <th>非连续Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>公式中的x。</td>
        <td>-</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>min</td>
        <td>输入</td>
        <td>表示量化范围的最小值的可选指针，对应公式中的min。</td>
        <td>可选，需要小于max。传入 nullptr 表示使用缺省值 -6.0。</td>
        <td>FLOAT*（nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>max</td>
        <td>输入</td>
        <td>表示量化范围的最大值的可选指针，对应公式中的max。</td>
        <td>可选，需要大于min。传入 nullptr 表示使用缺省值 6.0。</td>
        <td>FLOAT*（nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>numBits</td>
        <td>输入</td>
        <td>表示量化位宽的可选指针，对应公式中的numBits。</td>
        <td>可选，取值范围[2, 16]。传入 nullptr 表示使用缺省值 8。</td>
        <td>INT64*（nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>narrowRange</td>
        <td>输入</td>
        <td>表示是否使用窄量化范围的可选指针，true时qMin=1，false时qMin=0。</td>
        <td>可选，传入 nullptr 表示使用缺省值 false。</td>
        <td>BOOL*（nullable）</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>公式中的y。</td>
        <td>shape需要和`x`一致。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>0-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
  <col style="width: 267px">
  <col style="width: 124px">
  <col style="width: 775px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的x或out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>x或out的数据类型不在支持的范围之内（仅支持FLOAT）。</td>
    </tr>
    <tr>
      <td>out的shape与x不一致。</td>
    </tr>
    <tr>
      <td>min大于等于max，或numBits不在[2, 16]范围内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>当前芯片型号不是Ascend 950（DAV_3510），不支持该接口。</td>
    </tr>
  </tbody>
  </table>

## aclnnFakeQuantWithMinMaxArgs

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1166px"><colgroup>
    <col style="width: 173px">
    <col style="width: 133px">
    <col style="width: 860px">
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
        <td>在Device侧申请的workspace大小，由第一段接口aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize获取。</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 仅支持 <term>Ascend 950PR/Ascend 950DT</term>（NpuArch DAV_3510）。
- 输入 `x` 与输出 `out` 的数据类型仅支持 FLOAT32，shape 必须完全一致。
- `min` 必须小于 `max`（指针为 nullptr 时分别取缺省值 -6.0 / 6.0），`numBits` 取值范围为 [2, 16]（指针为 nullptr 时取缺省值 8）；`narrowRange` 指针为 nullptr 时取缺省值 false。
- 属性指针 `min`/`max`/`numBits`/`narrowRange` 均可独立传 nullptr 使用缺省值，支持任意组合（全缺省 / 部分缺省 / 全显式）。
- 确定性计算：aclnnFakeQuantWithMinMaxArgs默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fake_quant_with_min_max_args.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资源初始化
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
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> xShape = {2, 4};
  std::vector<int64_t> outShape = {2, 4};
  void* xDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> xHostData = {-8.0f, -3.0f, 0.0f, 1.5f, 3.0f, 6.0f, 7.0f, -6.0f};
  std::vector<float> outHostData(8, 0);
  // 属性，nullable 指针：传 nullptr 表示使用缺省值
  float min = -6.0f;
  float max = 6.0f;
  int64_t numBits = 8;
  bool narrowRange = false;
  // 用法 (1)：全部显式传指针
  const float* minPtr = &min;
  const float* maxPtr = &max;
  const int64_t* numBitsPtr = &numBits;
  const bool* narrowRangePtr = &narrowRange;
  // 用法 (2)：传 nullptr 使用缺省值（-6.0/6.0/8/false），示例：
  //   const float* minPtr = nullptr;
  //   const float* maxPtr = nullptr;
  //   const int64_t* numBitsPtr = nullptr;
  //   const bool* narrowRangePtr = nullptr;
  // 创建 aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnFakeQuantWithMinMaxArgs第一段接口
  ret = aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize(x, minPtr, maxPtr, numBitsPtr, narrowRangePtr, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFakeQuantWithMinMaxArgsGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnFakeQuantWithMinMaxArgs第二段接口
  ret = aclnnFakeQuantWithMinMaxArgs(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFakeQuantWithMinMaxArgs failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(x);
  aclDestroyTensor(out);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(xDeviceAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
