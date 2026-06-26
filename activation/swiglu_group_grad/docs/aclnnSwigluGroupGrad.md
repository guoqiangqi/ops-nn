# aclnnSwigluGroupGrad

[📄 查看源码](https://gitcode.com/cann/ops-math/tree/master/custom/swiglu_group_grad)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                     |     √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>    |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>    |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                               |    ×     |
| <term>Atlas 训练系列产品</term>                               |    ×     |

## 功能说明

- 接口功能：完成 SwiGLU（Swish-Gated Linear Unit）激活函数的反向梯度计算，专用于 MoE FFN 层的反向传播。
- 计算公式：

  $$
  \tilde{g} = \min(c, g), \quad \tilde{u} = \text{clip}(u, -c, c)
  $$

  $$
  s = \sigma(\tilde{g}), \quad f = \tilde{g} \cdot s, \quad \text{silu}'(\tilde{g}) = s + f - f \cdot s
  $$

  $$
  dg = \text{gradY} \cdot \text{silu}'(\tilde{g}) \cdot \tilde{u} \cdot w_t \cdot m_g \cdot m_r
  $$

  $$
  du = \text{gradY} \cdot f \cdot w_t \cdot m_u \cdot m_r
  $$

  $$
  \text{gradX} = [dg, du], \quad \text{gradWeight} = \sum(\text{gradY} \cdot y_{\text{origin}})
  $$

## 函数原型

- 每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSwigluGroupGradGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSwigluGroupGrad"接口执行计算。

  ```Cpp
  aclnnStatus aclnnSwigluGroupGradGetWorkspaceSize(
    const aclTensor* gradY,
    const aclTensor* x,
    const aclTensor* weightOptional,
    const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional,
    const aclScalar* clampLimitOptional,
    const aclTensor* gradXOut,
    const aclTensor* gradWeightOutOptional,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
  ```

  ```Cpp
  aclnnStatus aclnnSwigluGroupGrad(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream)
  ```

## aclnnSwigluGroupGradGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1496px"><colgroup>
  <col style="width: 149px">
  <col style="width: 120px">
  <col style="width: 205px">
  <col style="width: 305px">
  <col style="width: 317px">
  <col style="width: 121px">
  <col style="width: 134px">
  <col style="width: 145px">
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
      <td>gradY</td>
      <td>输入</td>
      <td>上游梯度。</td>
      <td>数据类型与x、gradXOut一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2维 (T, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>前向输入，包含gate和up分支。</td>
      <td>数据类型与gradY一致。最后一维必须为偶数。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2维 (T, 2H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightOptional</td>
      <td>输入</td>
      <td>MoE top-k路由权重（可选）。</td>
      <td>支持空指针。缺省视作全1。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2维 (T, 1)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOriginOptional</td>
      <td>输入</td>
      <td>前向输出y（可选）。</td>
      <td>支持空指针。weightOptional非空时建议同时提供。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2维 (T, H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndexOptional</td>
      <td>输入</td>
      <td>各分组token数量索引（可选）。</td>
      <td>支持空指针。缺省视作全部行有效。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1维 (G,)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>clampLimitOptional</td>
      <td>输入</td>
      <td>截断门限标量（可选）。</td>
      <td>支持空指针。0表示不clamp。</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradXOut</td>
      <td>输出</td>
      <td>输入梯度。</td>
      <td>shape与x一致，dtype与gradY一致。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2维 (T, 2H)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gradWeightOutOptional</td>
      <td>输出</td>
      <td>权重梯度（可选）。</td>
      <td>weightOptional非空时此参数必传非空指针。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2维 (T, 1)</td>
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
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1154px"><colgroup>
  <col style="width: 257px">
  <col style="width: 125px">
  <col style="width: 772px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的gradY、x或gradXOut是空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>gradY、x或gradXOut的数据类型不在支持范围内。</td>
    </tr>
    <tr>
      <td>gradY和x的dtype不一致。</td>
    </tr>
    <tr>
      <td>x的shape[1]不等于2*gradY的shape[1]。</td>
    </tr>
    <tr>
      <td>gradXOut的shape与x不一致。</td>
    </tr>
    <tr>
      <td>gradY维度不等于2。</td>
    </tr>
  </tbody>
  </table>

## aclnnSwigluGroupGrad

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1045px"><colgroup>
  <col style="width: 148px">
  <col style="width: 125px">
  <col style="width: 772px">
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
      <td>在Device侧申请的workspace大小，由第一段接口获取。</td>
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

  aclnnStatus：返回状态码。

## 约束说明

- 确定性计算：groupIndex 提供时前 trunc 行确定性，后续行不保证；未提供 groupIndex 时所有行确定性。
- gradY、x、yOrigin、gradX 四者 dtype 必须一致。
- weight 和 gradWeight 固定为 FP32。
- x 的最后一维必须为偶数。
- clampLimit = 0 时等价于不 clamp。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_grad.h"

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

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  int64_t T = 4, H = 8;
  std::vector<int64_t> gradYShape = {T, H};
  std::vector<int64_t> xShape = {T, 2 * H};
  std::vector<int64_t> gradXShape = {T, 2 * H};
  void* gradYDeviceAddr = nullptr;
  void* xDeviceAddr = nullptr;
  void* gradXDeviceAddr = nullptr;
  aclTensor* gradY = nullptr;
  aclTensor* x = nullptr;
  aclTensor* gradXOut = nullptr;
  std::vector<float> gradYHostData(T * H, 1.0f);
  std::vector<float> xHostData(T * 2 * H, 1.0f);
  std::vector<float> gradXHostData(T * 2 * H, 0.0f);

  ret = CreateAclTensor(gradYHostData, gradYShape, &gradYDeviceAddr, aclDataType::ACL_FLOAT, &gradY);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gradXHostData, gradXShape, &gradXDeviceAddr, aclDataType::ACL_FLOAT, &gradXOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  ret = aclnnSwigluGroupGradGetWorkspaceSize(gradY, x, nullptr, nullptr, nullptr, nullptr,
                                              gradXOut, nullptr, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnSwigluGroupGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluGroupGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  auto size = GetShapeSize(gradXShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), gradXDeviceAddr,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  aclDestroyTensor(gradY);
  aclDestroyTensor(x);
  aclDestroyTensor(gradXOut);
  aclrtFree(gradYDeviceAddr);
  aclrtFree(xDeviceAddr);
  aclrtFree(gradXDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
