# aclnnSleep

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     ×    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     ×    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：让 NPU 设备休眠指定的时钟周期数。该算子通过 SIMT `clock()` 忙等待实现精确的延时控制，语义与 CUDA 的 `spin_kernel` / `torch.cuda._sleep` 一致。

- 计算公式：

  对于给定的时钟周期数 cycles，aclnnSleep 执行以下计算：

  1. 获取当前 clock 计数器值作为起始时间：

     $$
     start = clock()
     $$

  2. 忙等待直到经过的 cycle 数达到指定值：

     $$
     while(clock() - start < cycles): spin
     $$

  3. 实际休眠时间（秒）与 clock 频率相关：

     $$
     t_{sleep} = \frac{cycles}{f_{clock}}
     $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSleepGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSleep"接口执行计算。

> **说明**：算子在 op_def 层定义的 `cycles` 输入为 INT64 类型的 Tensor（`Input("cycles").ValueDepend(REQUIRED)`）。由于该输入声明了 `ValueDepend(REQUIRED)`（值依赖），aclnn 自动生成工具会将其转换为 `aclIntArray*` 直接传值（避免 Device 侧读取开销），因此 aclnn 接口签名的 `cycles` 参数类型为 `const aclIntArray*`。框架内部会自动将 `aclIntArray` 转换为 Tensor 供 Tiling 阶段的 `GetRequiredInputTensor(0)->GetData<int64_t>()` 读取。

```Cpp
aclnnStatus aclnnSleepGetWorkspaceSize(
  const aclIntArray* cycles,
  uint64_t*          workspaceSize,
  aclOpExecutor**    executor)
```

```Cpp
aclnnStatus aclnnSleep(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnSleepGetWorkspaceSize

### 参数说明

<table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>cycles（aclIntArray*）</td>
      <td>输入</td>
      <td>休眠的时钟周期数。op_def 层为 INT64 Tensor，因声明 ValueDepend(REQUIRED)，aclnn 接口层转换为 aclIntArray* 传值。</td>
      <td><ul><li>必须为正整数（cycles > 0）。</li><li>不支持空数组。</li><li>受 AICore 看门狗超时限制，cycles 最大值约为 1.782e12（A5 @1.65GHz，约 18 分钟），详见约束说明。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>[1]</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>当前实现返回0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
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

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

<table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 650px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入数据类型不在支持范围之内（非INT64）。</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="2">561002</td>
      <td>cycles为空数组，tiling阶段获取数据失败。</td>
    </tr>
    <tr>
      <td>cycles参数非正数（cycles <= 0）。</td>
    </tr>
  </tbody></table>

## aclnnSleep

### 参数说明

<table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 770px">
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
      <td>在Device侧申请的workspace内存地址。当前实现无需workspace，可传入nullptr。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSleepGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。PyTorch集成时通过 c10_npu::getCurrentNPUStream().stream(false) 获取，对标 CUDA getCurrentCUDAStream()。</td>
    </tr>
  </tbody>
  </table>

### 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：aclnnSleep默认确定性实现。
- 输入限制：cycles必须为正整数（cycles > 0），否则返回ACLNN_ERR_INNER_TILING_ERROR（561002）。
- cycles在 op_def 层为 INT64 Tensor（shape=(1,)，声明 ValueDepend(REQUIRED)），aclnn 接口层转换为 `aclIntArray*` 传入，数组包含 1 个元素即休眠周期数。框架内部自动转换为 Tensor 供 Tiling 阶段读取。
- 不支持空数组：cycles为空数组时，tiling阶段`GetData`返回空指针，返回`ACLNN_ERR_INNER_TILING_ERROR`（561002）。
- 输入不支持包含±inf或nan：cycles为INT64类型，本身不存在inf/nan。若上游通过浮点类型转换传入（如PyTorch的`.to(torch.int64)`或numpy的`.astype(np.int64)`），转换行为如下：
  - `+inf` → `INT64_MAX`（9223372036854775807，约 9.22e18）：cycles > 0 校验通过，但远超看门狗上限，运行时触发 AICore 超时，算子被强制终止。
  - `-inf` → `INT64_MIN`（-9223372036854775808）：cycles <= 0，tiling 阶段拒绝，返回 `ACLNN_ERR_INNER_TILING_ERROR`（561002）。
  - `nan` → `0`：cycles <= 0，tiling 阶段拒绝，返回 `ACLNN_ERR_INNER_TILING_ERROR`（561002）。
- 该算子无输出张量。
- 该算子使用忙等待机制，在休眠期间会占用NPU计算资源。
- 实际休眠精度受clock频率影响。
- **AICore 看门狗超时**：AICore 默认执行超时时间为 18 分钟。在 A5 芯片（主频 1.65GHz）下，cycles 的最大值约为 **1.782e12**（= 1080s × 1.65GHz）。超出此值可能触发看门狗导致算子被强制终止，请根据实际场景合理设置 cycles。如需更长的休眠时间，用户可通过修改 AICore 超时配置来调整此限制。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

<term>Ascend 950PR/Ascend 950DT</term>：

```Cpp

#include <iostream>
#include "acl/acl.h"
#include "aclnnop/aclnn_sleep.h"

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

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  int64_t cyclesValue = 1000000;
  LOG_PRINT("Testing aclnnSleep with cycles = %ld\n", cyclesValue);

  void* cyclesDeviceAddr = nullptr;
  auto size = sizeof(int64_t);
  ret = aclrtMalloc(&cyclesDeviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(cyclesDeviceAddr, size, &cyclesValue, size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  int64_t shape[] = {1};
  int64_t strides[] = {1};
  aclTensor* cycles = aclCreateTensor(shape, 1, ACL_INT64, strides, 0, ACL_FORMAT_ND, shape, 1, cyclesDeviceAddr);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  ret = aclnnSleepGetWorkspaceSize(cycles, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSleepGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnSleep(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSleep failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  LOG_PRINT("aclnnSleep test passed.\n");

  aclDestroyTensor(cycles);
  aclrtFree(cyclesDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
