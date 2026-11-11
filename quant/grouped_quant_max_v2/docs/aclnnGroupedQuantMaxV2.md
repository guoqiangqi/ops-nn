# aclnnGroupedQuantMaxV2

## 产品支持情况


| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √    |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> |    ×    |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×    |
| <term>Atlas 200I/500 A2 推理产品</term>                  |    ×    |
| <term>Atlas 推理系列产品</term>                          |    ×    |
| <term>Atlas 训练系列产品</term>                          |    ×    |

## 功能说明

- 接口功能：

输入 `x` 支持按 `groupListOptional` 分组（不传 `groupListOptional` 时整个 tensor 视为单组，即 Per-Tensor），对每组求 `|x|` 的最大值 `amax`，并输出量化结果 `y`。 `amax` 为必选输出。传入 `xScaleOptional`时为静态量化；不传时为动态量化。静态量化不输出 `yScaleOutOptional`（传 `nullptr`）；动态量化时输出 `yScaleOutOptional`（shape 为 `[numGroups]`，Per-Tensor 为 `[1]`）。

相较于 `aclnnGroupedQuantMax`，V2接口支持"scale系数可选、grouplist分组可选、动态量化输出 `yScale`"三项能力，`amax` 升级为必选输出，并新增属性 `dstTypeMax`。

本算子支持静态量化与动态量化两种模式、Per-Group Per-Tensor 与 Per-Tensor（Per-Group 退化为单组）两类实现，其组合关系如下：

| `xScaleOptional` | `groupListOptional` | 模式             | 输出                                              |
| :----------------: | :-----------------: |  ---------------- | ------------------------------------------------- |
| 不传（`nullptr`）  | 不传（`nullptr`）   | Dynamic Per-Tensor | `y` + `amax[1]`（必选） + `yScaleOutOptional[1]`（必选） |
| 传               | 不传（`nullptr`）   | Static Per-Tensor |  `y` + `amax[1]`（必选） + `yScaleOutOptional`（不输出，传 `nullptr`）           |
| 不传（`nullptr`）  | 传                  | Dynamic Per-Group Per-Tensor |  `y` + `amax[G]`（必选） + `yScaleOutOptional[G]`（必选）           |
| 传               | 传                  | Static Per-Group Per-Tensor |  `y` + `amax[G]`（必选） + `yScaleOutOptional`（不输出，传 `nullptr`）           |

- 计算公式：

  `groupListOptional` 沿 dim-0 将 `x` 切分为 `numGroups`（记 `G`）组，`groupList[g]` 为前 `g+1` 组在 dim-0 上的累计结束位置（cumsum 语义）。对每个 group（`g = 0, 1, …, G-1`）：

  $$
  x_g = x\left[\,groupList[g-1] : groupList[g],\ \ldots\,\right] \qquad(\ g = 0\ \text{时下界为}\ 0\ )
  $$

  $$
  a_g = \max\left(|x_g|\right)
  $$

  **静态量化**（传入 `xScaleOptional`，`xScale[g] = 1/s` 为常规系数 `s` 的倒数）：
  $$
  q_g = xScale[g], \qquad y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$
  
  **动态量化**（不传 `xScaleOptional`，`dstTypeMax` 为目标类型最大有限值）：
  
  $$
  q_g = \begin{cases}
  \dfrac{dstTypeMax}{a_g}, & a_g > 0 \\[4pt]
  0, & a_g = 0
  \end{cases}, \qquad
  y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$
  
  **输出**：

  $$
  amax[g] = a_g \quad(\text{必选输出}), \qquad
  y = \mathrm{Concat}\left(y_0,\ y_1,\ \ldots,\ y_{G-1}\right), \qquad
  yScale[g] = \dfrac{1}{q_g} \quad(\text{仅动态量化输出})
  $$

  其中，`yScaleOutOptional` 为动态量化下 `y` 的量化系数（`yScale[g] = 1/q_g`，即 `amax[g] / dstTypeMax`；`a_g = 0` 时 `q_g = 0`，对应取 `yScale[g] = 0`），满足 `x ≈ y × yScale`；静态量化不输出 `yScaleOutOptional`（传 `nullptr`）。


## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnGroupedQuantMaxV2GetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnGroupedQuantMaxV2"接口执行计算。

```cpp
aclnnStatus aclnnGroupedQuantMaxV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *xScaleOptional,
  const aclTensor *groupListOptional,
  const char      *roundMode,
  int64_t          dstType,
  float            dstTypeMax,
  const aclTensor *yOut,
  const aclTensor *amaxOut,
  const aclTensor *yScaleOutOptional,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGroupedQuantMaxV2(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnGroupedQuantMaxV2GetWorkspaceSize

- **参数说明**

  | 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | x（aclTensor\*） | 输入 | 表示待量化张量，对应公式中的 `x`。 | 支持空Tensor。 | FLOAT32、FLOAT16、BFLOAT16 | ND | 2-8 | √ |
  | xScaleOptional（aclTensor\*） | 可选输入 | 表示量化缩放因子 `s` 的倒数。 | `nullptr` ：表示 动态量化，量化系数按本组 `amax` 现算。<br>非`nullptr`：表示静态量化。<br>不支持空Tensor。 | FLOAT32 | ND | 1 | √ |
  | groupListOptional（aclTensor\*） | 可选输入 | 表示输入x在0轴上每个group的偏移（cumsum模式），对应公式中group_list。 | 表示量化分组的累计结束位置。要求每个值在 `[0, x.shape[0]]` 范围内、非递减（允许相等，即空 group），且最后一个数必须与x的0轴大小相等；PyTorch 接口（`cann_ops_nn.quant_max`）对该约束做校验并抛出异常，aclnn C 接口要求调用方自行保证。<br> `nullptr`： 表示 Per-Tensor（整个 tensor 视为单组）。<br>非`nullptr`: 表示Per-Group。<br>shape为[num_groups]，num_groups取值范围为1-384。<br>不支持空Tensor。 | INT64 | ND | 1 | √ |
  | roundMode（const char\*） | 输入 | 表示量化结果转换到目标类型时使用的舍入模式（必选属性）。 | `dstType=34` 支持 `"round"`、`"hybrid"`；`dstType=35/36` 仅支持 `"rint"`。 | - | - | - | - |
  | dstType（int64_t） | 输入 | 表示 `yOut` 的目标数据类型（必选属性）。 | 支持取值 `34` = HIFLOAT8、`35` = FLOAT8_E5M2、`36` = FLOAT8_E4M3FN。 | - | - | - | - |
  | dstTypeMax（float） | 输入 | 表示目标类型的最大有限值。 | 默认值 `15.0`，取值范围 `0 ~ 32768`。仅 Dynamic 模式生效（Static 模式下不参与系数计算）。 | - | - | - | - |
  | yOut（aclTensor\*） | 输出 | 表示量化结果，对应公式中的 `y`。 | shape 与 `x` 完全一致；dtype 由 `dstType` 决定。 | HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN | ND（与 `x` 相同） | 2-8 | √ |
  | amaxOut（aclTensor\*） | 输出 | 表示量化前分组的 `x` 绝对值最大值。 | 必选输出。shape 必须为 `[numGroups]`（Per-Tensor 为 `[1]`）。数据类型必须与 `x` 一致。 | FLOAT32、FLOAT16、BFLOAT16 | ND | 1 | √ |
  | yScaleOutOptional（aclTensor\*） | 可选输出 | 表示 `y` 的量化系数（`yScale = 1/q`，动态量化下为 `amax/dstTypeMax`）。 | 仅动态量化（不传 `xScaleOptional`）时输出，shape 必须为 `[numGroups]`（Per-Tensor 为 `[1]`）；静态量化传 `nullptr`。 | FLOAT32 | ND | 1 | √ |
  | workspaceSize（uint64_t\*） | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - | - |
  | executor（aclOpExecutor\*\*） | 输出 | 返回op执行器，包含了算子计算流程。 | - | - | - | - | - |
  
  



- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  | 返回值 | 错误码 | 描述 |
  | --- | --- | --- |
  | ACLNN_ERR_PARAM_NULLPTR | 161001 | `x`、`yOut`、`amaxOut`、`roundMode` 存在空指针。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `x` 或 `amaxOut` 的数据类型不在支持的范围之内。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `xScaleOptional` 的数据类型非 FLOAT32、`groupListOptional` 的数据类型非 INT64。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `amaxOut` 为 `nullptr`，或 `amaxOut` 的 shape 不为 `[numGroups]`（Per-Tensor 为 `[1]`）。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `amaxOut` 的数据类型与 `x` 不一致。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `yScaleOutOptional` 的数据类型非 FLOAT32。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | 不传 `xScaleOptional`（Dynamic）但 `yScaleOutOptional` 为 `nullptr`，或 `yScaleOutOptional` 的 shape 不为 `[numGroups]`（Per-Tensor 为 `[1]`）。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `dstType` 不在 `{34, 35, 36}`，或 `roundMode` 与 `dstType` 不匹配。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `dstTypeMax` 超出 `0 ~ 32768`。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `x` 的维度数不在 2~8，或 `yOut` 的 shape 与 `x` 不一致。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | `groupListOptional` 的维度数不为 1，或 `numGroups` 不在 `1 ~ 384`。 |
  | ACLNN_ERR_PARAM_INVALID | - | `groupListOptional` 的值不在 `[0, x.shape[0]]` 内、非递减，或末值不等于 x 的 0 轴大小（PyTorch 接口校验抛出；C 接口由调用方保证）。 |
  | ACLNN_ERR_PARAM_INVALID | 161002 | 同时传入 `xScaleOptional` 与 `groupListOptional` 时两者 `numGroups` 不一致。 |


## aclnnGroupedQuantMaxV2

- **参数说明**

  | 参数名 | 输入/输出 | 描述 |
  | --- | --- | --- |
  | workspace | 输入 | 在Device侧申请的workspace内存地址。 |
  | workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口aclnnGroupedQuantMaxV2GetWorkspaceSize获取。 |
  | executor | 输入 | op执行器，包含了算子计算流程。 |
  | stream | 输入 | 指定执行任务的AscendCL Stream流。 |

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - <term>Ascend 950PR/Ascend 950DT</term>：aclnnGroupedQuantMaxV2默认为确定性实现。


## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

- <term>Ascend 950PR/Ascend 950DT</term>：

  ```cpp
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_grouped_quant_max_v2.h"
  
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
      // 固定写法，acl初始化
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
      // 1.(固定写法)device/stream初始化, 参考acl API手册
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
      // 2.构造输入与输出，需要根据API的接口自定义构造
      // 例：Dynamic Per-Group Per-Tensor，x shape [T, H] = [8, 4]，G = 2
      std::vector<int64_t> xShape = {8, 4};
      std::vector<int64_t> groupListShape = {2};
      std::vector<int64_t> yShape = {8, 4};
      std::vector<int64_t> amaxShape = {2};
      std::vector<int64_t> yScaleShape = {2};
      void* xDeviceAddr = nullptr;
      void* groupListDeviceAddr = nullptr;
      void* yDeviceAddr = nullptr;
      void* amaxDeviceAddr = nullptr;
      void* yScaleDeviceAddr = nullptr;
      aclTensor* x = nullptr;
      aclTensor* xScale = nullptr;   // 动态量化：不传（nullptr）
      aclTensor* groupList = nullptr;
      aclTensor* y = nullptr;
      aclTensor* amax = nullptr;            // 必选输出
      aclTensor* yScale = nullptr;          // 仅动态量化输出，静态量化传 nullptr
      std::vector<float> xHostData = {1, 2, 3, 4, -1, -2, -3, -4, 5, 6, 7, 8, -5, -6, -7, -8, 2, 4, 6, 8, 1, 3, 5, 7, 9, 8, 7, 6, 5, 4, 3, 2};
      std::vector<int64_t> groupListHostData = {4, 8};  // cumsum：前4行一组、后4行一组
      std::vector<float> yHostData(GetShapeSize(yShape), 0);
      std::vector<float> amaxHostData(GetShapeSize(amaxShape), 0);
      std::vector<float> yScaleHostData(GetShapeSize(yScaleShape), 0);
      // 创建x aclTensor（模拟BF16，此处按效果以FLOAT演示）
      ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建groupList aclTensor
      ret = CreateAclTensor(groupListHostData, groupListShape, &groupListDeviceAddr, aclDataType::ACL_INT64, &groupList);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建y aclTensor
      ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建amax aclTensor
      ret = CreateAclTensor(amaxHostData, amaxShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT, &amax);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // 创建yScaleOutOptional aclTensor（动态量化：输出本组量化系数）
      ret = CreateAclTensor(yScaleHostData, yScaleShape, &yScaleDeviceAddr, aclDataType::ACL_FLOAT, &yScale);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
  
      // 3.调用CANN算子库API
      uint64_t workspaceSize = 0;
      aclOpExecutor* executor;
      const char* roundMode = "round";
      int64_t dstType = 34;             // HIFLOAT8
      float dstTypeMax = 15.0f;
      // 调用aclnnGroupedQuantMaxV2第一段接口
      ret = aclnnGroupedQuantMaxV2GetWorkspaceSize(x, xScale, groupList, roundMode, dstType,
                                                   dstTypeMax, y, amax, yScale, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedQuantMaxV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
      // 根据第一段接口计算出的workspaceSize申请device内存
      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
      }
      // 调用aclnnGroupedQuantMaxV2第二段接口
      ret = aclnnGroupedQuantMaxV2(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedQuantMaxV2 failed. ERROR: %d\n", ret); return ret);
  
      // 4.(固定写法)同步等待任务执行结束
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  
      // 5.获取输出的值，将device侧内存上的结果拷贝至host侧
      auto ySize = GetShapeSize(yShape);
      std::vector<float> yResult(ySize, 0);
      ret = aclrtMemcpy(yResult.data(), yResult.size() * sizeof(yResult[0]), yDeviceAddr, ySize * sizeof(float),
                        ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
      for (int64_t i = 0; i < ySize; i++) {
          LOG_PRINT("y[%ld] is: %f\n", i, yResult[i]);
      }
  
      // 6.释放aclTensor
      aclDestroyTensor(x);
      aclDestroyTensor(groupList);
      aclDestroyTensor(y);
      aclDestroyTensor(amax);
      aclDestroyTensor(yScale);
  
      // 7.释放device资源
      aclrtFree(xDeviceAddr);
      aclrtFree(groupListDeviceAddr);
      aclrtFree(yDeviceAddr);
      aclrtFree(amaxDeviceAddr);
      aclrtFree(yScaleDeviceAddr);
      if (workspaceSize > 0) {
          aclrtFree(workspaceAddr);
      }
      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
      return 0;
  }
  ```

## 实现说明（不对外，代码上库评审需要，md上gitee前删除）

> <font color="#FF0000">**（暂时只对内，md文件上传gitee前需删除！！）**</font>

### 计算图一

场景：Per-Group / Per-Tensor，通用的分组量化计算主通路（内部按静态/动态模板与 Per-Tensor fast path 展开）。

```mermaid
graph LR
    A[(x)]
    B[(xScaleOptional)]
    C[(groupListOptional)]
    K([loop::GroupedQuantMaxV2])
    Y[(yOut)]
    Z[(amaxOut)]
    S[(yScaleOutOptional)]
    A --> K
    B -.-> K
    C -.-> K
    K --> Y
    K -.-> Z
    K -.-> S
```

## 附录（不对外，代码上库评审需要，md上gitee前删除）

> <font color="#FF0000">**（暂时只对内，md文件上传gitee前需删除！！）**</font>

### 1. 归属领域

ops-nn，quant类

### 2. Pytorch AtenIR

```
- func: quant_max(Tensor x, Tensor? x_scale=None, Tensor? group_list=None, *, str round_mode, int dst_type, float dst_type_max=15.0) -> (Tensor y, Tensor? y_scale, Tensor amax)

参考：
aclnnStatus aclnnGroupedQuantMaxV2GetWorkspaceSize(const aclTensor *x, const aclTensor *xScaleOptional, const aclTensor *groupListOptional, const char *roundMode, int64_t dstType, float dstTypeMax, const aclTensor *yOut, const aclTensor *amaxOut, const aclTensor *yScaleOutOptional, uint64_t *workspaceSize, aclOpExecutor **executor)
```

### 3. AtenIR参数描述

| 类型 | 名称 | 描述 | GPU支持的数据类型 | CPU支持的数据类型 |
| ---- | ---- | ---- | ----------------- | ----------------- |
| 输入 | x | 待量化输入张量 | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 输入 | x_scale | 量化系数的倒数（可选） | FLOAT | FLOAT |
| 输入 | group_list | 分组累计结束位置（可选） | INT64 | INT64 |
| 属性 | round_mode | 舍入模式 | STRING | STRING |
| 属性 | dst_type | 目标量化类型 | INT64 | INT64 |
| 属性 | dst_type_max | 目标类型最大有限值 | FLOAT | FLOAT |
| 输出 | y | 量化结果 | HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN | - |
| 输出 | amax | 逐组最大值（必选） | FLOAT、FLOAT16、BFLOAT16 | - |
| 输出 | y_scale | 本组量化系数（可选） | FLOAT | - |

### 4. HostAPI接口约束

| **功能维度** | **已支持** | **应支持但未支持** |
| ------------ | ---------- | ------------------ |
| 数据类型 | FLOAT、FLOAT16、BFLOAT16（x）；FLOAT32（xScale、yScale）；INT64（groupList）；HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN（y） | NA |
| 数据格式 | ND | NA |
| 空Tensor | x 支持空Tensor；xScaleOptional、groupListOptional 不支持空Tensor | NA |
| 非连续Tensor | 支持输入非连续、支持输出非连续 | NA |

### 5. HostAPI异常处理

以下场景会出现参数校验异常：

1. 传入的 x、yOut、roundMode 是空指针时。
2. x 或 amaxOut 的数据类型和数据格式不在支持的范围之内。
3. xScaleOptional 的数据类型非 FLOAT32、groupListOptional 的数据类型非 INT64。
4. amaxOut 为 nullptr，或 amaxOut 的 shape 不为 [numGroups]（Per-Tensor 为 [1]），或 amaxOut 的数据类型与 x 不一致。
5. dstType 不在 {34, 35, 36}，或 roundMode 与 dstType 不匹配。
6. dstTypeMax 超出 0 ~ 32768。
7. x 的维度数不在 2~8，或 yOut 的 shape 与 x 不一致。
8. groupListOptional 的维度数不为 1，或 numGroups 不在 1 ~ 384，或 groupListOptional 的值不在 [0, x.shape[0]] 内、非递减、末值不等于 x 的 0 轴大小。
9. 同时传入 xScaleOptional 与 groupListOptional 时两者 numGroups 不一致。
10. 不传 xScaleOptional（Dynamic）但 yScaleOutOptional 为 nullptr，或 yScaleOutOptional 的 shape 不为 [numGroups]（Per-Tensor 为 [1]）。
11. yScaleOutOptional 的数据类型非 FLOAT32。

### 6. 兼容性说明

1. 功能兼容性：兼容 Pytorch 框架定义；功能上完全收编 `aclnnGroupedQuantMax`（V1）；
2. 平台兼容性：支持 Ascend 950PR/Ascend 950DT，功能无差异；
3. 接口兼容性：新增接口（因新增 dstTypeMax 属性，无法与 `aclnnGroupedQuantMax` 兼容，新增 V2）；
4. 行为兼容性：新增接口；
5. 性能兼容性：新增接口；
6. 资源兼容性：新增接口；
7. 错误处理兼容性：新增接口。
