# aclnnAddLayerNorm

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>昇腾910_95 AI处理器</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品 </term>    |     √    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas 200/300/500 推理产品</term>       |     ×    |

## 功能说明
- **算子功能**：实现AddLayerNorm功能。
- **计算公式**：

  $$
  x = x1 + x2 + biasOptional
  $$

  $$
  rstd = {{1}\over\sqrt {Var(x)+eps}}
  $$

  $$
  y = (x-\bar{x}) * rstd * \gamma + \beta
  $$

## 函数原型

每个算子分为[两段式接口](common/两段式接口.md)，必须先调用`aclnnAddLayerNormGetWorkspaceSize`接口获取入参并根据计算流程所需workspace大小，再调用`aclnnAddLayerNorm`接口执行计算。

*  `aclnnStatus aclnnAddLayerNormGetWorkspaceSize(const aclTensor *x1, const aclTensor *x2, const aclTensor *gamma, const aclTensor *beta, const aclTensor *biasOptional, double epsilon, bool additionalOutput, const aclTensor *yOut, const aclTensor *meanOut, const aclTensor *rstdOut, const aclTensor *xOut, uint64_t *workspaceSize, aclOpExecutor **executor)`
*  `aclnnStatus aclnnAddLayerNorm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnAddLayerNormGetWorkspaceSize

- **参数说明：**

  * x1（aclTensor \*，计算输入）：表示AddLayerNorm中加法计算的输入，公式中的`x1`，将会在算子内做（x1 + x2 + biasOptional）的计算并对计算结果做层归一化；是Device侧的aclTensor，shape支持1-8维度，不支持输入的某一维的值为0，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * x2（aclTensor \*，计算输入）：表示AddLayerNorm中加法计算的输入，公式中的`x2`，将会在算子内做（x1 + x2 + biasOptional）的计算并对计算结果做层归一化；是Device侧的aclTensor，shape需要与`x1`一致，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * beta（aclTensor \*，计算输入）：对应LayerNorm计算公式中的$\beta$，表示层归一化中的`beta`参数；是Device侧的aclTensor，shape支持1-8维度，与`x1`需要norm的维度的维度值相同，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * gamma（aclTensor \*，计算输入）：对应LayerNorm计算公式中的$\gamma$，表示层归一化中的`gamma`参数；是Device侧的aclTensor，shape支持1-8维度，与`x1`需要norm的维度的维度值相同，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * biasOptional（aclTensor \*，计算输入）：可选输入参数，表示AddLayerNorm中加法计算的输入，公式中的`biasOptional`，将会在算子内做（x1 + x2 + biasOptional）的计算并对计算结果做层归一化；shape可以和`gamma`/`beta`或是和`x1`/`x2`一致，是Device侧的aclTensor，shape支持1-8维度，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * epsilon（double，计算输入）：公式中的输入`eps`，添加到分母中的值，以确保数值稳定；host侧的aclScalar，数据类型为double，仅支持取值1e-5。
  * additionalOutput（bool，计算输入）：表示是否开启x=x1+x2+biasOptional的输出，host侧的aclScalar，数据类型为bool。
  * meanOut（aclTensor \*，计算输出）：输出LayerNorm算过程中（x1 + x2 + biasOptional）的结果的均值，公式中的$\bar{x}$，Device侧的aclTensor，数据类型为FLOAT32，shape需要与`x1`满足[broadcast关系](common/broadcast关系.md)（前几维的维度和`x1`前几维的维度相同，后面的维度为1，总维度与`x1`维度相同，前几维指`x1`的维度减去gamma的维度，表示不需要norm的维度），[数据格式](common/数据格式.md)支持ND。计算逻辑：mean = np.mean(x1 + x2 + biasOptional)。
    * <term>Atlas 推理系列产品</term>：该输出在本产品无效。
  * rstdOut（aclTensor \*，计算输出）：输出LayerNorm算过程中`rstd`的结果，Device侧的aclTensor，数据类型为FLOAT32，shape需要与`x1`满足[broadcast关系](common/broadcast关系.md)（前几维的维度和`x1`前几维的维度相同，后面的维度为1，总维度与`x1`维度相同），[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：该输出在本产品无效。
  * yOut（aclTensor \*，计算输出）：表示LayerNorm的结果输出`y`，Device侧的aclTensor，shape需要与输入`x1`一致，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * xOut（aclTensor \*，计算输出）：表示LayerNorm的结果输出`x`，Device侧的aclTensor，shape需要与输入`x1`一致，[数据格式](common/数据格式.md)支持ND。
    * <term>Atlas 推理系列产品</term>：数据类型支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>昇腾910_95 AI处理器</term>：数据类型支持FLOAT32、FLOAT16、BFLOAT16。
  * workspaceSize（uint64_t \*，出参）：返回需要在Device侧申请的workspace大小。
  * executor（aclOpExecutor \*\*，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，出现以下场景时报错：
  返回161001（ACLNN_ERR_PARAM_NULLPTR）：如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。
  返回161002（ACLNN_ERR_PARAM_INVALID）：输入和输出的数据类型不在支持的范围之内。
  返回561002（ACLNN_ERR_INNER_TILING_ERROR）：算子tiling过程中触发主动拦截，包括如下情况：
    1. tiling阶段（x1、x2、gamma、beta、yOut、meanOut、rstdOut、xOut）的shape获取失败。
    2. （x1、gamma）的shape维数大于8或小于0。
    3. （x1、x2、yOut、meanOut、rstdOut、xOut）的维数不一致。
    4. x1的维数小于gamma。
    5. （x1、gamma、meanOut）的任意一个维度等于0。
    6. （x1、x2、yOut、xOut）的shape不是完全相同的shape。
    7. （gamma、beta）的shape不是完全相同的shape。
    8. （meanOut、rstdOut）的shape不是完全相同的shape。
    9. gamma的维度和x的需要作norm的维度不相同，或者是meanOut的维度和x的不需要norm的维度不相同，或是meanOut的需要norm的维度不为1。
  ```

## aclnnAddLayerNorm
- **参数说明：**
  * workspace（void \*，入参）：在Device侧申请的workspace内存返回需要在Device侧。
  * workspaceSize（uint64_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnAddLayerNormGetWorkspaceSize获取。
  * executor（aclOpExecutor \*，入参）：op执行器，包含了算子计算流程。
  * stream（aclrtStream，入参）：指定执行任务的Stream。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

## 约束说明
- **功能维度**
  * 数据类型支持
    * <term>Atlas 推理系列产品</term>：x1、x2、beta、gamma、biasOptional支持FLOAT32、FLOAT16。
    * <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：x1、x2、beta、gamma、biasOptional支持FLOAT32、FLOAT16、BFLOAT16。
    * rstdOut、meanOut支持：FLOAT32。
  * 数据格式支持：ND。
  * <term>Atlas 推理系列产品</term>：x1、x2、beta、gamma、biasOptional五个输入的尾轴长度必须大于等于32 Bytes。
- **未支持类型说明**
  * DOUBLE：不支持DOUBLE。
  * 是否支持空tensor：不支持空进空出。
  * 是否支持非连续tensor：输入输出不支持非连续。
- **边界值场景说明**
  * 当输入是inf时，输出为inf。
  * 当输入是nan时，输出为nan。
- **各产品支持数据类型说明**
  - <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：
    | x1数据类型 | x2数据类型 | gamma数据类型 | beta数据类型 | biasOptional数据类型 | yOut数据类型 | meanOut数据类型 | rstdOut数据类型 | xOut数据类型 |
    | -------- | -------- | ------------- | ------------- | ----------- | --------- | --------- | --------- | :-------- |
    | FLOAT32  | FLOAT16  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  |
    | FLOAT32  | BFLOAT16 | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  |
    | FLOAT16  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  |
    | BFLOAT16 | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  |
    | FLOAT16  | FLOAT16  | FLOAT32  | FLOAT32  | FLOAT16  | FLOAT16  | FLOAT32  | FLOAT32  | FLOAT16  |
    | BFLOAT16 | BFLOAT16 | FLOAT32  | FLOAT32  | BFLOAT16 | BFLOAT16 | FLOAT32  | FLOAT32  | BFLOAT16 |
    | FLOAT16  | FLOAT16  | FLOAT16  | FLOAT16  | FLOAT16  | FLOAT16  | FLOAT32  | FLOAT32  | FLOAT16  |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT32  | FLOAT32  | BFLOAT16 |
    | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  | FLOAT32  |
  - <term>Atlas 推理系列产品</term>：
    | x1数据类型 | x2数据类型 | gamma数据类型 | beta数据类型 | biasOptional数据类型 | yOut数据类型 | meanOut数据类型 | rstdOut数据类型 | xOut数据类型 |
    | -------- | -------- | ------------- | ------------- | ----------- | --------- | --------- | --------- | :-------- |
    | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT32 | FLOAT32 | FLOAT16 |

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](common/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_layer_norm.h"

#define CHECK_RET(cond, return_expr)\
do {                                \
  if (!(cond)) {                    \
    return_expr;                    \
  }                                 \
} while (0)

#define LOG_PRINT(message, ...)   \
    do {                          \
  printf(message, ##__VA_ARGS__); \
} while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream) {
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
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor) {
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
  // check根据自己的需要处理
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造，本示例中将各调用一次不带biasOptional可选输入的和带biasOptional输入的用例
  float eps = 1e-6;
  bool additionalOutput = true;

  std::vector<int64_t> x1Shape = {1, 2, 8};
  std::vector<int64_t> x2Shape = {1, 2, 8};
  std::vector<int64_t> gammaShape = {8};
  std::vector<int64_t> betaShape = {8};
  std::vector<int64_t> biasOptionalShape = {8};

  std::vector<int64_t> outputYShape = {1, 2, 8};
  std::vector<int64_t> outputMeanShape = {1, 2, 1};
  std::vector<int64_t> outputRstdShape = {1, 2, 1};
  std::vector<int64_t> outputXShape = {1, 2, 8};

  void *x1DeviceAddr = nullptr;
  void *x2DeviceAddr = nullptr;
  void *betaDeviceAddr = nullptr;
  void *gammaDeviceAddr = nullptr;
  void *biasOptionalDeviceAddr = nullptr;

  // 用于不带biasOptional的输出 Device 地址
  void *outputYDeviceAddr = nullptr;
  void *outputMeanDeviceAddr = nullptr;
  void *outputRstdDeviceAddr = nullptr;
  void *outputXDeviceAddr = nullptr;

  // 用于带biasOptional的输出 Device 地址
  void *outputYDeviceAddrbiasOptional = nullptr;
  void *outputMeanDeviceAddrbiasOptional = nullptr;
  void *outputRstdDeviceAddrbiasOptional = nullptr;
  void *outputXDeviceAddrbiasOptional = nullptr;

  aclTensor *x1 = nullptr;
  aclTensor *x2 = nullptr;
  aclTensor *beta = nullptr;
  aclTensor *gamma = nullptr;
  aclTensor *biasOptional = nullptr;

  // 用于不带biasOptional的aclTensor
  aclTensor *outputY = nullptr;
  aclTensor *outputMean = nullptr;
  aclTensor *outputRstd = nullptr;
  aclTensor *outputX = nullptr;

  // 用于带biasOptional的aclTensor
  aclTensor *outputYbiasOptional = nullptr;
  aclTensor *outputMeanbiasOptional = nullptr;
  aclTensor *outputRstdbiasOptional = nullptr;
  aclTensor *outputXbiasOptional = nullptr;

  std::vector<float> x1HostData = {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<float> x2HostData = {4, 4, 4, 4, 4, 4, 4, 4, -3, -3, -3, -3, -3, -3, -3, -3};
  std::vector<float> gammaHostData = {2, 2, 2, 2, 2, 2, 2, 2};
  std::vector<float> betaHostData = {0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
  std::vector<float> biasOptionalHostData = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};

  // 用于不带biasOptional的HostData
  std::vector<float> outputYHostData(1 * 2 * 8);
  std::vector<float> outputMeanHostData(2);
  std::vector<float> outputRstdHostData(2);
  std::vector<float> outputXHostData(1 * 2 * 8);

  // 用于带biasOptional的HostData
  std::vector<float> outputYHostDatabiasOptional(1 * 2 * 8);
  std::vector<float> outputMeanHostDatabiasOptional(2);
  std::vector<float> outputRstdHostDatabiasOptional(2);
  std::vector<float> outputXHostDatabiasOptional(1 * 2 * 8);

  // 创建self aclTensor
  ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT, &x1);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT, &x2);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(betaHostData,  betaShape, & betaDeviceAddr, aclDataType::ACL_FLOAT, &beta);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(biasOptionalHostData, biasOptionalShape, &biasOptionalDeviceAddr, aclDataType::ACL_FLOAT, &biasOptional);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建不带 biasOptional 的 aclTensor
  ret = CreateAclTensor(outputYHostData, outputYShape, &outputYDeviceAddr, aclDataType::ACL_FLOAT, &outputY);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputMeanHostData, outputMeanShape, &outputMeanDeviceAddr, aclDataType::ACL_FLOAT, &outputMean);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputRstdHostData, outputRstdShape, &outputRstdDeviceAddr, aclDataType::ACL_FLOAT, &outputRstd);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputXHostData, outputXShape, &outputXDeviceAddr, aclDataType::ACL_FLOAT, &outputX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建带 biasOptional 的 aclTensor
  ret = CreateAclTensor(outputYHostDatabiasOptional, outputYShape, &outputYDeviceAddrbiasOptional, aclDataType::ACL_FLOAT, &outputYbiasOptional);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputMeanHostDatabiasOptional, outputMeanShape, &outputMeanDeviceAddrbiasOptional, aclDataType::ACL_FLOAT, &outputMeanbiasOptional);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputRstdHostDatabiasOptional, outputRstdShape, &outputRstdDeviceAddrbiasOptional, aclDataType::ACL_FLOAT, &outputRstdbiasOptional);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outputXHostDatabiasOptional, outputXShape, &outputXDeviceAddrbiasOptional, aclDataType::ACL_FLOAT, &outputXbiasOptional);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // aclnnAddLayerNorm接口调用示例，包含带biasOptional和不带biasOptional的各一次
  // 3. 调用CANN算子库API，需要修改为具体的Api名称

  // 3.1 不带biasOptional可选输入的示例
  // 调用aclnnAddLayerNorm第一段接口
  uint64_t workspaceSize = 0;
  aclOpExecutor *executor;
  LOG_PRINT("\nUse aclnnAddLayerNorm Non-biasOptional Port.");
  // biasOptional参数直接传入nullptr即可
  ret = aclnnAddLayerNormGetWorkspaceSize(x1, x2, gamma, beta, nullptr, eps, additionalOutput,
                                      outputY, outputMean, outputRstd, outputX,
                                      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void *workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  // 调用aclnnAddLayerNorm第二段接口
  ret = aclnnAddLayerNorm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNorm failed. ERROR: %d\n", ret); return ret);

  // 3.2 带biasOptional可选输入的示例
  // 调用aclnnAddLayerNorm第一段接口
  uint64_t workspaceSizebiasOptional = 0;
  aclOpExecutor *executorbiasOptional;
  LOG_PRINT("\nUse aclnnAddLayerNorm biasOptional Port.");
  // 正常传入biasOptional即可
  ret = aclnnAddLayerNormGetWorkspaceSize(x1, x2, gamma, beta, biasOptional, eps, additionalOutput,
                                      outputYbiasOptional, outputMeanbiasOptional, outputRstdbiasOptional, outputXbiasOptional,
                                      &workspaceSizebiasOptional, &executorbiasOptional);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void *workspaceAddrbiasOptional = nullptr;
  if (workspaceSizebiasOptional > 0) {
    ret = aclrtMalloc(&workspaceAddrbiasOptional, workspaceSizebiasOptional, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  // 调用aclnnAddLayerNorm第二段接口
  ret = aclnnAddLayerNorm(workspaceAddrbiasOptional, workspaceSizebiasOptional, executorbiasOptional, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNorm failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改

  // 5.1 考出不带biasOptional的输出
  auto outputYSize = GetShapeSize(outputYShape);
  std::vector<float> resultDataY(outputYSize, 0);
  ret = aclrtMemcpy(resultDataY.data(), resultDataY.size() * sizeof(resultDataY[0]), outputYDeviceAddr,
                    outputYSize * sizeof(resultDataY[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm non-biasOptional: y output");
  for (int64_t i = 0; i < outputYSize; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataY[i]);
  }

  auto outputMeanSize = GetShapeSize(outputMeanShape);
  std::vector<float> resultDataMean(outputMeanSize, 0);
  ret = aclrtMemcpy(resultDataMean.data(), resultDataMean.size() * sizeof(resultDataMean[0]), outputMeanDeviceAddr,
                    outputMeanSize * sizeof(resultDataMean[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm non-biasOptional: mean output");
  for (int64_t i = 0; i < outputMeanSize; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataMean[i]);
  }

  auto outputRstdSize = GetShapeSize(outputRstdShape);
  std::vector<float> resultDataRstd(outputRstdSize, 0);
  ret = aclrtMemcpy(resultDataRstd.data(), resultDataRstd.size() * sizeof(resultDataRstd[0]), outputRstdDeviceAddr,
                    outputRstdSize * sizeof(resultDataRstd[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm non-biasOptional: rstd output");
  for (int64_t i = 0; i < outputRstdSize; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataRstd[i]);
  }

  auto outputXSize = GetShapeSize(outputXShape);
  std::vector<float> resultDataX(outputXSize, 0);
  ret = aclrtMemcpy(resultDataX.data(), resultDataX.size() * sizeof(resultDataX[0]), outputXDeviceAddr,
                    outputXSize * sizeof(resultDataX[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm non-biasOptional: x output");
  for (int64_t i = 0; i < outputXSize; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataX[i]);
  }

  // 5.2 考出带biasOptional的输出
  auto outputYSizebiasOptional = GetShapeSize(outputYShape);
  std::vector<float> resultDataYbiasOptional(outputYSizebiasOptional, 0);
  ret = aclrtMemcpy(resultDataYbiasOptional.data(), resultDataYbiasOptional.size() * sizeof(resultDataYbiasOptional[0]), outputYDeviceAddrbiasOptional,
                    outputYSizebiasOptional * sizeof(resultDataYbiasOptional[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm biasOptional: y output");
  for (int64_t i = 0; i < outputYSizebiasOptional; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataYbiasOptional[i]);
  }

  auto outputMeanSizebiasOptional = GetShapeSize(outputMeanShape);
  std::vector<float> resultDataMeanbiasOptional(outputMeanSizebiasOptional, 0);
  ret = aclrtMemcpy(resultDataMeanbiasOptional.data(), resultDataMeanbiasOptional.size() * sizeof(resultDataMeanbiasOptional[0]), outputMeanDeviceAddrbiasOptional,
                    outputMeanSizebiasOptional * sizeof(resultDataMeanbiasOptional[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm biasOptional: mean output");
  for (int64_t i = 0; i < outputMeanSizebiasOptional; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataMeanbiasOptional[i]);
  }

  auto outputRstdSizebiasOptional = GetShapeSize(outputRstdShape);
  std::vector<float> resultDataRstdbiasOptional(outputRstdSizebiasOptional, 0);
  ret = aclrtMemcpy(resultDataRstdbiasOptional.data(), resultDataRstdbiasOptional.size() * sizeof(resultDataRstdbiasOptional[0]), outputRstdDeviceAddrbiasOptional,
                    outputRstdSizebiasOptional * sizeof(resultDataRstdbiasOptional[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm biasOptional: rstd output");
  for (int64_t i = 0; i < outputRstdSizebiasOptional; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataRstdbiasOptional[i]);
  }

  auto outputXSizebiasOptional = GetShapeSize(outputXShape);
  std::vector<float> resultDataXbiasOptional(outputXSizebiasOptional, 0);
  ret = aclrtMemcpy(resultDataXbiasOptional.data(), resultDataXbiasOptional.size() * sizeof(resultDataXbiasOptional[0]), outputXDeviceAddrbiasOptional,
                    outputXSizebiasOptional * sizeof(resultDataXbiasOptional[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  LOG_PRINT("==== AddLayerNorm biasOptional: x output");
  for (int64_t i = 0; i < outputXSizebiasOptional; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultDataXbiasOptional[i]);
  }


  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(x1);
  aclDestroyTensor(x2);
  aclDestroyTensor(beta);
  aclDestroyTensor(gamma);
  aclDestroyTensor(biasOptional);

  aclDestroyTensor(outputY);
  aclDestroyTensor(outputMean);
  aclDestroyTensor(outputRstd);
  aclDestroyTensor(outputX);

  aclDestroyTensor(outputYbiasOptional);
  aclDestroyTensor(outputMeanbiasOptional);
  aclDestroyTensor(outputRstdbiasOptional);
  aclDestroyTensor(outputXbiasOptional);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(x1DeviceAddr);
  aclrtFree(x2DeviceAddr);
  aclrtFree(gammaDeviceAddr);
  aclrtFree(betaDeviceAddr);
  aclrtFree(biasOptionalDeviceAddr);

  aclrtFree(outputYDeviceAddr);
  aclrtFree(outputMeanDeviceAddr);
  aclrtFree(outputRstdDeviceAddr);
  aclrtFree(outputXDeviceAddr);

  aclrtFree(outputYDeviceAddrbiasOptional);
  aclrtFree(outputMeanDeviceAddrbiasOptional);
  aclrtFree(outputRstdDeviceAddrbiasOptional);
  aclrtFree(outputXDeviceAddrbiasOptional);

  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }

  if (workspaceSizebiasOptional > 0) {
    aclrtFree(workspaceAddrbiasOptional);
  }

  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```