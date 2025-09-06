# aclnnHeaviside

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>昇腾910_95 AI处理器</term>   |     ×    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品 </term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |
|  <term>Atlas 200/300/500 推理产品</term>       |     ×    |

## 功能说明

- 算子功能：
  计算输入input中每个元素的Heaviside阶跃函数，作为模型的激活函数。

- 计算公式：

  $$
  \text{heaviside}(\text{input},   \text{values}) =
  \begin{cases}
  0, & \text{如果 input} < 0 \\
  \text{values}, & \text{如果  input} = 0 \\
  1, & \text{如果 input} > 0
  \end{cases}
  $$

## 函数原型

每个算子分为[两段式接口](common/两段式接口.md)，必须先调用“aclnnHeavisideGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnHeaviside”接口执行计算。

- `aclnnStatus aclnnHeavisideGetWorkspaceSize(const aclTensor *input, const aclTensor *values, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)`
- `aclnnStatus aclnnHeaviside(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

## aclnnHeavisideGetWorkspaceSize

- **参数说明**：
  
  - input（aclTensor\*，计算输入）：输入的张量，公式中的`input`，Device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。shape维度0至8维，需要与values满足broadcast关系。[数据格式](common/数据格式.md)支持ND。支持[非连续的Tensor](common/非连续的Tensor.md)，支持空Tensor。
  - values（aclTensor\*，计算输入）：input值为零时使用的值的张量，公式中的`values`，Device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。shape维度0至8维，需要与input满足broadcast关系。[数据格式](common/数据格式.md)支持ND。支持[非连续的Tensor](common/非连续的Tensor.md)，支持空Tensor。
  - out（aclTensor\*，计算输出）： 输出的张量，Device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。shape维度0至8维。[数据格式](common/数据格式.md)支持ND，输出的数据类型与输入保持一致，输出shape和输入input和values经过broadcast后的shape一致。支持[非连续的Tensor](common/非连续的Tensor.md)。
  - workspaceSize（uint64_t\*，出参）：返回用户需要在Device侧申请的workspace大小。
  - executor（aclOpExecutor\**，出参）：返回op执行器，包含了算子计算流程。

- **返回值**：
  
  aclnnStatus：返回状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。
  
  ```
  第一段接口完成入参校验，出现以下场景时报错：
  返回161001（ACLNN_ERR_PARAM_NULLPTR）: 传入的输入参数（input，values）或输出参数out是空指针。
  返回161002（ACLNN_ERR_PARAM_INVALID）: 1.输入/输出参数的数据类型不在支持的范围之内。
                                        2.输入参数input和values的shape无法做broadcast。
                                        3.输出参数out的shape与输入参数经过broadcast后的shape不一致。
  ```

## aclnnHeaviside

- **参数说明**：
  
  - workspace（void\*，入参）：在Device侧申请的workspace内存地址。
  - workspaceSize（uint64_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnAddLoraGetWorkspaceSize获取。
  - executor（aclOpExecutor\*，入参）：op执行器，包含了算子计算流程。
  - stream（aclrtStream，入参）：指定执行任务的Stream流。

- **返回值**：
  
  aclnnStatus：返回状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

## 约束说明

无。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](common/编译与运行样例.md)。


```cpp
 #include <iostream>
 #include <vector>
 #include "acl/acl.h"
 #include "aclnnop/aclnn_heaviside.h"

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
     // 1.(固定写法)device/stream初始化, 参考acl对外接口列表
     // 根据自己的实际device填写deviceId
     int32_t deviceId = 0;
     aclrtStream stream;
     auto ret = Init(deviceId, &stream);
     // check根据自己的需要处理
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
     // 2.构造输入与输出，需要根据API的接口自定义构造
     std::vector<int64_t> selfShape = {2, 4};
     std::vector<int64_t> valuesShape = {2, 4};
     std::vector<int64_t> outShape = {2,4};
     void* selfDeviceAddr = nullptr;
     void* valuesDeviceAddr = nullptr;
     void* outDeviceAddr = nullptr;
     aclTensor* self = nullptr;
     aclTensor* values = nullptr;
     aclTensor* out = nullptr;
     std::vector<float> selfHostData = {-1.0, -1.0, 0, 0, 0, 0, 5, 7};
     std::vector<float> valuesHostData = {-1.0, -1.0, 0, 1, 2, 3, 4, 5};
     std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};

     // 创建self aclTensor
     ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
     // 创建other aclTensor
     ret = CreateAclTensor(valuesHostData, valuesShape, &valuesDeviceAddr, aclDataType::ACL_FLOAT, &values);
     CHECK_RET(ret == ACL_SUCCESS, return ret);
     // 创建out aclTensor
     ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
     CHECK_RET(ret == ACL_SUCCESS, return ret);

     // 3.调用CANN算子库API，需要修改为具体的HostApi
     uint64_t workspaceSize = 0;
     aclOpExecutor* executor;
     // 调用aclnnHeaviside第一段接口
     ret = aclnnHeavisideGetWorkspaceSize(self, values, out, &workspaceSize, &executor);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHeavisideGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
     // 根据第一段接口计算出的workspaceSize申请device内存
     void* workspaceAddr = nullptr;
     if (workspaceSize > 0) {
         ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
         CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
     }
     // 调用aclnnHeaviside第二段接口
     ret = aclnnHeaviside(workspaceAddr, workspaceSize, executor, stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHeaviside failed. ERROR: %d\n", ret); return ret);
     // 4.(固定写法)同步等待任务执行结束
     ret = aclrtSynchronizeStream(stream);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
     // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
     auto size = GetShapeSize(outShape);
     std::vector<float> resultData(size, 0);
     ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(float),
                       ACL_MEMCPY_DEVICE_TO_HOST);
     CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
     for (int64_t i = 0; i < size; i++) {
         LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
     }

     // 6.释放aclTensor和aclScalar，需要根据具体API的接口定义修改
     aclDestroyTensor(self);
     aclDestroyTensor(values);
     aclDestroyTensor(out);

     // 7.释放device资源，需要根据具体API的接口定义修改
     aclrtFree(selfDeviceAddr);
     aclrtFree(valuesDeviceAddr);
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