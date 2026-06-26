# aclnnApplyAdagradV2D

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_adagrad_v2d)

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

- 接口功能：实现Adagrad V2优化器的单步参数更新。Adagrad（Adaptive Gradient）通过累积历史梯度的平方和来自适应调整每个参数的学习率。V2相比V1在分母添加epsilon参数，提供数值稳定性保护，避免accum初始为0时除零。

- 计算公式：

  $$
  \text{accum\_new} = \text{accum} + \text{grad}^2
  $$

  $$
  \text{var\_new} = \text{var} - \text{lr} \times \frac{\text{grad}}{\sqrt{\text{accum\_new}} + \epsilon}
  $$

  其中，accum更新受updateSlots参数控制：当updateSlots=false时，accum_new = accum（不更新累积和）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnApplyAdagradV2DGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnApplyAdagradV2D”接口执行计算。

```Cpp
aclnnStatus aclnnApplyAdagradV2DGetWorkspaceSize(
  const aclTensor  *var,
  const aclTensor  *accum,
  const aclTensor  *grad,
  const aclTensor  *lr,
  const aclTensor  *epsilon,
  bool              updateSlots,
  aclTensor        *outVar,
  aclTensor        *outAccum,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnApplyAdagradV2D(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnApplyAdagradV2DGetWorkspaceSize

- **参数说明：**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
  <col style="width: 100px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>var（aclTensor*）</td>
      <td>输入</td>
      <td>模型参数（权重），对应公式中var。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与accum、grad保持一致。</li><li>shape需要与accum、grad一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>accum（aclTensor*）</td>
      <td>输入</td>
      <td>梯度平方累积和，对应公式中accum。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与var保持一致。</li><li>shape需要与var一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>grad（aclTensor*）</td>
      <td>输入</td>
      <td>当前梯度，对应公式中grad。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与var保持一致。</li><li>shape需要与var一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>lr（aclTensor*）</td>
      <td>输入</td>
      <td>学习率标量Tensor，对应公式中lr。shape=[]（标量）。</td>
      <td>-</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（aclTensor*）</td>
      <td>输入</td>
      <td>数值稳定性参数标量Tensor，对应公式中epsilon，防止除零。典型值1e-10。shape=[]（标量）。</td>
      <td>需保证epsilon > 0。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>updateSlots（bool）</td>
      <td>输入</td>
      <td>是否更新accum。true时执行accum += grad²，false时accum不变。</td>
      <td>默认值true。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outVar（aclTensor*）</td>
      <td>输出</td>
      <td>更新后的模型参数，对应公式中var_new。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型需要与var一致。</li><li>shape需要与var一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outAccum（aclTensor*）</td>
      <td>输出</td>
      <td>更新后的梯度平方累积和，对应公式中accum_new。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型需要与accum一致。</li><li>shape需要与accum一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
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
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入的var、accum、grad、outVar、outAccum是空指针。</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>var、accum、grad、outVar或outAccum的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>var、accum、grad的数据类型不一致。</td>
    </tr>
    <tr>
      <td>var、accum、grad的shape不一致。</td>
    </tr>
  </tbody></table>

## aclnnApplyAdagradV2D

- **参数说明：**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnApplyAdagradV2DGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：aclnnApplyAdagradV2D默认确定性实现。
- var、accum、grad三个Tensor参数的shape和数据类型必须完全一致，不支持广播。
- FP16/BF16输入时，kernel内部计算走FP32精度（FP16/BF16→FP32→FP16/BF16），确保中间计算精度。
- epsilon需保证大于0，否则当accum为0时会导致除零错误。
## 调用示例

示例代码如下，仅供参考，具体编译和运行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_adagrad_v2d.h"

#define CHECK_RET(cond, return_expr) \
 do {                                \
  if (!(cond)) {                     \
    return_expr;                     \
  }                                  \
 } while(0)

#define LOG_PRINT(message, ...)   \
 do {                             \
  printf(message, ##__VA_ARGS__); \
 } while(0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法,资源初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧引擎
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
  // 1. （固定写法）device/stream初始化, 参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> shape = {4, 2};
  void* varDeviceAddr = nullptr;
  void* accumDeviceAddr = nullptr;
  void* gradDeviceAddr = nullptr;
  void* outVarDeviceAddr = nullptr;
  void* outAccumDeviceAddr = nullptr;
  aclTensor* var = nullptr;
  aclTensor* accum = nullptr;
  aclTensor* grad = nullptr;
  aclTensor* outVar = nullptr;
  aclTensor* outAccum = nullptr;
  // 初始化数据：var=[0,1,2,3,4,5,6,7], accum=[0,0,0,0,0,0,0,0], grad=[1,1,1,1,1,1,1,1]
  std::vector<float> varHostData = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> accumHostData = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> gradHostData = {1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<float> outVarHostData = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> outAccumHostData = {0, 0, 0, 0, 0, 0, 0, 0};

  ret = CreateAclTensor(varHostData, shape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(accumHostData, shape, &accumDeviceAddr, aclDataType::ACL_FLOAT, &accum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gradHostData, shape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outVarHostData, shape, &outVarDeviceAddr, aclDataType::ACL_FLOAT, &outVar);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outAccumHostData, shape, &outAccumDeviceAddr, aclDataType::ACL_FLOAT, &outAccum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的API
  // 算子属性：lr=0.01, epsilon=1e-10, updateSlots=true
  double lr = 0.01;
  double epsilon = 1e-10;
  bool updateSlots = true;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnApplyAdagradV2D第一段接口
  ret = aclnnApplyAdagradV2DGetWorkspaceSize(var, accum, grad, lr, epsilon, updateSlots,
                                              outVar, outAccum, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdagradV2DGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnApplyAdagradV2D第二段接口
  ret = aclnnApplyAdagradV2D(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdagradV2D failed. ERROR: %d\n", ret); return ret);
  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(shape);
  std::vector<float> resultVarData(size, 0);
  ret = aclrtMemcpy(resultVarData.data(), resultVarData.size() * sizeof(resultVarData[0]), outVarDeviceAddr,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("outVar[%ld] is: %f\n", i, resultVarData[i]);
  }
  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(var);
  aclDestroyTensor(accum);
  aclDestroyTensor(grad);
  aclDestroyTensor(outVar);
  aclDestroyTensor(outAccum);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(varDeviceAddr);
  aclrtFree(accumDeviceAddr);
  aclrtFree(gradDeviceAddr);
  aclrtFree(outVarDeviceAddr);
  aclrtFree(outAccumDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

完整 GE IR 调用示例参见 [test_geir_apply_adagrad_v2d.cpp](../examples/arch35/test_geir_apply_adagrad_v2d.cpp)。

编译与运行环境要求参见 [编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。
