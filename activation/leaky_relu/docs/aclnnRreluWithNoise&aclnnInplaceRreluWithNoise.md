# aclnnRreluWithNoise&aclnnInplaceRreluWithNoise

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id6 -->

## 功能说明

- 接口功能：实现了带噪声的随机修正线性单元激活函数，它在输入小于等于0时，斜率为a；输入大于0时斜率为1

- 计算公式：

  $$
  RreluWithNoise(self)=\begin{cases}
  self, & self\gt0 \\
  a*self, & self\le 0
  \end{cases}
  $$

  其中a是随机变量，服从均匀分布$U$(lower,upper)。
  如果是训练模式（training == true），noise计算公式如下：

  $$
  noise_i = \begin{cases}
  1, & self_i \gt 0 \\
  a, & self_i \le 0
  \end{cases}
  $$

## 函数原型

- aclnnRreluWithNoise和aclnnInplaceRreluWithNoise实现相同的功能，使用区别如下，请根据自身实际场景选择合适的算子。
  - aclnnRreluWithNoise：需新建 y/noise 两个输出张量对象存储计算结果。
  - aclnnInplaceRreluWithNoise：无需新建输出张量对象，直接在输入张量的内存中存储计算结果。
- 每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnRreluWithNoiseGetWorkspaceSize”或“aclnnInplaceRreluWithNoiseGetWorkspaceSize”接口获取入参并根据流程计算所需workspace大小，再调用“aclnnRreluWithNoise”或“aclnnInplaceRreluWithNoise”接口执行计算。

```Cpp
aclnnStatus aclnnRreluWithNoiseGetWorkspaceSize(
  const aclTensor *self,
  const aclScalar *lower,
  const aclScalar *upper,
  bool             training,
  int64_t          seed,
  int64_t          offset,
  aclTensor       *y,
  aclTensor       *noise,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnRreluWithNoise(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  const aclrtStream stream)
```

```Cpp
aclnnStatus aclnnInplaceRreluWithNoiseGetWorkspaceSize(
  aclTensor*       selfRef,
  aclTensor*       noiseRef,
  const aclScalar* lower,
  const aclScalar* upper,
  bool             training,
  int64_t          seed,
  int64_t          offset,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnInplaceRreluWithNoise(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  const aclrtStream stream)
```

## aclnnRreluWithNoiseGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1360px"><colgroup>
  <col style="width: 211px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 250px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>self（aclTensor*）</td>
      <td>输入</td>
      <td>待进行RreluWithNoise计算的入参，公式中的self。</td>
      <td><ul><li>shape支持的维度不超过25。</li><li>数据类型需要和out的数据类型保持一致。</li><li>shape需要和out的shape保持一致。</li><li>数据格式需要和out的数据格式保持一致。</li><li>支持空Tensor。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-25</td>
      <td>√</td>
    </tr>
      <tr>
      <td>lower（aclScalar*）</td>
      <td>输入</td>
      <td>均匀分布U中的lower。</td>
      <td>数据类型需要与self、out满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md" target="_blank">互推导关系</a>）。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>upper（aclScalar*）</td>
      <td>输入</td>
      <td>均匀分布U中的upper。</td>
      <td>数据类型需要与self、out满足数据类型推导规则（参见<a href="../../../docs/zh/context/deduction_relationship.md" target="_blank">互推导关系</a>）。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>training（bool）</td>
      <td>输入</td>
      <td>区分是训练还是推理。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>seed（int64_t）</td>
      <td>输入</td>
      <td>随机数生成器的种子，影响生成的随机数序列。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>offset（int64_t）</td>
      <td>输入</td>
      <td>随机数生成器的偏移量，影响生成的随机数序列的位置。</td>
      <td>偏移量设置后，生成的随机数序列会从指定位置开始。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>公式中的self经RreluWithNoise计算后的结果。</td>
      <td><ul><li>数据类型需要和self的数据类型保持一致。</li><li>shape需要和self的shape保持一致。</li><li>数据格式需要和self的数据格式类型保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>noise（aclTensor*）</td>
      <td>输出</td>
      <td>公式中的noise_i，逐元素斜率张量；training=true时由算子生成并写回（传入内容不参与计算），training=false时不会写回该张量（参数校验仍生效）。</td>
      <td><ul><li>数据类型需要和self的数据类型保持一致。</li><li>shape需要和self的shape保持一致。</li><li>数据格式需要和self的数据格式保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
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
  </tbody>
  </table>

  <!-- npu="910" id7 -->
  - <term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT。
  <!-- end id7 -->

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：
  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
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
      <td>传入的self、lower、upper、y或noise是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>self、y或noise的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>y与self的shape、数据类型或数据格式不一致。</td>
    </tr>
       <tr>
      <td>noise与self的shape、数据类型或数据格式不一致。</td>
    </tr>
    <tr>
      <td>self、y或noise的shape维度超过25。</td>
    </tr>
  </tbody></table>

## aclnnRreluWithNoise

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnRreluWithNoiseGetWorkspaceSize获取。</td>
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

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## aclnnInplaceRreluWithNoiseGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1360px"><colgroup>
  <col style="width: 111px">
  <col style="width: 115px">
  <col style="width: 220px">
  <col style="width: 250px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 238px">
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
      <td>selfRef</td>
      <td>输入</td>
      <td>公式中的self。</td>
      <td>双原地语义：该张量将被写回。shape支持的维度不超过25。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-25</td>
      <td>√</td>
    </tr>
    <tr>
      <td>noiseRef</td>
      <td>输入</td>
      <td>公式中的noise_i，逐元素斜率张量；training=true时由算子生成并写回（传入内容不参与计算），training=false时不会写回该张量（参数校验仍生效）。</td>
      <td><ul><li>双原地语义：training=true时该张量将被写回。</li><li>shape需要和selfRef的shape保持一致。</li><li>数据类型需要和selfRef的数据类型保持一致。</li><li>数据格式需要和selfRef的数据格式保持一致。</li><li>shape支持的维度不超过25。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-25</td>
      <td>√</td>
    </tr>
      <tr>
      <td>lower</td>
      <td>输入</td>
      <td>均匀分布U中的lower。</td>
      <td>数据类型需要与self一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
       <tr>
      <td>upper</td>
      <td>输入</td>
      <td>均匀分布U中的upper。</td>
      <td>数据类型需要与self一致。</td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>training</td>
      <td>输入</td>
      <td>区分是训练还是推理。</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>seed</td>
      <td>输入</td>
      <td>随机数生成器的种子，影响生成的随机数序列。</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
     <tr>
      <td>offset</td>
      <td>输入</td>
      <td>随机数生成器的偏移量，影响生成的随机数序列的位置。</td>
      <td>偏移量设置后，生成的随机数序列会从指定位置开始。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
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

   <!-- npu="910" id8 -->
   - <term>Atlas训练系列产品</term>：数据类型支持FLOAT16、FLOAT。
   <!-- end id8 -->

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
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
      <td>传入的selfRef、noiseRef、lower或upper是空指针。</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>selfRef或noiseRef的数据类型不在支持的范围之内。</td>
    </tr>
       <tr>
      <td>selfRef与noiseRef的shape不一致。</td>
    </tr>
       <tr>
      <td>selfRef、noiseRef的数据类型、数据格式不一致。</td>
    </tr>
    <tr>
      <td>self或noise的shape维度超过25。</td>
    </tr>
  </tbody></table>

## aclnnInplaceRreluWithNoise

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceRreluWithNoiseGetWorkspaceSize获取。</td>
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

  aclnnStatus: 返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnRreluWithNoise&aclnnInplaceRreluWithNoise默认确定性实现。
- training=true时，Ascend 950PR&950DT系列产品会校验lower≤upper、seed≥0、offset≥0，且offset需为4的倍数，不满足时返回ACLNN_ERR_PARAM_INVALID；其他产品接口层不做上述校验。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_rrelu_with_noise.h"

#define CHECK_RET(cond, return_expr) \
 do {                                \
    if (!(cond)) {                   \
        return_expr;                 \
    }                                \
 } while (0)

#define LOG_PRINT(message, ...)      \
 do {                                \
    printf(message, ##__VA_ARGS__);  \
 } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i: shape) {
        shape_size *= i;
    }
    return shape_size;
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
  // check根据自己的需要处理
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> selfShape = {2, 2};
  std::vector<int64_t> yShape = {2, 2};
  std::vector<int64_t> noiseShape = {2, 2};
  void* selfDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  void* noiseDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* y = nullptr;
  aclTensor* noise = nullptr;
  aclScalar* lower = nullptr;
  aclScalar* upper = nullptr;
  std::vector<float> selfHostData = {1, 2, 3, 4};
  std::vector<float> yHostData = {0, 0, 0, 0};
  std::vector<float> noiseHostData = {0, 0, 0, 0};
  float lowerValue = 0.1f;
  float upperValue = 0.3f;
  // 创建self aclTensor
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建y aclTensor
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建noise aclTensor
  ret = CreateAclTensor(noiseHostData, noiseShape, &noiseDeviceAddr, aclDataType::ACL_FLOAT, &noise);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建lower aclScalar
  lower = aclCreateScalar(&lowerValue, aclDataType::ACL_FLOAT);
  CHECK_RET(lower != nullptr, return ret);
  // 创建upper aclScalar
  upper = aclCreateScalar(&upperValue, aclDataType::ACL_FLOAT);
  CHECK_RET(upper != nullptr, return ret);
  // training=true 走训练模式单 kernel（y/noise 均写回）；training=false 走推理模式（仅写 y，noise 不写回）
  bool training = false;
  int64_t seed = 0;
  int64_t offset = 0;

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // aclnnRreluWithNoise接口调用示例
  // 3. 调用aclnnRreluWithNoise第一段接口
  ret = aclnnRreluWithNoiseGetWorkspaceSize(self, lower, upper, training, seed, offset,
                                            y, noise, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRreluWithNoiseGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnRreluWithNoise第二段接口
  ret = aclnnRreluWithNoise(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRreluWithNoise failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(yShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr,
           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("y result[%ld] is: %f\n", i, resultData[i]);
  }
  std::vector<float> noiseResultData(size, 0);
  // training=false 时 noise 不会被写回，跳过打印；training=true 时 noise 由算子生成并写回
  if (training) {
    ret = aclrtMemcpy(noiseResultData.data(), noiseResultData.size() * sizeof(noiseResultData[0]), noiseDeviceAddr,
             size * sizeof(noiseResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy noise result from device to host failed. ERROR: %d\n", ret);
         return ret);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("noise result[%ld] is: %f\n", i, noiseResultData[i]);
    }
  }

  // aclnnInplaceRreluWithNoise接口调用示例（双原地：selfRef 总是写回，noiseRef 仅 training=true 时写回）
  // 3. 调用aclnnInplaceRreluWithNoise第一段接口
  ret = aclnnInplaceRreluWithNoiseGetWorkspaceSize(self, noise, lower, upper, training, seed, offset,
                                                   &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceRreluWithNoiseGetWorkspaceSize failed. ERROR: %d\n", ret);
                                          return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnInplaceRreluWithNoise第二段接口
  ret = aclnnInplaceRreluWithNoise(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceRreluWithNoise failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), selfDeviceAddr,
           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy selfRef result from device to host failed. ERROR: %d\n", ret);
       return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("selfRef result[%ld] is: %f\n", i, resultData[i]);
  }
  // training=false 时 noiseRef 不会被写回，跳过打印
  if (training) {
    ret = aclrtMemcpy(noiseResultData.data(), noiseResultData.size() * sizeof(noiseResultData[0]), noiseDeviceAddr,
             size * sizeof(noiseResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy noiseRef result from device to host failed. ERROR: %d\n", ret);
         return ret);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("noiseRef result[%ld] is: %f\n", i, noiseResultData[i]);
    }
  }

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(self);
  aclDestroyTensor(y);
  aclDestroyTensor(noise);
  aclDestroyScalar(lower);
  aclDestroyScalar(upper);

  // 7. 释放device资源，需要根据具体API的接口定义参数
  aclrtFree(selfDeviceAddr);
  aclrtFree(yDeviceAddr);
  aclrtFree(noiseDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
