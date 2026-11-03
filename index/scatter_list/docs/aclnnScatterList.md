# aclnnScatterList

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
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：将updates中的值按indice给出的起始位置，沿axis指定的维度整段覆盖写入var张量列表中对应的张量。

- 计算公式：

  记varRef列表中的张量个数为B，`i`为列表下标（`0 <= i < B`），`start`为第`i`个张量的写入起始位置，`len`为写入长度，则：

  $$
  var[i][\dots, start + k, \dots] = updates[i][\dots, k, \dots] \quad , \quad 0 \le k < len
  $$

  其中省略号表示axis轴之外的其余维度，写入沿axis指定的维度进行。`start`与`len`由indice给出：

  - indice为1维时，`start = indice[i]`，`len`为updates在axis轴上的大小（各张量写入长度相同）。
  - indice为2维时，`start = indice[i][0]`，`len = indice[i][1]`（各张量写入长度可不同）。

  可选输入maskOptional按列表元素逐个门控是否执行写入。reduce当前仅支持"update"，即直接覆盖。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnScatterListGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnScatterList"接口执行计算。

```Cpp
aclnnStatus aclnnScatterListGetWorkspaceSize(
  aclTensorList*       varRef,
  const aclTensor*     indice,
  const aclTensor*     updates,
  const aclTensor*     maskOptional,
  char*                reduceOptional,
  int64_t              axis,
  uint64_t*            workspaceSize,
  aclOpExecutor**      executor)
```

```Cpp
aclnnStatus aclnnScatterList(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  aclrtStream       stream)
```

## aclnnScatterListGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1523px"><colgroup>
  <col style="width: 146px">
  <col style="width: 120px">
  <col style="width: 301px">
  <col style="width: 219px">
  <col style="width: 328px">
  <col style="width: 120px">
  <col style="width: 143px">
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
      <td>varRef（aclTensorList*）</td>
      <td>输入</td>
      <td>待被更新的张量列表。计算结果原地写回varRef各成员所引用的存储，shape和数据类型保持不变。调用完成并完成流同步后，从原varRef读取更新结果，无需另行提供输出张量列表。</td>
      <td>不支持空TensorList，列表中各tensor均须为非空Tensor。列表长度B满足1≤B≤256。张量列表中各tensor的shape需相同，数据类型需与updates相同。<br>与updates的维度对应关系须满足下文“约束说明”，不支持广播扩展。</td>
      <td>INT8、INT16、INT32、UINT8、UINT16、UINT32、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>indice（aclTensor*）</td>
      <td>输入</td>
      <td>写入位置张量，逐varRef列表元素给出写入的起始位置（1维时）或起始位置与长度（2维时）。<br>1维：indice[i]为第i个张量在axis轴上的写入起始位置，写入长度为updates在axis轴上的大小。<br>2维：indice[i][0]为起始位置，indice[i][1]为写入长度。</td>
      <td>不支持空Tensor。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1或2，shape为(B,)或(B,2)，B为varRef列表长度</td>
      <td>√</td>
    </tr>
    <tr>
      <td>updates（aclTensor*）</td>
      <td>输入</td>
      <td>需要更新到var上的值张量。</td>
      <td>不支持空Tensor。数据类型需与varRef中各tensor的数据类型相同。<br>第一维大小等于varRef列表长度；除第一维外，各维与varRef中单个tensor逐维对应，其中更新轴长度不大于目标轴长度，其余维度必须相等，不支持广播扩展。</td>
      <td>INT8、INT16、INT32、UINT8、UINT16、UINT32、FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2-8，且等于varRef中单个tensor的维度数加1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>maskOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>掩码张量。</td>
      <td>可传nullptr，表示不使用掩码，所有列表成员均执行更新，等价于各项均为1的掩码；nullptr表示省略参数，不表示传入空Tensor。传入mask Tensor时，必须为非空的一维Tensor，长度等于B。<br>非空时，取值仅支持0和1：0表示该列表元素不执行写入，1表示执行写入。其余取值行为未定义。<br>值位于Device侧，第一段接口无法校验，由调用方保证。</td>
      <td>UINT8</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>reduceOptional（char*）</td>
      <td>可选输入</td>
      <td>应用的reduction操作类型。</td>
      <td>非空时仅支持字符串"update"；传nullptr时使用默认值"update"。</td>
      <td>string</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>输入</td>
      <td>用来scatter的维度。</td>
      <td>本参数须显式传入；对应IR属性的默认值为-2。使用-2要求updates至少3维；varRef成员为1维时，应传入1或-1。归一化规则见下文“约束说明”。</td>
      <td>int64_t</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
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
      <td>必需输入varRef、indice或updates为空指针。可选输入maskOptional允许为nullptr。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>varRef中tensor的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>indice的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>非空的reduceOptional参数不在支持的范围之内（Ascend 950PR&amp;950DT系列产品除外，该系列在tiling阶段校验并返回561002）。</td>
    </tr>
    <tr>
      <td>varRef中tensor与updates的数据类型不一致。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>内部tiling错误。Ascend 950PR&amp;950DT系列产品在tiling阶段因输入维度、shape、axis、maskOptional数据类型或reduceOptional约束校验失败时，第一段接口返回该错误码。具体输入约束见下文“约束说明”。</td>
    </tr>
  </tbody></table>

## aclnnScatterList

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnScatterListGetWorkspaceSize获取。</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 不支持空TensorList及零元素Tensor。varRef各成员、indice和updates均须为非空Tensor；maskOptional可传nullptr，若提供maskOptional Tensor，则须为非空的一维Tensor，长度等于B。元素值全为0不属于空Tensor。

- 确定性计算：
  - aclnnScatterList默认非确定性实现，支持通过aclrtSetSysParamOpt开启确定性。

- <term>Ascend 950PR&950DT系列产品</term>：各输入的shape需满足以下关系，不满足时第一段接口返回561002。记varRef列表中的张量个数为B。
  - varRef：列表中每个张量的shape需相同，每个张量的维度数为1～7。
  - updates：维度数为2～8，且等于varRef中单个张量的维度数加1；第一维大小等于B；axis轴的大小不大于varRef对应轴；其余维度与varRef一致。
  - indice：shape支持1维或2维。1维时shape为(B,)，只给出写入起始位置；2维时shape为(B, 2)，给出写入起始位置与长度。
  - maskOptional：shape支持1维，第一维大小等于B。
  - axis：归一化（负数按updates的维度数折算）后的取值必须落在开区间(0, updates的维度数)内，即不能指向第0维，也不能越界。默认值-2要求updates的维度数大于等于3；varRef成员为1维时，应显式传入axis=1或-1。

- indice语义与取值范围（取值由调用方保证，算子不做校验）：indice给出的是**写入起始位置**，不是散射目标下标。写入是从该位置开始的一段连续区间，需保证整段不越出axis轴。
  - 1维：`indice[i]`为第i个张量的写入起始位置，写入长度为updates在axis轴上的大小。
  - 2维：`indice[i][0]`为起始位置，`indice[i][1]`为写入长度，长度不应超过updates在axis轴上的大小。

- maskOptional取值范围（调用方保证，算子不做校验）：取值仅支持0和1，0表示该列表元素不执行写入，1表示执行写入，其余取值行为未定义。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_scatter_list.h"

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

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，初始化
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
  // 1.（固定写法）device/stream初始化，参考acl API文档
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> varShape = {5, 3, 4};
  std::vector<int64_t> indicesShape = {1, 2};
  std::vector<int64_t> updatesShape = {1, 5, 3, 4};

  void* varDeviceAddr = nullptr;
  void* indicesDeviceAddr = nullptr;
  void* updatesDeviceAddr = nullptr;

  aclTensor* varTensor = nullptr;
  aclTensor* indices = nullptr;
  aclTensor* updates = nullptr;

  std::vector<float> varHostData(5 * 3 * 4, 0);
  std::vector<int64_t> indicesHostData = {0, 1};
  std::vector<float> updatesHostData(1 * 5 * 3 * 4, 10);

  ret = CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &varTensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  aclTensor* varArray[] = {varTensor};
  auto varTensorList = aclCreateTensorList(varArray, 1);

  ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT64, &indices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  ret = CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_FLOAT, &updates);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用aclnnScatterList第一段接口
  ret = aclnnScatterListGetWorkspaceSize(varTensorList, indices, updates, nullptr, "update", -2, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterListGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  // 调用aclnnScatterList第二段接口
  ret = aclnnScatterList(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterList failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
  PrintOutResult(varShape, &varDeviceAddr);

  // 6. 释放aclTensor
  aclDestroyTensorList(varTensorList);
  aclDestroyTensor(indices);
  aclDestroyTensor(updates);

  // 7. 释放device资源
  aclrtFree(varDeviceAddr);
  aclrtFree(indicesDeviceAddr);
  aclrtFree(updatesDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
