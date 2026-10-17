# aclnnUniqueConsecutive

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

算子功能：去除输入中连续重复的元素，从每一个连续的相同元素组中消除除第一个元素之外的所有元素（即保留每段连续重复元素的第一个元素）。当 dim 不为空时，去除对应维度上的每一个张量后的重复张量。

- 计算公式（展平模式，输入 x 长度为 num，$s_0 < s_1 < \dots < s_{K-1}$ 为各连续等值段首元素下标）：

  $$
  mask[i] = \mathbb{1}(i = 0) \vee \mathbb{1}(x[i] \neq x[i-1])
  $$

  $$
  y[k] = x[s_k], \quad counts[k] = s_{k+1} - s_k, \quad counts[K-1] = num - s_{K-1}
  $$

- 示例：

  ```
  x = [5, 5, 3, 3, 3, 7]
  y = [5, 3, 7]，idx = [0, 2, 5]，counts = [2, 3, 1]
  ```

  当输入中存在连续 +0/−0 混合序列时（IEEE754 中 +0 与 −0 按值比较相等），算子保留每段第一个元素，与框架（PyTorch torch.unique_consecutive）语义一致，保证输出 0 值符号位正确。

> **修改说明**：本次版本仅修改算子 kernel 内部的去重保留策略（由"保留每段连续重复元素的最后一个元素"调整为"保留每段连续重复元素的第一个元素"，即比较方向由元素与右邻比较改为与左邻比较），用于解决连续 +0/−0 序列去重的精度问题（GitCode issue #104）。本次修改**不改变接口定义、参数、返回值、数据类型支持及约束限制**。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用 `aclnnUniqueConsecutiveGetWorkspaceSize` 接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用 `aclnnUniqueConsecutive` 接口执行计算。

```cpp
aclnnStatus aclnnUniqueConsecutiveGetWorkspaceSize(
  const aclTensor* self,
  bool             returnInverse,
  bool             returnCounts,
  int64_t          dim,
  aclTensor*       valueOut,
  aclTensor*       inverseOut,
  aclTensor*       countsOut,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnUniqueConsecutive(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnUniqueConsecutiveGetWorkspaceSize

* **参数说明**

  <table style="undefined;table-layout: fixed; width: 1391px"><colgroup>
  <col style="width: 128px">
  <col style="width: 122px">
  <col style="width: 300px">
  <col style="width: 156px">
  <col style="width: 294px">
  <col style="width: 106px">
  <col style="width: 136px">
  <col style="width: 149px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度（shape）</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>self（aclTensor*）</td>
      <td>输入</td>
      <td>输入张量。</td>
      <td>支持空 Tensor 场景</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX64、COMPLEX128、BOOL、BFLOAT16</td>
      <td>ND</td>
      <td>≤8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>returnInverse（bool）</td>
      <td>输入</td>
      <td>表示是否返回 self 中各元素在 valueOut 中对应元素的位置下标，True 时返回，False 时不返回。</td>
      <td>-</td>
      <td>bool</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnCounts（bool）</td>
      <td>输入</td>
      <td>表示是否返回 valueOut 中各元素在 self 中连续重复出现的次数，True 时返回，False 时不返回。</td>
      <td>-</td>
      <td>bool</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dim（int64_t）</td>
      <td>输入</td>
      <td>表示进行去重的维度。取值范围为[-self.dim(), self.dim())，传入 1000 表示不指定维度（展平模式，将输入展平后去重）</td>
      <td>-</td>
      <td>int64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>valueOut（aclTensor*）</td>
      <td>输出</td>
      <td>第一个输出张量，返回消除连续重复元素后的结果（各连续等值段的首个元素）。</td>
      <td>数据类型与 self 一致</td>
      <td>FLOAT、FLOAT16、DOUBLE、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、COMPLEX64、COMPLEX128、BOOL、BFLOAT16。</td>
      <td>ND</td>
      <td>与 self 保持一致</td>
      <td>-</td>
    </tr>
    <tr>
      <td>inverseOut（aclTensor*）</td>
      <td>输出</td>
      <td>第二个输出张量，当 returnInverse 为 True 时有意义，返回 self 中各元素在 valueOut 中对应元素的位置下标。</td>
      <td>inverseOut 和 countsOut 的数据类型须一致。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>与 valueOut 保持一致</td>
      <td>-</td>
    </tr>
    <tr>
      <td>countsOut（aclTensor*）</td>
      <td>输出</td>
      <td>第三个输出张量，当 returnCounts 为 True 时有意义，返回 valueOut 中各元素在 self 中连续重复出现的次数。</td>
      <td>inverseOut 和 countsOut 的数据类型须一致。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>与 valueOut 保持一致</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在 Device 侧申请的 workspace 大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回 op 执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  输入 `self` 不支持 DOUBLE、COMPLEX64、COMPLEX128、BOOL 类型

  输入 `returnInverse` 仅支持 false

  输入 `dim` 仅支持 1000。

<!-- end id7 -->

* **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1015px"><colgroup>
  <col style="width: 257px">
  <col style="width: 101px">
  <col style="width: 657px">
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
      <td>传入的 self 或 valueOut 或 inverseOut 或 countsOut 是空指针时。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>self 或 valueOut 的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>self 的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>inverseOut 或 countsOut 的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>inverseOut 和 countsOut 的数据类型不一致。</td>
    </tr>
  </tbody>
  </table>

## aclnnUniqueConsecutive

* **参数说明**

  <table style="undefined;table-layout: fixed; width: 950px"><colgroup>
  <col style="width: 122px">
  <col style="width: 105px">
  <col style="width: 723px">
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
      <td>在 Device 侧申请的 workspace 内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在 Device 侧申请的 workspace 大小，由第一段接口 aclnnUniqueConsecutiveGetWorkspaceSize 获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op 执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的 Stream。</td>
    </tr>
  </tbody>
  </table>

* **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：
  - aclnnUniqueConsecutive 默认确定性实现。
- 性能：
  - A2、A3 及训练系列产品上，当 self 在 dim 上的维度值超过 2 亿时，性能很差甚至是运行超时。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cstdio>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_unique_consecutive.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d
", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d
", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d
", ret); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d
", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d
", ret); return ret);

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

int main()
{
    // 1. （固定写法）device/stream初始化, 参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d
", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 展平模式（dim=1000）去除连续重复元素，保留每段连续重复元素的第一个元素（Pre语义，对齐torch.unique_consecutive）
    // 输入含 +0/-0 混合段（IEEE754 中 +0 与 -0 数值相等，属同一段）：
    //   x = [1, +0, -0, -0, 2, 2, 3, 3]，连续等值段为 [1] [+0,-0,-0] [2,2] [3,3]
    // 期望输出（保留段首，Ascend950 AICore 路径 return_idx 仅支持 false，idx 不产出）：
    //   y      = [1, +0, 2, 3]（bits: 0x3F800000 0x00000000 0x40000000 0x40400000，
    //            +0/-0 段保留段首 +0；若保留段尾 -0 则 bits 为 0x80000000）
    //   counts = [1, 3, 2, 2]（各段长度，Post/Pre 语义下不变）
    // 输出个数 K=4 由计算决定，输出张量按满长度预分配，算子仅写入前 K 个有效元素
    std::vector<int64_t> selfShape = {8};
    std::vector<int64_t> valueShape = {8};
    std::vector<int64_t> inverseShape = {8};
    std::vector<int64_t> countsShape = {8};
    void* selfDeviceAddr = nullptr;
    void* valueDeviceAddr = nullptr;
    void* inverseDeviceAddr = nullptr;
    void* countsDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* valueOut = nullptr;
    aclTensor* inverseOut = nullptr;
    aclTensor* countsOut = nullptr;
    std::vector<float> selfHostData = {1.0f, 0.0f, -0.0f, -0.0f, 2.0f, 2.0f, 3.0f, 3.0f};
    std::vector<float> valueHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> inverseHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> countsHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    bool returnInverse = false;
    bool returnCounts = true;
    int64_t dim = 1000;

    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建valueOut aclTensor
    ret = CreateAclTensor(valueHostData, valueShape, &valueDeviceAddr, aclDataType::ACL_FLOAT, &valueOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建inverseOut aclTensor
    ret = CreateAclTensor(inverseHostData, inverseShape, &inverseDeviceAddr, aclDataType::ACL_INT64, &inverseOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建countsOut aclTensor
    ret = CreateAclTensor(countsHostData, countsShape, &countsDeviceAddr, aclDataType::ACL_INT64, &countsOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnUniqueConsecutive第一段接口
    ret = aclnnUniqueConsecutiveGetWorkspaceSize(self, returnInverse, returnCounts, dim, valueOut, inverseOut,
                                                 countsOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutiveGetWorkspaceSize failed. ERROR: %d
", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d
", ret); return ret;);
    }
    // 调用aclnnUniqueConsecutive第二段接口
    ret = aclnnUniqueConsecutive(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutive failed. ERROR: %d
", ret); return ret);
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d
", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    // 输出个数 K 由计算决定（OutputShapeDependOnCompute），counts 每项均 >= 1 且算子仅写前 K 项，
    // 预分配区其余元素保持初始 0，因此可用 counts 中非零项个数推断 K
    auto size = GetShapeSize(valueShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), valueDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d
", ret); return ret);
    std::vector<int64_t> countsData(GetShapeSize(countsShape), 0);
    ret = aclrtMemcpy(countsData.data(), countsData.size() * sizeof(countsData[0]), countsDeviceAddr,
                      countsData.size() * sizeof(int64_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy counts from device to host failed. ERROR: %d
", ret); return ret);
    int64_t outNum = 0;
    while (outNum < static_cast<int64_t>(countsData.size()) && countsData[outNum] != 0) {
        outNum++;
    }
    LOG_PRINT("unique consecutive output num K = %ld
", outNum);
    for (int64_t i = 0; i < outNum; i++) {
        uint32_t bits = 0;
        memcpy(&bits, &resultData[i], sizeof(bits));
        LOG_PRINT("result[%ld] is: %f (bits: 0x%08x)
", i, resultData[i], bits);
    }
    for (int64_t i = 0; i < outNum; i++) {
        LOG_PRINT("counts[%ld] is: %ld
", i, countsData[i]);
    }
    // 6. 结果校验（Pre 语义：y 保留段首元素位模式，counts 为各段长度）
    const std::vector<float> expectedY = {1.0f, 0.0f, 2.0f, 3.0f};
    const std::vector<int64_t> expectedCounts = {1, 3, 2, 2};
    bool checkOk = (outNum == static_cast<int64_t>(expectedY.size()));
    for (int64_t i = 0; checkOk && i < outNum; i++) {
        uint32_t gotBits = 0;
        uint32_t expBits = 0;
        memcpy(&gotBits, &resultData[i], sizeof(gotBits));
        memcpy(&expBits, &expectedY[i], sizeof(expBits));
        checkOk = (gotBits == expBits) && (countsData[i] == expectedCounts[i]);
    }
    if (!checkOk) {
        LOG_PRINT("check result failed, expected y = [1, +0, 2, 3] (bits 0x3F800000/0x00000000/0x40000000/0x40400000),"
                  " counts = [1, 3, 2, 2]
");
        return 1;
    }
    LOG_PRINT("check result success: y keeps the first element of each consecutive group (Pre semantics),"
              " +0/-0 group keeps leading +0
");

    // 7. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(self);
    aclDestroyTensor(valueOut);
    aclDestroyTensor(inverseOut);
    aclDestroyTensor(countsOut);

    // 8.释放device资源，需要根据具体API的接口定义修改
    aclrtFree(selfDeviceAddr);
    aclrtFree(valueDeviceAddr);
    aclrtFree(inverseDeviceAddr);
    aclrtFree(countsDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
