# aclnnGroupedDynamicHiF4Quant

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- 接口功能：对输入张量进行基于HiF4（HiFloat4）量化规范的动态量化，采用三层分层缩放架构（Block=64 + Sub-block=8 + Micro-block=4）。

- 计算公式：
  - 将输入x在第0维上先按照groupIndex进行分组，每个group内按64个数为一组（Block），计算出该组对应的三层缩放因子Ea、Eb、Ec，计算公式为下面公式(1)~(6)。

  1. 每4个元素取最大绝对值：
  $$
  max\_per4 = \max_{i \in [1,4]} |x_i| \tag{1}
  $$

  2. 每8个元素取最大绝对值（由两个per4归约）：
  $$
  max\_per8 = \max(max\_per4_a, max\_per4_b) \tag{2}
  $$

  3. 每64个元素取最大绝对值（由8个per8归约），计算Block Scale（Ea，E6M2格式）：
  $$
  Ea = cast\_to\_e6m2(max\_per8_{max} \times \frac{1}{7}) \tag{3}
  $$

  4. 计算Sub-block Scale（Eb，E1M0格式，8元素共享）：
  $$
  Eb = \begin{cases} 1, & \text{if } max\_per8 / Ea \ge 4 \\ 0.5, & \text{otherwise} \end{cases} \tag{4}
  $$

  5. 计算Micro-block Scale（Ec，E1M0格式，4元素共享）：
  $$
  Ec = \begin{cases} 1, & \text{if } max\_per4 \times Eb / Ea \ge 2 \\ 0.5, & \text{otherwise} \end{cases} \tag{5}
  $$

  6. 最终量化输出：
  $$
  P_i = cast\_to\_hif4(x_i \times Ec \times Eb \times (1/Ea)), \quad i \in block \tag{6}
  $$

  量化后的P<sub>i</sub>按对应的x<sub>i</sub>的位置组成输出y，Ea/Eb/Ec按三层拼接打包后按对应的groupIndex分组组成输出scale。

  其中：
  - Ea: Block Scale，E6M2格式（8-bit），64元素共享
  - Eb: Sub-block Scale，E1M0格式（1-bit），8元素共享
  - Ec: Micro-block Scale，E1M0格式（1-bit），4元素共享

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnGroupedDynamicHiF4QuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnGroupedDynamicHiF4Quant"接口执行计算。

```Cpp
aclnnStatus aclnnGroupedDynamicHiF4QuantGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* group_index,
    int64_t scale_alg,
    const aclTensor* y,
    const aclTensor* scale,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
```

```Cpp
aclnnStatus aclnnDynamicHiF4Quant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
```

## aclnnGroupedDynamicHiF4QuantGetWorkspaceSize

- **参数说明**：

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
      <td>x (aclTensor*)</td>
      <td>输入</td>
      <td>表示算子输入的Tensor。计算公式中的输入x。</td>
      <td>支持空Tensor。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndex (aclTensor*)</td>
      <td>输入</td>
      <td>量化分组的起始索引。</td>
      <td><ul><li>不支持空Tensor。</li><li>索引要求大于等于0，且非递减，并且最后一个数需要与x的第一个维度大小相等。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleAlg</td>
      <td>输入</td>
      <td>Eb/Ec缩放因子比较阈值选择。</td>
      <td><ul><li>可选值0、1，默认0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。</li></ul></td>
      <td>INT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>输出</td>
      <td>表示量化后的输出Tensor。对应公式中的y。</td>
      <td><ul><li>支持空Tensor。</li><li>shape的维度与x保持一致。</li><li>数据类型支持HIFLOAT4。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scale (aclTensor*)</td>
      <td>输出</td>
      <td>三层缩放因子拼接输出</td>
      <td><ul><li>支持空Tensor。</li><li>假设x的shape为 [m,n]，groupedIndex的shape为 [g]，则scale的shape为 [(floor(m/64)+g),n,1]。</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>3</td>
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

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1048px"><colgroup>
  <col style="width: 319px">
  <col style="width: 108px">
  <col style="width: 621px">
  </colgroup>
  <thead>
  <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
  </tr></thead>
  <tbody>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
  </tr>
  <tr>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>x、groupIndex、y、scale的数据类型不在支持的范围之内。</td>
  </tr>
  <tr>
    <td>scale不支持非连续的Tensor。</td>
  </tr>
  <tr>
      <td>scale_alg取值不是0或1。</td>
  </tr>
  <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">561002</td>
      <td>x、groupIndex、y、scale的shape不满足校验条件。</td>
  </tr>
  <tr>
  </tr>
  <tr>
    <td>x、groupIndex、y和scale的维度不在支持的范围之内。</td>
  </tr>
  <tr>
    <td rowspan="6">ACLNN_ERR_RUNTIME_ERROR</td>
    <td rowspan="6">361001</td>
    <td>当前平台不在支持的平台范围内。</td>
  </tr>
  </tbody>
  </table>

## aclnnGroupedDynamicHiF4Quant

- **参数说明**：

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGroupedDynamicHiF4QuantGetWorkspaceSize获取。</td>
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

## 约束说明

- aclnnGroupedDynamicHIF4Quant默认确定性实现。
- 输入x的尾轴（-1轴）大小必须为64的倍数
- scale_alg仅支持0和1，默认0。0=mte_first（有偏，建议PTQ推理场景使用）；1=unbiased（无偏，建议训练场景使用）。
- 输出y为HIFLOAT4格式（S1P2），每2个4-bit元素打包为1个uint8
- 输出scale为HIFLOAT4_SCALE格式，存储打包的三层缩放因子（每Block 4字节：Ea + Eb + Ec打包）

## 调用示例

 示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_dynamic_hi_f4_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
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
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnGroupedDynamicHiF4QuantTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> xShape = {1, 64};
    std::vector<int64_t> groupedIndexShape = {1};
    std::vector<int64_t> yOutShape = {1, 64};
    std::vector<int64_t> scaleOutShape = {1, 64, 1};
    void* xDeviceAddr = nullptr;
    void* groupedIndexDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* scaleOutDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* groupedIndex = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* scaleOut = nullptr;
    // 对应BF16的值(1, 1, 1, 1)
    std::vector<uint16_t> xHostData = {{16256}, {16256}, {16256}, {16256}, {16256}, {16256}, {16256}, {16256}};

    std::vector<uint32_t> groupedIndexHostData = {1};
    // 对应float8_e4m3的值(0, 4, 32, 256)
    std::vector<uint8_t> yOutHostData = {{102}, {102}, {102}, {101}};
    // 对应float8_e8m0的值(2)
    std::vector<float> scaleOutHostData = {{128}};
    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(x, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建groudedIndex aclTensor
    ret = CreateAclTensor(
        groupedIndexHostData, groupedIndexShape, &groupedIndexDeviceAddr, aclDataType::ACL_INT32, &groupedIndex);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> groupedIndexTensorPtr(groupedIndex, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> groupedIndexDeviceAddrPtr(groupedIndexDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建yOut aclTensor
    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_HIFLOAT4, &yOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yOutTensorPtr(yOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yOutDeviceAddrPtr(yOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建scaleOut aclTensor
    ret = CreateAclTensor(
        scaleOutHostData, scaleOutShape, &scaleOutDeviceAddr, aclDataType::ACL_HIFLOAT4_SCALE, &scaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> scaleOutTensorPtr(scaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> scaleOutDeviceAddrPtr(scaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    int64_t scaleAlg = 0;

    // 调用aclnnGroupedDynamiHiF4Quant第一段接口
    ret = aclnnGroupedDynamicHiF4QuantGetWorkspaceSize(x, groupedIndex, scaleAlg, yOut, scaleOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedDynamicHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // 调用aclnnGroupedDynamicHiF4Quant第二段接口
    ret = aclnnGroupedDynamicHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedDynamicHiF4Quant failed. ERROR: %d\n", ret); return ret);

    // （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(yOutShape);
    std::vector<uint8_t> yOutData(size, 0); // C语言中无法直接打印fp4的数据，需要用uint8读出来，自行通过二进制转成fp4
    ret = aclrtMemcpy(
        yOutData.data(), yOutData.size() * sizeof(yOutData[0]), yOutDeviceAddr, size * sizeof(yOutData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("y[%ld] is: %d\n", i, yOutData[i]);
    }
    size = GetShapeSize(scaleOutShape);
    std::vector<uint8_t> scaleOutData(
        size, 0); // C语言中无法直接打印fp8的数据，需要用uint8读出来，自行通过二进制转成fp8
    ret = aclrtMemcpy(
        scaleOutData.data(), scaleOutData.size() * sizeof(scaleOutData[0]), scaleOutDeviceAddr,
        size * sizeof(scaleOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scaleOut from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("scaleOut[%ld] is: %d\n", i, scaleOutData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnGroupedDynamicHiF4QuantTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedDynamicHiF4QuantTest failed. ERROR: %d\n", ret);
                   return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
