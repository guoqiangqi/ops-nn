# aclnnAntiHiF4Quant

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/9.2.0/quant/anti_hi_f4_quant)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT</term>                                   |    √     |
| <term>Ascend 950PR/Ascend 950DT</term>                       |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 接口功能：将HiFloat4（S1P2编码，4-bit）量化数据通过三层缩放因子（Ea/Eb/Ec）反量化为高精度浮点格式（FLOAT16或BFLOAT16）。

- 计算公式：

  HiF4反量化采用三层缩放因子还原原始数值：
  $$
  y = \text{element\_value} \times E_a \times 2^{(\text{ec\_bit} + \text{eb\_bit})}
  $$

  等价展开：
  $$
  y = \text{element\_value} \times E_c \times E_b \times E_a
  $$

  其中：
  - $y$：反量化后的输出张量（FLOAT16或BFLOAT16）
  - $\text{element\_value}$：S1P2(E1M2)解码后的元素值
  - $E_a$：Block Scale（E6M2格式，8-bit），`Ea = (1 + M × 0.25) × 2^(E - 48)`
  - $E_b$：Sub-block Scale（E1M0格式，1-bit），取值{1, 2}
  - $E_c$：Micro-block Scale（E1M0格式，1-bit），取值{1, 2}
  - $\text{ec\_bit} + \text{eb\_bit}$：E1M0 bit之和，取值{0, 1, 2}，故 $E_c \times E_b = 2^{(\text{ec\_bit} + \text{eb\_bit})} \in \{1, 2, 4\}$

  S1P2(E1M2)解码公式（支持Normal和Subnormal数）：
  $$
  \text{value} = (-1)^S \times (P + M \times 0.25)
  $$

  其中 $S \in \{0,1\}$，$P \in \{0,1\}$（P=1为Normal数，P=0为Subnormal数），$M \in \{0,1,2,3\}$。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnAntiHiF4QuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnAntiHiF4Quant"接口执行计算。

```cpp
aclnnStatus aclnnAntiHiF4QuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *scale,
  int64_t          dstType,
  aclTensor       *y,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnAntiHiF4Quant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAntiHiF4QuantGetWorkspaceSize

- **参数说明：**
  <table>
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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>输入张量，HiF4量化数据（S1P2编码）。</td>
      <td><ul><li>不支持空Tensor；</li><li>量化轴元素数必须为64的倍数；</li><li>尾轴必须为偶数（S1P2打包要求：每2个4-bit元素=1个UINT8字节）。</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>2-7维</td>
      <td>x</td>
    </tr>
    <tr>
      <td>scale（aclTensor*）</td>
      <td>输入</td>
      <td>HiF4三层缩放因子，包含Ea、Eb、Ec的组合。</td>
      <td><ul><li>不支持空Tensor；</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>3-8维（rank(x)+1维，来自DynamicHiF4Quant的scale输出）</td>
      <td>x</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>输出数据类型，决定反量化后的目标数据类型。</td>
      <td><ul><li>取值{1, 27}；</li><li>1=FLOAT16（DT_FLOAT16）；</li><li>27=BFLOAT16（DT_BF16）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>标量</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y（aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，反量化后的数据。</td>
      <td><ul><li>不支持空Tensor；</li><li>shape与x一致；</li><li>数据类型由dstType决定。</li></ul></td>
      <td>FLOAT16、BF16</td>
      <td>ND</td>
      <td>与x一致</td>
      <td>x</td>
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

  第一段接口完成入参校验，出现以下场景时报错：

  <table>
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
      <td>x、scale、y是空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="1">161002</td>
      <td>x、scale、y的数据类型不在支持范围之内。</td>
    </tr>
    <tr>
      <td rowspan="3">561002</td>
      <td>dstType取值不在{1, 27}范围内。</td>
    </tr>
    <tr>
      <td>x、scale或y的shape不满足校验条件（x的-1轴和-2轴是非64的倍数，scale shape与x不匹配等）。</td>
    </tr>
    <tr>
      <td>y的dtype与dstType不一致。</td>
    </tr>
  </tbody>
  </table>

## aclnnAntiHiF4Quant

- **参数说明：**
  <table>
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnAntiHiF4QuantGetWorkspaceSize获取。</td>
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

- **量化模式**：仅支持PER_CHANNEL（尾轴量化）和PER_HEAD（倒数第二轴量化）两种模式，根据scale的shape自动判定
- **HiF4Scale存储结构**（HIFLOAT4_SCALE类型，物理存储为float32，4 bytes/element）：
  - PER_CHANNEL模式（axis=-1）：scale shape = [x[0], ..., x[n-2], ceil(x[-1]/64), 1]，来自DynamicHiF4Quant(axis=-1)的输出
  - PER_HEAD模式（axis=-2）：scale shape = [x[0], ..., ceil(x[-2]/64), x[-1], 1]，来自DynamicHiF4Quant(axis=-2)的输出
- 关于x、scale、y的shape约束说明如下：
  - x的最后一维和倒数第二维都必须为64的倍数（HiF4 Block粒度约束）
  - y.shape与x.shape一致
  - x维度范围为[2, 7]维
- 确定性说明：aclnnAntiHiF4Quant默认确定性实现

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_anti_hi_f4_quant.h"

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
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnAntiHiF4QuantTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // PER_CHANNEL模式示例: x shape [2, 128], scale shape [2, 2, 1]
    // x有128个HiFloat4元素(物理存储为128/2=64个UINT8字节，每行)，共2行
    // scale来自DynamicHiF4Quant(axis=-1)输出，shape=[x_shape..., ceil(x[-1]/64), 1]=[2, 2, 1]
    std::vector<int64_t> xShape = {64, 128};
    std::vector<int64_t> scaleShape = {64, 2, 1};  // ceil(128/64) = 2, appended 1
    std::vector<int64_t> yShape = {64, 128};
    void* xDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* y = nullptr;

    // x: HIFLOAT4, each element 4-bit (0.5 byte), packed as uint8
    // xElementNum = 2*128 = 256, xBytes = 256/2 = 128 bytes
    int64_t xElementNum = GetShapeSize(xShape);
    size_t xBytes = xElementNum / 2;
    std::vector<uint8_t> xHostData(xBytes, 0);

    // scale: HIFLOAT4_SCALE, 本质float32 (4 bytes/element)
    // scaleShape = {2, 2, 1}, total elements = 2*2*1 = 4
    int64_t scaleElementNum = GetShapeSize(scaleShape);
    size_t scaleBytes = scaleElementNum * sizeof(float);
    std::vector<float> scaleHostData(scaleElementNum, 0.0f);

    // y: FP16, 2*128 elements, each 2 bytes
    int64_t yElementNum = GetShapeSize(yShape);
    size_t yBytes = yElementNum * sizeof(uint16_t);
    std::vector<uint16_t> yHostData(yElementNum, 0);

    ret = aclrtMalloc(&xDeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(xDeviceAddr, xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&scaleDeviceAddr, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc scale failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(scaleDeviceAddr, scaleBytes, scaleHostData.data(), scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy scale failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&yDeviceAddr, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc y failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(yDeviceAddr, yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy y failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> xStrides = {128, 1};
    std::vector<int64_t> scaleStrides = {2, 1, 1};
    std::vector<int64_t> yStrides = {128, 1};

    x = aclCreateTensor(
        xShape.data(), xShape.size(), aclDataType::ACL_HIFLOAT4, xStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, xShape.data(), xShape.size(), xDeviceAddr);
    CHECK_RET(x != nullptr, LOG_PRINT("aclCreateTensor x failed.\n"); return 1);

    scale = aclCreateTensor(
        scaleShape.data(), scaleShape.size(), aclDataType::ACL_HIFLOAT4_SCALE, scaleStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDeviceAddr);
    CHECK_RET(scale != nullptr, LOG_PRINT("aclCreateTensor scale failed.\n"); return 1);

    y = aclCreateTensor(
        yShape.data(), yShape.size(), aclDataType::ACL_FLOAT16, yStrides.data(), 0,
        aclFormat::ACL_FORMAT_ND, yShape.data(), yShape.size(), yDeviceAddr);
    CHECK_RET(y != nullptr, LOG_PRINT("aclCreateTensor y failed.\n"); return 1);

    int64_t dstType = 1;  // 1=FLOAT16, 27=BFLOAT16

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnAntiHiF4Quant第一段接口
    ret = aclnnAntiHiF4QuantGetWorkspaceSize(x, scale, dstType, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAntiHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // 调用aclnnAntiHiF4Quant第二段接口
    ret = aclnnAntiHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAntiHiF4Quant failed. ERROR: %d\n", ret); return ret);

    // （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 获取输出的值，将device侧内存上的结果拷贝至host侧
    // Copy out y: FLOAT16
    std::vector<uint16_t> yResultData(yElementNum, 0);
    ret = aclrtMemcpy(yResultData.data(), yBytes, yDeviceAddr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("---- y result (FLOAT16) ----\n");
    for (int64_t i = 0; i < yElementNum; i++) {
        LOG_PRINT("y[%ld] is: %d\n", i, yResultData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnAntiHiF4QuantTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAntiHiF4QuantTest failed. ERROR: %d\n", ret);
                   return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
