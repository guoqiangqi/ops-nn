# aclnnGroupedSituMxQuant

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term>     |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：稀疏 SiTU 激活（gate/up 拆分，expert_tokens 决定有效行数）与
  MXFP8（e4m3fn，group_size=32）尾轴动态量化融合。对输入 x 每行的前半（gate）与
  后半（up）做 SiTU 激活，再按 32 元素组做 MX 动态量化，输出 y（FP8_E4M3FN）与逐组
  scale（E8M0，相邻两组交错的 [.., ceil(ceil(EPR/32)/2), 2] 布局）。仅
  sum(expert_tokens)（钳位到总行数）之前的有效行被计算与写出。

- 计算公式：

  $$
  g' = \beta \times \tanh(gate / \beta) \times sigmoid(gate)
  $$

  $$
  u' = \alpha \times \tanh(up / \alpha)
  $$

  $$
  act = g' \times u', \quad y = cast\_to\_fp8\_e4m3fn\_sat(act \times recip(mxscale))
  $$

- 典型示例：x[128, 6144]，expert_tokens[1]=[128]，beta=alpha=1.0，high_precision=false
  → y[128, 3072]（FP8_E4M3FN），mxscale[128, 48, 2]（E8M0）。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnGroupedSituMxQuantGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnGroupedSituMxQuant"接口执行计算。

```Cpp
aclnnStatus aclnnGroupedSituMxQuantGetWorkspaceSize(
    const aclTensor*  x,
    const aclTensor*  expertTokens,
    double            beta,
    double            alpha,
    bool              highPrecision,
    const aclTensor*  yOut,
    const aclTensor*  mxScaleOut,
    uint64_t*         workspaceSize,
    aclOpExecutor**   executor)
```

```Cpp
aclnnStatus aclnnGroupedSituMxQuant(
    void*            workspace,
    uint64_t         workspaceSize,
    aclOpExecutor*   executor,
    aclrtStream      stream)
```

## aclnnGroupedSituMxQuantGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1600px"><colgroup>
  <col style="width: 210px">
  <col style="width: 100px">
  <col style="width: 160px">
  <col style="width: 300px">
  <col style="width: 100px">
  <col style="width: 190px">
  <col style="width: 120px">
  <col style="width: 420px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>类型</th>
      <th>说明</th>
      <th>是否必填</th>
      <th>数据类型（aclDataType）</th>
      <th>数据格式</th>
      <th>取值范围</th>
    </tr></thead>
   <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>aclTensor*</td>
      <td>公式中的输入x，每行前半（gate）与后半（up）拼接。</td>
      <td>必填</td>
      <td>ACL_FLOAT16、ACL_BF16</td>
      <td>ACL_FORMAT_ND</td>
      <td><ul><li>支持1-8维。</li><li>最后一维为2*EPR（gate/up拼接，须为偶数；EPR=x.shape[-1]/2，须为256的倍数且不超过3072，即最后一维为512的倍数且不超过6144）。</li><li>不支持空Tensor。</li></ul></td>
    </tr>
    <tr>
      <td>expertTokens</td>
      <td>输入</td>
      <td>aclTensor*</td>
      <td>各expert的token数，sum(expert_tokens)（钳位到x总行数）决定有效行数。</td>
      <td>必填</td>
      <td>ACL_INT64</td>
      <td>ACL_FORMAT_ND</td>
      <td><ul><li>shape为[E]，E为expert数量。</li><li>不支持空Tensor。</li></ul></td>
    </tr>
    <tr>
      <td>beta</td>
      <td>输入</td>
      <td>double</td>
      <td>SiTU激活gate分支的beta参数。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>必须大于0。默认1.0。</td>
    </tr>
    <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>double</td>
      <td>SiTU激活up分支的alpha参数。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>必须大于0。默认1.0。</td>
    </tr>
    <tr>
      <td>highPrecision</td>
      <td>输入</td>
      <td>bool</td>
      <td>是否保留fp32精度直至最终量化。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td><ul><li>false（默认）：激活结果按输入dtype round-to-input回写（与两小算子链位一致）。</li><li>true：保留fp32精度直至最终量化。</li></ul></td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>输出</td>
      <td>aclTensor*</td>
      <td>量化输出，公式中的y。</td>
      <td>必填</td>
      <td>ACL_FLOAT8_E4M3FN</td>
      <td>ACL_FORMAT_ND</td>
      <td><ul><li>shape为x.shape[:-1]+[EPR]，其中EPR=x.shape[-1]/2。</li></ul></td>
    </tr>
    <tr>
      <td>mxScaleOut</td>
      <td>输出</td>
      <td>aclTensor*</td>
      <td>MX量化的scale（E8M0格式），相邻两组交错的[.., ceil(ceil(EPR/32)/2), 2]布局。</td>
      <td>必填</td>
      <td>ACL_FLOAT8_E8M0</td>
      <td>ACL_FORMAT_ND</td>
      <td><ul><li>shape为x.shape[:-1]+[ceil(ceil(EPR/32)/2), 2]，其中EPR=x.shape[-1]/2。</li></ul></td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>uint64_t*</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>aclOpExecutor**</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  - ACLNN_SUCCESS：调用成功。
  - ACLNN_ERR_PARAM_NULLPTR（161001）：必填参数为空。
  - ACLNN_ERR_PARAM_INVALID（161002）：dtype/shape/attr校验失败（末维偶数、%512、≤6144、
    beta/alpha > 0、dtype组合、空Tensor等确定性校验在本层拦截，快速失败）。

## aclnnGroupedSituMxQuant

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1600px"><colgroup>
  <col style="width: 210px">
  <col style="width: 100px">
  <col style="width: 160px">
  <col style="width: 300px">
  <col style="width: 100px">
  <col style="width: 190px">
  <col style="width: 120px">
  <col style="width: 420px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>类型</th>
      <th>说明</th>
      <th>是否必填</th>
      <th>数据类型（aclDataType）</th>
      <th>数据格式</th>
      <th>取值范围</th>
    </tr></thead>
   <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>void*</td>
      <td>在Device侧申请的workspace内存地址。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>uint64_t</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnGroupedSituMxQuantGetWorkspaceSize获取。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>aclOpExecutor*</td>
      <td>op执行器，包含了算子计算流程。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>aclrtStream</td>
      <td>指定执行任务的Stream。</td>
      <td>必填</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性 shape/attr 约束（末维偶数、EPR % 256 == 0、EPR ≤ 3072、beta/alpha > 0、
  dtype 组合）在 aclnn 外层校验拦截（错误码 161002）；图模式（GE 成图）路径不经过
  该层，由 tiling 同口径兜底。
- 有效行数 validRows = min(sum(expert_tokens), x 总行数)，仅前 validRows 行的 y/mxscale
  被写出，其余行内容为输出 buffer 的未定义值。
- 非连续输入由算子定义侧 AutoContiguous 自动处理。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include <cstring>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_situ_mx_quant.h"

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

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

uint16_t FloatToBf16Bits(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 典型示例：x[128, 6144]，expertTokens[1]=[128]，beta=alpha=1.0
    // EPR = x最后一维/2 = 3072，group数 = ceil(3072/32) = 96
    std::vector<int64_t> xShape = {128, 6144};
    std::vector<int64_t> expertTokensShape = {1};
    std::vector<int64_t> yShape = {128, 3072};
    std::vector<int64_t> mxscaleShape = {128, 48, 2};

    // 生成BF16输入数据
    std::vector<uint16_t> xHostData(GetShapeSize(xShape));
    for (int64_t i = 0; i < GetShapeSize(xShape); i++) {
        float val = ((i * 17 + 3) % 200 - 100) / 50.0f;
        xHostData[i] = FloatToBf16Bits(val);
    }
    // 1个expert共128个token，sum(expertTokens)=128与x总行数相等，全部行有效
    std::vector<int64_t> expertTokensHostData = {128};
    std::vector<uint8_t> yHostData(GetShapeSize(yShape), 0);
    std::vector<uint8_t> mxscaleHostData(GetShapeSize(mxscaleShape), 0);

    void* xDeviceAddr = nullptr;
    void* expertTokensDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* expertTokens = nullptr;
    aclTensor* y = nullptr;
    aclTensor* mxscale = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expertTokensHostData, expertTokensShape, &expertTokensDeviceAddr,
                          aclDataType::ACL_INT64, &expertTokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double beta = 1.0;
    double alpha = 1.0;
    bool highPrecision = false;

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnGroupedSituMxQuant第一段接口
    ret = aclnnGroupedSituMxQuantGetWorkspaceSize(x, expertTokens, beta, alpha, highPrecision,
                                                  y, mxscale, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedSituMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnGroupedSituMxQuant第二段接口
    ret = aclnnGroupedSituMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedSituMxQuant failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. （可选）数据比对：将device侧结果拷贝至host侧，与golden数据比对（比对骨架，
    // golden数据可通过CPU参考实现生成，完整比对逻辑参见examples/arch35/test_aclnn_grouped_situ_mx_quant.cpp）
    auto yResultSize = GetShapeSize(yShape);
    auto mxscaleResultSize = GetShapeSize(mxscaleShape);
    std::vector<uint8_t> yGolden(yResultSize, 0); // 需替换为CPU参考实现生成的golden数据
    std::vector<uint8_t> mxscaleGolden(mxscaleResultSize, 0); // 需替换为CPU参考实现生成的golden数据
    std::vector<uint8_t> yResult(yResultSize, 0);
    ret = aclrtMemcpy(yResult.data(), yResult.size(), yDeviceAddr, yResultSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yResult from device to host failed. ERROR: %d\n", ret); return ret);
    std::vector<uint8_t> mxscaleResult(mxscaleResultSize, 0);
    ret = aclrtMemcpy(mxscaleResult.data(), mxscaleResult.size(), mxscaleDeviceAddr, mxscaleResultSize,
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscaleResult from device to host failed. ERROR: %d\n", ret); return ret);
    int64_t yMismatch = 0;
    for (int64_t i = 0; i < yResultSize; i++) {
        if (yResult[i] != yGolden[i]) {
            yMismatch++;
        }
    }
    LOG_PRINT("y mismatch count: %lld\n", static_cast<long long>(yMismatch));
    int64_t mxscaleMismatch = 0;
    for (int64_t i = 0; i < mxscaleResultSize; i++) {
        if (mxscaleResult[i] != mxscaleGolden[i]) {
            mxscaleMismatch++;
        }
    }
    LOG_PRINT("mxscale mismatch count: %lld\n", static_cast<long long>(mxscaleMismatch));

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(x);
    aclDestroyTensor(expertTokens);
    aclDestroyTensor(y);
    aclDestroyTensor(mxscale);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(xDeviceAddr);
    aclrtFree(expertTokensDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
