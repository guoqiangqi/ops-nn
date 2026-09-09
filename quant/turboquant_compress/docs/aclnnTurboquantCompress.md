# aclnnTurboquantCompress

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/quant/turboquant_compress)

## 产品支持情况

<!-- npu="950" id1 -->

- <term>Ascend 950PR/Ascend 950DT</term>：不支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2 推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas 推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas 训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

将MLA推理的KV latent压缩为TurboQuant 4bit slot。`outputMode=0`输出320字节原始范数布局，`outputMode=1`输出258字节码本范数修正布局。

对每个token计算范数并归一化，使用16个升序码本中心的15个相邻中点边界得到4bit索引，再将相邻两个索引打包为一个字节。

$$
norm_i = \sqrt{\sum_{d=0}^{511} latent_{i,d}^{2} + \epsilon}, \qquad
u_{i,d} = latent_{i,d} \times \frac{1}{norm_i}, \qquad \epsilon = 10^{-16}
$$

$$
nibble_{i,d} = \sum_{b=0}^{14}\left[u_{i,d} \ge \frac{centroids_b + centroids_{b+1}}{2}\right]
$$

$$
out_{i,k} = nibble_{i,2k}\;|\;(nibble_{i,2k+1} \ll 4), \qquad 0 \le k < 256
$$

$$
scale_i = \begin{cases}
norm_i, & outputMode = 0, \\
\displaystyle\frac{norm_i}{\sqrt{\sum_{d=0}^{511} centroids_{nibble_{i,d}}^{2} + \epsilon}}, & outputMode = 1.
\end{cases}
$$

其中，`i`为token索引，`d`为latent维度索引，`b`为码本边界索引，`k`为输出字节索引，方括号表示条件成立时取1、否则取0。平方和、归一化和scale修正使用FLOAT32计算，scale最终转换为FLOAT16存储。

| 输出模式 | 每个slot的字节数 | 字节布局 |
| --- | --- | --- |
| 0 | 320 | `[0, 256)`存放索引，低4bit对应偶数维；`[256, 258)`存放小端FLOAT16 scale；`[258, 320)`填0。 |
| 1 | 258 | `[0, 256)`存放同样的索引；`[256, 258)`存放小端FLOAT16修正scale，无填充。 |

公式中的`out`对应算子输出`slot`，由调用方预先分配。

## 函数原型

本算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnTurboquantCompressGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnTurboquantCompress”接口执行计算。

```cpp
aclnnStatus aclnnTurboquantCompressGetWorkspaceSize(
    const aclTensor *latent,
    const aclTensor *centroids,
    int64_t outputMode,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

```cpp
aclnnStatus aclnnTurboquantCompress(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

## aclnnTurboquantCompressGetWorkspaceSize

**参数说明**

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度(shape) | 非连续Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| latent（const aclTensor*） | 输入 | 待压缩的KV latent，对应公式中的`latent`。 | 支持`numTokens=0`的空Tensor；末维固定为512，输入已旋转且未归一化。 | FLOAT32 | ND | [numTokens, 512] | √ |
| centroids（const aclTensor*） | 输入 | 4bit量化码本，对应公式中的`centroids`。 | 不支持空Tensor；元素总数为16，按展平顺序升序排列。 | FLOAT32 | ND | 元素总数为16，推荐[16] | √ |
| outputMode（int64_t） | 输入 | 输出模式，对应公式中的`outputMode`。 | 必须显式传入0或1；C接口没有默认实参。0存储原始范数，1存储修正scale。 | INT64 | - | - | - |
| out（const aclTensor*） | 输出 | 压缩后的slot，对应公式中的`out`。 | 由调用方分配；`numTokens=0`时为空Tensor。`slotSize`在模式0为320、模式1为258。 | UINT8 | ND | [numTokens, slotSize] | × |
| workspaceSize（uint64_t*） | 输出 | 返回Device侧所需workspace大小，单位为字节。 | 传入有效指针。 | - | - | - | - |
| executor（aclOpExecutor**） | 输出 | 返回包含算子计算流程的执行器。 | 传入有效指针。 | - | - | - | - |

**返回值**

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

第一段接口完成入参校验和执行流程准备。参数异常说明表见下文，调用方应同时读取`aclGetRecentErrMsg`获取原因。

| 返回码 | 错误码 | 描述 |
| --- | --- | --- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | `latent`、`centroids`或`out`为空指针。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | 输入输出数据类型不在接口支持范围内。 |
| ACLNN_ERR_INNER_TILING_ERROR | 561002 | `latent`不是2维、末维不为512、`centroids`元素总数不为16，或`outputMode`不为0或1，导致执行流程准备失败。 |

以上异常已在CANN 9.1.0下直接调用第一段接口核对。输出shape匹配关系和码本有序性不能依赖接口校验，必须由调用方保证；不同CANN版本的详细诊断以实际返回码和错误信息为准。

## aclnnTurboquantCompress

**参数说明**

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| workspace | 输入 | Device侧workspace地址，大小为0时可传入空指针。 |
| workspaceSize | 输入 | 第一段接口返回的workspace大小，单位为字节。 |
| executor | 输入 | 第一段接口返回的执行器。 |
| stream | 输入 | 执行任务的Stream。 |

**返回值**

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnTurboquantCompress默认确定性实现。同一平台、设备、软件版本和相同输入下重复计算结果一致，不保证跨后端按位一致。
- 本接口用于推理场景；输入输出张量应位于同一设备，输出使用连续ND布局，并与所选模式的shape匹配。

- 用于MLA推理的KV latent压缩。调用方负责signed Hadamard量化基旋转和码本生成，输入应为旋转后且未归一化的latent；算子不执行旋转。正交变换在实数运算下保持L2范数，浮点旋转、归约和归一化仍会产生舍入误差。
- 码本按展平顺序升序排列，算子不执行排序，也不校验码本数值和有序性。调用方应提供有限码本，并保证中点及平方和计算不会溢出；码本拟合的目标分布由调用方决定。
- 有限正常值按相邻中点边界选择最近码本中心，恰好落在中点时取较大索引；超出首末中心范围时取边界索引。浮点计算在边界附近可能影响索引选择。
- 读取方必须使用相同码本、量化基和输出布局；模式1的scale包含码本向量范数修正，不能按模式0的范数语义解码。
- FLOAT16 scale采用最近偶数舍入，最大有限值为65504。接近上界的值可能先舍入为65504，发生转换溢出时存为正无穷，无法恢复原幅值；模式1应检查修正后的scale。有限latent的FLOAT32平方和也可能溢出，不能仅凭输入有限保证输出有限。
- 非有限latent不作特殊修复。在有限且计算不溢出的码本前提下，含NaN的token得到全0索引和NaN scale；含正负无穷且不含NaN的token中，无穷所在维度索引为0，其余有限维度的索引等于满足`0 >= (centroids[b] + centroids[b+1]) / 2`的边界数，scale为正无穷。该边界数取决于码本，不固定为8。
- FLOAT32归约顺序可能与CPU参考实现不同，scale在FLOAT16舍入中点附近可能相差1ULP。跨后端按位一致性需单独验证，不能由同一设备上的重复运行一致性推断。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_turboquant_compress.h"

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

constexpr int64_t NUM_TOKENS = 2;
constexpr int64_t HEAD_DIM = 512;
constexpr int64_t N_CENT = 16;
constexpr int64_t OUTPUT_MODE = 0; // 改为1可验证紧凑布局
constexpr int64_t SLOT_SIZE = OUTPUT_MODE == 0 ? 320 : 258;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<uint8_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    // 只打印首个slot的前8个字节，每个字节承载2个4bit量化值
    for (int64_t i = 0; i < 8; i++) {
        LOG_PRINT("slot[0][%ld] is: %u\n", i, static_cast<uint32_t>(resultData[i]));
    }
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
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
    std::vector<int64_t> latentShape = {NUM_TOKENS, HEAD_DIM};
    std::vector<int64_t> centroidsShape = {N_CENT};
    std::vector<int64_t> slotShape = {NUM_TOKENS, SLOT_SIZE};

    void* latentDeviceAddr = nullptr;
    void* centroidsDeviceAddr = nullptr;
    void* slotDeviceAddr = nullptr;

    aclTensor* latent = nullptr;
    aclTensor* centroids = nullptr;
    aclTensor* slot = nullptr;

    // latent已完成signed Hadamard旋转且未归一化，这里用一个确定性的取值填充
    std::vector<float> latentHostData(NUM_TOKENS * HEAD_DIM);
    for (int64_t i = 0; i < NUM_TOKENS * HEAD_DIM; i++) {
        latentHostData[i] = std::sin(static_cast<float>(i) * 0.01f) / std::sqrt(static_cast<float>(HEAD_DIM));
    }
    // 码本必须升序排列，取值为N(0, 1/HEAD_DIM)上的16个Lloyd-Max中心
    std::vector<float> centroidsHostData = {
        -0.1209128f, -0.0911112f, -0.0711246f, -0.0551360f, -0.0413207f, -0.0287497f, -0.0170049f, -0.0056868f,
        0.0054729f,  0.0168041f,  0.0285761f,  0.0410862f,  0.0549298f,  0.0710182f,  0.0911537f,  0.1203780f};
    std::vector<uint8_t> slotHostData(NUM_TOKENS * SLOT_SIZE, 0);

    // 创建latent aclTensor
    ret = CreateAclTensor(latentHostData, latentShape, &latentDeviceAddr, aclDataType::ACL_FLOAT, &latent);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建centroids aclTensor
    ret = CreateAclTensor(centroidsHostData, centroidsShape, &centroidsDeviceAddr, aclDataType::ACL_FLOAT, &centroids);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建slot aclTensor
    ret = CreateAclTensor(slotHostData, slotShape, &slotDeviceAddr, aclDataType::ACL_UINT8, &slot);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的API名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用aclnnTurboquantCompress第一段接口
    ret = aclnnTurboquantCompressGetWorkspaceSize(
        latent, centroids, OUTPUT_MODE, slot, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTurboquantCompressGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用aclnnTurboquantCompress第二段接口
    ret = aclnnTurboquantCompress(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTurboquantCompress failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    PrintOutResult(slotShape, &slotDeviceAddr);

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(latent);
    aclDestroyTensor(centroids);
    aclDestroyTensor(slot);

    // 7. 释放device资源
    aclrtFree(latentDeviceAddr);
    aclrtFree(centroidsDeviceAddr);
    aclrtFree(slotDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
