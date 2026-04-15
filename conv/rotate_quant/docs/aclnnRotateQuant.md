# aclnnRotateQuant

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/matmul/rotate_quant)

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| Ascend 950PR/Ascend 950DT                   |    ×     |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 |    √     |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 |    √     |
| Atlas 200I/500 A2 推理产品                  |    ×     |
| Atlas 推理系列产品                          |    ×     |
| Atlas 训练系列产品                          |    ×     |

## 功能说明

- 接口功能：对张量x进行旋转变换，再执行对称动态量化。
- 计算公式：

1. 旋转变换

$$
Y = (x.reshape(*,k) @ rotation).reshape(m, n)
$$

其中$\mathbf{x} \in \mathbb{R}^{m \times n}，\mathbf{Y} \in \mathbb{R}^{m \times n}， \mathbb{rotation} \in \mathbb{R}^{k \times k}$。

2. 当指定输出yOut为int8或者quint4x2，进行pertoken量化

缩放因子计算，对于每一行，计算缩放因子：

$$
s_i = \frac{\max_{j \in [0,\ n-1]} |Y_{i,j}|}{C_{\text{MAX}}}
$$

其中：$s_i$ 是第 $i$ 行的缩放因子，$C_{\text{MAX}}$ 是量化范围的最大值，对于 int8：$C_{\text{MAX}} = 127$，对于 quint4x2：$C_{\text{MAX}} = 7$。

量化计算：

$$
y_{i,j} = \frac{Y_{i,j}}{s_i}
$$

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnRotateQuantGetWorkspaceSize”接口获取入参并根据流程计算所需workspace大小，再调用“aclnnRotateQuant”接口执行计算。

```c++
aclnnStatus aclnnRotateQuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *rotation,
  float alpha,
  aclTensor *yOut,
  aclTensor *scaleOut,
  uint64_t *workspaceSize,
  aclOpExecutor **executor)
```

```c++
aclnnStatus aclnnRotateQuant(
  void *workspace,
  uint64_t workspaceSize,
  aclOpExecutor *executor,
  aclrtStream stream)
```

## aclnnRotateQuantGetWorkspaceSize

- **参数说明**
  
  <table style="undefined;table-layout: fixed; width: 1461px"><colgroup>
  <col style="width: 162px">
  <col style="width: 121px">
  <col style="width: 332px">
  <col style="width: 169px">
  <col style="width: 275px">
  <col style="width: 118px">
  <col style="width: 138px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待旋转量化的输入张量</td>
      <td>必选参数，数据类型支持FLOAT16、BFLOAT16，支持非连续Tensor，不支持空Tensor</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rotation</td>
      <td>输入</td>
      <td>旋转矩阵</td>
      <td>必选参数，数据类型与x保持一致，支持非连续Tensor，不支持空Tensor</td>
      <td>BFLOAT16、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
  <tr>
      <td>alpha</td>
      <td>输入</td>
      <td>clamp需要限制的范围的缩放系数</td>
      <td>默认为0.0，不做clamp处理</td>
      <td>float</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>输出</td>
      <td>量化后的输出张量</td>
      <td>输出Tensor需预先分配，数据类型支持INT8、INT32、FLOAT4_E2M1</td>
      <td>INT8、INT32、FLOAT4_E2M1</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut</td>
      <td>输出</td>
      <td>动态量化计算出的缩放系数</td>
      <td>输出Tensor需预先分配，数据类型为FLOAT32、FLOAT8_E8M0</td>
      <td>FLOAT32、FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1</td>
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
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **返回值**
  
  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。
  
  第一段接口完成入参校验，出现以下场景时报错：
  
  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 288px">
  <col style="width: 125px">
  <col style="width: 742px">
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
      <td>x、rotation或yOut、scaleOut是空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>x和rotation的数据类型和格式不在支持的范围内。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561001</td>
      <td>内部创建OpExecutor执行器失败。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561003</td>
      <td>内部算子调用或数据拷贝操作失败。</td>
    </tr>  
  </tbody>
  </table>

## aclnnRotateQuant

- **参数说明**
  
  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 173px">
  <col style="width: 133px">
  <col style="width: 849px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnMatrixTransformRopeGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream流。</td>
    </tr>
  </tbody>
  </table>
- **返回值**
  
  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：
  - x的shape为(M, N)，rotation的shape为(K, K)。
  - rotation的shape必须是方阵(K, K)。
  - x第二维的长度(N)必须是K的整数倍，N必须可以整除8。
  - 当yOut的输出类型为int8时，y的shape必须和x相同(M, N)。
  - 当yOut的输出类型为int32时，y的shape必须为(M, N//8)。
  - x和rotation的数据类型必须相同。
  - scaleOut的shape必须是(M)。
  - N的范围为[128, 16000]；K的范围为[16, 1024]；M最小值为1024；M * (N / K) ≥ 9216。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_convrot_quant.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto dim : shape) {
        shape_size *= dim;
    }
    return shape_size;
}

int CreateAclTensorBf16(const std::vector<uint16_t>& hostData,
                        const std::vector<int64_t>& shape,
                        void** deviceAddr,
                        aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(uint16_t);  // BF16 = 2 bytes
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_BF16,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

int CreateAclTensorInt8(const std::vector<int64_t>& shape,
                        void** deviceAddr,
                        aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(int8_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, nreturn ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_INT8,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

int CreateAclTensorFloat(const std::vector<int64_t>& shape,
                         void** deviceAddr,
                         aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

int InitAcl(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return ACL_SUCCESS;
}

std::vector<uint16_t> GenerateRandomBf16Data(int64_t size, unsigned int seed = 42) {
    std::vector<uint16_t> data(size);
    std::mt19937 gen(seed);

    for (int64_t i = 0; i < size; i++) {
        int sign = (gen() % 2) ? 0x8000 : 0;
        int exp = 0x3F00;0
        int mant = gen() % 128;
        data[i] = sign | exp | mant;
    }
    return data;
}

std::vector<uint16_t> GenerateIdentityMatrix(int64_t K, int64_t N) {
    std::vector<uint16_t> matrix(K * N, 0);  // BF16 的 0 = 0x0000

    uint16_t bf16_one = 0x3F80;

    for (int64_t i = 0; i < K && i < N; i++) {
        matrix[i * N + i] = bf16_one;
    }
    return matrix;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t M = 128;   
    int64_t K = 64;    
    int64_t N = 32;     

    std::vector<int64_t> xShape = {M, K};    
    std::vector<int64_t> rotShape = {K, N};   
    std::vector<int64_t> yShape = {M, N};     
    std::vector<int64_t> scaleShape = {M};     

    auto xData = GenerateRandomBf16Data(M * K, 42);
    auto rotData = GenerateIdentityMatrix(K, N); 

    void* xDeviceAddr = nullptr;
    void* rotDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* rotTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* scaleTensor = nullptr;

    ret = CreateAclTensorBf16(xData, xShape, &xDeviceAddr, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorBf16(rotData, rotShape, &rotDeviceAddr, &rotTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorInt8(yShape, &yDeviceAddr, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorFloat(scaleShape, &scaleDeviceAddr, &scaleTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnConvRotQuantGetWorkspaceSize(xTensor, rotTensor, yTensor, scaleTensor,
                                              &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnConvRotQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t yResultSize = GetShapeSize(yShape) * sizeof(int8_t);
    std::vector<int8_t> yResult(yResultSize);
    ret = aclrtMemcpy(yResult.data(), yResultSize, yDeviceAddr, yResultSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t scaleResultSize = GetShapeSize(scaleShape) * sizeof(float);
    std::vector<float> scaleResult(scaleResultSize / sizeof(float));
    ret = aclrtMemcpy(scaleResult.data(), scaleResultSize, scaleDeviceAddr, scaleResultSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclDestroyTensor(xTensor);
    aclDestroyTensor(rotTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(scaleTensor);
    aclrtFree(xDeviceAddr);
    aclrtFree(rotDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
