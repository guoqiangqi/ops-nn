# aclnnLayerNormalizationGrad


## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |

## 功能说明

计算层归一化（Layer Normalization）的反向梯度。层归一化对每个样本独立归一化，常用于Transformer等架构中。

数学公式：
- x_hat[i] = (x[i] - mean[i]) * rstd[i]
- dxhat[i] = dy[i] * gamma
- ds[i] = sum(dxhat[i] * x_hat[i])
- db[i] = sum(dxhat[i])
- dx[i] = rstd[i] * (dxhat[i] - (db[i] + ds[i] * x_hat[i]) / D)
- dgamma = sum(dy * x_hat, axis=0)
- dbeta = sum(dy, axis=0)

其中：
- `dy`：上游梯度，shape [N, D]
- `x`：前向输入，shape [N, D]
- `gamma`：缩放参数，shape [D]
- `mean`：前向保存的均值，shape [N]
- `rstd`：前向保存的 1/sqrt(var+eps)，shape [N]

## 函数原型

每个算子分为[两段式接口](../../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnLayerNormalizationGradGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnLayerNormalizationGrad"接口执行计算。

```Cpp
aclnnStatus aclnnLayerNormalizationGradGetWorkspaceSize(
    const aclTensor* dy,
    const aclTensor* x,
    const aclTensor* gamma,
    const aclTensor* mean,
    const aclTensor* rstd,
    aclTensor*       dx,
    aclTensor*       dgamma,
    aclTensor*       dbeta,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnLayerNormalizationGrad(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnLayerNormalizationGradGetWorkspaceSize

- **参数说明**：

    </style>
    <table class="tg" style="undefined;table-layout: fixed; width: 1547px"><colgroup>
    <col style="width: 217px">
    <col style="width: 120px">
    <col style="width: 280px">
    <col style="width: 350px">
    <col style="width: 200px">
    <col style="width: 115px">
    <col style="width: 120px">
    <col style="width: 145px">
    </colgroup>
    <thead>
      <tr>
        <th class="tg-0pky">参数名</th>
        <th class="tg-0pky">输入/输出</th>
        <th class="tg-0pky">描述</th>
        <th class="tg-0pky">使用说明</th>
        <th class="tg-0pky">数据类型</th>
        <th class="tg-0pky">数据格式</th>
        <th class="tg-0pky">维度(shape)</th>
        <th class="tg-0pky">非连续Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td class="tg-0pky">dy（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">上游梯度输入，shape [N, D]。</td>
        <td class="tg-0pky">shape需与x完全一致。<br>数据类型需为FLOAT / FLOAT16 / BF16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">2-8</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">x（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">前向输入，shape [N, D]。</td>
        <td class="tg-0pky">shape需与dy完全一致。<br>数据类型需为FLOAT / FLOAT16 / BF16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">2-8</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">gamma（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">缩放参数，shape [D]。</td>
        <td class="tg-0pky">数据类型需为FLOAT / FLOAT16 / BF16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-7</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">mean（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">前向保存的均值，shape [N]。</td>
        <td class="tg-0pky">数据类型需为FLOAT / FLOAT16 / BF16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-7</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">rstd（aclTensor*）</td>
        <td class="tg-0pky">输入</td>
        <td class="tg-0pky">前向保存的1/sqrt(var+eps)，shape [N]。</td>
        <td class="tg-0pky">数据类型需为FLOAT / FLOAT16 / BF16。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-7</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">dx（aclTensor*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">对输入的梯度输出，shape与dy一致。</td>
        <td class="tg-0pky">shape与dy一致。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">2-8</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">dgamma（aclTensor*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">对gamma的梯度输出，shape与gamma一致。</td>
        <td class="tg-0pky">shape与gamma一致。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-7</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">dbeta（aclTensor*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">对beta的梯度输出，shape与gamma一致。</td>
        <td class="tg-0pky">shape与gamma一致。</td>
        <td class="tg-0pky">FLOAT / FLOAT16 / BF16</td>
        <td class="tg-0pky">ND</td>
        <td class="tg-0pky">1-7</td>
        <td class="tg-0pky">√</td>
      </tr>
      <tr>
        <td class="tg-0pky">workspaceSize（uint64_t*）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">返回需要在Device侧申请的workspace大小。</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
      </tr>
      <tr>
        <td class="tg-0pky">executor（aclOpExecutor**）</td>
        <td class="tg-0pky">输出</td>
        <td class="tg-0pky">返回op执行器，包含了算子计算流程。</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
        <td class="tg-0pky">-</td>
      </tr>
    </tbody></table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：
    </style>
  <table class="tg" style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 269px">
  <col style="width: 135px">
  <col style="width: 746px">
    </colgroup>
    <thead>
      <tr>
        <th class="tg-0pky">返回值</th>
        <th class="tg-0pky">错误码</th>
        <th class="tg-0pky">描述</th>
      </tr></thead>
    <tbody>
      <tr>
        <td class="tg-0pky">ACLNN_ERR_PARAM_NULLPTR</td>
        <td class="tg-0pky">161001</td>
        <td class="tg-0pky">传入的dy、x、gamma、mean、rstd、dx、dgamma或dbeta是空指针。</td>
      </tr>
      <tr>
        <td class="tg-0pky" rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
        <td class="tg-0pky" rowspan="2">161002</td>
        <td class="tg-0pky">dy、x、gamma、mean、rstd、dx、dgamma或dbeta的数据类型不在支持的范围之内。</td>
      </tr>
      <tr>
        <td class="tg-0lax">dy、x、gamma、mean、rstd、dx、dgamma或dbeta的shape不一致。</td>
      </tr>
    </tbody>
  </table>

## aclnnLayerNormalizationGrad

- **参数说明：**

    <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
      <col style="width: 200px">
      <col style="width: 150px">
      <col style="width: 800px">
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
          <td>在Device侧申请的workspace大小，由第一段接口aclnnLayerNormalizationGradGetWorkspaceSize获取。</td>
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


- **返回值**：

  **aclnnStatus**：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 输入dy、x、gamma、mean、rstd和输出dx、dgamma、dbeta的数据类型必须一致。
- 输入dy和x的shape必须完全一致。
- gamma的shape必须与D维度一致。
- mean和rstd的shape必须与N维度一致。
- 输出dx的shape与dy一致，dgamma/dbeta的shape与gamma一致。
- 确定性计算：aclnnLayerNormalizationGrad默认确定性实现。

## 调用示例
示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/编译与运行样例.md)。
```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_layer_normalization_grad.h"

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
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

  int64_t N = 4;
  int64_t D = 8;
  float eps = 1e-5f;
  std::vector<int64_t> ndShape = {N, D};
  std::vector<int64_t> dShape = {D};
  std::vector<int64_t> nShape = {N};

  std::vector<float> xHostData(N * D);
  std::vector<float> dyHostData(N * D);
  std::vector<float> gammaHostData(D);
  std::vector<float> meanHostData(N);
  std::vector<float> rstdHostData(N);

  for (int64_t i = 0; i < N; i++) {
    float sum = 0.0f, sumSq = 0.0f;
    for (int64_t j = 0; j < D; j++) {
      float val = static_cast<float>((i * D + j) % 7 - 3) * 0.5f;
      xHostData[i * D + j] = val;
      dyHostData[i * D + j] = static_cast<float>((j % 3) - 1) * 0.5f;
      sum += val;
      sumSq += val * val;
    }
    float mean = sum / static_cast<float>(D);
    meanHostData[i] = mean;
    rstdHostData[i] = 1.0f / std::sqrt(sumSq / static_cast<float>(D) - mean * mean + eps);
  }
  for (int64_t j = 0; j < D; j++) {
    gammaHostData[j] = 0.5f + static_cast<float>(j) * 0.1f;
  }

  std::vector<float> dxHostData(N * D, 0.0f);
  std::vector<float> dgammaHostData(D, 0.0f);
  std::vector<float> dbetaHostData(D, 0.0f);

  void* dyDeviceAddr = nullptr;
  void* xDeviceAddr = nullptr;
  void* gammaDeviceAddr = nullptr;
  void* meanDeviceAddr = nullptr;
  void* rstdDeviceAddr = nullptr;
  void* dxDeviceAddr = nullptr;
  void* dgammaDeviceAddr = nullptr;
  void* dbetaDeviceAddr = nullptr;
  aclTensor* dy = nullptr;
  aclTensor* x = nullptr;
  aclTensor* gamma = nullptr;
  aclTensor* mean = nullptr;
  aclTensor* rstd = nullptr;
  aclTensor* dx = nullptr;
  aclTensor* dgamma = nullptr;
  aclTensor* dbeta = nullptr;

  ret = CreateAclTensor(dyHostData, ndShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(xHostData, ndShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(gammaHostData, dShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(meanHostData, nShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(rstdHostData, nShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dxHostData, ndShape, &dxDeviceAddr, aclDataType::ACL_FLOAT, &dx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dgammaHostData, dShape, &dgammaDeviceAddr, aclDataType::ACL_FLOAT, &dgamma);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(dbetaHostData, dShape, &dbetaDeviceAddr, aclDataType::ACL_FLOAT, &dbeta);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  ret = aclnnLayerNormalizationGradGetWorkspaceSize(dy, x, gamma, mean, rstd, dx, dgamma, dbeta, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormalizationGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnLayerNormalizationGrad(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormalizationGrad failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 打印结果
  std::vector<float> dxResult(N * D, 0);
  ret = aclrtMemcpy(dxResult.data(), dxResult.size() * sizeof(float), dxDeviceAddr,
                    N * D * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dx result failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < std::min(N, (int64_t)3); i++) {
    for (int64_t j = 0; j < std::min(D, (int64_t)3); j++) {
      LOG_PRINT("dx[%ld,%ld]=%f\n", i, j, dxResult[i * D + j]);
    }
  }

  aclDestroyTensor(dy);
  aclDestroyTensor(x);
  aclDestroyTensor(gamma);
  aclDestroyTensor(mean);
  aclDestroyTensor(rstd);
  aclDestroyTensor(dx);
  aclDestroyTensor(dgamma);
  aclDestroyTensor(dbeta);

  aclrtFree(dyDeviceAddr);
  aclrtFree(xDeviceAddr);
  aclrtFree(gammaDeviceAddr);
  aclrtFree(meanDeviceAddr);
  aclrtFree(rstdDeviceAddr);
  aclrtFree(dxDeviceAddr);
  aclrtFree(dgammaDeviceAddr);
  aclrtFree(dbetaDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
