# aclnnApplyCamePart3

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_came_part3)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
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

- **接口功能：** 实现CAME（Commutative Adam with Momentum Estimator）优化器第三阶段计算。接口对更新量进行全局裁剪，更新一阶矩估计，并输出逐行、逐列和全局的二阶统计量。

- **计算公式：**

  设输入`u`和`mIn`的shape为$[N,M]$。未传入`globalShapeOptional`时，$N_g=N$、$M_g=M$；否则$[N_g,M_g]$由`globalShapeOptional`指定。

  $$
  scale=\frac{sumSquareU}{N_g\times M_g\times clipThreshold}
  $$

  $$
  divisor=\begin{cases}
  scale,&scale>1\\
  1,&\text{其他情况}
  \end{cases},\qquad \hat{u}=\frac{u}{divisor}
  $$

  $$
  m_{new}=beta1\times mIn+(1-beta1)\times\hat{u}
  $$

  $$
  stat=(\hat{u}-m_{new})^2+eps
  $$

  当`useFirstMoment`为`true`时，`mOutOut`输出$m_{new}$；否则输出`mIn`。其余输出为：

  $$
  sumUROut=\operatorname{reduce\_sum}(stat,axis=1)
  $$

  $$
  sumUCOut=\operatorname{reduce\_sum}(stat,axis=0)
  $$

  $$
  sumURcOut=\operatorname{reduce\_sum}(stat)
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnApplyCamePart3GetWorkspaceSize”接口获取计算所需workspace大小以及包含算子计算流程的执行器，再调用“aclnnApplyCamePart3”接口执行计算。

```Cpp
aclnnStatus aclnnApplyCamePart3GetWorkspaceSize(
    const aclTensor *u,
    const aclTensor *mIn,
    const aclTensor *eps,
    const aclTensor *beta1,
    const aclTensor *clipThreshold,
    const aclTensor *sumSquareU,
    const aclTensor *globalShapeOptional,
    bool             useFirstMoment,
    const aclTensor *mOutOut,
    const aclTensor *sumUROut,
    const aclTensor *sumUCOut,
    const aclTensor *sumURcOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnApplyCamePart3(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnApplyCamePart3GetWorkspaceSize

- **参数说明：**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 210px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 390px">
  <col style="width: 200px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>u（aclTensor*）</td>
      <td>输入</td>
      <td>待裁剪的更新量，对应公式中的u。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[N,M]，N和M均大于0。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mIn（aclTensor*）</td>
      <td>输入</td>
      <td>一阶矩估计，对应公式中的mIn。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须与u相同。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>eps（aclTensor*）</td>
      <td>输入</td>
      <td>二阶统计量的平滑系数，对应公式中的eps。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>beta1（aclTensor*）</td>
      <td>输入</td>
      <td>一阶矩估计的衰减系数，对应公式中的beta1。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>clipThreshold（aclTensor*）</td>
      <td>输入</td>
      <td>全局裁剪阈值，对应公式中的clipThreshold。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sumSquareU（aclTensor*）</td>
      <td>输入</td>
      <td>更新量平方和，对应公式中的sumSquareU。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>globalShapeOptional（aclTensor*）</td>
      <td>可选输入</td>
      <td>计算全局裁剪系数时使用的原始矩阵shape，内容为[N<sub>g</sub>,M<sub>g</sub>]。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[2]，内容中的N<sub>g</sub>和M<sub>g</sub>均大于0。</li><li>传入空指针时使用u的shape。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>useFirstMoment（bool）</td>
      <td>输入</td>
      <td>是否将更新后的一阶矩估计输出到mOutOut。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mOutOut（aclTensor*）</td>
      <td>输出</td>
      <td>一阶矩估计输出。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape和数据类型必须与mIn相同。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sumUROut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的逐行求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[N]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sumUCOut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的逐列求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[M]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sumURcOut（aclTensor*）</td>
      <td>输出</td>
      <td>stat的全局求和结果。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape必须为[1]。</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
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
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

  > 上述Tensor仅支持连续的ND Tensor，不支持非连续Tensor。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr><th>返回值</th><th>错误码</th><th>描述</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>必选输入、输出、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>输入或输出的数据类型不在支持范围内。</td>
    </tr>
    <tr><td>u与mIn的shape不一致，或者输入和输出shape不满足接口要求。</td></tr>
    <tr><td>u或mIn不是非空二维Tensor。</td></tr>
    <tr><td>标量Tensor或globalShapeOptional的shape不满足接口要求。</td></tr>
  </tbody></table>

## aclnnApplyCamePart3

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnApplyCamePart3GetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `u`和`mIn`必须为shape相同的非空二维Tensor。
- `globalShapeOptional`未传入时，全局矩阵shape使用`u`的shape。
- `useFirstMoment`为`false`时，算子仍使用$m_{new}$计算二阶统计量，但`mOutOut`输出`mIn`。
<!-- npu="950" id7 -->
- <term>Ascend 950PR/Ascend 950DT</term>：aclnnApplyCamePart3默认确定性实现。
<!-- end id7 -->
<!-- npu="A3" id8 -->
<!-- npu="910b" id9 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：aclnnApplyCamePart3默认非确定性实现，支持通过aclrtCtxSetSysParamOpt开启确定性。
<!-- end id9 -->
<!-- end id8 -->

## 调用示例

<term>Ascend 950PR/Ascend 950DT</term>示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_came_part3.h"

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK_RET(cond, returnExpr) \
    do {                            \
        if (!(cond)) {              \
            returnExpr;             \
        }                           \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (const auto dim : shape) {
        shapeSize *= dim;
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
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    const auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

int PrintFloatTensor(const char* name, const std::vector<int64_t>& shape, const void* deviceAddr)
{
    std::vector<float> hostData(GetShapeSize(shape), 0.0F);
    const auto size = hostData.size() * sizeof(float);
    auto ret = aclrtMemcpy(hostData.data(), size, deviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s to host failed. ERROR: %d\n", name, ret); return ret);
    for (size_t i = 0; i < hostData.size(); ++i) {
        LOG_PRINT("%s[%zu] is: %f\n", name, i, hostData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    constexpr int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const std::vector<int64_t> matrixShape = {2, 3};
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> globalShapeTensorShape = {2};
    const std::vector<int64_t> rowOutputShape = {2};
    const std::vector<int64_t> colOutputShape = {3};

    const std::vector<float> uData = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> mInData(matrixShape[0] * matrixShape[1], 0.5F);
    const std::vector<float> epsData = {0.01F};
    const std::vector<float> beta1Data = {0.9F};
    const std::vector<float> clipThresholdData = {1.0F};
    const std::vector<float> sumSquareUData = {91.0F};
    const std::vector<int64_t> globalShapeData = {2, 3};
    const std::vector<float> mOutData(matrixShape[0] * matrixShape[1], 0.0F);
    const std::vector<float> sumURData(rowOutputShape[0], 0.0F);
    const std::vector<float> sumUCData(colOutputShape[0], 0.0F);
    const std::vector<float> sumURcData(1, 0.0F);

    void* uAddr = nullptr;
    void* mInAddr = nullptr;
    void* epsAddr = nullptr;
    void* beta1Addr = nullptr;
    void* clipThresholdAddr = nullptr;
    void* sumSquareUAddr = nullptr;
    void* globalShapeAddr = nullptr;
    void* mOutAddr = nullptr;
    void* sumURAddr = nullptr;
    void* sumUCAddr = nullptr;
    void* sumURcAddr = nullptr;
    aclTensor* u = nullptr;
    aclTensor* mIn = nullptr;
    aclTensor* eps = nullptr;
    aclTensor* beta1 = nullptr;
    aclTensor* clipThreshold = nullptr;
    aclTensor* sumSquareU = nullptr;
    aclTensor* globalShape = nullptr;
    aclTensor* mOut = nullptr;
    aclTensor* sumUR = nullptr;
    aclTensor* sumUC = nullptr;
    aclTensor* sumURc = nullptr;

    ret = CreateAclTensor(uData, matrixShape, &uAddr, ACL_FLOAT, &u);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mInData, matrixShape, &mInAddr, ACL_FLOAT, &mIn);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(epsData, scalarShape, &epsAddr, ACL_FLOAT, &eps);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta1Data, scalarShape, &beta1Addr, ACL_FLOAT, &beta1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(clipThresholdData, scalarShape, &clipThresholdAddr, ACL_FLOAT, &clipThreshold);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumSquareUData, scalarShape, &sumSquareUAddr, ACL_FLOAT, &sumSquareU);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(globalShapeData, globalShapeTensorShape, &globalShapeAddr, ACL_INT64, &globalShape);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mOutData, matrixShape, &mOutAddr, ACL_FLOAT, &mOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumURData, rowOutputShape, &sumURAddr, ACL_FLOAT, &sumUR);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumUCData, colOutputShape, &sumUCAddr, ACL_FLOAT, &sumUC);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumURcData, scalarShape, &sumURcAddr, ACL_FLOAT, &sumURc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    constexpr bool useFirstMoment = true;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnApplyCamePart3GetWorkspaceSize(u, mIn, eps, beta1, clipThreshold, sumSquareU, globalShape,
                                              useFirstMoment, mOut, sumUR, sumUC, sumURc, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyCamePart3GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnApplyCamePart3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyCamePart3 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    CHECK_RET(PrintFloatTensor("mOut", matrixShape, mOutAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumUR", rowOutputShape, sumURAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumUC", colOutputShape, sumUCAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);
    CHECK_RET(PrintFloatTensor("sumURc", scalarShape, sumURcAddr) == ACL_SUCCESS, return ACL_ERROR_FAILURE);

    aclDestroyTensor(u);
    aclDestroyTensor(mIn);
    aclDestroyTensor(eps);
    aclDestroyTensor(beta1);
    aclDestroyTensor(clipThreshold);
    aclDestroyTensor(sumSquareU);
    aclDestroyTensor(globalShape);
    aclDestroyTensor(mOut);
    aclDestroyTensor(sumUR);
    aclDestroyTensor(sumUC);
    aclDestroyTensor(sumURc);
    aclrtFree(uAddr);
    aclrtFree(mInAddr);
    aclrtFree(epsAddr);
    aclrtFree(beta1Addr);
    aclrtFree(clipThresholdAddr);
    aclrtFree(sumSquareUAddr);
    aclrtFree(globalShapeAddr);
    aclrtFree(mOutAddr);
    aclrtFree(sumURAddr);
    aclrtFree(sumUCAddr);
    aclrtFree(sumURcAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SUCCESS;
}
```
