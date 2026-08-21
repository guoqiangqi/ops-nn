# aclnnInplaceApplyAddSign

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->

<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->

<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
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

- 接口功能：以AddSign优化器算法对可训练变量var与一阶动量m进行原地（in-place）更新，等价于TensorFlow的`ResourceApplyAddSign`。每个训练step根据当前梯度grad更新一阶动量m与可训练变量var，更新后的值通过varRef与mRef原地写回。
- 计算公式：

  $$
  m_{out} = beta \times m + (1 - beta) \times grad
  $$

  $$
  var_{out} = var - lr \times (alpha + sign\_decay \times sign(grad) \times sign(m_{out})) \times grad
  $$

  其中`sign(x)`遵循numpy.sign语义：x>0返回+1，x<0返回-1，x==0返回0，NaN返回0。公式变量含义见参数说明。

## 函数原型

每个算子分为两段式接口，必须先调用"aclnnInplaceApplyAddSignGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnInplaceApplyAddSign"接口执行计算。

```cpp
aclnnStatus aclnnInplaceApplyAddSignGetWorkspaceSize(
  aclTensor        *varRef,
  aclTensor        *mRef,
  const aclTensor  *lr,
  const aclTensor  *alpha,
  const aclTensor  *signDecay,
  const aclTensor  *beta,
  const aclTensor  *grad,
  bool             useLocking,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnInplaceApplyAddSign(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnInplaceApplyAddSignGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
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
      <td>varRef（aclTensor*）</td>
      <td>输入</td>
      <td>待更新的可训练变量，对应公式中var，原地写回更新后的值。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型须为BFLOAT16、FLOAT16或FLOAT。</li><li>shape需要与mRef、grad一致。</li><li>原地写回，输出与输入同名var。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mRef（aclTensor*）</td>
      <td>输入</td>
      <td>一阶动量缓冲区，对应公式中m，原地写回更新后的值。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型与varRef保持一致。</li><li>shape需要与varRef、grad一致。</li><li>原地写回，输出与输入同名m。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>lr（const aclTensor*）</td>
      <td>输入</td>
      <td>学习率，对应公式中lr。</td>
      <td><ul><li>不能传入空指针，rank=0标量不涉及空Tensor。</li><li>数据类型与varRef保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha（const aclTensor*）</td>
      <td>输入</td>
      <td>步长增量基准值，对应公式中alpha。</td>
      <td><ul><li>不能传入空指针，rank=0标量不涉及空Tensor。</li><li>数据类型与varRef保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>signDecay（const aclTensor*）</td>
      <td>输入</td>
      <td>sign一致性的衰减权重，对应公式中sign_decay。</td>
      <td><ul><li>不能传入空指针，rank=0标量不涉及空Tensor。</li><li>数据类型与varRef保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta（const aclTensor*）</td>
      <td>输入</td>
      <td>动量衰减系数，对应公式中beta。</td>
      <td><ul><li>不能传入空指针，rank=0标量不涉及空Tensor。</li><li>数据类型与varRef保持一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0</td>
      <td>-</td>
    </tr>
    <tr>
      <td>grad（const aclTensor*）</td>
      <td>输入</td>
      <td>当前step梯度，对应公式中grad。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型与varRef保持一致。</li><li>shape需要与varRef、mRef一致。</li></ul></td>
      <td>BFLOAT16、FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>useLocking（bool）</td>
      <td>可选输入</td>
      <td>是否对var与m的更新加锁，对应attr use_locking。</td>
      <td><ul><li>默认false，true与false行为一致。</li><li>接口对齐TensorFlow，Ascend单算子执行天然串行化。</li></ul></td>
      <td>-</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>varRef、mRef、lr、alpha、signDecay、beta、grad或executor存在空指针。</td>
    </tr>
  </tbody></table>

## aclnnInplaceApplyAddSign

- **参数说明**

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnInplaceApplyAddSignGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码。

## 约束说明

- 确定性说明：aclnnInplaceApplyAddSign默认确定性实现。
- use_locking属性在Ascend单算子执行模式下true与false行为一致，仅用于接口对齐TensorFlow。
- workspace大小为0，elementwise计算无需额外workspace。

## 调用示例

```cpp
#include <cstdint>
#include <vector>
#include "acl/acl.h"
#include "aclnn_inplace_apply_add_sign.h"

#define CHECK_ACL(x) \
    do { \
        aclError __ret = (x); \
        if (__ret != ACL_SUCCESS) { return -1; } \
    } while (0)

#define CHECK_ACLNN(x) \
    do { \
        aclnnStatus __ret = (x); \
        if (__ret != 0) { return -1; } \
    } while (0)

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    const int64_t dims[] = {2, 3};
    const int64_t strides[] = {3, 1};
    const aclDataType dtype = ACL_FLOAT;
    const size_t elemBytes = sizeof(float);
    const size_t numElems = 6;
    const size_t bytes = numElems * elemBytes;

    std::vector<float> varHost = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<float> mHost = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    std::vector<float> gradHost = {0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f};
    float lr = 0.01f;
    float alpha = 1.0f;
    float signDecay = 0.9f;
    float beta = 0.9f;

    void *devVar = nullptr;
    void *devM = nullptr;
    void *devGrad = nullptr;
    void *devLr = nullptr;
    void *devAlpha = nullptr;
    void *devSignDecay = nullptr;
    void *devBeta = nullptr;
    CHECK_ACL(aclrtMalloc(&devVar, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devM, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devGrad, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devLr, elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devAlpha, elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devSignDecay, elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devBeta, elemBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    CHECK_ACL(aclrtMemcpy(devVar, bytes, varHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devM, bytes, mHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devGrad, bytes, gradHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devLr, elemBytes, &lr, elemBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devAlpha, elemBytes, &alpha, elemBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devSignDecay, elemBytes, &signDecay, elemBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devBeta, elemBytes, &beta, elemBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor *varRef = aclCreateTensor(dims, 2, dtype, strides, 0,
                                        ACL_FORMAT_ND, dims, 2, devVar);
    aclTensor *mRef = aclCreateTensor(dims, 2, dtype, strides, 0,
                                      ACL_FORMAT_ND, dims, 2, devM);
    aclTensor *lrT = aclCreateTensor(nullptr, 0, dtype, nullptr, 0,
                                     ACL_FORMAT_ND, nullptr, 0, devLr);
    aclTensor *alphaT = aclCreateTensor(nullptr, 0, dtype, nullptr, 0,
                                        ACL_FORMAT_ND, nullptr, 0, devAlpha);
    aclTensor *signDecayT = aclCreateTensor(nullptr, 0, dtype, nullptr, 0,
                                            ACL_FORMAT_ND, nullptr, 0, devSignDecay);
    aclTensor *betaT = aclCreateTensor(nullptr, 0, dtype, nullptr, 0,
                                       ACL_FORMAT_ND, nullptr, 0, devBeta);
    aclTensor *gradT = aclCreateTensor(dims, 2, dtype, strides, 0,
                                       ACL_FORMAT_ND, dims, 2, devGrad);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACLNN(aclnnInplaceApplyAddSignGetWorkspaceSize(
        varRef, mRef, lrT, alphaT, signDecayT, betaT, gradT,
        false, &workspaceSize, &executor));

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACLNN(aclnnInplaceApplyAddSign(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(varHost.data(), bytes, devVar, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(mHost.data(), bytes, devM, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(varRef);
    aclDestroyTensor(mRef);
    aclDestroyTensor(lrT);
    aclDestroyTensor(alphaT);
    aclDestroyTensor(signDecayT);
    aclDestroyTensor(betaT);
    aclDestroyTensor(gradT);
    aclrtFree(devVar);
    aclrtFree(devM);
    aclrtFree(devGrad);
    aclrtFree(devLr);
    aclrtFree(devAlpha);
    aclrtFree(devSignDecay);
    aclrtFree(devBeta);
    aclrtDestroyStream(stream);

    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return 0;
}
```
