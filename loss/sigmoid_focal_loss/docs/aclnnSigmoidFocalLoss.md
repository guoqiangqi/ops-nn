# aclnnSigmoidFocalLoss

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

aclnnSigmoidFocalLoss计算二分类或逐类别独立二分类场景的Sigmoid Focal Loss。输入`pred`为logits，`target`为二值标签，可选输入`weightOptional`用于逐元素加权；结果可保持逐元素形式，也可对全部元素求和或求均值。

设逐元素logit为$x=\operatorname{FP32}(pred)$，标签为$t=\operatorname{FP32}(target)$，可选权重为$w=\operatorname{FP32}(weightOptional)$，$\varepsilon=1.17549435\times10^{-38}$，则：

  $$
  p=\frac{1}{1+e^{-x}},\quad p_{+}=\max(p,\varepsilon),\quad p_{-}=\max(1-p,\varepsilon)
  $$

  $$
  \operatorname{BCE}(x,t)=-t\log(p_{+})-(1-t)\log(p_{-})
  $$

  $$
  p_t=(1-p)t+p(1-t),\quad a_t=\alpha t+(1-\alpha)(1-t)
  $$

  $$
  \ell=\operatorname{BCE}(x,t)\,a_t\max(p_t,\varepsilon)^{\gamma}\times
  \begin{cases}
  w,&\text{提供weightOptional},\\
  1,&\text{未提供weightOptional}.
  \end{cases}
  $$

令$M=N\times C$，输出为：

  $$
  out=\operatorname{Cast}_{dtype(pred)}\left(
  \begin{cases}
  \{\ell_i\}_{i=1}^{M},&reductionOptional=\texttt{none},\\
  \sum_{i=1}^{M}\ell_i,&reductionOptional=\texttt{sum},\\
  \dfrac{1}{M}\sum_{i=1}^{M}\ell_i,&reductionOptional=\texttt{mean}.
  \end{cases}\right)
  $$

## 函数原型

每个算子分为两段式接口，必须先调用`aclnnSigmoidFocalLossGetWorkspaceSize`接口获取计算所需workspace大小以及包含算子计算流程的执行器，再调用`aclnnSigmoidFocalLoss`接口执行计算。

```cpp
aclnnStatus aclnnSigmoidFocalLossGetWorkspaceSize(
  const aclTensor  *pred,
  const aclTensor  *target,
  const aclTensor  *weightOptional,
  double            gamma,
  double            alpha,
  char              *reductionOptional,
  const aclTensor   *out,
  uint64_t          *workspaceSize,
  aclOpExecutor     **executor);
```

```cpp
aclnnStatus aclnnSigmoidFocalLoss(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream);
```

## aclnnSigmoidFocalLossGetWorkspaceSize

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
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>使用说明</th><th>数据类型</th><th>数据格式</th><th>维度(shape)</th><th>非连续Tensor</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>pred（const aclTensor*）</td><td>输入</td><td>logits输入，对应公式中的pred。</td>
      <td><ul><li>不能传入空指针，支持形状为[0,C]的空Tensor。</li><li>仅支持rank为2的[N,C]，shape需与target及已提供的weightOptional相同。</li></ul></td>
      <td>FLOAT16、FLOAT</td><td>ND</td><td>2</td><td>×</td>
    </tr>
    <tr>
      <td>target（const aclTensor*）</td><td>输入</td><td>二值标签，对应公式中的target。</td>
      <td><ul><li>不能传入空指针，支持形状为[0,C]的空Tensor。</li><li>shape需与pred相同，元素值应为0或1。</li></ul></td>
      <td>INT32</td><td>ND</td><td>2</td><td>×</td>
    </tr>
    <tr>
      <td>weightOptional（const aclTensor*）</td><td>可选输入</td><td>逐元素样本权重，对应公式中的weightOptional。</td>
      <td><ul><li>可以传入空指针，传入空指针时不进行逐元素权重乘法。</li><li>提供时支持形状为[0,C]的空Tensor，dtype及shape需与pred相同。</li></ul></td>
      <td>FLOAT16、FLOAT</td><td>ND</td><td>2</td><td>×</td>
    </tr>
    <tr>
      <td>gamma（double）</td><td>输入</td><td>聚焦指数，对应公式中的gamma。</td>
      <td>必须为有限值，取值范围为[0.0,5.0]。算子属性默认值为2.0，调用本接口时需显式传入。</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>alpha（double）</td><td>输入</td><td>正负类别平衡系数，对应公式中的alpha。</td>
      <td>必须为有限值，取值范围为[0.0,1.0]。算子属性默认值为0.25，调用本接口时需显式传入。</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>reductionOptional（char*）</td><td>可选输入</td><td>输出归约方式，对应公式中的reductionOptional。</td>
      <td>支持`none`、`sum`、`mean`。可以传入空指针，传入空指针时按`mean`处理。</td>
      <td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>out（const aclTensor*）</td><td>输出</td><td>Focal Loss输出，对应公式中的out。</td>
      <td><ul><li>不能传入空指针；`none`时支持与pred同形的空Tensor。</li><li>dtype需与pred相同；`none`时shape为[N,C]，`sum`或`mean`时shape为标量()。</li></ul></td>
      <td>FLOAT16、FLOAT</td><td>ND</td><td>0或2</td><td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td><td>输出</td><td>返回需要在Device侧申请的workspace大小。</td>
      <td>不能传入空指针。</td><td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td><td>输出</td><td>返回op执行器，包含算子计算流程。</td>
      <td>不能传入空指针。</td><td>-</td><td>-</td><td>-</td><td>-</td>
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px"><col style="width: 150px"><col style="width: 550px">
  </colgroup>
  <thead><tr><th>返回值</th><th>错误码</th><th>描述</th></tr></thead>
  <tbody>
    <tr><td>ACLNN_ERR_PARAM_INVALID</td><td>161002</td><td>必选指针为空，Tensor元数据、dtype、格式或shape不符合要求，属性值不合法，或者输出dtype、shape与输入及归约方式不匹配。</td></tr>
  </tbody></table>

## aclnnSigmoidFocalLoss

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px"><col style="width: 120px"><col style="width: 700px">
  </colgroup>
  <thead><tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr></thead>
  <tbody>
    <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。workspaceSize为0时可传入空指针。</td></tr>
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSigmoidFocalLossGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码。

## 约束说明

- `pred`、`target`和已提供的`weightOptional`必须为完全相同的rank-2 shape，不支持广播；维度值必须非负，且`N*C`不能发生int64溢出。
- `target`的元素值应属于二值集合{0,1}。
- `reductionOptional="none"`时`out`与`pred`同形；`sum`或`mean`时`out`必须为rank-0标量。
- 空输入执行`sum`时输出0，执行`mean`时输出NaN，执行`none`时输出同形空Tensor。
- aclnnSigmoidFocalLoss默认确定性实现。

## 调用示例

下面以FLOAT输入、shape为[2,2]、不提供`weightOptional`且执行`mean`归约为例。编译时需包含CANN和已安装算子包的头文件目录，并链接`cust_opapi`、`ascendcl`、`nnopbase`和`opapi`。

```cpp
#include <cstdint>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnn_sigmoid_focal_loss.h"

int main()
{
    constexpr int32_t deviceId = 0;
    constexpr size_t predBytes = 4 * sizeof(float);
    constexpr size_t targetBytes = 4 * sizeof(int32_t);
    constexpr size_t outBytes = sizeof(float);
    std::vector<float> predHost{0.0f, 1.0f, -1.0f, 2.0f};
    std::vector<int32_t> targetHost{0, 1, 0, 1};
    float outHost = 0.0f;
    int64_t inputShape[2] = {2, 2};
    int64_t inputStride[2] = {2, 1};
    char reduction[] = "mean";

    bool aclInitialized = false;
    bool deviceSet = false;
    int result = 1;
    aclrtStream stream = nullptr;
    void *predDevice = nullptr;
    void *targetDevice = nullptr;
    void *outDevice = nullptr;
    void *workspace = nullptr;
    aclTensor *pred = nullptr;
    aclTensor *target = nullptr;
    aclTensor *out = nullptr;
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;

    do {
        if (aclInit(nullptr) != ACL_SUCCESS) {
            break;
        }
        aclInitialized = true;
        if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
            break;
        }
        deviceSet = true;
        if (aclrtCreateStream(&stream) != ACL_SUCCESS ||
            aclrtMalloc(&predDevice, predBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&targetDevice, targetBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMalloc(&outDevice, outBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            break;
        }
        if (aclrtMemcpy(predDevice, predBytes, predHost.data(), predBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemcpy(targetDevice, targetBytes, targetHost.data(), targetBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            break;
        }

        pred = aclCreateTensor(inputShape, 2, ACL_FLOAT, inputStride, 0, ACL_FORMAT_ND,
                               inputShape, 2, predDevice);
        target = aclCreateTensor(inputShape, 2, ACL_INT32, inputStride, 0, ACL_FORMAT_ND,
                                 inputShape, 2, targetDevice);
        out = aclCreateTensor(nullptr, 0, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND,
                              nullptr, 0, outDevice);
        if (pred == nullptr || target == nullptr || out == nullptr) {
            break;
        }

        aclnnStatus status = aclnnSigmoidFocalLossGetWorkspaceSize(
            pred, target, nullptr, 2.0, 0.25, reduction, out, &workspaceSize, &executor);
        if (status != 0) {
            break;
        }
        if (workspaceSize > 0 &&
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            break;
        }
        status = aclnnSigmoidFocalLoss(workspace, workspaceSize, executor, stream);
        if (status != 0 || aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
            aclrtMemcpy(&outHost, outBytes, outDevice, outBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            break;
        }
        std::cout << "loss=" << outHost << std::endl;
        result = 0;
    } while (false);

    if (executor != nullptr) {
        (void)aclDestroyAclOpExecutor(executor);
    }
    if (out != nullptr) {
        (void)aclDestroyTensor(out);
    }
    if (target != nullptr) {
        (void)aclDestroyTensor(target);
    }
    if (pred != nullptr) {
        (void)aclDestroyTensor(pred);
    }
    if (workspace != nullptr) {
        (void)aclrtFree(workspace);
    }
    if (outDevice != nullptr) {
        (void)aclrtFree(outDevice);
    }
    if (targetDevice != nullptr) {
        (void)aclrtFree(targetDevice);
    }
    if (predDevice != nullptr) {
        (void)aclrtFree(predDevice);
    }
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        (void)aclrtResetDevice(deviceId);
    }
    if (aclInitialized) {
        (void)aclFinalize();
    }
    return result;
}
```
