# aclnnChunkLossBackward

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

当前文档描述源码声明的支持范围；当前优化版本实卡验证平台为A5。

- 接口功能：用于大词表交叉熵损失的反向计算，使用hidden、weight及正向保存的softmax统计量，输出经过上游梯度缩放的weight梯度。接口不接收loss或grad_hidden，不计算hidden梯度。
- 计算公式：

  首先重新计算每个token对应的词表得分：

  $$

  \ell_{ij}=\sum_{k=0}^{H-1}h_{ik}W_{jk}

  $$
  说明：使用当前hidden和weight恢复与正向统计相对应的得分。

  结合保存的最大值和指数和恢复概率，并生成归一化的得分梯度：

  $$
  p_{ij}=\frac{\exp(\ell_{ij}-m_i)}{s_i},\qquad
   g_{ij}=\frac{p_{ij}-\mathbf{1}[j=y_i]}{\alpha}
  $$

  说明：正确类别减一，并应用全局归一化常数；缓存必须来自对应的正向计算。

  沿token维度归约，输出经过上游梯度缩放的权重梯度：

  $$

  D_{jk}=q\sum_{i=0}^{N-1}g_{ij}h_{ik}

  $$
  说明：输出已包含一次归一化及一次上游缩放，调用方无需再应用这两个因子。

  其中，$h$表示hidden，$W$表示weight，$y$表示labels，$\alpha$表示alpha，$m$表示savedMax，$s$表示savedSum，$q$表示gradOutput中的唯一元素，$D$表示gradWeightOut。

  - $N$、$H$、$V$分别为token数量、隐藏维度和词表大小。
  - $\ell$、$p$、$g$分别为重算得分、概率和得分梯度，不作为接口输出。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnChunkLossBackwardGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnChunkLossBackward"接口执行计算。

```cpp
aclnnStatus aclnnChunkLossBackwardGetWorkspaceSize(
  const aclTensor *hidden,
  const aclTensor *weight,
  const aclTensor *labels,
  const aclTensor *alpha,
  const aclTensor *savedMax,
  const aclTensor *savedSum,
  const aclTensor *gradOutput,
  aclTensor       *gradWeightOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor
)
```

```cpp
aclnnStatus aclnnChunkLossBackward(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream
)
```

## aclnnChunkLossBackwardGetWorkspaceSize

- **参数说明**

<table style="table-layout: fixed; width: 1500px">
<colgroup><col style="width: 220px"><col style="width: 80px"><col style="width: 200px"><col style="width: 350px"><col style="width: 180px"><col style="width: 70px"><col style="width: 150px"><col style="width: 150px"></colgroup>
<thead><tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>使用说明</th><th>数据类型</th><th>数据格式</th><th>维度(shape)</th><th>非连续Tensor</th></tr></thead>
<tbody>
<tr><td>hidden（const aclTensor*）</td><td>输入</td><td>隐藏状态，对应公式中的h。</td><td><ul><li>不支持空Tensor；与weight和gradWeightOut的数据类型相同。</li></ul></td><td>FLOAT16、BFLOAT16</td><td>ND</td><td>[N,H]</td><td>×</td></tr>
<tr><td>weight（const aclTensor*）</td><td>输入</td><td>投影权重，对应公式中的W。</td><td><ul><li>不支持空Tensor；H与hidden第二维一致；使用对应正向的同一版本权重。</li></ul></td><td>FLOAT16、BFLOAT16</td><td>ND</td><td>[V,H]</td><td>×</td></tr>
<tr><td>labels（const aclTensor*）</td><td>输入</td><td>正确类别索引，对应公式中的y。</td><td><ul><li>不支持空Tensor；每项满足0≤labels[i]&lt;V；不接收ignore_index。</li></ul></td><td>INT64</td><td>ND</td><td>[N]</td><td>×</td></tr>
<tr><td>alpha（const aclTensor*）</td><td>输入</td><td>全局归一化常数，对应公式中的α。</td><td><ul><li>不支持空Tensor；必须为有限正数；与正向相同；不支持0维Tensor或按token广播。</li></ul></td><td>FLOAT32</td><td>ND</td><td>[1]</td><td>×</td></tr>
<tr><td>savedMax（const aclTensor*）</td><td>输入</td><td>正向词表得分的逐token最大值，对应公式中的m。</td><td><ul><li>不支持空Tensor；与savedSum配对，且对应当前hidden和weight。</li></ul></td><td>FLOAT32</td><td>ND</td><td>[N]</td><td>×</td></tr>
<tr><td>savedSum（const aclTensor*）</td><td>输入</td><td>正向减去最大值后的指数和，对应公式中的s。</td><td><ul><li>不支持空Tensor；每项为正；不是logsumexp，也不是未减最大值的指数和。</li></ul></td><td>FLOAT32</td><td>ND</td><td>[N]</td><td>×</td></tr>
<tr><td>gradOutput（const aclTensor*）</td><td>输入</td><td>上游损失梯度，对应公式中的q。</td><td><ul><li>不支持空Tensor；单元素Tensor；可为正、负或零；单独求当前loss的梯度时传入1。</li></ul></td><td>FLOAT32</td><td>ND</td><td>[1]</td><td>×</td></tr>
<tr><td>gradWeightOut（aclTensor*）</td><td>输出</td><td>最终weight梯度，对应公式中的D。</td><td><ul><li>不支持空Tensor；shape和dtype与weight一致；调用方预分配；不得与输入内存重叠。</li></ul></td><td>FLOAT16、BFLOAT16</td><td>ND</td><td>[V,H]</td><td>×</td></tr>
<tr><td>workspaceSize（uint64_t*）</td><td>输出</td><td>返回Device临时内存字节数。</td><td>有效可写的Host指针。</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
<tr><td>executor（aclOpExecutor**）</td><td>输出</td><td>返回包含计算流程的执行器。</td><td>有效可写的Host指针。</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>
</tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

<table style="table-layout: fixed; width: 1000px">
<colgroup><col style="width: 260px"><col style="width: 100px"><col style="width: 640px"></colgroup>
<thead><tr><th>返回值</th><th>错误码</th><th>描述</th></tr></thead>
<tbody>
<tr><td>ACLNN_ERR_PARAM_NULLPTR</td><td>161001</td><td>任一必选Tensor参数为空指针。</td></tr>
<tr><td>ACLNN_ERR_PARAM_INVALID</td><td>161002</td><td>Tensor的数据类型、格式、连续性、shape或参数关联关系不满足要求；输出复用了输入的同一Tensor句柄；或当前设备不在接口支持范围内。</td></tr>
</tbody></table>

labels、alpha及缓存的Device数值不由Host同步读取校验，不能依赖上述返回码检测值域错误。

## aclnnChunkLossBackward

- **参数说明**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnChunkLossBackwardGetWorkspaceSize获取。</td>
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

- 返回值

  aclnnStatus：返回状态码，具体参见[aclnn返回码](https://gitcode.com/cann/ops-math/blob/master/docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 所有Tensor必须为同一Device上的连续ND Tensor，均为必选参数。hidden、weight和gradWeightOut必须全部为FLOAT16或全部为BFLOAT16，不支持混合输入类型。
- N、H、V均为正整数，且不超过2147483647。N×H和V×H均不得超过⌊(2^63−1)/4⌋；实际可执行规模还受Device内存及所依赖矩阵乘能力限制，不表示所有满足整数上限的shape都已通过运行验证。
- savedMax和savedSum须与当前hidden、weight的正向计算一致。调用方不得在反向执行完成前修改输入或缓存。正反向投影精度不一致会影响恢复概率的准确性。
- alpha的归一化与gradOutput的缩放各应用一次。跨chunk调用应共用同一全局alpha，并由调用方累加各chunk输出的weight梯度。
- 输入及重算logits应为有限值，savedSum应为有限正值。A5 对 alpha<1 或 >65504 的路径在 FP32 累加后除 alpha，避免 g 提前转低精度导致的部分溢出/下溢。任意有限输入组合仍可能产生超出 FP32 或输出 dtype 范围的中间值，不保证自动清理 NaN/Inf。A2/A3 保留原有归一化顺序，极端 alpha 不在本轮实卡验证范围。
- 概率及归一化使用FLOAT32计算，得分梯度在矩阵乘前转换为hidden的数据类型，权重梯度部分和使用FLOAT32累加；上游缩放后转换为输出类型。低精度转换会产生舍入、下溢或溢出。
- 输出存储不得与任一输入重叠。当前Host检查相同Tensor句柄，调用方仍须保证不同句柄不共享重叠存储。
- 第一段返回的workspaceSize为实际执行计划需要的临时内存大小，不能仅按局部logits块大小估算。第二段异步执行，调用方须在释放输入、输出和workspace前等待stream完成；跨stream使用缓存时须建立依赖。
- 正向grad_hidden由框架保存，框架backward单独乘gradOutput；本接口不负责该乘法。
- 确定性计算：

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT系列产品</term>：当前未承诺确定性计算；默认行为及通过运行时配置切换的能力待确认。
  <!-- end id7 -->

  <!-- npu="A3" id8 -->
  - <term>Atlas A3系列产品</term>：当前未承诺确定性计算；默认行为及通过运行时配置切换的能力待确认。
  <!-- end id8 -->

  <!-- npu="910b" id9 -->
  - <term>Atlas A2系列产品</term>：当前未承诺确定性计算；默认行为及通过运行时配置切换的能力待确认。
  <!-- end id9 -->

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for the full license text.
 */
#include <cstdint>
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn_chunk_loss_backward.h"

#define LOG_PRINT(...) std::printf(__VA_ARGS__)
#define CHECK_RET(cond, action) do { if (!(cond)) { action; } } while (0)

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> allocations;
    ~Resources()
    {
        if (stream != nullptr) { aclrtSynchronizeStream(stream); }
        for (auto t : tensors) { aclDestroyTensor(t); }
        for (auto address : allocations) { aclrtFree(address); }
        if (stream != nullptr) { aclrtDestroyStream(stream); }
        if (deviceSet) { aclrtResetDevice(0); }
        if (initialized) { aclFinalize(); }
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) { size *= dim; }
    return size;
}

bool Init(Resources& resources)
{
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return false);
    resources.initialized = true;
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, return false);
    resources.deviceSet = true;
    return aclrtCreateStream(&resources.stream) == ACL_SUCCESS;
}

template <typename T>
aclTensor* CreateAclTensor(const std::vector<T>& data, const std::vector<int64_t>& shape,
    aclDataType dtype, Resources& resources, void** deviceAddress = nullptr)
{
    auto bytes = GetShapeSize(shape) * sizeof(T);
    void* address = nullptr;
    CHECK_RET(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return nullptr);
    resources.allocations.push_back(address);
    CHECK_RET(aclrtMemcpy(address, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
        return nullptr);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), address);
    if (tensor != nullptr) { resources.tensors.push_back(tensor); }
    if (deviceAddress != nullptr) { *deviceAddress = address; }
    return tensor;
}

int main()
{
    // 1. 初始化Device和Stream，资源在退出时统一释放。
    Resources resources;
    CHECK_RET(Init(resources), LOG_PRINT("ACL initialization failed\n"); return 1);
    // 2. 构造N=1、H=1、V=2的例子。uint16_t保存FLOAT16的原始位表示。
    auto hidden = CreateAclTensor<uint16_t>({0x3c00}, {1, 1}, ACL_FLOAT16, resources); // 1.0
    auto weight = CreateAclTensor<uint16_t>({0, 0}, {2, 1}, ACL_FLOAT16, resources);
    auto labels = CreateAclTensor<int64_t>({0}, {1}, ACL_INT64, resources);
    auto alpha = CreateAclTensor<float>({1.0f}, {1}, ACL_FLOAT, resources);
    // logits全为0，因此savedMax=0、savedSum=exp(0)+exp(0)=2。
    auto savedMax = CreateAclTensor<float>({0.0f}, {1}, ACL_FLOAT, resources);
    auto savedSum = CreateAclTensor<float>({2.0f}, {1}, ACL_FLOAT, resources);
    auto gradOutput = CreateAclTensor<float>({1.0f}, {1}, ACL_FLOAT, resources);
    void* outputAddress = nullptr;
    auto output = CreateAclTensor<uint16_t>({0, 0}, {2, 1}, ACL_FLOAT16, resources, &outputAddress);
    CHECK_RET(hidden && weight && labels && alpha && savedMax && savedSum && gradOutput && output,
        LOG_PRINT("Tensor construction failed\n"); return 1);
    // 3. 查询workspace并创建执行器。
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnChunkLossBackwardGetWorkspaceSize(hidden, weight, labels, alpha,
        savedMax, savedSum, gradOutput, output, &workspaceSize, &executor);
    CHECK_RET(status == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", status); return 1);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 1);
        resources.allocations.push_back(workspace);
    }
    // 4. 异步执行并等待结果。
    status = aclnnChunkLossBackward(workspace, workspaceSize, executor, resources.stream);
    CHECK_RET(status == ACL_SUCCESS, LOG_PRINT("Backward failed: %d\n", status); return 1);
    CHECK_RET(aclrtSynchronizeStream(resources.stream) == ACL_SUCCESS, return 1);
    // 5. 拷贝输出，预期FLOAT16位表示为[-0.5, 0.5]，即[0xb800, 0x3800]。
    uint16_t result[2] = {};
    CHECK_RET(aclrtMemcpy(result, sizeof(result), outputAddress, sizeof(result),
        ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, return 1);
    LOG_PRINT("dW bits: [0x%04x, 0x%04x], expected [0xb800, 0x3800]\n", result[0], result[1]);
    return result[0] == 0xb800 && result[1] == 0x3800 ? 0 : 1;
}

```
