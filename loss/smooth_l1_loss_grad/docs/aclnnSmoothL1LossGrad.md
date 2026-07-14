# aclnnSmoothL1LossGrad

> 本文档为 SmoothL1LossGrad 算子的 aclnnAPI 接口文档。
> 说明：CANN 侧 canndev 原型为 TBE DSL 算子（GEIR only，无 aclnn 接口），本接口为 registry-invoke Ascend C V2 从零开发新增交付件。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------:|
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

> 当前任务目标平台为 <term>Ascend 950PR/Ascend 950DT</term>（arch35，DAV_3510），按 Ascend910B 语义从零移植。其余产品暂不在本次交付范围（Ascend910B 仅作为算法语义参考基线，非本任务构建目标）。

## 功能说明

- 接口功能：计算 Smooth L1 Loss 在 `reduction='none'` 语义下对预测值 predict 的梯度，并与上游梯度 dout 相乘输出。该算子用于目标检测模型训练中边界框回归分支的反向传播。为逐元素运算，无归约（mean/sum 归约由前向 SmoothL1Loss 承担）。
- 计算公式：

  令 predict 为预测值，label 为目标值，dout 为上游梯度，sigma 为平滑阈值属性（默认 1.0，取值 > 0）。

  $$
  gradient = clamp\left(\frac{predict - label}{sigma}, -1, 1\right) \times dout
  $$

  等价的先钳位再归一化形式（天然规避除零，与实现指令链一致）：

  $$
  gradient = \frac{\max(\min(predict - label,\ sigma),\ -sigma)}{sigma} \times dout
  $$

  其中 sigma 等价于 PyTorch `smooth_l1_loss` 的 beta 参数。当差值 `predict - label = 0` 时 gradient = 0。

## 函数原型

每个算子分为[两段式接口](../../../docs/context/两段式接口.md)，必须先调用"aclnnSmoothL1LossGradGetWorkspaceSize"接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用"aclnnSmoothL1LossGrad"接口执行计算。

```cpp
aclnnStatus aclnnSmoothL1LossGradGetWorkspaceSize(
  const aclTensor  *predict,
  const aclTensor  *label,
  const aclTensor  *dout,
  double            sigma,
  aclTensor        *gradient,
  uint64_t         *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnSmoothL1LossGrad(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnSmoothL1LossGradGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 300px">
  <col style="width: 350px">
  <col style="width: 250px">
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
    </tr></thead>
  <tbody>
    <tr>
      <td>predict（aclTensor*）</td>
      <td>输入</td>
      <td>预测值，对应公式中predict。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型需与label、dout一致。</li><li>shape需与label、dout一致。</li></ul></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>label（aclTensor*）</td>
      <td>输入</td>
      <td>目标值，对应公式中label。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape与predict保持一致。</li></ul></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dout（aclTensor*）</td>
      <td>输入</td>
      <td>上游梯度，对应公式中dout。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型与predict保持一致。</li><li>shape与predict保持一致。</li></ul></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sigma（double）</td>
      <td>输入</td>
      <td>Smooth L1平滑阈值属性，对应公式中sigma，等价PyTorch的beta。</td>
      <td>取值需大于0，默认1.0。不支持sigma≤0降级为L1的语义。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradient（aclTensor*）</td>
      <td>输出</td>
      <td>输出梯度，对应公式中gradient。</td>
      <td><ul><li>支持空Tensor。</li><li>数据类型需与predict一致。</li><li>shape需与predict一致。</li></ul></td>
      <td>FLOAT16、FLOAT、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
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
    </tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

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
      <td>predict、label、dout、gradient存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>predict、label或dout的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>predict、label、dout的数据类型不一致。</td>
    </tr>
    <tr>
      <td>predict、label、dout、gradient的shape不一致。</td>
    </tr>
    <tr>
      <td>sigma取值不大于0。</td>
    </tr>
  </tbody></table>

## aclnnSmoothL1LossGrad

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnSmoothL1LossGradGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnSmoothL1LossGrad默认确定性实现。（算子为纯逐元素运算，不含Reduce/矩阵累加，相同输入必然产生相同输出。）
- predict、label、dout三者的数据类型必须一致，且均为FLOAT16、FLOAT、BFLOAT16之一；gradient的数据类型与predict一致。
- predict、label、dout、gradient四者的shape必须一致（当前不支持broadcast）。
- sigma取值必须大于0（默认1.0），不实现sigma≤0降级为L1 Loss backward的语义。
- <term>Ascend 950PR/Ascend 950DT</term>：BFLOAT16在计算时升为FLOAT32计算、结果降回BFLOAT16；FLOAT16采用原生精度计算，不做FLOAT16→FLOAT32提升。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

完整示例代码请参考：[`examples/test_aclnn_smooth_l1_loss_grad.cpp`](../examples/test_aclnn_smooth_l1_loss_grad.cpp)

以下为 ACLNN 两段式接口调用的核心流程示例（float32 用例）：

```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn_smooth_l1_loss_grad.h"

// CPU golden：gradient = clamp((predict - label) / sigma, -1, 1) * dout
static float GoldenScalar(float predict, float label, float dout, double sigma)
{
    double diff = static_cast<double>(predict) - static_cast<double>(label);
    double c = std::min(std::max(diff, -sigma), sigma);
    double s = c / sigma;
    return static_cast<float>(s * static_cast<double>(dout));
}

int main()
{
    // 1. 初始化 ACL 与 Stream
    const int32_t deviceId = 0;
    aclError ret = aclInit(nullptr);
    ret = aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 2. 准备输入数据（覆盖 diff>σ / |diff|≤σ / diff<−σ / diff=0 拐点）
    const double sigma = 1.0;
    std::vector<float> hPredict = {3.0f, -2.0f, 0.5f, 1.0f, -0.5f, 5.0f, -5.0f, 2.0f};
    std::vector<float> hLabel   = {0.0f,  0.0f, 0.0f, 0.5f,  0.5f, 0.0f,  0.0f, 2.0f};
    std::vector<float> hDout    = {1.0f,  1.0f, 1.0f, 2.0f,  2.0f, 0.5f,  0.5f, 3.0f};
    const int64_t numElements = static_cast<int64_t>(hPredict.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    // 3. 分配 Device 内存并拷贝输入数据
    void* dPredict = nullptr;
    void* dLabel   = nullptr;
    void* dDout    = nullptr;
    void* dOut     = nullptr;
    aclrtMalloc(&dPredict, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dLabel,   tensorSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dDout,    tensorSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dOut,     tensorSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dPredict, tensorSize, hPredict.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dLabel,   tensorSize, hLabel.data(),   tensorSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDout,    tensorSize, hDout.data(),    tensorSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 4. 创建 aclTensor
    aclTensor* aclPredict = aclCreateTensor(shape.data(), numDims, ACL_FLOAT,
                                            nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dPredict);
    aclTensor* aclLabel   = aclCreateTensor(shape.data(), numDims, ACL_FLOAT,
                                            nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dLabel);
    aclTensor* aclDout    = aclCreateTensor(shape.data(), numDims, ACL_FLOAT,
                                            nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dDout);
    aclTensor* aclOut     = aclCreateTensor(shape.data(), numDims, ACL_FLOAT,
                                            nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dOut);

    // 5. 第一段：GetWorkspaceSize 获取 workspace 和执行器（本算子预期 workspaceSize=0）
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnSmoothL1LossGradGetWorkspaceSize(aclPredict, aclLabel, aclDout,
                                           sigma, aclOut, &workspaceSize, &executor);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    // 6. 第二段：执行计算
    aclnnSmoothL1LossGrad(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    // 7. 拷贝输出并比对（fp32 双万分之一：rtol=atol=1e-4）
    std::vector<float> hOut(numElements, 0.0f);
    aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST);
    const float rtol = 1e-4f;
    const float atol = 1e-4f;
    bool passed = true;
    for (int64_t i = 0; i < numElements; ++i) {
        float expected = GoldenScalar(hPredict[i], hLabel[i], hDout[i], sigma);
        float err = std::abs(hOut[i] - expected);
        float tol = atol + rtol * std::abs(expected);
        if (err > tol) passed = false;
        std::cout << "  gradient=" << hOut[i] << " (expected " << expected
                  << ", err " << err << (err <= tol ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float32" : "[FAIL] float32") << std::endl;

    // 8. 资源释放
    aclDestroyTensor(aclPredict);
    aclDestroyTensor(aclLabel);
    aclDestroyTensor(aclDout);
    aclDestroyTensor(aclOut);
    if (workspace) aclrtFree(workspace);
    aclrtFree(dPredict);
    aclrtFree(dLabel);
    aclrtFree(dDout);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return passed ? 0 : 1;
}
```

> **说明**：完整示例还包含 float16 用例和 sigma 变体（sigma=2.0）用例，以及 fp16↔float 互转辅助函数，详见 [`examples/test_aclnn_smooth_l1_loss_grad.cpp`](../examples/test_aclnn_smooth_l1_loss_grad.cpp)。编译方式参见 `examples/CMakeLists.txt`，运行方式参见 `examples/run.sh`。
