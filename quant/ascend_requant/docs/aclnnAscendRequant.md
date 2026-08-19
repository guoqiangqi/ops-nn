# aclnnAscendRequant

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

算子功能：将 INT8 量化网络中上游 Conv/MatMul 在 INT8 权重下产生的 INT32 累加结果，按反量化缩放因子重新量化回 INT8，作为下一层 INT8 计算的输入。`req_scale` 为 UINT64 类型的硬件亲和反量化缩放因子（DeqScale 编码），按 numpy 广播规则作用到 `x`；计算结果按 round-to-nearest-even 取整并饱和到 INT8 范围 `[-128, 127]`。`relu_flag` 为 `true` 时对结果负值截零（融合 ReLU）。

计算公式：

  $$
  y = \text{SaturateInt8}(\text{RoundToNearestEven}(x \times scale))
  $$

  其中 `scale` 由 `req_scale`（UINT64 DeqScale 编码）解码得到，`SaturateInt8` 将结果饱和到 `[-128, 127]`。当 `relu_flag=true` 时再执行 $y = \max(y, 0)$。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnAscendRequantGetWorkspaceSize”接口获取计算所需 workspace 大小以及包含了算子计算流程的执行器，再调用“aclnnAscendRequant”接口执行计算。

```cpp
aclnnStatus aclnnAscendRequantGetWorkspaceSize(
    const aclTensor  *x,
    const aclTensor  *reqScale,
    bool              reluFlag,
    const aclTensor  *out,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnAscendRequant(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream)
```

## aclnnAscendRequantGetWorkspaceSize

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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>待再量化的 INT32 累加结果，对应公式中x。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为INT32。</li><li>shape需与reqScale满足numpy广播关系。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>reqScale（aclTensor*）</td>
      <td>输入</td>
      <td>UINT64 硬件亲和反量化缩放因子（DeqScale 编码），对应公式中scale的来源。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为UINT64。</li><li>shape需可按numpy广播规则广播到x，且rank(reqScale)需小于等于rank(x)。</li></ul></td>
      <td>UINT64</td>
      <td>ND</td>
      <td>0-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>reluFlag（bool）</td>
      <td>输入</td>
      <td>是否对再量化结果融合ReLU，对应属性relu_flag。</td>
      <td>传入true时对结果负值截零，传入false时输出可含负值，默认语义为false。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>再量化 INT8 结果，对应公式中y。</td>
      <td><ul><li>不能传入空指针，支持空Tensor。</li><li>数据类型需为INT8。</li><li>shape需与x相同，dtype恒为INT8。</li></ul></td>
      <td>INT8</td>
      <td>ND</td>
      <td>1-8</td>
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
      <td>x、reqScale、out或executor传入空指针。</td>
    </tr>
  </tbody></table>

## aclnnAscendRequant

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
    <tr><td>workspaceSize</td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnAscendRequantGetWorkspaceSize获取。</td></tr>
    <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
    <tr><td>stream</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码。

## 约束说明

- 确定性说明：aclnnAscendRequant默认确定性实现。

- 数据类型固定组合：`x` 为 INT32、`reqScale` 为 UINT64、`out` 为 INT8，不支持其他数据类型组合。
- 数据格式仅支持 ND。
- `x` 的维度范围为 1-8；`reqScale` 的维度范围为 0-8，且 `rank(reqScale)` 需小于等于 `rank(x)`。
- `reqScale` 的 shape 需可按 numpy 广播规则广播到 `x` 的 shape，广播在 Kernel 内处理；输出 shape 等于 `x` 的 shape。
- 输入需为连续 Tensor，不支持非连续 Tensor。
- <term>Ascend 950PR/Ascend 950DT</term>：本算子仅在该产品上支持。

## 调用示例

```cpp
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnn_ascend_requant.h"

#define CHECK_ACL(x)                                                          \
    do {                                                                      \
        aclError __ret = (x);                                                 \
        if (__ret != ACL_SUCCESS) {                                           \
            fprintf(stderr, "ACL error %d at %s:%d: %s\n",                    \
                    __ret, __FILE__, __LINE__, #x);                           \
            return -1;                                                        \
        }                                                                     \
    } while (0)

#define CHECK_ACLNN(x)                                                        \
    do {                                                                      \
        aclnnStatus __ret = (x);                                              \
        if (__ret != 0) {                                                     \
            fprintf(stderr, "ACLNN error %d at %s:%d: %s\n",                  \
                    __ret, __FILE__, __LINE__, #x);                           \
            return -1;                                                        \
        }                                                                     \
    } while (0)

int main()
{
    // 1. 初始化设备与Stream
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 构造输入输出：x(int32,[4])、reqScale(uint64,[1]标量广播)、out(int8,[4])
    const int64_t dimsX[]  = {4};
    const int64_t dimsS[]  = {1};
    const int64_t strides[] = {1};
    const int64_t storageX[] = {4};
    const int64_t storageS[] = {1};

    std::vector<int32_t>  xHost = {1, 2, 3, 4};
    std::vector<uint64_t> sHost = {1};
    std::vector<int8_t>   yHost(4, 0);

    size_t xBytes = 4 * sizeof(int32_t);
    size_t sBytes = 1 * sizeof(uint64_t);
    size_t yBytes = 4 * sizeof(int8_t);

    void *devX = nullptr;
    void *devS = nullptr;
    void *devY = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devS, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devY, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(devX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devS, sBytes, sHost.data(), sBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor *x = aclCreateTensor(dimsX, 1, ACL_INT32, strides, 0,
                                   ACL_FORMAT_ND, storageX, 1, devX);
    aclTensor *reqScale = aclCreateTensor(dimsS, 1, ACL_UINT64, strides, 0,
                                          ACL_FORMAT_ND, storageS, 1, devS);
    aclTensor *out = aclCreateTensor(dimsX, 1, ACL_INT8, strides, 0,
                                     ACL_FORMAT_ND, storageX, 1, devY);

    // 3. 两段式接口调用：先获取workspace与executor，再执行计算
    bool reluFlag = false;
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACLNN(aclnnAscendRequantGetWorkspaceSize(x, reqScale, reluFlag,
                                                    out, &workspaceSize, &executor));

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACLNN(aclnnAscendRequant(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 4. 结果回传
    CHECK_ACL(aclrtMemcpy(yHost.data(), yBytes, devY, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // 5. 释放资源
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(x);
    aclDestroyTensor(reqScale);
    aclDestroyTensor(out);
    aclrtFree(devX);
    aclrtFree(devS);
    aclrtFree(devY);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```
