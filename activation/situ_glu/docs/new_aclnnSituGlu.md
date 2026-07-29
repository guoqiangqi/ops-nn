# aclnnSituGlu

[ 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/situ_glu)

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

- 接口功能：SiTU门控线性单元（SiTU Gated Linear Unit）激活函数。对输入张量x沿指定维度切分为门控（gate）与上路径（up）两半，按SiTU公式计算输出。
- 计算公式：

  对给定的输入张量x，其维度为[a, b, c, d, e, f, g, ...]，aclnnSituGlu对其执行以下计算：

  1. 将x基于输入参数dim进行合轴，合轴后维度为[pre, cut]。其中cut轴为需要切分为两个张量的轴，cut必须为偶数。令h = cut // 2。

  2. 根据输入参数activate_left对x进行前后切分：

     - activate_left为true时：

     $$
     gate = x[:, :h], \quad up = x[:, h:]
     $$

     - activate_left为false时：

     $$
     gate = x[:, h:], \quad up = x[:, :h]
     $$

  3. 根据输入参数beta、linear_beta进行SiTU计算：

     $$
     situ\_a = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \text{sigmoid}(gate)
     $$

     当linear_beta > 0时：

     $$
     up = linear\_beta \cdot \tanh\left(\frac{up}{linear\_beta}\right)
     $$

  4. 输出：

     $$
     y = situ\_a \cdot up
     $$

  5. 重塑输出张量y的维度数量与合轴前的x的维度数量一致，dim轴上的大小为x的一半，其他维度与x相同。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSituGluGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSituGlu"接口执行计算。

```cpp
aclnnStatus aclnnSituGluGetWorkspaceSize(
    const aclTensor *x,
    int64_t          dim,
    double           beta,
    double           linear_beta,
    bool             activate_left,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnSituGlu(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnSituGluGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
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
      <td>公式中的输入x。</td>
      <td><ul><li>不支持空Tensor。</li><li>输入不支持包含±inf或nan。</li><li>shape必须在入参dim对应的维度上为偶数。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dim（int64_t）</td>
      <td>输入</td>
      <td>公式中的输入dim，表示对x进行合轴以及切分的维度序号。</td>
      <td>取值范围为[-x.dim(), x.dim()-1]，默认-1。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>beta（double）</td>
      <td>输入</td>
      <td>公式中的输入beta，SiTU门控部分的缩放系数。</td>
      <td>建议为非零值，默认1.0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>linear_beta（double）</td>
      <td>输入</td>
      <td>公式中的输入linear_beta，up路径线性tanh的缩放系数。小于等于0时up路径不进行变换。</td>
      <td>默认0.0。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activate_left（bool）</td>
      <td>输入</td>
      <td>公式中的输入activate_left，表示切分x时gate是否为前半部分。</td>
      <td>true表示gate为前半、up为后半；false表示gate为后半、up为前半。默认true。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>公式中的输出y。</td>
      <td><ul><li>不支持空Tensor。</li><li>shape在入参dim对应的维度上为x的一半，其他维度与x一致。</li><li>数据类型与x一致。</li></ul></td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 650px">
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
      <td>x、out存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x或out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x或out的shape维度不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>dim不在指定的取值范围内或x在dim对应维度上不能被2整除。</td>
    </tr>
    <tr>
      <td>out的维度数与x不一致，或out在dim对应维度上的大小不等于x的一半。</td>
    </tr>
    <tr>
      <td>out的数据类型与x不匹配。</td>
    </tr>
  </tbody></table>

## aclnnSituGlu

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 770px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSituGluGetWorkspaceSize获取。</td>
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
  </tbody></table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性说明：aclnnSituGlu默认确定性实现。
- 输入数据类型支持FLOAT（float32）、FLOAT16（fp16）、BFLOAT16（bf16），输出数据类型与输入保持一致；fp16/bf16输入时算子内部统一转为float32计算后再转回原数据类型。
- 输入x在dim维度上的大小必须为偶数。
- dim取值范围为[-x.dim(), x.dim()-1]，默认-1。
- 输入不支持包含±inf或nan。
- 不支持非连续Tensor。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

- <term>Ascend 950PR/Ascend 950DT</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：

  ```cpp
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_situ_glu.h"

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
  int CreateAclTensor(
      const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
      aclTensor** tensor)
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
      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
          *deviceAddr);
      return 0;
  }

  int main()
  {
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      std::vector<int64_t> xShape = {2, 32};
      std::vector<int64_t> outShape = {2, 16};
      void* xDeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      aclTensor* x = nullptr;
      aclTensor* out = nullptr;
      std::vector<float> xHostData = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                      16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                      32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                      48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

      int64_t dim = -1;
      double beta = 1.0;
      double linear_beta = 0.0;
      bool activate_left = true;
      ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      uint64_t workspaceSize = 0;
      aclOpExecutor* executor;
      ret = aclnnSituGluGetWorkspaceSize(x, dim, beta, linear_beta, activate_left, out, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGluGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
      }
      ret = aclnnSituGlu(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituGlu failed. ERROR: %d\n", ret); return ret);

      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      auto size = GetShapeSize(outShape);
      std::vector<float> resultData(size, 0);
      ret = aclrtMemcpy(
          resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
      for (int64_t i = 0; i < size; i++) {
          LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
      }
      aclDestroyTensor(x);
      aclDestroyTensor(out);
      aclrtFree(xDeviceAddr);
      aclrtFree(outDeviceAddr);
      if (workspaceSize > 0) {
          aclrtFree(workspaceAddr);
      }
      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
      return 0;
  }
  ```

## 实现说明（不对外，代码上库评审需要，md文件上gitcode前删除）

<font color="#FF0000">**（暂时只对内，md文件上传gitee前需删除！！）**</font>

### 计算图一：

场景：当输入数据类型为FLOAT（float32）时，直接使用float32完成计算。

```mermaid
graph LR
    A[(x)] --> B([Split])
    B --> C[gate]
    B --> D[up]
    C --> E([tanh gate/beta])
    C --> F([sigmoid gate])
    E --> G([beta * tanh * sigmoid])
    F --> G
    G --> H[situ_a]
    D --> I{linear_beta > 0?}
    I -->|是| J([linear_beta * tanh up/linear_beta])
    I -->|否| K[up 原值]
    J --> L[up']
    K --> L
    H --> M([situ_a * up'])
    L --> M
    M --> N[(y)]
```

### 计算图二：

场景：当输入数据类型为FLOAT16（fp16）或BFLOAT16（bf16）时，先将输入转为float32计算，最后再转回原数据类型。

```mermaid
graph LR
    A[(x fp16/bf16)] --> B([Cast to fp32])
    B --> C([Split])
    C --> D[gate fp32]
    C --> E[up fp32]
    D --> F([tanh gate/beta])
    D --> G([sigmoid gate])
    F --> H([beta * tanh * sigmoid])
    G --> H
    H --> I[situ_a fp32]
    E --> J{linear_beta > 0?}
    J -->|是| K([linear_beta * tanh up/linear_beta])
    J -->|否| L[up 原值]
    K --> M[up' fp32]
    L --> M
    I --> N([situ_a * up'])
    M --> N
    N --> O([Cast to fp16/bf16])
    O --> P[(y)]
```

## 附录（不对外，代码上库评审需要，md文件上gitcode前删除）

<font color="#FF0000">**（暂时只对内，md文件上传gitee前需删除！！）**</font>

### 1. 归属领域

算子仓/算子分类：ops-nn/activation

### 2. Pytorch AtenIR

本算子为自定义算子，无对应PyTorch原生AtenIR。算子定义如下：

```
REG_OP(SituGlu)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(dim, Int, -1)
    .ATTR(beta, Float, 1.0)
    .ATTR(linear_beta, Float, 0.0)
    .ATTR(activate_left, Bool, true)
```

### 3. AtenIR参数描述

| 类型 | 名称 | 描述 | NPU支持的数据类型 | CPU支持的数据类型 |
| ---- | ---- | ---- | ------------------ | ----------------- |
| 输入 | x | 输入tensor | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |
| 属性 | dim | 切分维度 | INT64 | INT64 |
| 属性 | beta | SiTU门控缩放系数 | FLOAT | FLOAT |
| 属性 | linear_beta | up路径tanh缩放系数 | FLOAT | FLOAT |
| 属性 | activate_left | gate是否为前半 | BOOL | BOOL |
| 输出 | y | 输出tensor | FLOAT、FLOAT16、BFLOAT16 | FLOAT、FLOAT16、BFLOAT16 |

### 4. HostAPI接口约束

| **功能维度** | **已支持** | **应支持但未支持** |
| ------------ | ---------- | ------------------ |
| 数据类型 | FLOAT、FLOAT16、BFLOAT16 | 无 |
| 数据格式 | ND | NA |
| 空Tensor | 不支持 | NA |
| 非连续Tensor | 不支持 | NA |

### 5. HostAPI异常处理

以下场景会出现参数校验异常：

1. 传入的x、out是空指针时。
2. x或out的数据类型不在支持的范围之内。
3. x或out的shape维度不在支持的范围之内。
4. dim不在取值范围[-x.dim(), x.dim()-1]内。
5. x在dim对应维度上的大小不能被2整除。
6. out的维度数与x不一致。
7. out在dim对应维度上的大小不等于x的一半。
8. out的数据类型与x不匹配。

### 6. 兼容性说明

1. 功能兼容性：自定义算子，兼容SiTU GLU激活函数数学定义；
2. 平台兼容性：已支持的芯片版本（Ascend 950PR/Ascend 950DT、Atlas A3训练系列产品/Atlas A3推理系列产品、Atlas A2训练系列产品/Atlas A2推理系列产品），功能无差异；
3. 接口兼容性：新增接口；
4. 行为兼容性：新增接口；
5. 性能兼容性：新增接口；
6. 资源兼容性：新增接口；
7. 错误处理兼容性：新增接口；
