# aclnnThnnFusedLstmCell

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>昇腾910_95 AI处理器</term>                             |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品 </term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |
| <term>Atlas 200/300/500 推理产品</term>                      |    ×     |

## 功能说明

- 算子功能：实现长短期记忆网络单元（LSTM Cell）的单步前向计算。支持遗忘门、输入门、输出门和候选状态的计算，并输出当前时刻的隐状态和细胞状态。
- 计算公式：
  
  计算线性变换与门控激活值：
  
  $$
  \begin{aligned}
  b &= b_{ih} + b_{hh} \\
  gates &= x W_{ih}^T + h_{prev} W_{hh}^T + b \\
  i_{out} &= \sigma(gates_{i}) \\
  f_{out} &= \sigma(gates_{f}) \\
  j_{out} &= \tanh(gates_{c}) \\
  o_{out} &= \sigma(gates_{o})
  \end{aligned}
  $$
  
  更新细胞状态：
  
  $$
  c_{out} = f_{out} \odot c_{prev} + i_{out} \odot j_{out}
  $$
  
  更新隐状态：
  
  $$
  \begin{aligned}
  tanhc &= \tanh(c_{out}) \\
  h_{out} &= o_{out} \odot tanhc
  \end{aligned}
  $$
  
  相关符号说明：
  
  * 输入 $x = \text{input}$
  * 上一时刻隐状态 $h_{prev} = \text{hx}[0]$
  * 上一时刻细胞状态 $c_{prev} = \text{hx}[1]$
  * 权重 $W_{ih} = \text{w\_ih}$, $W_{hh} = \text{w\_hh}$
  * 偏置 $b_{ih} = \text{bias\_ih\_optional}$, $b_{hh} = \text{bias\_hh\_optional}$ ，如无偏置则不涉及相关计算
  * 将 $gates$ 沿最后一维平均切分为 4 个分量，即 $gates \xrightarrow{\text{split}} [gates_i, gates_f, gates_c, gates_o]$
  * $\sigma$ 为 Sigmoid 激活函数，$\odot$ 为逐元素乘积

## 函数原型

每个算子分为[两段式接口](../../../docs/context/两段式接口.md)，必须先调用“aclnnThnnFusedLstmCellGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnThnnFusedLstmCell”接口执行计算。

```Cpp
aclnnStatus aclnnThnnFusedLstmCellGetWorkspaceSize(
  const aclTensor    *inputGates, 
  const aclTensor    *hiddenGates, 
  const aclTensor    *cx, 
  const aclTensor    *inputBiasOptional, 
  const aclTensor    *hiddenBiasOptional, 
  aclTensor          *hyOut, 
  aclTensor          *cyOut, 
  aclTensor          *storageOut,
  uint64_t           *workspaceSize, 
  aclOpExecutor      **executor);
```

```Cpp
aclnnStatus aclnnThnnFusedLstmCell(
  void              *workspace, 
  uint64_t           workspaceSize, 
  aclOpExecutor     *executor, 
  const aclrtStream  stream)
```

## aclnnThnnFusedLstmCellGetWorkspaceSize

- **参数说明：**

<table><thead>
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
      <td>inputGates</td>
      <td>输入</td>
      <td>输入层的4个门，即输入门（Input Gate）、候选细胞状态（Cell Candidate）、遗忘门（Forget Gate）、输出门（Output Gate）的值。</td>
      <td>shape为(batch_size, 4*hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenGates</td>
      <td>输入</td>
      <td>隐藏层的4个门的值。</td>
      <td>shape为(batch_size, 4*hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cx</td>
      <td>输入</td>
      <td>上一时的刻细胞状态。</td>
      <td>shape均为(batch_size, hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputBiasOptional</td>
      <td>可选输入</td>
      <td>可选的输入偏置。传入nullptr时，代表没有偏置。</td>
      <td>shape为(4*hidden_size,)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hiddenBiasOptional</td>
      <td>可选输入</td>
      <td>可选的隐藏层偏置。传入nullptr时，代表没有偏置。</td>
      <td>shape为(4*hidden_size,)。当inputBiasOptional输入有效时，hiddenBiasOptional须有效，否则须为nullptr。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>hyOut</td>
      <td>输出</td>
      <td>当前时刻的隐状态，即当前时刻的输出。</td>
      <td>shape为(batch_size, hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cyOut</td>
      <td>输出</td>
      <td>当前时刻的细胞状态。</td>
      <td>shape为(batch_size, hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>storageOut</td>
      <td>输出</td>
      <td>4个门的激活值，提供给反向计算。</td>
      <td>shape为(batch_size, 4 * hidden_size)。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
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
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>
- **返回值：**

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

第一段接口会完成入参校验，出现以下场景时报错：

<table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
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
      <td>传入的tensor是空指针。</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>参数的数据类型或数据格式不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>参数的维度不在支持的范围内，或shape不满足参数之间的数量关系。</td>
    </tr>
  </tbody></table>

## aclnnThnnFusedLstmCell

- **参数说明：**
  
  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnThnnFusedLstmCellGetWorkspaceSize获取。</td>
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
- **返回值：**
  
  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/context/aclnn返回码.md)。

## 约束说明

* 确定性说明：aclnnThnnFusedLstmCell默认确定性实现。
* 所有输入的数据类型需保持一致。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/context/编译与运行样例.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_abs.h"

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

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，初始化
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

int main() {
  // 1. （固定写法）device/stream初始化，参考acl API文档
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> selfShape = {4, 2};
  std::vector<int64_t> outShape = {4, 2};

  void* selfDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;

  aclTensor* self = nullptr;
  aclTensor* out = nullptr;

  std::vector<float> selfHostData = {1, -1, -1, -2, 2, -2, -3, 3};
  std::vector<float> outHostData = {1, -1, -1, -2, 2, -2, -3, 3};

  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用aclnnThnnFusedLstmCell第一段接口
  ret = aclnnThnnFusedLstmCellGetWorkspaceSize(self, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnThnnFusedLstmCellGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  // 调用aclnnThnnFusedLstmCell第二段接口
  ret = aclnnThnnFusedLstmCell(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnThnnFusedLstmCell failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  PrintOutResult(outShape, &outDeviceAddr);

  // 6. 释放aclTensor，需要根据具体API的接口定义修改
  aclDestroyTensor(self);
  aclDestroyTensor(out);

  // 7. 释放device资源
  aclrtFree(selfDeviceAddr);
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

# 实现说明ThnnFusedLstmCell

## 计算图

```mermaid
graph LR
    A1[(inputGates)] --> R1([l0op::Contiguous]) --> C
    A2[(hiddenGates)] --> R2([l0op::Contiguous]) --> C
    A3[(cx)] --> R3([l0op::Contiguous]) --> C
    A4[(inputBias)] --> R4([l0op::Contiguous]) --> C
    A5[(hiddenBias)] --> R5([l0op::Contiguous]) --> C

    C([l0op::ThnnFusedLstmCell])

    C --> E2[(hy)]
    C --> E3[(cy)]
    C --> E4[(storage)]

```

# 附录

### 1.缓存机制

是

### 2.归属领域

aclnnop\_ops\_train，NN网络算子训练库；

### 3. Pytorch AtenIR

待补充

### 4. AtenIR参数描述

待补充

### 5. HostAPI接口约束

| **功能维度** | **已支持**     | **应支持但未支持** |
| -------------------- | ---------------------- | -------------------------- |
| 数据类型           | FLOAT、FLOAT16 |      NA    |
| 数据格式           | ND                   | NA                       |
| 空Tensor           | 支持空进空出         | NA                       |
| 非连续Tensor    | 支持    | NA                       |

### 6. HostAPI异常处理

以下场景会出现参数校验异常：

1. 传入的非可选输入是空指针。
2. 传入的inputBiasOptional、hiddenBiasOptional中只有1个为空指针。
3. 输入的数据类型不在支持的范围内。
4. 输入的数据格式不在支持的范围内。
5. 输入的shape不在支持的范围内，或不满足数量关系。

### 7. 兼容性说明

1. 功能兼容性：兼容 Pytorch 框架；
2. 平台兼容性：已支持的芯片版本，功能无差异；
3. 接口兼容性：新增接口；
4. 行为兼容性：新增接口；
5. 性能兼容性：新增接口；
6. 资源兼容性：新增接口；
7. 错误处理兼容性：新增接口；

### 8. inf/nan效果说明
1. 当输入的gates、bias中存在inf值时，由于激活函数的特性，结果仍将为有限值
2. 当cx中存在inf值时，在与细胞候选激活值相乘时可能乘以零，导致出现nan值，结果中可能出现nan值
3. 当输入中存在nan值时，输出中将出现nan值