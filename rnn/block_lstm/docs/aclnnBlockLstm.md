# aclnnBlockLstm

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

- 接口功能：实现统一的TF BlockLSTM（V1+V2）前向计算。在T个时间步上计算LSTM的细胞状态和隐状态，同时输出每个时间步的输入门、遗忘门、输出门和候选状态。
- 计算公式：

  计算门控激活值：

  $$
  \begin{aligned}
  gates &= x \cdot w_{ix} + h_{prev} \cdot w_{hh} + b \\
  i_{out} &= \sigma(gates_{i}) \\
  f_{out} &= \sigma(gates_{f} + forgetBias) \\
  g_{out} &= \tanh(gates_{g}) \\
  o_{out} &= \sigma(gates_{o})
  \end{aligned}
  $$

  更新细胞状态：

  $$
  \begin{aligned}
  ci_{out} &= g_{out} \\
  cs_{out} &= f_{out} \odot cs_{prev} + i_{out} \odot ci_{out}
  \end{aligned}
  $$

  若 cellClip > 0，则对细胞状态进行裁剪：

  $$
  cs_{out} = \min(\max(cs_{out}, -cellClip), cellClip)
  $$

  更新隐状态：

  $$
  \begin{aligned}
  co_{out} &= \tanh(cs_{out}) \\
  h_{out} &= o_{out} \odot co_{out}
  \end{aligned}
  $$

  若 usePeephole 为 true，则门控计算中引入窥孔连接：

  $$
  \begin{aligned}
  i_{out} &= \sigma(gates_{i} + wci \odot cs_{prev}) \\
  f_{out} &= \sigma(gates_{f} + forgetBias + wcf \odot cs_{prev}) \\
  o_{out} &= \sigma(gates_{o} + wco \odot cs_{out})
  \end{aligned}
  $$

  相关符号说明：

  * $x$ 为输入序列，形状为 $(T, B, I)$，其中 $T$ 为时间步数，$B$ 为batch size，$I$ 为输入维度
  * $w$ 为融合权重矩阵，形状为 $(I+H, 4H)$，其中 $H$ 为隐层维度
  * $b$ 为偏置，形状为 $(4H,)$
  * $cs_{prev}$ 和 $h_{prev}$ 分别为上一时刻的细胞状态和隐状态，形状均为 $(B, H)$
  * $wci$、$wcf$、$wco$ 为窥孔权重，形状均为 $(H,)$
  * gate_order="ifco" 对应 TF BlockLSTMV2；gate_order="icfo" 对应 TF BlockLSTM (V1)
  * $\sigma$ 为Sigmoid激活函数，$\odot$ 为逐元素乘积

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnBlockLstmGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnBlockLstm"接口执行计算。

```Cpp
aclnnStatus aclnnBlockLstmGetWorkspaceSize(
  const aclIntArray *seqLenMax,
  const aclTensor    *x,
  const aclTensor    *csPrev,
  const aclTensor    *hPrev,
  const aclTensor    *w,
  const aclTensor    *wci,
  const aclTensor    *wcf,
  const aclTensor    *wco,
  const aclTensor    *b,
  double              forgetBias,
  double              cellClip,
  bool                usePeephole,
  char               *gateOrderOptional,
  const aclTensor    *iOut,
  const aclTensor    *csOut,
  const aclTensor    *fOut,
  const aclTensor    *oOut,
  const aclTensor    *ciOut,
  const aclTensor    *coOut,
  const aclTensor    *hOut,
  uint64_t           *workspaceSize,
  aclOpExecutor      **executor);
```

```Cpp
aclnnStatus aclnnBlockLstm(
  void              *workspace,
  uint64_t           workspaceSize,
  aclOpExecutor     *executor,
  const aclrtStream  stream)
```

## aclnnBlockLstmGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1599px"><colgroup>
  <col style="width: 210px">
  <col style="width: 125px">
  <col style="width: 344px">
  <col style="width: 244px">
  <col style="width: 179px">
  <col style="width: 122px">
  <col style="width: 230px">
  <col style="width: 145px">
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
        <td>seqLenMax（aclIntArray*）</td>
        <td>输入</td>
        <td>实际序列长度最大值，用于对超出该长度的时间步进行掩码处理。</td>
        <td>无。</td>
        <td>INT64</td>
        <td>-</td>
        <td>(1,)</td>
        <td>-</td>
      </tr>
      <tr>
        <td>x（aclTensor*）</td>
        <td>输入</td>
        <td>输入序列，即每个时间步的输入数据。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, I)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>csPrev（aclTensor*）</td>
        <td>输入</td>
        <td>初始细胞状态。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>hPrev（aclTensor*）</td>
        <td>输入</td>
        <td>初始隐状态。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>w（aclTensor*）</td>
        <td>输入</td>
        <td>融合权重矩阵，包含输入权重和隐藏权重。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(I + H, 4 * H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>wci（aclTensor*）</td>
        <td>输入</td>
        <td>输入门窥孔权重。usePeephole为false时传入全零向量。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(H,)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>wcf（aclTensor*）</td>
        <td>输入</td>
        <td>遗忘门窥孔权重。usePeephole为false时传入全零向量。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(H,)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>wco（aclTensor*）</td>
        <td>输入</td>
        <td>输出门窥孔权重。usePeephole为false时传入全零向量。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(H,)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>b（aclTensor*）</td>
        <td>输入</td>
        <td>偏置。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(4 * H,)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>forgetBias（double）</td>
        <td>属性</td>
        <td>遗忘门偏置加成。gate_order="icfo"（V1）默认1.0，gate_order="ifco"（V2）默认0.0。</td>
        <td>无。</td>
        <td>DOUBLE</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>cellClip（double）</td>
        <td>属性</td>
        <td>细胞状态裁剪阈值。为0时不裁剪。gate_order="icfo"（V1）默认3.0，gate_order="ifco"（V2）默认0.0。</td>
        <td>无。</td>
        <td>DOUBLE</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>usePeephole（bool）</td>
        <td>属性</td>
        <td>是否使用窥孔连接。</td>
        <td>无。</td>
        <td>BOOL</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>gateOrderOptional（char*）</td>
        <td>属性</td>
        <td>门控顺序。"ifco"对应TF BlockLSTMV2，"icfo"对应TF BlockLSTM (V1)。</td>
        <td>无。</td>
        <td>CHAR</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>iOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的输入门激活值。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>csOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的细胞状态。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>fOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的遗忘门激活值。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>oOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的输出门激活值。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>ciOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的候选状态。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>coOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的tanh(cs)值。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>hOut（aclTensor*）</td>
        <td>输出</td>
        <td>每个时间步的隐状态。</td>
        <td>无。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>(T, B, H)</td>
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
    </tbody> </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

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

## aclnnBlockLstm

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
        <td>在Device侧申请的workspace大小，由第一段接口aclnnBlockLstmGetWorkspaceSize获取。</td>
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

      aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 仅支持Ascend 950系列产品。
- 所有输入、输出float参数的数据类型需保持一致，仅支持FLOAT。
- 输入维度需满足约束：w的shape为(I+H, 4H)，b的shape为(4H)，wci/wcf/wco的shape为(H)。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <cmath>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_block_lstm.h"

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
  // 固定写法，AscendCL初始化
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
  // 1.（固定写法）device/stream初始化，参考AscendCL对外接口列表
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // 定义变量
  int64_t T = 4;
  int64_t B = 2;
  int64_t I = 8;
  int64_t H = 4;

  // 形状定义
  std::vector<int64_t> seqLenMaxShape = {1};
  std::vector<int64_t> xShape = {T, B, I};
  std::vector<int64_t> csPrevShape = {B, H};
  std::vector<int64_t> hPrevShape = {B, H};
  std::vector<int64_t> wShape = {I + H, 4 * H};
  std::vector<int64_t> peepholeShape = {H};
  std::vector<int64_t> bShape = {4 * H};
  std::vector<int64_t> outShape = {T, B, H};

  // seqLenMax
  int64_t seqLenMaxVal = T;
  const aclIntArray* seqLenMax = aclCreateIntArray(&seqLenMaxVal, 1);

  // 输入设备地址指针
  void* xDeviceAddr = nullptr;
  void* csPrevDeviceAddr = nullptr;
  void* hPrevDeviceAddr = nullptr;
  void* wDeviceAddr = nullptr;
  void* wciDeviceAddr = nullptr;
  void* wcfDeviceAddr = nullptr;
  void* wcoDeviceAddr = nullptr;
  void* bDeviceAddr = nullptr;

  // 输出设备地址指针
  void* iDeviceAddr = nullptr;
  void* csDeviceAddr = nullptr;
  void* fDeviceAddr = nullptr;
  void* oDeviceAddr = nullptr;
  void* ciDeviceAddr = nullptr;
  void* coDeviceAddr = nullptr;
  void* hDeviceAddr = nullptr;

  // 输入ACL Tensor指针
  aclTensor* x = nullptr;
  aclTensor* csPrev = nullptr;
  aclTensor* hPrev = nullptr;
  aclTensor* w = nullptr;
  aclTensor* wci = nullptr;
  aclTensor* wcf = nullptr;
  aclTensor* wco = nullptr;
  aclTensor* b = nullptr;

  // 输出ACL Tensor指针
  aclTensor* iOut = nullptr;
  aclTensor* csOut = nullptr;
  aclTensor* fOut = nullptr;
  aclTensor* oOut = nullptr;
  aclTensor* ciOut = nullptr;
  aclTensor* coOut = nullptr;
  aclTensor* hOut = nullptr;

  std::vector<float> xHostData(T * B * I, 1.0f);
  std::vector<float> csPrevHostData(B * H, 0.1f);
  std::vector<float> hPrevHostData(B * H, 0.1f);
  std::vector<float> wHostData((I + H) * 4 * H, 0.3f);
  std::vector<float> peepholeHostData(H, 0.0f);
  std::vector<float> bHostData(4 * H, 0.1f);

  std::vector<float> iHostData(T * B * H, 0.0f);
  std::vector<float> csHostData(T * B * H, 0.0f);
  std::vector<float> fHostData(T * B * H, 0.0f);
  std::vector<float> oHostData(T * B * H, 0.0f);
  std::vector<float> ciHostData(T * B * H, 0.0f);
  std::vector<float> coHostData(T * B * H, 0.0f);
  std::vector<float> hHostData(T * B * H, 0.0f);

  // 创建input aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(csPrevHostData, csPrevShape, &csPrevDeviceAddr, aclDataType::ACL_FLOAT, &csPrev);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(hPrevHostData, hPrevShape, &hPrevDeviceAddr, aclDataType::ACL_FLOAT, &hPrev);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(wHostData, wShape, &wDeviceAddr, aclDataType::ACL_FLOAT, &w);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(peepholeHostData, peepholeShape, &wciDeviceAddr, aclDataType::ACL_FLOAT, &wci);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcfDeviceAddr, aclDataType::ACL_FLOAT, &wcf);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(peepholeHostData, peepholeShape, &wcoDeviceAddr, aclDataType::ACL_FLOAT, &wco);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, aclDataType::ACL_FLOAT, &b);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 创建输出aclTensor
  ret = CreateAclTensor(iHostData, outShape, &iDeviceAddr, aclDataType::ACL_FLOAT, &iOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(csHostData, outShape, &csDeviceAddr, aclDataType::ACL_FLOAT, &csOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(fHostData, outShape, &fDeviceAddr, aclDataType::ACL_FLOAT, &fOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(oHostData, outShape, &oDeviceAddr, aclDataType::ACL_FLOAT, &oOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(ciHostData, outShape, &ciDeviceAddr, aclDataType::ACL_FLOAT, &ciOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(coHostData, outShape, &coDeviceAddr, aclDataType::ACL_FLOAT, &coOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(hHostData, outShape, &hDeviceAddr, aclDataType::ACL_FLOAT, &hOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用aclnn API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnBlockLstm第一段接口
  ret = aclnnBlockLstmGetWorkspaceSize(seqLenMax, x, csPrev, hPrev, w, wci, wcf, wco, b,
    0.0, 0.0, false, const_cast<char*>("ifco"),
    iOut, csOut, fOut, oOut, ciOut, coOut, hOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstmGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnBlockLstm第二段接口
  ret = aclnnBlockLstm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockLstm failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  // 打印hOut结果
  auto outSize = GetShapeSize(outShape);
  std::vector<float> resultData(outSize, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), hDeviceAddr,
                    outSize * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy hOut result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < outSize and i < 10; i++) {
    LOG_PRINT("result hOut[%ld] is: %f\n", i, resultData[i]);
  }

  // 释放aclTensor
  aclDestroyTensor(x);
  aclDestroyTensor(csPrev);
  aclDestroyTensor(hPrev);
  aclDestroyTensor(w);
  aclDestroyTensor(wci);
  aclDestroyTensor(wcf);
  aclDestroyTensor(wco);
  aclDestroyTensor(b);
  aclDestroyTensor(iOut);
  aclDestroyTensor(csOut);
  aclDestroyTensor(fOut);
  aclDestroyTensor(oOut);
  aclDestroyTensor(ciOut);
  aclDestroyTensor(coOut);
  aclDestroyTensor(hOut);
  aclDestroyIntArray(seqLenMax);

  // 释放Device资源
  aclrtFree(xDeviceAddr);
  aclrtFree(csPrevDeviceAddr);
  aclrtFree(hPrevDeviceAddr);
  aclrtFree(wDeviceAddr);
  aclrtFree(wciDeviceAddr);
  aclrtFree(wcfDeviceAddr);
  aclrtFree(wcoDeviceAddr);
  aclrtFree(bDeviceAddr);
  aclrtFree(iDeviceAddr);
  aclrtFree(csDeviceAddr);
  aclrtFree(fDeviceAddr);
  aclrtFree(oDeviceAddr);
  aclrtFree(ciDeviceAddr);
  aclrtFree(coDeviceAddr);
  aclrtFree(hDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
