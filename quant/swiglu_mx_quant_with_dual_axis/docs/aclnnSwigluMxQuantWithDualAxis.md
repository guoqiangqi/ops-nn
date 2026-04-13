# aclnnSwigluMxQuantWithDualAxis

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     &#10003;    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     x    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     x    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>    |     ×    |
|  <term>Atlas 训练系列产品</term>    |     ×    |

## 功能说明

- 接口功能：在Swish门控线性单元激活函数后，同时在-1轴和-2轴进行DynamicMxQuant操作，实现x的SwigluMxQuantWithDualAxis计算。
- swigluMode为0时的计算公式：

  $$
  swigluOut_i = Swiglu(x_i)=Swish(A_i)*B_i
  $$

  -1轴量化：

  $$
  y1, mxscale1 = DynamicMxQuant_{axis=-1}(swigluOut_i)
  $$

  -2轴量化：

  $$
  y2, mxscale2 = DynamicMxQuant_{axis=-2}(swigluOut_i)
  $$

  其中，A<sub>i</sub>表示x<sub>i</sub>的前半部分，B<sub>i</sub>表示x<sub>i</sub>的后半部分。

- swigluMode为1时的计算公式：

  $$
  x\_glu = x\_glu.clamp(min=None, max=clampLimit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(gluAlpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + gluBias)
  $$

  -1轴量化：

  $$
  y1, mxscale1 = DynamicMxQuant_{axis=-1}(swigluOut_i)
  $$

  -2轴量化：

  $$
  y2, mxscale2 = DynamicMxQuant_{axis=-2}(swigluOut_i)
  $$

  其中，x\_glu表示x<sub>i</sub>的偶数索引部分，x\_linear表示x<sub>i</sub>的奇数索引部分。

- 当scaleAlg为1时，DynamicMxQuant计算逻辑（FP8类型）：
  - 将长向量按块分，每块长度为k，对每块单独计算一个块缩放因子$S_{fp32}^b$，再把块内所有元素用同一个$S_{fp32}^b$映射到目标低精度类型FP8。如果最后一块不足k个元素，把缺失值视为0，按照完整块处理。
  - 找到该块中数值的最大绝对值：
    $$
    Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
    $$

  - 将FP32映射到目标数据类型FP8可表示的范围内，其中$Amax(DType)$是目标精度能表示的最大值
    $$
    S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
    $$

  - 将块缩放因子$S_{fp32}^b$转换为FP8格式下可表示的缩放值$S_{ue8m0}^b$
  - 从块的浮点缩放因子$S_{fp32}^b$中提取无偏指数$E_{int}^b$和尾数$M_{fixp}^b$
  - 为保证量化时不溢出，对指数进行向上取整，且在FP8可表示的范围内：
    $$
    E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为非正规数，且} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{否则} \end{cases}
    $$

  - 计算块缩放因子：$S_{ue8m0}^b=2^{E_{int}^b}$
  - 计算块转换因子：$R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
  - 应用到量化的最终步骤，对于每个块内元素，$d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$，最终输出的量化结果是$\left(S^b, [d^i]_{i=1}^k\right)$，其中$S^b$代表块的缩放因子，这里指$S_{ue8m0}^b$，$[d^i]_{i=1}^k$代表块内量化后的数据

- -1轴量化：按照每32个元素分组，每组计算一个mxscale1值
- -2轴量化：按照每64个元素分组，每组计算一个mxscale2值

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnSwigluMxQuantWithDualAxis"接口执行计算。

```Cpp
aclnnStatus aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *groupIndexOptional,
  bool             activateLeft,
  char            *roundModeOptional,
  int64_t          scaleAlg,
  int64_t          dstType,
  double           maxDtypeValue,
  const aclTensor *y1Out,
  const aclTensor *mxscale1Out,
  const aclTensor *y2Out,
  const aclTensor *mxscale2Out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluMxQuantWithDualAxis(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 301px">
  <col style="width: 115px">
  <col style="width: 150px">
  <col style="width: 350px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>输入待处理的数据，公式中的x。</td>
      <td><ul><li>shape为[M, 2H]，仅支持2维。</li><li>输入x的最后一维需要是2的倍数。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>&#10003;</td>
    </tr>
      <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>输入</td>
      <td>MoE分组需要的group_index。</td>
      <td><ul><li>shape支持1维的Tensor，shape为[groupNum]，groupNum大于等于1且小于等于256。</li><li>可选参数，支持传空指针。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>&#10003;</td>
    </tr>
      <tr>
      <td>activateLeft（bool）</td>
      <td>输入</td>
      <td>表示是否对输入的左半部分做swiglu激活。</td>
      <td><ul><li>当值为false时，对输入的右半部分做激活。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>roundModeOptional（char*）</td>
      <td>输入</td>
      <td>表示对输出y1Out和y2Out结果的舍入模式。</td>
      <td><ul><li>取值范围是：["rint", "round", "floor"]。</li><li>仅支持"rint"模式。</li><li>支持传入空指针，传入空指针时，则表示使用"rint"。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>scaleAlg（int64_t）</td>
      <td>输入</td>
      <td>表示mxscale1Out和mxscale2Out的计算方法，对应公式中的scaleAlg。</td>
      <td><ul><li>scaleAlg的取值范围是:[0, 1, 2]，仅支持取值为1（cuBLAS模式）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>表示指定输出y1Out和y2Out的数据类型。</td>
      <td><ul><li>dstType的取值范围是:[35, 36]，分别对应FLOAT8_E5M2、FLOAT8_E4M3FN。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>maxDtypeValue（double）</td>
      <td>输入</td>
      <td>表示DynamicMxQuant过程中指定的目标数据类型最大值。</td>
      <td><ul><li>该参数为保留参数，暂未使用。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>y1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入x在-1轴量化后的对应结果。</td>
      <td><ul><li>shape为[M, H]。</li><li>y1Out的数据类型由dstType决定。</li></ul></td>
      <td>FLOAT8_E5M2、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2</td>
      <td>&#10003;</td>
    </tr>
    <tr>
      <td>mxscale1Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示-1轴每个分组对应的量化尺度</td>
      <td><ul><li>shape为[M, ceil(H/32), 2]，在-1轴上按32个元素分组。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>&#10003;</td>
    </tr>
    <tr>
      <td>y2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示输入x在-2轴量化后的对应结果。</td>
      <td><ul><li>shape为[M, H]。</li><li>y2Out的数据类型由dstType决定。</li></ul></td>
      <td>FLOAT8_E5M2、FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2</td>
      <td>&#10003;</td>
    </tr>
    <tr>
      <td>mxscale2Out（aclTensor*）</td>
      <td>输出</td>
      <td>表示-2轴每个分组对应的量化尺度</td>
      <td><ul><li>shape为[ceil(M/64) + groupNum, H, 2]，在-2轴上按64个元素分组。</li><li>包含groupNum个额外的scale行用于MoE分组。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>&#10003;</td>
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
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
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
      <td>传入的x、y1Out、mxscale1Out、y2Out或mxscale2Out是空指针。</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>输入或输出的数据类型不在支持的范围内。</td>
    </tr>
    <tr>
      <td>输入或输出的参数维度不在支持的范围内。</td>
    </tr>
    <tr>
      <td>输入x不是2维Tensor。</td>
    </tr>
    <tr>
      <td>dstType不在指定的取值范围内。</td>
    </tr>
    <tr>
      <td>roundModeOptional不在指定的取值范围内。</td>
    </tr>
    <tr>
      <td>scaleAlg不在指定的取值范围内。</td>
    </tr>
  </tbody></table>

## aclnnSwigluMxQuantWithDualAxis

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize获取。</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - aclnnSwigluMxQuantWithDualAxis默认确定性实现。

- 输入x必须是2维Tensor，shape为[M, 2H]，最后一维必须是2的倍数。
- 输入groupIndexOptional必须是1维Tensor，shape为[groupNum]，groupNum ≤ 256。
- groupIndexOptional所有元素之和不能大于输入x的行数M，groupIndexOptional的每个元素需要大于0。
- dstType仅支持35（FLOAT8_E5M2）或36（FLOAT8_E4M3FN）。
- roundModeOptional仅支持"rint"。
- scaleAlg仅支持1（cuBLAS模式）。
- 输出y1Out和y2Out的shape均为[M, H]，数据类型由dstType决定。
- 输出mxscale1Out的shape为[M, ceil(H/32), 2]，数据类型为FLOAT8_E8M0。
- 输出mxscale2Out的shape为[ceil(M/64) + groupNum, H, 2]，数据类型为FLOAT8_E8M0。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```C++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_mx_quant_with_dual_axis.h"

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
  // 固定写法，资源初始化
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
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> xShape = {64, 128};
  std::vector<int64_t> groupIndexShape = {1};
  std::vector<int64_t> y1OutShape = {64, 64};
  std::vector<int64_t> mxscale1OutShape = {64, 2, 2};
  std::vector<int64_t> y2OutShape = {64, 64};
  std::vector<int64_t> mxscale2OutShape = {2, 64, 2};

  void* xDeviceAddr = nullptr;
  void* groupIndexDeviceAddr = nullptr;
  void* y1OutDeviceAddr = nullptr;
  void* mxscale1OutDeviceAddr = nullptr;
  void* y2OutDeviceAddr = nullptr;
  void* mxscale2OutDeviceAddr = nullptr;

  aclTensor* x = nullptr;
  aclTensor* groupIndex = nullptr;
  aclTensor* y1Out = nullptr;
  aclTensor* mxscale1Out = nullptr;
  aclTensor* y2Out = nullptr;
  aclTensor* mxscale2Out = nullptr;

  std::vector<uint16_t> xHostData(64 * 128, 1);
  std::vector<int32_t> groupIndexHostData = {64};
  std::vector<uint8_t> y1OutHostData(64 * 64, 0);
  std::vector<uint8_t> mxscale1OutHostData(64 * 2 * 2, 0);
  std::vector<uint8_t> y2OutHostData(64 * 64, 0);
  std::vector<uint8_t> mxscale2OutHostData(2 * 64 * 2, 0);

  bool activateLeft = true;
  int64_t dstType = 36;  // FLOAT8_E4M3FN
  int64_t scaleAlg = 1;
  float maxDtypeValue = 0.0;

  // 创建x aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建groupIndex aclTensor
  ret = CreateAclTensor(groupIndexHostData, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT32, &groupIndex);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建y1Out aclTensor
  ret = CreateAclTensor(y1OutHostData, y1OutShape, &y1OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y1Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建mxscale1Out aclTensor
  ret = CreateAclTensor(mxscale1OutHostData, mxscale1OutShape, &mxscale1OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale1Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建y2Out aclTensor
  ret = CreateAclTensor(y2OutHostData, y2OutShape, &y2OutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y2Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建mxscale2Out aclTensor
  ret = CreateAclTensor(mxscale2OutHostData, mxscale2OutShape, &mxscale2OutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale2Out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // 调用aclnnSwigluMxQuantWithDualAxis第一段接口
  ret = aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize(x, groupIndex, activateLeft, "rint", scaleAlg, dstType, maxDtypeValue, y1Out, mxscale1Out, y2Out, mxscale2Out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluMxQuantWithDualAxisGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnSwigluMxQuantWithDualAxis第二段接口
  ret = aclnnSwigluMxQuantWithDualAxis(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSwigluMxQuantWithDualAxis failed. ERROR: %d\n", ret); return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(y1OutShape);
  std::vector<uint8_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), y1OutDeviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
  }
  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(x);
  aclDestroyTensor(groupIndex);
  aclDestroyTensor(y1Out);
  aclDestroyTensor(mxscale1Out);
  aclDestroyTensor(y2Out);
  aclDestroyTensor(mxscale2Out);
  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(xDeviceAddr);
  aclrtFree(groupIndexDeviceAddr);
  aclrtFree(y1OutDeviceAddr);
  aclrtFree(mxscale1OutDeviceAddr);
  aclrtFree(y2OutDeviceAddr);
  aclrtFree(mxscale2OutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```