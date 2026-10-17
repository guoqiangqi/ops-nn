# aclnnLpNormReduceV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- 接口功能：计算Lp范数的归约段。对输入`x`逐元素取绝对值后，沿`axesOptional`指定的轴做归约，归约算子由`p`决定。本接口只做归约，不做最后的$\frac{1}{p}$次开方；完整的Lp范数由本接口与aclnnLpNormUpdateV2串联得到。
- 版本演进：相比经aclnnNorm、aclnnLinalgVectorNorm组合接口间接调用，本接口为LpNormReduceV2算子的独立两段式直调接口。
- 计算公式：记$a_i = \lvert x_i \rvert$，$S$为规范化后的归约轴集合（`axesOptional`为空表示全轴，负轴按`axis + rank`折算，重复轴去重）。

  当`p`为0时，统计非零元素个数：

  $$
  y = \sum_{i \in S}{[a_i \neq 0]}
  $$

  当`p`为其余有限值（含非整数阶与负阶）时：

  $$
  y = \sum_{i \in S}{a_i^p}
  $$

  当`p`为2147483647.0（表示$+\infty$）时：

  $$
  y = \max\limits_{i \in S}{a_i}
  $$

  当`p`为-2147483648.0（表示$-\infty$）时：

  $$
  y = \min\limits_{i \in S}{a_i}
  $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnLpNormReduceV2GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnLpNormReduceV2”接口执行计算。

```Cpp
aclnnStatus aclnnLpNormReduceV2GetWorkspaceSize(
  const aclTensor    *x,
  double              p,
  const aclIntArray  *axesOptional,
  bool                keepdim,
  double              epsilon,
  const aclTensor    *out,
  uint64_t           *workspaceSize,
  aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnLpNormReduceV2(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnLpNormReduceV2GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 350px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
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
      <td>表示待归约的输入张量。对应公式中的`x`。</td>
      <td><ul><li>非归约维长度为0时输出为空Tensor；归约轴长度为0时报错。</li><li>数据类型须与out保持一致。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>p（double）</td>
      <td>输入</td>
      <td>表示范数的阶。对应公式中的`p`。</td>
      <td><ul><li>取值为任意有限浮点数。</li><li>2147483647.0按正无穷处理，-2147483648.0按负无穷处理。</li><li>`p`为负数且`x`中存在0元素时，对应归约项为$+\infty$。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axesOptional（aclIntArray*）</td>
      <td>输入</td>
      <td>表示归约轴集合。对应公式中的$S$。</td>
      <td><ul><li>传空指针时表示对所有轴归约。</li><li>取值范围为[-rank(x), rank(x))，支持负轴（按+rank折算）与重复轴（按首次出现去重）。</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim（bool）</td>
      <td>输入</td>
      <td>决定输出张量是否保留归约轴。</td>
      <td><ul><li>true时归约轴保留为长度1。</li><li>false时删除归约轴，全轴归约时输出为0维标量。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>表示数值稳定参数。</td>
      <td>本接口的归约段不参与计算，为与aclnnLpNormUpdateV2家族接口签名保持一致而保留，建议传入1e-12。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（aclTensor*）</td>
      <td>输出</td>
      <td>表示归约计算的结果张量。对应公式中的`y`。</td>
      <td><ul><li>数据类型与x保持一致。</li><li>shape由x的shape、axesOptional与keepdim共同决定。</li></ul></td>
      <td>FLOAT32、FLOAT16、BFLOAT16</td>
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

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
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
      <td>x、out、workspaceSize或executor为空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>x或out的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>x或out的数据格式不是ND。</td>
    </tr>
    <tr>
      <td>x的rank不在[0, 8]范围之内。</td>
    </tr>
    <tr>
      <td>axesOptional元素越界，即不在[-rank(x), rank(x))范围之内。</td>
    </tr>
    <tr>
      <td>归约轴长度为0。</td>
    </tr>
  </tbody>
  </table>

## aclnnLpNormReduceV2

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnLpNormReduceV2GetWorkspaceSize获取。</td>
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

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：aclnnLpNormReduceV2默认确定性实现。

- 本接口仅输出归约结果，不做$\frac{1}{p}$次开方；完整的Lp范数需再调用aclnnLpNormUpdateV2。

- 为保证字节偏移及对齐计算可表示，`x`所有非零维度的乘积不得超过$\lfloor (\text{INT64\_MAX} - 4096) / 4 \rfloor$。实际可运行shape还受设备与主机内存容量限制。

- FLOAT16和BFLOAT16输入的绝对值、幂与归约累加中间过程以FLOAT32完成，结束后转换回输入数据类型。

- 全归约且`keepdim`为false时，out的shape兼容`[]`与`[1]`两种形式。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_lp_norm_reduce_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                            \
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
    // 1.(固定写法)device/stream初始化, 参考acl API手册
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2.构造输入与输出：x为[16, 300]的FLOAT张量，out为[16]
    //   计算y[i] = sum_j |x[i][j]|^2
    std::vector<int64_t> xShape = {16, 300};
    std::vector<int64_t> outShape = {16};
    void* xDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> xHostData(GetShapeSize(xShape), 0.0f);
    for (int64_t i = 0; i < GetShapeSize(xShape); i++) {
        xHostData[i] = static_cast<float>((i % 17) - 8) * 0.5f;
    }
    std::vector<float> outHostData(GetShapeSize(outShape), 0.0f);
    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3.设置属性：p=2，axes={-1}，keepdim=false，epsilon=1e-12
    double p = 2.0;
    int64_t axesArray[1] = {-1};
    aclIntArray* axes = aclCreateIntArray(axesArray, 1);
    bool keepdim = false;
    double epsilon = 1e-12;

    // 4.调用aclnnLpNormReduceV2第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnLpNormReduceV2GetWorkspaceSize(x, p, axes, keepdim, epsilon, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpNormReduceV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 5.调用aclnnLpNormReduceV2第二段接口
    ret = aclnnLpNormReduceV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLpNormReduceV2 failed. ERROR: %d\n", ret); return ret);

    // 6.(固定写法)同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 7.获取输出的值，将device侧内存上的结果拷贝至host侧
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 8.释放aclTensor
    aclDestroyTensor(x);
    aclDestroyTensor(out);
    // 9.释放device资源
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
