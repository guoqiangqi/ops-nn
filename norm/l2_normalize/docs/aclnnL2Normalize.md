# aclnnL2Normalize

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

- 接口功能：L2Normalize算子的aclnn接口，用于对输入张量`x`沿`axis`指定的轴列表做L2归一化。接口先沿归一化轴计算平方和，再与`eps`取最大值后开方作为分母，最后逐元素相除得到输出`out`，`out`与`x`同shape、同dtype。
- 计算公式：

  $$
  s = \sum_{i \in axis} x_i^2 \quad (keepdims)
  $$

  $$
  out = x / \sqrt{\max(s, eps)}
  $$

  其中：`x`为输入张量；`axis`为归一化轴列表（支持多轴联合归约）；`s`为沿`axis`求得的平方和（keepdims保留维度以便与`x`对齐相除）；`eps`为分母下限，作用于平方和（先max后sqrt）；`out`为输出张量。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnL2NormalizeGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnL2Normalize”接口执行计算。

```cpp
aclnnStatus aclnnL2NormalizeGetWorkspaceSize(
  const aclTensor   *x,
  const aclIntArray *axisOptional,
  double             eps,
  const aclTensor   *out,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnL2Normalize(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnL2NormalizeGetWorkspaceSize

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
      <td>x（const aclTensor*）</td>
      <td>输入</td>
      <td>表示被归一化的输入张量，对应计算公式中x。</td>
      <td><li>支持空Tensor（某维为0时输出为同维空Tensor，不执行计算）。</li><li>数据类型仅支持FLOAT16、FLOAT。</li><li>shape需要与out保持一致。</li></td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axisOptional（const aclIntArray*）</td>
      <td>输入</td>
      <td>表示归一化轴列表，对应计算公式中axis，支持多轴联合归约。</td>
      <td><li>传入空指针或空列表时不做跨元素归约，逐元素计算out = x / sqrt(max(x * x, eps))。</li><li>非空列表中每个元素的取值范围为[-rank(x), rank(x))，支持负索引折算（如-1等价于rank-1）；折算到同一维的重复项按一个归约轴处理。</li></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps（double）</td>
      <td>输入</td>
      <td>表示平方和的下限，对应计算公式中eps，作用顺序为先max后sqrt。</td>
      <td>计算时转换为FLOAT值；不限制符号，eps &lt;= 0时按计算公式直接处理。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（const aclTensor*）</td>
      <td>输出</td>
      <td>表示归一化结果张量，对应计算公式中out。</td>
      <td><li>支持空Tensor（x为空Tensor时out为同维空Tensor）。</li><li>数据类型需要与x保持一致。</li><li>shape需要与x保持一致。</li><li>不支持某维长度大于1且stride为0的重叠view。</li></td>
      <td>数据类型与x保持一致</td>
      <td>ND</td>
      <td>1-8（与x一致）</td>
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

    aclnnStatus：返回状态码，具体参见aclnn返回码。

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
      <td> ACLNN_ERR_PARAM_NULLPTR </td>
      <td> 161001 </td>
      <td>x、out、workspaceSize或executor存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="7"> ACLNN_ERR_PARAM_INVALID </td>
      <td rowspan="7"> 161002 </td>
      <td>x的数据类型不在支持的范围之内。</td>
    </tr>
    <tr>
      <td>out的数据类型与x不一致。</td>
    </tr>
    <tr>
      <td>x或out的数据格式不是ND。</td>
    </tr>
    <tr>
      <td>x或out的维度大于8，或x为0维标量。</td>
    </tr>
    <tr>
      <td>out的shape与x不一致。</td>
    </tr>
    <tr>
      <td>out存在某维长度大于1且stride为0的重叠view。</td>
    </tr>
    <tr>
      <td>axisOptional中存在超出[-rank(x), rank(x))的元素。</td>
    </tr>
    </tbody></table>

## aclnnL2Normalize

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
            <tr><td>workspaceSize </td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnL2NormalizeGetWorkspaceSize获取。</td></tr>
            <tr><td>executor</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
            <tr><td>stream </td><td>输入</td><td>指定执行任务的Stream。</td></tr>
        </tbody>
    </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见aclnn返回码。

## 约束说明

- 确定性说明：aclnnL2Normalize默认确定性实现。

- 数据类型：x、out仅支持FLOAT16、FLOAT，且out的数据类型需要与x保持一致。
- 数据格式：x、out仅支持ND。
- 维度与shape：x、out维度范围为1-8维，0维标量输入不支持；out的shape需要与x保持一致；支持动态shape（-1维）。
- axis约束：空指针或空列表表示不归约，逐元素计算；非空列表中每个元素的取值范围为[-rank(x), rank(x))，支持负索引折算；折算到同一维的重复项按一个归约轴处理。
- eps约束：计算时转换为FLOAT值。
- 非连续Tensor：x、out均支持非连续Tensor，由内部自动物化与回写；out不支持某维长度大于1且stride为0的重叠view。
- 空Tensor：x某维为0时，out为同维空Tensor，不执行计算。
- 精度行为：FLOAT16输入在算子内部提升为FLOAT32计算（平方、累加、max、sqrt、除法），计算结果回转FLOAT16输出；输入含NaN/Inf时按IEEE浮点语义传播。

## 调用示例

示例代码如下，仅供参考。编译运行前需先完成ops-nn的构建与安装。安装后可引用`${INSTALL_DIR}/include/aclnnop/aclnn_l2_normalize.h`，并链接`${INSTALL_DIR}/lib64/libopapi_nn.so`。

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_l2_normalize.h"

#define CHECK_RET(cond, return_expr) \
    do {                              \
        if (!(cond)) {                \
            return_expr;              \
        }                             \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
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
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2.构造输入与输出，需要根据API的接口自定义构造
    // shape为(2, 4)，沿最后一轴(axis=[-1])做L2归一化
    std::vector<int64_t> xShape = {2, 4};
    std::vector<int64_t> outShape = {2, 4};
    void* xDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* out = nullptr;
    aclIntArray* axis = nullptr;
    std::vector<float> xHostData = {3, 4, 0, 0, 0, 0, 3, 4};
    std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    double eps = 1e-4;
    std::vector<int64_t> axisData = {-1};
    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建axis aclIntArray
    axis = aclCreateIntArray(axisData.data(), axisData.size());
    CHECK_RET(axis != nullptr, return ret);

    // 3.调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnL2Normalize第一段接口
    ret = aclnnL2NormalizeGetWorkspaceSize(x, axis, eps, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL2NormalizeGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnL2Normalize第二段接口
    ret = aclnnL2Normalize(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL2Normalize failed. ERROR: %d\n", ret); return ret);
    // 4.(固定写法)同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5.获取输出的值，将device侧内存上的结果拷贝至host侧
    // 预期输出：[0.6, 0.8, 0, 0, 0, 0, 0.6, 0.8]
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6.释放aclTensor和aclIntArray
    aclDestroyTensor(x);
    aclDestroyTensor(out);
    aclDestroyIntArray(axis);

    // 7.释放device资源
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
