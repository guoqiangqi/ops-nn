# aclnnLpNormReduce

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

- 接口功能：LpNormReduce 是 Lp 范数计算链的归约段算子。对输入张量 `x` 逐元素取绝对值后，按 `axes` 指定的维度计算 $\sum |x|^p$，**不做 1/p 开方、不使用 epsilon**，输出 `out` 与输入 `x` 同数据类型。本接口与更新段算子 LpNormUpdate（1/p 开方 + epsilon 分母保护 + 逐元素除）配对使用，二者拼合等价于完整 Lp 归一化；单独使用时可作为梯度范数统计、嵌入归一化前置归约等场景的归约原语。
- 计算公式：对输入张量 $x$，设归约轴集合 $I$ 由属性 `axes` 决定（`axes` 为空时 $I$ 为全部维度，负轴按 $+\,\mathrm{rank}(x)$ 归一），$j$ 索引非归约维，本接口计算：

  $$
  y_j =
  \begin{cases}
  \displaystyle\max_{i \in I} \left| x_{j,i} \right|, & p = 2147483647\ \text{（}+\infty\ \text{整型哨兵）} \\[2ex]
  \displaystyle\min_{i \in I} \left| x_{j,i} \right|, & p = -2147483648\ \text{（}-\infty\ \text{整型哨兵）} \\[2ex]
  \displaystyle\sum_{i \in I} \mathbb{1}\!\left[ x_{j,i} \neq 0 \right], & p = 0 \\[2ex]
  \displaystyle\sum_{i \in I} \left| x_{j,i} \right|, & p = 1 \\[2ex]
  \displaystyle\sum_{i \in I} \left| x_{j,i} \right|^{p}, & p \geq 2,\ p \in \mathbb{Z}
  \end{cases}
  $$

  变量说明：
  - $x$：输入张量。
  - $y$：输出张量，与 $x$ 同数据类型。
  - $p$：范数阶数，$+\infty$、$-\infty$ 分别以整型哨兵 2147483647、-2147483648 表达。
  - $I$：归约轴集合，由 `axesOptional` 指定；`axesOptional` 为空（空指针或空数组）时为全部维度。
  - 所有分支均不执行 $1/p$ 开方；FLOAT16 输入的绝对值、幂与归约累加中间过程以 FLOAT32 完成，结束后转换回 FLOAT16 输出。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnLpNormReduceGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnLpNormReduce”接口执行计算。

```cpp
aclnnStatus aclnnLpNormReduceGetWorkspaceSize(
    const aclTensor *x,
    int64_t p,
    const aclIntArray *axesOptional,
    bool keepdim,
    double epsilon,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnLpNormReduce(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnLpNormReduceGetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 200px">
  <col style="width: 100px">
  <col style="width: 300px">
  <col style="width: 380px">
  <col style="width: 180px">
  <col style="width: 100px">
  <col style="width: 120px">
  <col style="width: 120px">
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
      <td>输入张量，对应计算公式中x。</td>
      <td><li>支持空Tensor：非归约轴长度为0时输出为空Tensor；归约轴长度为0且p非±inf整型哨兵时归约结果为0。</li><li>空Tensor且p为±inf整型哨兵时，不允许对全张量或空维度归约，报错拒绝。</li><li>数据类型仅支持FLOAT16、FLOAT。</li></td>
      <td>FLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>p（int64_t）</td>
      <td>输入</td>
      <td>范数阶数，对应计算公式中p。</td>
      <td><li>取值范围为[0, 2147483647]∪{-2147483648}，其中2147483647表示+inf、-2147483648表示-inf（整型哨兵）。</li><li>p=0时为非零元素计数，p=1时为绝对值和，p≥2时为幂和（不开方），±inf时为绝对值最大/最小。</li><li>其余取值报错拒绝。</li></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axesOptional（const aclIntArray*）</td>
      <td>输入</td>
      <td>归约轴列表，对应计算公式中的归约轴集合。</td>
      <td><li>支持传空指针或空数组，语义为全部维度参与归约。</li><li>各元素取值范围为[-rank(x), rank(x))，负轴按+rank(x)归一。</li><li>轴越界或重复报错拒绝。</li></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepdim（bool）</td>
      <td>输入</td>
      <td>表示输出是否保留被归约的维度。</td>
      <td><li>取值为true或false。</li><li>true时被归约维度以size=1保留在输出，false时被归约维度删除。</li></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon（double）</td>
      <td>输入</td>
      <td>数值稳定性保护值，完整Lp归一化x/max(norm, epsilon)的分母保护参数。</td>
      <td><li>本接口中不参与计算（1/p开方与epsilon分母保护由配套算子LpNormUpdate完成），仅为与配套算子接口对齐而保留。</li><li>建议值1e-12。</li></td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out（const aclTensor*）</td>
      <td>输出</td>
      <td>输出张量，对应计算公式中y。</td>
      <td><li>支持空Tensor：x非归约轴长度为0时，输出为空Tensor。</li><li>shape须与按axesOptional和keepdim推导的期望shape一致（axesOptional为空按全归约、负轴按+rank(x)归一、keepdim为true时归约维保留1、为false时删除），不匹配报错。</li><li>数据类型与x保持一致。</li></td>
      <td>数据类型与x保持一致（FLOAT16、FLOAT）</td>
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
      <td>x、out或executor存在空指针。</td>
    </tr>
    <tr>
      <td> ACLNN_ERR_PARAM_INVALID </td>
      <td> 161002 </td>
      <td>out的shape与按axesOptional、keepdim推导的期望归约shape不一致。</td>
    </tr>
    </tbody></table>

## aclnnLpNormReduce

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
            <tr><td>workspace（void*）</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
            <tr><td>workspaceSize（uint64_t） </td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnLpNormReduceGetWorkspaceSize获取。</td></tr>
            <tr><td>executor（aclOpExecutor*）</td><td>输入</td><td>op执行器，包含了算子计算流程。</td></tr>
            <tr><td>stream（aclrtStream）</td><td>输入</td><td>指定执行任务的Stream。</td></tr>
        </tbody>
    </table>

- **返回值**

    aclnnStatus：返回状态码，具体参见aclnn返回码。

## 约束说明

- 确定性说明：aclnnLpNormReduce默认确定性实现。

- 数据类型：输入x与输出out仅支持FLOAT16、FLOAT，且二者数据类型一致；FLOAT16输入的绝对值、幂与归约累加中间过程以FLOAT32完成，结束后转换回FLOAT16输出；其余数据类型不支持。

- 数据格式：仅支持ND。

- 维度：rank(x) ∈ [1, 8]；单轴长度可为0（空Tensor语义见下）。

- p取值：合法取值为[0, 2147483647]∪{-2147483648}（2147483647、-2147483648分别为+inf、-inf整型哨兵），其余取值报错拒绝。

- axes取值：各元素 ∈ [-rank(x), rank(x))，负轴按+rank(x)归一；轴越界或重复报错拒绝；axesOptional为空指针或空数组时表示全部维度参与归约。

- 空张量：x非归约轴长度为0时，输出为空Tensor；归约轴长度为0且p非±inf整型哨兵时，归约结果为0（p=0时空张量全量归约结果亦为0）；x为空张量且p为±inf整型哨兵时，不允许对全张量或空维度归约，报错拒绝。

- axes指向输入shape维度值为1的轴时，计算结果可能有精度差异。

- 本接口输出为Lp范数开方前的归约中间量：不做1/p开方、不使用epsilon；开方与epsilon分母保护由配套算子LpNormUpdate完成。

- 特殊值：NaN沿|x|^p与归约全程传播（含NaN的归约组输出NaN）；±Inf按IEEE-754参与运算，不做饱和截断；FLOAT16输入的累加值超出FLOAT16表示范围时，输出为Inf。

## 调用示例

示例代码如下，仅供参考。安装 ops-nn 算子包后，头文件位于
`${INSTALL_DIR}/include/aclnnop`，动态库为 `${INSTALL_DIR}/lib64/libopapi_nn.so`。

1. 初始化 CANN 环境（source CANN 安装路径下的 `set_env.sh`）；
2. 编译时将 `${INSTALL_DIR}/include/aclnnop` 与 CANN include 目录加入头文件搜索路径，
   并链接 `opapi_nn`、`opapi` 和 `ascendcl` 库；
3. 运行前将 `${INSTALL_DIR}/lib64` 加入 `LD_LIBRARY_PATH`。

```cpp
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnn_lp_norm_reduce.h"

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
    // 1.(固定写法)device/stream初始化, 参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2.构造输入与输出：x为[2, 3]的FLOAT张量，沿最后一轴（axes={-1}）做p=2的归约，keepdim=false
    //   预期输出（不开方）：out[0] = |1|^2 + |2|^2 + |3|^2 = 14，out[1] = |4|^2 + |5|^2 + |6|^2 = 77
    std::vector<int64_t> xShape = {2, 3};
    std::vector<int64_t> outShape = {2};
    void* xDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> xHostData = {1, 2, 3, 4, 5, 6};
    std::vector<float> outHostData = {0, 0};
    int64_t p = 2;
    std::vector<int64_t> axes = {-1};
    bool keepdim = false;
    double epsilon = 1e-12;
    // 创建x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建out aclTensor
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建axes的aclIntArray
    aclIntArray* axesArray = aclCreateIntArray(axes.data(), axes.size());
    CHECK_RET(axesArray != nullptr, LOG_PRINT("aclCreateIntArray failed.\n"); return -1);

    // 3.调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnLpNormReduce第一段接口
    ret = aclnnLpNormReduceGetWorkspaceSize(x, p, axesArray, keepdim, epsilon, out, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnLpNormReduceGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnLpNormReduce第二段接口
    ret = aclnnLpNormReduce(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnLpNormReduce failed. ERROR: %d\n", ret); return ret);
    // 4.(固定写法)同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5.获取输出的值，将device侧内存上的结果拷贝至host侧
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
    aclDestroyIntArray(axesArray);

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
