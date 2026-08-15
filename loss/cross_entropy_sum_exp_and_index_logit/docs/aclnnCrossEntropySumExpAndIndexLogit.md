# aclnnCrossEntropySumExpAndIndexLogit

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/loss/cross_entropy_sum_exp_and_index_logit)

## 产品支持情况

|产品      | 是否支持 |
|:----------------------------|:-----------:|
|<term>Ascend 950PR/Ascend 950DT</term>|      √     |
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|    ×     |
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|    ×     |
|<term>Atlas 200I/500 A2 推理产品</term>|      ×     |
|<term>Atlas 推理系列产品</term>|      ×     |
|<term>Atlas 训练系列产品</term>|      ×     |

## 功能说明

- **接口功能**：本算子为 vocab 并行（Tensor Parallel）场景下 CrossEntropy 本地计算段的融合算子。对按 vocab 维切分后的 TP rank 本地 logits，在 `all_reduce(MAX)` 之后、`predicted_logits` / `sum_exp_logits` 的 `all_reduce(SUM)` 之前，一次性完成 logits 平移（减全局最大值）、target 越界 mask 判定、本地 target offset 计算、target 对应 logit 的 gather，以及 `exp` 与沿 vocab 维的本地求和，降低小算子 launch、GM 读写和中间 tensor materialization 开销。面向超大词表大模型训练场景。

- **计算公式**：

  设当前 rank 本地 vocab shard 为 `vocab_parallel_logits`，全局最大 logit 为 `global_logits_max`，vocab 分片范围为 `[vocab_start_index, vocab_end_index)`。对每个 token `i`、每个本地 vocab 位置 `j`：

  **1. target mask：**

  $$
  target\_mask[i] = \begin{cases} 1, & target[i] < vocab\_start\_index \text{ 或 } target[i] \geq vocab\_end\_index \\ 0, & \text{otherwise} \end{cases}
  $$

  **2. 本地 target offset：**

  $$
  target\_offset[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ target[i] - vocab\_start\_index, & target\_mask[i] = 0 \end{cases}
  $$

  **3. predicted logit gather（logits 平移）：**

  $$
  predicted\_logits[i] = \begin{cases} 0, & target\_mask[i] = 1 \\ vocab\_parallel\_logits[i, target\_offset[i]] - global\_logits\_max[i], & target\_mask[i] = 0 \end{cases}
  $$

  **4. 指数计算：**

  $$
  exp\_logits[i, j] = \exp\big(vocab\_parallel\_logits[i, j] - global\_logits\_max[i]\big)
  $$

  **5. 本地求和：**

  $$
  sum\_exp\_logits[i] = \sum_{j=0}^{V\_local-1} exp\_logits[i, j]
  $$

- **特殊处理说明**：中间计算强制使用 FLOAT（`BFLOAT16` 输入自动升精度），exp 操作数已减去全局最大值以抑制上溢，下溢按 FLOAT 自然返回 0。本算子不涉及除法，无需除零保护。`sum_exp_logits` 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定，相同输入多次调用结果一致，为确定性实现。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用"aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnCrossEntropySumExpAndIndexLogit"接口执行计算。

```Cpp
aclnnStatus aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
    const aclTensor* vocab_parallel_logits,
    const aclTensor* target,
    const aclTensor* global_logits_max,
    int64_t vocab_start_index,
    int64_t vocab_end_index,
    const aclTensor* predicted_logits,
    const aclTensor* sum_exp_logits,
    const aclTensor* exp_logits,
    const aclTensor* target_offset,
    const aclTensor* target_mask,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```Cpp
aclnnStatus aclnnCrossEntropySumExpAndIndexLogit(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize

- **参数说明**：

<table class="tg" style="undefined;table-layout: fixed; width: 1200px"><colgroup>
<col style="width: 160px">
<col style="width: 100px">
<col style="width: 260px">
<col style="width: 260px">
<col style="width: 140px">
<col style="width: 80px">
<col style="width: 280px">
<col style="width: 100px">
</colgroup>
<thead>
<tr>
    <th class="tg-0pky">参数名</th>
    <th class="tg-0pky">输入/输出</th>
    <th class="tg-0pky">描述</th>
    <th class="tg-0pky">使用说明</th>
    <th class="tg-0pky">数据类型</th>
    <th class="tg-0pky">数据格式</th>
    <th class="tg-0pky">维度(shape)</th>
    <th class="tg-0pky">非连续Tensor</th>
</tr></thead>
<tbody>
<tr>
    <td class="tg-0pky">vocab_parallel_logits（aclTensor*）</td>
    <td class="tg-0pky">输入</td>
    <td class="tg-0pky">当前 TP rank 的本地 vocab shard logits，公式中的 vocab_parallel_logits。</td>
    <td class="tg-0pky">不支持空Tensor。</td>
    <td class="tg-0pky">FLOAT、BFLOAT16</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky"><ul><li>仅支持 2 维 [N, V_local] 或 3 维 [S, B, V_local]。</li><li>shape[:-1] 需与 target.shape 完全一致。</li><li>最后一维 V_local 范围：[16, 200K]；BFLOAT16 时需为 16 的倍数，FLOAT 时需为 8 的倍数。</li></ul></td>
    <td class="tg-0pky">√</td>
</tr>
<tr>
    <td class="tg-0pky">target（aclTensor*）</td>
    <td class="tg-0pky">输入</td>
    <td class="tg-0pky">全局 vocab 索引，公式中的 target。</td>
    <td class="tg-0pky">不支持空Tensor。取值为非负整数。</td>
    <td class="tg-0pky">INT32</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky"><ul><li>shape 与 vocab_parallel_logits.shape[:-1] 完全一致。</li><li>展平后 N = prod(shape) 范围：[1, 32K]。</li></ul></td>
    <td class="tg-0pky">√</td>
</tr>
<tr>
    <td class="tg-0pky">global_logits_max（aclTensor*）</td>
    <td class="tg-0pky">输入</td>
    <td class="tg-0pky">all_reduce(MAX) 后得到的全局最大 logit，公式中的 global_logits_max。</td>
    <td class="tg-0pky">不支持空Tensor。数据类型需与 vocab_parallel_logits 一致。</td>
    <td class="tg-0pky">FLOAT、BFLOAT16</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">shape 与 target 完全一致。</td>
    <td class="tg-0pky">√</td>
</tr>
<tr>
    <td class="tg-0pky">vocab_start_index（int64_t）</td>
    <td class="tg-0pky">输入</td>
    <td class="tg-0pky">当前 rank vocab 分片起始索引（全局），公式中的 vocab_start_index。</td>
    <td class="tg-0pky">标量属性。需满足 vocab_end_index > vocab_start_index。</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">vocab_end_index（int64_t）</td>
    <td class="tg-0pky">输入</td>
    <td class="tg-0pky">当前 rank vocab 分片结束索引（全局），公式中的 vocab_end_index。</td>
    <td class="tg-0pky">标量属性。需满足 vocab_end_index - vocab_start_index == vocab_parallel_logits.size(-1)。</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">predicted_logits（aclTensor*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">target 对应的 logit 减去 global_max 的结果，公式中的 predicted_logits。</td>
    <td class="tg-0pky">需在调用前预分配内存。shape 同 target；target 不在当前 rank 分片内时对应位置为 0。</td>
    <td class="tg-0pky">FLOAT</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">同 target.shape</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">sum_exp_logits（aclTensor*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">本地 exp(logits - global_max) 沿最后一维的求和，公式中的 sum_exp_logits。</td>
    <td class="tg-0pky">需在调用前预分配内存。shape 同 target。</td>
    <td class="tg-0pky">FLOAT</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">同 target.shape</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">exp_logits（aclTensor*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">exp(vocab_parallel_logits - global_logits_max)，公式中的 exp_logits。</td>
    <td class="tg-0pky">需在调用前预分配内存。shape 同 vocab_parallel_logits。</td>
    <td class="tg-0pky">FLOAT</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">同 vocab_parallel_logits.shape</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">target_offset（aclTensor*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">target - vocab_start_index，公式中的 target_offset。</td>
    <td class="tg-0pky">需在调用前预分配内存。shape 同 target；target 不在当前 rank 分片内时置 0。</td>
    <td class="tg-0pky">INT32</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">同 target.shape</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">target_mask（aclTensor*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">vocab 越界掩码，1 表示 target 不在当前 rank 分片内、0 表示在内，公式中的 target_mask。</td>
    <td class="tg-0pky">需在调用前预分配内存。shape 同 target。</td>
    <td class="tg-0pky">INT32</td>
    <td class="tg-0pky">ND</td>
    <td class="tg-0pky">同 target.shape</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">workspaceSize（uint64_t*）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">返回需要在Device侧申请的workspace大小。</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
</tr>
<tr>
    <td class="tg-0pky">executor（aclOpExecutor**）</td>
    <td class="tg-0pky">输出</td>
    <td class="tg-0pky">返回op执行器，包含了算子计算流程。</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
    <td class="tg-0pky">-</td>
</tr>
</tbody></table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table class="tg" style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 263px">
  <col style="width: 88px">
  <col style="width: 619px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">返回值</th>
      <th class="tg-0pky">错误码</th>
      <th class="tg-0pky">描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">ACLNN_ERR_PARAM_NULLPTR</td>
      <td class="tg-0pky">161001</td>
      <td class="tg-0pky">vocab_parallel_logits、target、global_logits_max、predicted_logits、sum_exp_logits、exp_logits、target_offset、target_mask 是空指针。</td>
    </tr>
    <tr>
      <td class="tg-0pky" rowspan="9">ACLNN_ERR_PARAM_INVALID</td>
      <td class="tg-0pky" rowspan="9">161002</td>
      <td class="tg-0pky">vocab_parallel_logits 维度不是 2 或 3。</td>
    </tr>
    <tr>
      <td class="tg-0pky">vocab_parallel_logits.shape[:-1] 与 target.shape 不一致。</td>
    </tr>
    <tr>
      <td class="tg-0pky">global_logits_max.shape 与 target.shape 不一致。</td>
    </tr>
    <tr>
      <td class="tg-0pky">vocab_end_index <= vocab_start_index。</td>
    </tr>
    <tr>
      <td class="tg-0pky">vocab_end_index - vocab_start_index != vocab_parallel_logits.size(-1)。</td>
    </tr>
    <tr>
      <td class="tg-0pky">vocab_parallel_logits 或 global_logits_max 的数据类型不在支持范围内（FLOAT / BFLOAT16），或两者数据类型不一致。</td>
    </tr>
    <tr>
      <td class="tg-0pky">target 的数据类型不是 INT32。</td>
    </tr>
    <tr>
      <td class="tg-0pky">V_local 不满足对齐约束（BFLOAT16 时非 16 的倍数，FLOAT 时非 8 的倍数）。</td>
    </tr>
    <tr>
      <td class="tg-0pky">N 不在 [1, 32K] 范围或 V_local 不在 [16, 200K] 范围。</td>
    </tr>
  </tbody>
  </table>

## aclnnCrossEntropySumExpAndIndexLogit

- **参数说明**：

  <table class="tg" style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">参数名</th>
      <th class="tg-0pky">输入/输出</th>
      <th class="tg-0pky">描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">workspace</td>
      <td class="tg-0pky">输入</td>
      <td class="tg-0pky">在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td class="tg-0pky">workspaceSize</td>
      <td class="tg-0pky">输入</td>
      <td class="tg-0pky">在Device侧申请的workspace大小，由第一段接口aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td class="tg-0pky">executor</td>
      <td class="tg-0pky">输入</td>
      <td class="tg-0pky">op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td class="tg-0pky">stream</td>
      <td class="tg-0pky">输入</td>
      <td class="tg-0pky">指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**：

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- **确定性计算**：
  aclnnCrossEntropySumExpAndIndexLogit 默认为确定性实现。sum_exp_logits 沿 V_local 维的累加在单核内完成（无跨核规约、无 AtomicAdd），累加顺序固定为低地址到高地址，相同输入必得相同输出。

- **输入 shape 限制**：
    - vocab_parallel_logits 仅支持 2 维 [N, V_local] 或 3 维 [S, B, V_local]。
    - vocab_parallel_logits.shape[:-1] 与 target.shape 完全一致。
    - global_logits_max.shape 与 target.shape 完全一致。
    - vocab_end_index - vocab_start_index 必须等于 vocab_parallel_logits.size(-1)，且 vocab_end_index > vocab_start_index。
    - target 为 INT32，值域为非负整数（全局 vocab 索引）；不在 [vocab_start_index, vocab_end_index) 范围内的 target 会被 mask（target_mask=1，predicted_logits 及 target_offset 对应位置置 0）。
    - V_local 对齐约束：BFLOAT16 输入时 V_local 需为 16 的倍数，FLOAT 输入时 V_local 需为 8 的倍数（保证 UB 32 字节对齐）。
    - N（prod(target.shape)）范围：[1, 32K]。
    - V_local 范围：[16, 200K]。

- **其他约束**：
    - 所有输出 Tensor 必须在调用前预先分配内存。
    - vocab_parallel_logits 与 global_logits_max 的数据类型必须一致（同为 FLOAT 或同为 BFLOAT16）。
    - 浮点输出（predicted_logits/sum_exp_logits/exp_logits）固定为 FLOAT，整型输出（target_offset/target_mask）固定为 INT32。
    - 中间计算强制 FLOAT（BFLOAT16 输入自动升精度）。
    - 非连续输入 Tensor 由 OpDef 的 AutoContiguous 机制在框架侧自动转为连续 ND 布局，kernel 侧不感知。
    - 该接口支持图模式。
## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_cross_entropy_sum_exp_and_index_logit.h"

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

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
}

void PrintOutIntResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<int32_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
        strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. 固定写法，device/stream初始化, 参考acl API
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口定义构造
    // 示例使用 2 维 shape：N=4, V_local=16（FLOAT 时 V_local 需为 8 的倍数）
    int64_t N = 4;
    int64_t vLocal = 16;
    int64_t vocabStart = 0;
    int64_t vocabEnd = vLocal;   // target 均落在 [0, 16) 内，target_mask 全 0

    std::vector<int64_t> logitsShape = {N, vLocal};
    std::vector<int64_t> targetShape = {N};

    void* logitsDeviceAddr = nullptr;
    void* targetDeviceAddr = nullptr;
    void* maxDeviceAddr = nullptr;
    void* predictedDeviceAddr = nullptr;
    void* sumExpDeviceAddr = nullptr;
    void* expLogitsDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;

    aclTensor* logitsTensor = nullptr;
    aclTensor* targetTensor = nullptr;
    aclTensor* maxTensor = nullptr;
    aclTensor* predictedTensor = nullptr;
    aclTensor* sumExpTensor = nullptr;
    aclTensor* expLogitsTensor = nullptr;
    aclTensor* offsetTensor = nullptr;
    aclTensor* maskTensor = nullptr;

    // 构造示例输入数据
    std::vector<float> logitsHostData(N * vLocal, 0);
    for (int64_t i = 0; i < N; i++) {
        for (int64_t j = 0; j < vLocal; j++) {
            logitsHostData[i * vLocal + j] = static_cast<float>(i) * 1.0f + static_cast<float>(j) * 0.1f;
        }
    }
    std::vector<int32_t> targetHostData = {2, 5, 10, 15};
    std::vector<float> maxHostData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> predictedHostData(N, 0);
    std::vector<float> sumExpHostData(N, 0);
    std::vector<float> expLogitsHostData(N * vLocal, 0);
    std::vector<int32_t> offsetHostData(N, 0);
    std::vector<int32_t> maskHostData(N, 0);

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr,
        aclDataType::ACL_FLOAT, &logitsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr,
        aclDataType::ACL_INT32, &targetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maxHostData, targetShape, &maxDeviceAddr,
        aclDataType::ACL_FLOAT, &maxTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(predictedHostData, targetShape, &predictedDeviceAddr,
        aclDataType::ACL_FLOAT, &predictedTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumExpHostData, targetShape, &sumExpDeviceAddr,
        aclDataType::ACL_FLOAT, &sumExpTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expLogitsHostData, logitsShape, &expLogitsDeviceAddr,
        aclDataType::ACL_FLOAT, &expLogitsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, targetShape, &offsetDeviceAddr,
        aclDataType::ACL_INT32, &offsetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maskHostData, targetShape, &maskDeviceAddr,
        aclDataType::ACL_INT32, &maskTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 调用第一段接口
    ret = aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
        logitsTensor,
        targetTensor,
        maxTensor,
        vocabStart,
        vocabEnd,
        predictedTensor,
        sumExpTensor,
        expLogitsTensor,
        offsetTensor,
        maskTensor,
        &workspaceSize,
        &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用第二段接口
    ret = aclnnCrossEntropySumExpAndIndexLogit(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnCrossEntropySumExpAndIndexLogit failed. ERROR: %d\n", ret); return ret);

    // 4. 固定写法，同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值
    LOG_PRINT("predicted_logits:\n");
    PrintOutResult(targetShape, &predictedDeviceAddr);
    LOG_PRINT("sum_exp_logits:\n");
    PrintOutResult(targetShape, &sumExpDeviceAddr);
    LOG_PRINT("exp_logits:\n");
    PrintOutResult(logitsShape, &expLogitsDeviceAddr);
    LOG_PRINT("target_offset:\n");
    PrintOutIntResult(targetShape, &offsetDeviceAddr);
    LOG_PRINT("target_mask:\n");
    PrintOutIntResult(targetShape, &maskDeviceAddr);

    // 6. 释放aclTensor
    aclDestroyTensor(logitsTensor);
    aclDestroyTensor(targetTensor);
    aclDestroyTensor(maxTensor);
    aclDestroyTensor(predictedTensor);
    aclDestroyTensor(sumExpTensor);
    aclDestroyTensor(expLogitsTensor);
    aclDestroyTensor(offsetTensor);
    aclDestroyTensor(maskTensor);

    // 7. 释放device资源
    aclrtFree(logitsDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(maxDeviceAddr);
    aclrtFree(predictedDeviceAddr);
    aclrtFree(sumExpDeviceAddr);
    aclrtFree(expLogitsDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(maskDeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
