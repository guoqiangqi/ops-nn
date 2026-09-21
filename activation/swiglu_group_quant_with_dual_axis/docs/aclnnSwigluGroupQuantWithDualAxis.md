# aclnnSwigluGroupQuantWithDualAxis

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/swiglu_group_quant_with_dual_axis)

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

### 接口功能

融合 Clipped-SwiGLU、可选逐行 weight 乘法以及**两个方向**的 MX FP8 量化，一次调用输出五路结果：

- `y1Out`、`mxScale1Out`：沿最后一维（-1 轴）量化，每个 token 行内每 32 个元素共享一个尺度。
- `y2Out`、`mxScale2Out`：沿行方向（-2 轴）量化；提供 `groupIndexOptional` 时按分组边界、
  组内每 32 行且每列共享一个尺度；不提供时按全体行成块。
- `yOriginOut`：可选的乘 weight 前激活结果。

`groupIndexOptional` 使用 **cumsum（累积组端索引）** 语义；`weightOptional` 仅允许在 group 场景使用。
第一路的量化数值与单轴算子 `aclnnSwigluGroupQuant`（`quantMode=5`）逐字节一致。

### 计算公式

Clamped-SwiGLU 激活公式：

$$
F[t, h] = \text{clamp}_{max}(A[t, h], L) \times \sigma\!\left(\alpha \times \text{clamp}_{max}(A[t, h], L)\right)
\times \left(\text{clamp}(B[t, h], -L, L) + \beta\right)
$$

其中 $A = x[:, :H]$、$B = x[:, H:]$、$H = D/2$，$L$ 为 `clampLimit`，$\alpha$ 为 `alpha`，$\beta$ 为 `bias`。

<details>
<summary><strong>阶段一：Clipped-SwiGLU 激活</strong></summary>

1. **切分**（仅沿末维 -1 轴前后切分）：$A = x[:,\ :H]$，$B = x[:,\ H:]$
2. **Clamp**（在 silu 之前，`clampLimit > 0` 时生效）：
   $A' = \min(A, L)$，$B' = \min(\max(B, -L), L)$
3. **变体 SwiGLU**：$F = A' \cdot \sigma(\alpha \cdot A') \cdot (B' + \beta)$
4. **逐 token 加权**（`weightOptional` 非空时）：$u = R_T(R_T(F) \cdot w[t])$；
   `weight` 缺省时 $u = R_T(F)$。$R_T(\cdot)$ 表示舍入到输入 dtype，$u$ 即量化输入。

</details>

<details>
<summary><strong>阶段二：两路 MX FP8 量化（CuBALS，块大小 32）</strong></summary>

两路均采用 CuBALS（`scaleAlg=1`）尺度算法，`round_scale` 固定生效。块内绝对值最大值
$amax$ 映射到目标类型可表示范围 $s^{raw} = amax / Amax(DType)$（E4M3FN 为 448，E5M2 为 57344），
再按 CuBALS 规则对无偏指数向上取整得到 $s = 2^{E^*}$，以 E8M0 存储：

$$
E^{*} =
\begin{cases}
E + 1, & \text{正规数且 } E < 254 \text{ 且 } M > 0 \\
E + 1, & \text{非正规数且 } M > 0.5 \\
E, & \text{否则}
\end{cases}
$$

块内数据 $d = Q8(u / s)$，FP32→FP8 采用 **RINT（就近舍入）**；全零块 $mxScale = 0$。

- **第一路（-1 轴）**：`[T, H]` 内每行独立、行内每 32 元素成块。
- **第二路（-2 轴）**：group 场景按 `groupIndexOptional` 累积组端索引分组，组内每 32 行成块、
  每列独立尺度、块不跨组（组末不足 32 行补 0）；non-group 场景按全体行成块。

</details>

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSwigluGroupQuantWithDualAxis”接口执行计算。

```Cpp
aclnnStatus aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightOptional,
  const aclTensor *groupIndexOptional,
  int64_t          dstType,
  int64_t          quantMode,
  double           clampLimit,
  bool             outputOrigin,
  double           alpha,
  double           bias,
  const aclTensor *y1Out,
  const aclTensor *mxScale1Out,
  const aclTensor *y2Out,
  const aclTensor *mxScale2Out,
  const aclTensor *yOriginOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuantWithDualAxis(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 240px">
  <col style="width: 110px">
  <col style="width: 180px">
  <col style="width: 460px">
  <col style="width: 170px">
  <col style="width: 90px">
  <col style="width: 130px">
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
      <td>x（aclTensor*）</td>
      <td>输入</td>
      <td>SwiGLU输入。</td>
      <td><ul><li>shape为[T, D]（D = 2H）。</li><li>D 须为偶数、<b>64 元素对齐</b>且 H ≥ 32（即 D ≥ 64）。</li><li>不支持空Tensor。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td>逐 token 权重，用于 Clipped-SwiGLU 输出的加权计算。</td>
      <td><ul><li>可选参数，不支持空Tensor。</li><li><b>仅当提供 groupIndexOptional 时允许</b>，non-group 场景传非空将被拒绝。</li><li>元素个数需等于合轴行数 T。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndexOptional（aclTensor*）</td>
      <td>输入（可选）</td>
      <td><b>累积组端索引（cumsum 语义，元素值本身即组端行索引）</b>，仅用于第二路分组量化。</td>
      <td><ul><li>可选参数，不支持空Tensor。</li><li>NULL 缺省 = 退化为 non-group，第二路按全体行成块。</li><li>不为空时须 INT64、1 维 [G]，元素 ≥ 0 且<b>非递减</b>、末元素等于 T。</li><li>相邻元素相等表示空组，不产块。</li><li><b>不承担输出截断</b>：激活与第一路始终处理全部 T 行。</li><li>元素值在设备侧校验，详见“约束说明”。</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>输入</td>
      <td>目标量化类型。</td>
      <td><ul><li>支持 <b>36</b>（FLOAT8_E4M3FN，默认）与 <b>35</b>（FLOAT8_E5M2）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td><ul><li><b>仅支持 1</b>（双轴 MX FP8）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit（double）</td>
      <td>输入</td>
      <td>Clipped-SwiGLU 的 clamp 门限（公式中的 L）。</td>
      <td><ul><li>默认 -1.0 表示不启用 clamp。</li><li>启用时必须为有限正数。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOrigin（bool）</td>
      <td>输入</td>
      <td>是否额外输出乘 weight 前的激活 y_origin。</td>
      <td><ul><li>true 时 yOriginOut 为 [T, H] 的量化前激活（供训练反向缓存中间结果）。</li><li>false 时 yOriginOut 为 [0] 占位，内容无效。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha（double）</td>
      <td>输入</td>
      <td>变体 SwiGLU 的 silu 缩放系数。</td>
      <td><ul><li>默认 1.0（不缩放，退化为标准 silu）。</li><li>必须为有限正数。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias（double）</td>
      <td>输入</td>
      <td>变体 SwiGLU 的线性分支偏置。</td>
      <td><ul><li>默认 0.0（无偏移）。</li><li>必须为有限数。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out（aclTensor*）</td>
      <td>输出</td>
      <td>第一路（-1 轴）量化输出。</td>
      <td><ul><li>shape为[T, H]。</li><li>数据类型需与 dstType 一致。</li></ul></td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mxScale1Out（aclTensor*）</td>
      <td>输出</td>
      <td>第一路量化尺度。</td>
      <td><ul><li>shape为[T, ceil(ceil(H/32)/2), 2]。</li><li>最后一维每 2 个 scale 成对存放；未使用的 padding 位置填 0。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out（aclTensor*）</td>
      <td>输出</td>
      <td>第二路（-2 轴）量化输出。</td>
      <td><ul><li>shape为[T, H]。</li><li>数据类型需与 dstType 一致。</li></ul></td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mxScale2Out（aclTensor*）</td>
      <td>输出</td>
      <td>第二路量化尺度。</td>
      <td><ul><li>shape为 [floor(T/64) + G, H, 2]（group）或 [ceil(T/64), H, 2]（non-group），G 为 groupIndexOptional 的元素个数。</li><li>每两行 scale 交织存放于最后一维；未使用的预留槽位填 0，无初始化契约。</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOriginOut（aclTensor*）</td>
      <td>输出</td>
      <td>乘 weight 前的激活结果（含 clamp/alpha/bias 效果）。</td>
      <td><ul><li>outputOrigin 为 true 时 shape 为 [T, H]，数据类型与 x 一致；false 时为 [0] 占位。</li><li>不支持空指针。</li></ul></td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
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
      <td>x、y1Out、mxScale1Out、y2Out、mxScale2Out、yOriginOut、workspaceSize 或 executor 存在空指针。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>输入或输出的数据类型不在支持范围内。</td>
    </tr>
    <tr>
      <td>输入或输出的 shape 不满足约束（例如 x 非二维、D 未按 64 对齐）。</td>
    </tr>
    <tr>
      <td>dstType 或 quantMode 不符合支持的值。</td>
    </tr>
    <tr>
      <td>clampLimit、alpha 或 bias 取值非法（非有限、alpha 非正等）。</td>
    </tr>
    <tr>
      <td>weightOptional 与 groupIndexOptional 的组合不合法（non-group 传 weight）。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>tiling 阶段失败，例如 weight 元素数与 T 不匹配、groupIndexOptional 维数或元素个数非法。</td>
    </tr>
  </tbody></table>

## aclnnSwigluGroupQuantWithDualAxis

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize获取。</td>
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

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- `x` 仅支持二维 `[T, 2H]`、FLOAT16 或 BFLOAT16，非空，`2H >= 64` 且能被 64 整除。
- `quantMode` 仅支持 `1`；`dstType` 仅支持 FLOAT8_E4M3FN（默认）与 FLOAT8_E5M2。
- `weightOptional` 仅在提供 `groupIndexOptional` 时允许，元素数必须等于 `T`；non-group 场景传 `weight` 将被拒绝。
- `groupIndexOptional` 的元素值在**设备执行时**校验：非法值（负值、递减、越界、末元素不等于 `T`）
  触发设备执行异常；异步调用可能在后续流同步时才报告失败，失败后所有输出均不可使用。
  `GetWorkspaceSize` 阶段只校验元数据（dtype、维数、元素个数非零），不保证元素值合法。
- `outputOrigin` 为 true/false 均支持：true 时 `yOriginOut` 为 `[T, H]`，false 时为 `[0]` 占位。
- 第一路的量化数值与单轴算子 `aclnnSwigluGroupQuant`（`quantMode=5`）逐字节一致。
- 默认支持确定性计算；仅支持前向。
- `x`、`weightOptional`、`groupIndexOptional` 均支持非连续 Tensor。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_quant_with_dual_axis.h"

#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
        }                       \
    } while (0)

namespace {
int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape)
        size *= dim;
    return size;
}

template <typename T>
int CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype, void** device,
                 aclTensor** tensor)
{
    const size_t bytes = host.size() * sizeof(T);
    auto ret = aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *device);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}
} // namespace

int main()
{
    constexpr int32_t deviceId = 0;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, return 1);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, return 1);

    // T = 64, D = 2H = 128, H = 64；D 须能被 64 整除
    const std::vector<int64_t> xShape{64, 128};
    const std::vector<int64_t> yShape{64, 64};
    // mx_scale1: [T, ceil(ceil(H/32)/2), 2] = [64, 1, 2]
    const std::vector<int64_t> scale1Shape{64, 1, 2};
    // non-group 场景 mx_scale2: [ceil(T/64), H, 2] = [1, 64, 2]
    const std::vector<int64_t> scale2Shape{1, 64, 2};
    std::vector<uint16_t> xHost(Numel(xShape), 0x3C00);   // FP16 1.0
    std::vector<uint8_t> yHost(Numel(yShape), 0);
    std::vector<uint8_t> scale1Host(Numel(scale1Shape), 0);
    std::vector<uint8_t> scale2Host(Numel(scale2Shape), 0);
    std::vector<uint16_t> originHost(Numel(yShape), 0);

    void *xAddr = nullptr, *y1Addr = nullptr, *s1Addr = nullptr, *y2Addr = nullptr, *s2Addr = nullptr,
         *originAddr = nullptr;
    aclTensor *x = nullptr, *y1 = nullptr, *s1 = nullptr, *y2 = nullptr, *s2 = nullptr, *origin = nullptr;
    CHECK_RET(CreateTensor(xHost, xShape, ACL_FLOAT16, &xAddr, &x) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN, &y1Addr, &y1) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(scale1Host, scale1Shape, ACL_FLOAT8_E8M0, &s1Addr, &s1) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN, &y2Addr, &y2) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(scale2Host, scale2Shape, ACL_FLOAT8_E8M0, &s2Addr, &s2) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(originHost, yShape, ACL_FLOAT16, &originAddr, &origin) == ACL_SUCCESS, return 1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // groupIndexOptional / weightOptional 传 nullptr 表示 non-group
    auto ret = aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(
        x, nullptr, nullptr, 36 /* FLOAT8_E4M3FN */, 1, 7.0, true, 1.702, 1.0, y1, s1, y2, s2, origin,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return 1);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 1);
    }
    ret = aclnnSwigluGroupQuantWithDualAxis(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return 1);

    if (workspace != nullptr)
        aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(y1);
    aclDestroyTensor(s1);
    aclDestroyTensor(y2);
    aclDestroyTensor(s2);
    aclDestroyTensor(origin);
    aclrtFree(xAddr);
    aclrtFree(y1Addr);
    aclrtFree(s1Addr);
    aclrtFree(y2Addr);
    aclrtFree(s2Addr);
    aclrtFree(originAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::cout << "aclnnSwigluGroupQuantWithDualAxis example succeeded" << std::endl;
    return 0;
}
```
