# aclnnSwigluGroupQuant

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 接口功能：在 SwiGLU 激活后执行分组低比特量化，支持 Block FP8、MX FP8 和 MX FP4 输出。
- 令输入 `x` 的最后一维为 `D`，左半部分为 `A`，右半部分为 `B`，计算：

  $$
  y_{tmp}=silu(A) \times B
  $$

  若传入 `weight`，则量化前执行：

  $$
  y_{tmp}=y_{tmp} \times weight
  $$

  Block FP8 模式下输出 FP8 `yOut` 和 FP32 `scaleOut`；MX 模式下输出 FP8/FP4 `yOut` 和 FLOAT8_E8M0 `scaleOut`。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用 `aclnnSwigluGroupQuantGetWorkspaceSize` 接口获取计算所需 workspace 大小以及包含算子计算流程的执行器，再调用 `aclnnSwigluGroupQuant` 接口执行计算。

```Cpp
aclnnStatus aclnnSwigluGroupQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weightOptional,
    const aclTensor *groupIndexOptional,
    int64_t          dstType,
    int64_t          quantMode,
    int64_t          blockSize,
    bool             roundScale,
    double           clampLimit,
    bool             outputOrigin,
    const aclTensor *yOut,
    const aclTensor *scaleOut,
    const aclTensor *yOriginOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnSwigluGroupQuantGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1280px"><colgroup>
  <col style="width: 220px">
  <col style="width: 90px">
  <col style="width: 350px">
  <col style="width: 260px">
  <col style="width: 160px">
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
      <th>维度</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>SwiGLU 输入。</td>
      <td>shape 为 [..., D]，D 必须大于等于 256 且能被 256 整除。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
    </tr>
    <tr>
      <td>weightOptional</td>
      <td>输入</td>
      <td>量化前按 token 乘到 SwiGLU 输出上的权重。</td>
      <td>可选参数，支持传空指针。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-2</td>
    </tr>
    <tr>
      <td>groupIndexOptional</td>
      <td>输入</td>
      <td>count 模式的 group token 数。</td>
      <td>可选参数，支持传空指针。</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
    </tr>
    <tr>
      <td>dstType</td>
      <td>输入</td>
      <td>目标量化类型。</td>
      <td>35=FLOAT8_E5M2，36=FLOAT8_E4M3FN，40=FLOAT4_E2M1，41=FLOAT4_E1M2。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode</td>
      <td>输入</td>
      <td>量化模式。</td>
      <td>0=Block FP8，1=MX。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockSize</td>
      <td>输入</td>
      <td>量化块大小。</td>
      <td>0 表示默认值；Block FP8 支持 128，MX 支持 32。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale</td>
      <td>输入</td>
      <td>是否将 scale 取整为 2 的幂。</td>
      <td>MX 模式必须为 true。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit</td>
      <td>输入</td>
      <td>SwiGLU 计算前的 clamp 阈值。</td>
      <td>不启用 clamp 时传默认占位值 -3.4028234663852886e38；启用时需大于等于 0。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOrigin</td>
      <td>输入</td>
      <td>是否输出量化前的 SwiGLU 结果。</td>
      <td>MX FP4 模式下 yOriginOut 仅作占位。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>输出</td>
      <td>量化输出。</td>
      <td>FP8 shape 为 [..., D/2]；FP4 shape 为 [..., D/4]。</td>
      <td>FLOAT8_E4M3FN、FLOAT8_E5M2、FLOAT4_E2M1、FLOAT4_E1M2</td>
      <td>ND</td>
      <td>1-7</td>
    </tr>
    <tr>
      <td>scaleOut</td>
      <td>输出</td>
      <td>量化 scale 输出。</td>
      <td>Block FP8 shape 为 [..., ceil((D/2)/128)]；MX shape 为 [..., ceil(ceil((D/2)/32)/2), 2]。</td>
      <td>FLOAT32、FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1-8</td>
    </tr>
    <tr>
      <td>yOriginOut</td>
      <td>输出</td>
      <td>量化前的 SwiGLU 结果。</td>
      <td>shape 为 [..., D/2]。</td>
      <td>FLOAT16、BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回用户需要在 Device 侧申请的 workspace 大小。</td>
      <td>第一段接口输出。</td>
      <td>UINT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回包含算子计算流程的执行器。</td>
      <td>第一段接口输出。</td>
      <td>aclOpExecutor*</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  `aclnnStatus`：返回状态码，`ACL_SUCCESS` 表示成功。

## aclnnSwigluGroupQuant

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 760px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 460px">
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
      <td>Device 侧 workspace 地址，由第一段接口返回的 workspaceSize 决定申请大小。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>workspace 大小。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>第一段接口返回的执行器。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>执行任务的 aclrtStream。</td>
    </tr>
  </tbody></table>

- **返回值：**

  `aclnnStatus`：返回状态码，`ACL_SUCCESS` 表示成功。

## 约束说明

- `quantMode=0` 时仅支持 FP8 输出，`blockSize` 支持 0 或 128。
- `quantMode=1` 时支持 FP8/FP4 输出，`blockSize` 支持 0 或 32，`roundScale` 必须为 true。
- `dstType` 为 FLOAT4_E2M1 或 FLOAT4_E1M2 时必须使用 `quantMode=1`。
- `scaleOut` 的 dtype 必须与 `quantMode` 匹配：Block FP8 为 FLOAT32，MX 为 FLOAT8_E8M0。
- 确定性说明：`aclnnSwigluGroupQuant` 默认确定性实现。

## 调用示例

参见 [test_aclnn_swiglu_group_quant.cpp](../examples/test_aclnn_swiglu_group_quant.cpp)。
