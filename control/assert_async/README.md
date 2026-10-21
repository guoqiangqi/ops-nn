# AssertAsync

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                         |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：断言输入张量 `input_condition`（要求 `numel == 1`）的数值非 0。若其数值为 0（含 bool 的 `False`），
  设备侧打印属性 `assert_msg` 指定的消息并触发算子失败；数值非 0 直接通过。本算子**无输出张量**，
  语义对齐 PyTorch 的 `torch._assert_async`（含 `.msg` 重载语义）。

- 判定口径（bit-exact，无数值计算）：
  - 浮点类型（FLOAT16、FLOAT、BFLOAT16）按符号位掩码判定：FLOAT 取 `& 0x7FFFFFFF`，FLOAT16/BFLOAT16 取 `& 0x7FFF`。
    `+0.0` 与 `-0.0` 均判失败，`NaN`、`+inf`、`-inf` 判通过。
  - 整型与布尔类型判全字节零：`0`（含 bool 的 `False`）判失败，非 0（含 `True`）判通过。

- 失败通路：kernel 内以 `AscendC::printf` 打印消息后调用 `AscendC::Trap()` 中断 AI Core，使算子执行失败；
  失败状态经 stream 同步（如 `aclrtSynchronizeStream`）回传给上层。判定通过时不产生任何打印或输出。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|--------------|------|---------|---------|
| input_condition | 输入 | 待断言的条件张量，要求 `numel == 1`（rank-0 或任意收缩为单元素的 shape）。数值为 0（含 bool 的 `False`）判失败。 | BOOL、INT8、INT16、INT32、INT64、UINT8、UINT16、UINT32、UINT64、FLOAT16、FLOAT、BFLOAT16 | ND |
| assert_msg | 可选属性 | 断言失败时打印的消息字符串，默认 `""`。可用长度 254 字节（长度须小于 255；缓冲 256 字节，含结尾 `'\0'`），超长时 tiling 阶段报错。 | String | - |

> 本算子无输出张量。

## 支持数据类型

| 数据类型 | 说明 |
|----------|------|
| BOOL | `False` 判失败，`True` 通过。 |
| INT8、INT16、INT32、INT64 | 值为 0 判失败。 |
| UINT8、UINT16、UINT32、UINT64 | 值为 0 判失败。 |
| FLOAT16、FLOAT、BFLOAT16 | 精确 0.0（含 `-0.0`）判失败；`NaN`、`±inf` 通过。 |

## 约束说明

- 输入 `input_condition` 必须为单元素（`numel == 1`）；非单元素输入（含空张量）由 `aclnnAssertAsyncGetWorkspaceSize` 返回 `ACLNN_ERR_PARAM_INVALID`(161002) 拒绝。
- 输入 `input_condition` 的 dtype 必须属于上表支持集合；其它类型（如 DOUBLE、STRING）由 `aclnnAssertAsyncGetWorkspaceSize` 返回 `ACLNN_ERR_PARAM_INVALID`(161002) 拒绝。
- 属性 `assert_msg` 可用长度上限为 254 字节（长度须小于 255；缓冲 `ASSERT_ASYNC_MAX_MSG_LEN = 256` 字节，含结尾 `'\0'`）；超过 255 字节的消息在 host 侧 tiling 阶段直接报错（不截断）。
- 本算子无输出张量、无浮点计算，判定按行为 bit-exact 进行，不适用输出张量的浮点容差（atol/rtol）精度标准。
- 断言失败发生在设备侧 kernel 内，需通过 stream 同步感知算子失败。
- 仅支持 <term>Ascend 950PR/Ascend 950DT</term>（arch35 / `dav_c310`）。

## 返回值 / 错误码

- `aclnnAssertAsyncGetWorkspaceSize` 返回值（`aclnnStatus`）：

| 返回值 | 错误码 | 含义 |
|--------|--------|------|
| ACLNN_SUCCESS | 0 | 成功。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | `input_condition` 为空指针、`numel != 1`，或 dtype 不在支持范围内。 |
| ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | 内部创建 `aclOpExecutor` 失败。 |
| ACLNN_ERR_INNER_NULLPTR | 561103 | 内部转连续（`l0op::Contiguous`）返回空。 |

- `aclnnAssertAsync` 返回值：`aclnnStatus`，成功为 `ACLNN_SUCCESS`；断言失败时经 stream 同步返回失败。
  返回码含义详见 [aclnn返回码](../../docs/zh/context/aclnn_return_code.md)。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn 调用 | [test_aclnn_assert_async](./examples/arch35/test_aclnn_assert_async.cpp) | 通过 [aclnnAssertAsync](./docs/aclnnAssertAsync.md) 接口方式调用 AssertAsync 算子。 |
| 图模式调用 | - | 通过[算子IR](./op_graph/assert_async_proto.h)的 `REG_OP(AssertAsync)` 构图方式调用 AssertAsync 算子；仓内暂未随附 GEIR 样例。 |

图模式构图示意（基于 [`op_graph/assert_async_proto.h`](./op_graph/assert_async_proto.h) 注册的 IR；
原型为 `AssertAsync(Tensor input_condition, str assert_msg="") -> ()`，无输出）：

```cpp
#include "graph.h"
#include "ge_api.h"
#include "nn_other.h"
#include "../op_graph/assert_async_proto.h"

ge::Graph graph("assert_async_graph");

// 条件张量（numel == 1），dtype 为 BOOL/INT8/INT16/INT32/INT64/UINT8/UINT16/UINT32/UINT64/FLOAT16/FLOAT/BFLOAT16
auto condition = op::Data("input_condition");
// ... 设置 shape、dtype、数据（numel 必须为 1）...

// AssertAsync 节点：1 个输入，无输出；失败时打印消息由属性 assert_msg 传入
auto assertAsync = op::AssertAsync("assert_async");
assertAsync.set_input_input_condition(condition);
assertAsync.set_attr_assert_msg("condition must be non-zero");

graph.AddOp(condition);
graph.AddOp(assertAsync);
// 无输出张量，AssertAsync 作为图尾节点提交执行。
```

## 支持芯片

- <term>Ascend 950PR/Ascend 950DT</term>（`dav_c310`，NpuArch = 3510 / arch35）。
