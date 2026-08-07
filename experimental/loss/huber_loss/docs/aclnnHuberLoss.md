# aclnnHuberLoss

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| <term>Atlas A2 训练系列产品</term> | √ |

## 功能说明

计算 `predictions` 与 `targets` 的 Huber 损失。两个输入必须具有相同 shape 和 dtype，不执行广播。
设 $e=predictions-targets$：

$$
loss =
\begin{cases}
0.5e^2, & |e| \leq delta \\
delta(|e|-0.5delta), & |e| > delta
\end{cases}
$$

`reduction=0` 输出逐元素损失，`reduction=1` 输出均值，`reduction=2` 输出和。

## 函数原型

先调用第一段接口获取 workspace 和执行器，再调用第二段接口执行：

```Cpp
aclnnStatus aclnnHuberLossGetWorkspaceSize(
    const aclTensor* predictions,
    const aclTensor* targets,
    int64_t          reduction,
    double           delta,
    const aclTensor* out,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnHuberLoss(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream)
```

## aclnnHuberLossGetWorkspaceSize

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| predictions | 输入 | FLOAT、FLOAT16 或 BFLOAT16 的 ND 张量；shape/dtype 与 `targets` 一致 |
| targets | 输入 | 目标张量，不支持与 `predictions` 广播 |
| reduction | 输入 | `0=none`、`1=mean`、`2=sum`；其他值非法 |
| delta | 输入 | 正浮点阈值，必须满足 `delta > 0` |
| out | 输出 | Huber loss 输出；dtype 与输入一致；`none` 同输入 shape，`mean/sum` 为标量 |
| workspaceSize | 输出 | Device workspace 字节数，以接口返回值为准 |
| executor | 输出 | 包含算子执行流程的执行器 |

非连续输入由 OpDef 的 `AutoContiguous` 机制转为连续 ND 数据。FLOAT16/BFLOAT16 先转换为
FLOAT 计算；`mean/sum` 在 FLOAT 中完成 tile 内、核内和核间归约，最终转换为输出 dtype。

归约输出的语义 shape 为 0D。Host Tiling 只接受 0D 和一维 `[1]` storage；官方
AscendOpTest 使用 `[1]` 的端到端路径仍须在 A2/CANN 环境验证，不能仅凭 Host 校验视为已兼容。

常见参数错误包括：

- 输入、输出或第一段接口的输出指针为空；
- 输入 shape 或 dtype 不一致；
- 输出 dtype 与输入不一致，或输出 shape 不符合 reduction；
- dtype 不在 FLOAT、FLOAT16、BFLOAT16 范围内；
- `reduction` 不在 `[0, 2]`，或 `delta <= 0`。

### 返回值

调用成功时返回 `ACL_SUCCESS`；调用失败时返回其他 `aclnnStatus` 错误码。返回状态码定义参见
[aclnn 返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## aclnnHuberLoss

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| workspace | 输入 | Device workspace 地址；可为 `nullptr` 的条件以第一段返回的大小为准 |
| workspaceSize | 输入 | 第一段接口返回的 workspace 字节数 |
| executor | 输入 | 第一段接口返回的执行器 |
| stream | 输入 | 执行 Stream |

多核 `mean/sum` 使用 workspace 保存每核 32B 对齐的 FLOAT partial sum，并通过系统 workspace
完成核间同步；`none` 和单核归约不申请用户归约 workspace。tile 内和核间 ReduceSum 分别使用
与源/目的张量不重叠的 FLOAT 临时缓冲，这些片上缓冲由 Host Tiling 纳入 UB 预算，不属于调用者
按 `workspaceSize` 申请的 Device workspace。

### 返回值

调用成功时返回 `ACL_SUCCESS`；调用失败时返回其他 `aclnnStatus` 错误码。返回状态码定义参见
[aclnn 返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 边界语义

| 输入 | none | mean | sum |
| --- | --- | --- | --- |
| 0D 单元素 | 0D 单元素损失 | 同一损失 | 同一损失 |
| 空张量 | 同 shape 空张量 | 同 dtype `NaN` 标量 | 同 dtype `0` 标量 |

NaN 按浮点计算传播。`delta` 的算子属性默认值为 `1.0`，`reduction` 默认值为 `1`；ACLNN
接口调用时两个属性均显式传入。

## 调用示例

完整可运行示例见 [test_aclnn_huber_loss.cpp](../examples/test_aclnn_huber_loss.cpp)。核心调用如下：

```Cpp
constexpr int64_t reduction = 1;
constexpr float delta = 1.0f;
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

aclError ret = aclnnHuberLossGetWorkspaceSize(
    predictions, targets, reduction, delta, loss, &workspaceSize, &executor);
if (ret != ACL_SUCCESS) {
    return ret;
}

void* workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
}
ret = aclnnHuberLoss(workspace, workspaceSize, executor, stream);
```
