# HuberLoss

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| <term>Atlas A2 训练系列产品</term> | √ |

## 功能说明

HuberLoss 计算 `predictions` 与 `targets` 的 Huber 损失。两个输入必须具有相同的 shape 和 dtype，
不支持广播；非连续输入由算子框架自动连续化。

设 `e = predictions - targets`，逐元素损失为：

$$
loss =
\begin{cases}
0.5e^2, & |e| \leq delta \\
delta(|e| - 0.5delta), & |e| > delta
\end{cases}
$$

`reduction` 支持 `0=none`、`1=mean`、`2=sum`。`none` 输出逐元素损失；`mean` 和 `sum`
输出标量。FLOAT16 和 BFLOAT16 在 Kernel 内转换为 FLOAT 计算；三种 dtype 的归约均使用 FLOAT
累加，最后一次转换为输出 dtype。tile 内归约和核间归约分别使用与源/目的张量不重叠的 FLOAT
临时缓冲，Host Tiling 已将两级临时缓冲计入 UB 预算。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 | Shape 规格 |
| --- | --- | --- | --- | --- | --- |
| predictions | 输入 | 预测值张量 | FLOAT、FLOAT16、BFLOAT16 | ND | 任意维，必须与 `targets` 完全一致 |
| targets | 输入 | 目标值张量 | 与 `predictions` 一致 | ND | 必须与 `predictions` 完全一致 |
| reduction | 可选属性 | `0=none`、`1=mean`、`2=sum`，默认 `1` | INT | - | - |
| delta | 可选属性 | Huber 分段阈值，默认 `1.0`，必须大于 `0` | FLOAT | - | - |
| loss | 输出 | Huber 损失 | 与 `predictions` 一致 | ND | `none` 同输入；`mean/sum` 为 0D 标量 |

## 边界语义

- 0D 输入在三种 reduction 下均输出 0D。
- 空输入在 `none` 下输出同 shape 的空张量，在 `sum` 下输出 `0`，在 `mean` 下输出 `NaN`。
- InferShape 对 `mean/sum` 生成真正的 0D shape；Tiling 的标量 storage 校验只接受 0D 和一维 `[1]`。
  官方 AscendOpTest 使用 `[1]` 的端到端兼容性仍须在 A2/CANN 环境实测确认。
- `reduction` 超出 `[0, 2]`、`delta <= 0`、输入 shape/dtype 不一致或不支持的 dtype 均返回失败。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| ACLNN | [接口文档](./docs/aclnnHuberLoss.md)、[示例](./examples/test_aclnn_huber_loss.cpp) | 使用 `aclnnHuberLossGetWorkspaceSize` 和 `aclnnHuberLoss` 两段式接口 |
| GE | - | 通过 OpDef、InferShape、Tiling 和 Kernel 注册路径调用 |
| PyTorch | - | 由上层适配接入 |

## 编译与 UT

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash build.sh -u --ophost --ops=huber_loss --soc=ascend910b --experimental
bash build.sh -u --opkernel --ops=huber_loss --soc=ascend910b --experimental
```

UT 覆盖三种 dtype 和 reduction、0D、空输入、分段边界、自定义 `delta`、NaN/Inf 输入、非对齐尾块、
65-127 元素跨 repeat 尾掩码、255 repeat Tiling 上限、单核/多核归约、system/user workspace，以及
FLOAT/FLOAT16/BFLOAT16 真实生产入口。Golden 脚本位于
[huber_loss_data](./tests/ut/op_kernel/huber_loss_data)。

## eager 示例

先加载匹配的 CANN 环境并安装包含该算子的 custom package，然后执行：

```bash
bash build.sh --run_example huber_loss eager cust --example_name=huber_loss --vendor_name=custom --experimental
```

## 社区任务完整验收

算子目录内的 UT 和 eager 示例不替代社区任务验收。完整验收还必须在同一台 Atlas A2 上执行任务书
冻结的 100 条 AscendOpTest 用例、补充的 0D/空输入/非连续/非法输入用例，以及 P01-P09 性能和
同机 roofline 校准；保存原始日志、profiler、环境、动态库绑定和 SHA-256 证据。官方用例来源与要求见
[2026 年 8 月 HuberLoss 任务书](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/docs/202608/huber_loss_task_doc.md)。

本社区任务验收附件提供 `delivery/README_SERVER_VALIDATION.md` 作为唯一服务器执行入口；该附件位于
任务交付包而非 `ops-nn` 代码 PR 中。不得在 Windows 开发机上把静态检查结果写成 A2 实测结果。
