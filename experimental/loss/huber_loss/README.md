# HuberLoss

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Atlas A2 训练系列产品</term>     |     √    |

## 功能说明

HuberLoss 计算 `input` 与 `target` 的逐元素 Huber 损失，不执行广播。支持 reduction 模式 `none`、`mean`、`sum`。

设 `e = input - target`，则：

$$
loss =
\begin{cases}
0.5e^2, & |e| \leq delta \\
delta(|e| - 0.5delta), & |e| > delta
\end{cases}
$$

- `reduction=0`（none）：输出与输入同 shape 的逐元素损失。
- `reduction=1`（mean）：输出全部元素损失的均值（0 维标量）。
- `reduction=2`（sum）：输出全部元素损失的和（0 维标量）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 | Shape 规格 |
| --- | --- | --- | --- | --- | --- |
| input | 输入 | 预测值张量。 | FLOAT、FLOAT16、BFLOAT16 | ND | 必须与 `target` 完全一致，支持非连续 Tensor。 |
| target | 输入 | 目标值张量。 | FLOAT、FLOAT16、BFLOAT16 | ND | 必须与 `input` 完全一致，支持非连续 Tensor。 |
| reduction | 可选属性 | 归约模式，默认 `1`。`0`=none，`1`=mean，`2`=sum。 | INT | - | 取值仅支持 0/1/2。 |
| delta | 可选属性 | Huber 分段阈值，默认 `1.0`。 | FLOAT | - | 必须大于 0。 |
| output | 输出 | Huber 损失结果。 | 与 `input` 一致 | ND | `reduction=0` 时与 `input` 一致；`reduction=1/2` 时为 0 维标量。 |

## 约束说明

- `input`、`target` 的 shape、dtype 必须一致，输出 dtype 与输入一致；不支持广播。
- 支持动态 rank 和动态 shape。
- 支持非连续 Tensor（框架自动插入连续化处理）。
- `reduction=mean` 时内部按 FLOAT 累加后再转回输出 dtype，避免精度损失。
- `reduction=mean/sum` 使用跨核归约（各核算局部和写入 workspace 用户区，结果核汇总），需要申请 workspace；
  workspace 首部为框架系统预留区，Kernel 侧经 `SetSysWorkspace`/`GetUserWorkspace` 取得用户区。
- 空张量（任一维度为 `0`）与 PyTorch 语义一致：`none` 输出空张量、`sum` 输出 `0`、`mean` 输出 `NaN`。
- FLOAT16、BFLOAT16 在 Kernel 内优先转换为 FLOAT 计算，再转换回输出 dtype。
- 仅支持表中所列产品。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| --- | --- | --- |
| ACLNN 调用 | [aclnnHuberLoss 接口文档](./docs/aclnnHuberLoss.md)、[test_aclnn_huber_loss.cpp](./examples/test_aclnn_huber_loss.cpp) | 使用 `aclnnHuberLossGetWorkspaceSize` 和 `aclnnHuberLoss` 两段式接口。 |
| GE | - | 暂不提供。 |
| PyTorch | - | 暂不提供。 |

## 本地编译运行 UT

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash build.sh -u --ophost --ops=huber_loss --soc=ascend910b --experimental
bash build.sh -u --opkernel --ops=huber_loss --soc=ascend910b --experimental
```

## 真机验证结论（Atlas A2 910B3 + CANN 9.0.0）

精度：**97909 个用例全部通过，0 FAIL**。golden 由 PyTorch 官方实现直接生成
（`torch.nn.functional.huber_loss`，任务书要求与 CPU `aten::huber_loss` 对齐），
判据为 AscendOpTest 默认阈值。float16 与 bfloat16 与 CPU 输出**逐 bit 一致**，
float32 最大相对误差 3.233e-07（阈值 1e-4）。
另有 48 个「非有限值 × 多 tile」专项用例（Inf/NaN 分别落在首/中/末 tile）全部通过。

性能：9 个 256MB 主判定用例全部达到任务书要求的 80% compute/memory bound，
**最低达成率 95.9%**。memory 基线用 CANN 自带官方算子同机同口径标定
（`aclnnAdd` / `aclnnReduceSum` / `aclnnAbs`）。

完整用例清单、判据出处与可复现命令见 [tests/README.md](tests/README.md)。

## 本地自测 UT 覆盖率

- Host InferShape UT：覆盖默认 reduction（mean，标量输出）、标量、空张量，以及输入 shape 不一致的失败场景。
- Host Tiling UT：覆盖 FLOAT、FLOAT16、BFLOAT16、三种 reduction、单元素、空张量、非均匀多核切分、多 tile、workspace 申请、非法 reduction/dtype/shape/`delta`、UB 不足。
- Kernel UT：覆盖三种数据类型、`|e| < delta`、`|e| = delta`、`|e| > delta` 两个计算分支及边界、自定义 `delta`、单元素、非均匀多核和多 tile，以及 `mean`/`sum` 单核与多核归约（含 FLOAT16/BFLOAT16）。
  低精度用例一律使用非零 `target`，避免 `input - target` 相减类缺陷被掩盖；另含空张量 `mean`（`NaN`）与 `sum`（`0`）用例。
- Golden 数据脚本位于 [huber_loss_data](./tests/ut/op_kernel/huber_loss_data)，可生成并比较 FLOAT、FLOAT16、BFLOAT16 数据。

## eager 调用前置条件

先 source 匹配的 CANN 环境，并构建、安装包含该算子的 custom package；运行时使用 `cust`，且 `vendor_name=custom` 必须与安装包匹配。随后执行：

```bash
bash build.sh --run_example huber_loss eager cust --example_name=huber_loss --vendor_name=custom --experimental
```
