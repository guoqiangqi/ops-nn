# MlpMuonAcc（experimental）

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：MlpMuonAcc 是美团 Muon 优化器的「加速度状态（acceleration）」融合更新算子。它把动量
  加速度状态的维护与参数更新融合到一次访存中：以 `param`（权重）、`update`（本步更新量）和
  `exp_update_diff`（加速度状态）为输入，完成参数衰减、加速度更新与写回。
- 计算公式（流式等价形式，`s = exp_update_diff`，`β = beta_accel`，`α = alpha_accel`，`lr = adjusted_lr`，
  `wd = wd_factor`）：

  $$
  \begin{aligned}
  a &= s + (1-\beta)\,u \\
  \text{modified} &= u + \alpha\,a \\
  param &= wd \cdot param - lr \cdot \text{modified} \\
  s &= \beta\,a - (1-\beta)\,u
  \end{aligned}
  $$

  其中 `s` 初值为 0。该实现数学等价于对 update 的差分做指数滑动平均
  `a_t = β·a_{t-1} + (1-β)·(u_t − u_{t-1})`，但仅维护单状态 `s`，无需保存上一步 update。

- 两种模式：
  - **Standard**：`param/update/param_out` 与状态 `exp_update_diff` 均为 fp32（或 `param/update` 为 bf16、
    状态 fp32），全程 fp32 计算。
  - **Lite**：状态 `exp_update_diff` 以 bf16 存储，`param/update` 可为 fp32 或 bf16；kernel 内部以
    fp32 计算并用 bf16 量化模拟 torch `add_`/`mul_` 的 bf16 标量行为，参数更新额外乘 `adaptive_scale`。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| param | 输入 | 待更新的权重张量；kernel 原地更新该缓冲（结果写回 `param`）。 | FLOAT、BFLOAT16 | ND |
| update | 输入 | 本步更新量（如动量/梯度），形状与 `param` 一致。 | FLOAT、BFLOAT16 | ND |
| exp_update_diff | 输入 | 加速度状态 `s`（初始 0），形状与 `param` 一致；输出新状态写回该缓冲。 | Standard：FLOAT；Lite：BFLOAT16 | ND |
| param_out | 输出 | 声明为参数输出（形状/dtype 与 `param` 一致）。 | 与 `param` 一致 | ND |
| beta_accel | 属性 | 加速度动量系数 β。 | FLOAT（必选） | - |
| alpha_accel | 属性 | 加速度增益 α。 | FLOAT（必选） | - |
| adjusted_lr | 属性 | 调整后的学习率。 | FLOAT（必选） | - |
| wd_factor | 属性 | 权重衰减系数。 | FLOAT（必选） | - |
| adaptive_scale | 属性 | Lite 模式的额外缩放（Standard 传 0）。 | FLOAT（必选） | - |
| use_lite_optimizer | 属性 | 是否使用 Lite 模式（1 开启、0 关闭）。 | INT（必选） | - |

## 约束说明

- `param`、`update`、`exp_update_diff` 形状一致，按连续内存处理（支持多维）。
- dtype 组合固定为四档，由 `param` dtype 与 `use_lite_optimizer` 共同决定：

  | tilingKey | use_lite_optimizer | param/update/param_out | exp_update_diff |
  | :---: | :---: | :--- | :--- |
  | 0 | 0 | FLOAT | FLOAT |
  | 1 | 1 | FLOAT | BFLOAT16 |
  | 2 | 0 | BFLOAT16 | FLOAT |
  | 3 | 1 | BFLOAT16 | BFLOAT16 |

  即 `exp_update_diff` 为 BFLOAT16 当且仅当 `use_lite_optimizer == 1`，否则 host tiling 返回失败。
- **原地语义**：源 kernel 将更新后的参数写回 `param` 输入缓冲（`param_out` 入参未被使用）；调用方需保证
  `param` 与 `param_out` 指向同一存储。
- 当前支持 Atlas A2（ascend910b）和 Atlas A3（ascend910_93）系列产品。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_muon_acc.cpp](./examples/test_aclnn_mlp_muon_acc.cpp)

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT | [test_mlp_muon_acc.cpp](./tests/ut/op_kernel/test_mlp_muon_acc.cpp) | 通过 x86 CPU 仿真（ICPU）逐位验证 kernel 逻辑，覆盖 tilingKey 0/1/2/3、多核/单核、多 tile 与尾部非对齐场景。 |
| Infershape UT | [test_mlp_muon_acc_infershape.cpp](./tests/ut/op_host/test_mlp_muon_acc_infershape.cpp) | 验证输出 shape/dtype 推导。 |

## 编译与部署

```bash
# 在 ops-nn 仓根目录
# 仅编译算子 kernel
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_muon_acc

# 编译并运行单元测试
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_muon_acc
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_muon_acc
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpMuonAcc | 2026/10/15 | 新增 Muon 优化器加速度状态融合更新算子（Standard/Lite）。 |
