# PoissonNllLoss

## 产品支持情况

|产品|是否支持|
|:---|:---:|
|<term>Ascend 950PR/Ascend 950DT</term>|√|
|<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>|√|
|<term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>|√|
|<term>Atlas 200I/500 A2 推理产品</term>|×|
|<term>Atlas 推理系列产品</term>|×|
|<term>Atlas 训练系列产品</term>|√|

> 说明：Ascend 950PR/950DT 为本仓 arch35 AscendC 实现；Atlas A2/A3、Atlas 训练系列产品由 A2 TBE 实现支持（canndev `tbe/impl/poisson_nll_loss.py`）。只要该产品在任一形式（TBE/AscendC）下支持即标记为支持。

## 功能说明

- 算子功能：计算泊松分布的负对数似然损失（Poisson negative log likelihood loss），常用于计数数据回归。对标 PyTorch `torch.nn.PoissonNLLLoss` / `torch.nn.functional.poisson_nll_loss` 与 A2 TBE 实现。逐元素计算损失后按 `reduction` 归约。

- 计算公式：

  当 `log_input=True` 时：

  $$loss = e^{input\_x} - target \times input\_x$$

  当 `log_input=False` 时：

  $$loss = input\_x - target \times \ln(input\_x + eps)$$

  当 `full=True` 时，对 `target > 1` 的元素额外添加斯特林近似项（`target ≤ 1` 时该项为 0）：

  $$loss = loss + \left(target \times \ln(target) - target + 0.5 \times \ln(2\pi \times target)\right)$$

  `reduction` 归约：`none` 输出逐元素损失（shape 同 `input_x`）；`sum` 输出所有元素之和（标量）；`mean` 输出所有元素均值（标量，除以元素总数 N）。

## 参数说明

<table><thead>
    <tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>数据类型</th><th>数据格式</th></tr>
</thead><tbody>
    <tr><td>input_x</td><td>输入</td><td>预测值张量，公式中的 input_x。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>target</td><td>输入</td><td>目标值张量，公式中的 target。dtype、shape 必须与 input_x 完全相同（非广播，见约束说明）。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
    <tr><td>log_input</td><td>属性</td><td>bool，默认 true。控制是否对输入取指数（见计算公式）。</td><td>BOOL</td><td>-</td></tr>
    <tr><td>full</td><td>属性</td><td>bool，默认 false。为 true 时添加斯特林近似项。</td><td>BOOL</td><td>-</td></tr>
    <tr><td>eps</td><td>属性</td><td>float，默认 1e-8，不能为 0。log_input=false 时防止 ln(0) 的小常数。</td><td>FLOAT</td><td>-</td></tr>
    <tr><td>reduction</td><td>属性</td><td>string，默认 "mean"。归约模式，可选 "none"/"mean"/"sum"。</td><td>STRING</td><td>-</td></tr>
    <tr><td>loss</td><td>输出</td><td>损失值，公式中的 loss。reduction=none 时 shape 同 input_x；mean/sum 时为标量。</td><td>FLOAT16、FLOAT</td><td>ND</td></tr>
</tbody></table>

## 约束说明

以下约束均在实现中有对应校验（正例接受 / 反例拒绝返回 GRAPH_FAILED），与 A2 TBE 行为一致：

| # | 约束 | 正例（接受） | 反例（拒绝） | 校验位置 |
|---|------|-------------|-------------|---------|
| 1 | dtype ∈ {float16, float32} 且 input_x/target/loss 同 dtype | fp16+fp16、fp32+fp32 | bf16/int；fp16+fp32 混合 | def.cpp DataType + 框架 binary 匹配 |
| 2 | input_x 与 target shape 完全相同（非广播） | (32,64)+(32,64) | (32,64)+(32,128)；rank 不同 | infershape shape-equal 校验 |
| 3 | eps ≠ 0 | 1e-8、1e-7 | eps=0 | tiling（对齐 A2 `if eps==0: raise`） |
| 4 | reduction ∈ {none, sum, mean} | "none"/"sum"/"mean" | 非法字符串 | tiling strcmp 三分支 else 拒绝 |
| 5 | 非空 tensor | 任意非空 shape | 空 tensor（元素数 0） | tiling `totalIdx==0` 拒绝 |

> 非广播说明：A2 TBE 的 compute 层虽调用 `tbe.broadcast`，但入口有硬校验 `if not operator.eq(shape_input, shape_target): raise`（canndev `tbe/impl/poisson_nll_loss.py`），A2 实际不支持广播（broadcast 为恒等死代码）。A5 保持同契约：infershape 显式逐维校验，不等时返回 GRAPH_FAILED。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn 调用 | [aclnnPoissonNllLoss](./docs/aclnnPoissonNllLoss.md) | 通过 aclnn 接口方式调用 PoissonNllLoss 算子。 |
| 图模式调用 | [test_geir_poisson_nll_loss](./examples/arch35/test_geir_poisson_nll_loss.cpp) | 通过算子 IR 构图方式调用 PoissonNllLoss 算子。 |
