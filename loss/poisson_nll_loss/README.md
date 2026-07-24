# PoissonNllLoss

## 功能描述

PoissonNllLoss 算子计算泊松分布的负对数似然损失，常用于计数数据的回归任务。对标 PyTorch
`torch.nn.PoissonNLLLoss` 与 A2 TBE 实现。

## 算子定义

```
output = PoissonNllLoss(input_x, target, log_input=True, full=False, eps=1e-8, reduction="mean")
```

### 参数说明

- **input_x**: 预测值张量，dtype 支持 float16、float32。
- **target**: 目标值张量，dtype、shape 必须与 input_x **完全相同**（非广播算子，见「约束说明」）。
- **log_input**: bool，默认 True。True 时 `loss = exp(input_x) - target * input_x`；False 时 `loss = input_x - target * log(input_x + eps)`。
- **full**: bool，默认 False。True 时额外添加斯特林近似项。
- **eps**: float，默认 1e-8，**不能为 0**。防止 log(0) 的小常数（仅 log_input=False 时参与）。
- **reduction**: str，默认 "mean"。归约模式，可选 "none" / "mean" / "sum"。

### 输出

- **loss**: 损失值张量。
  - reduction="none" 时，shape 与 input_x 相同。
  - reduction="mean" 或 "sum" 时，输出为标量（shape (1,)）。

## 数学公式

**log_input=True：**
```
loss = exp(input_x) - target * input_x
```

**log_input=False：**
```
loss = input_x - target * log(input_x + eps)
```

**full=True 时，额外添加斯特林项：**
```
full_loss = target * log(target) - target + 0.5 * log(2π * target)   (target > 1)
full_loss = 0                                                        (target <= 1)
loss = loss + full_loss
```

**reduction：**
```
none: output = loss              (shape 同 input_x)
sum:  output = Σ loss            (标量)
mean: output = (Σ loss) / N      (标量，N = 元素总数)
```

## 支持的数据类型与平台

| 平台 | input_x | target | loss |
|------|---------|--------|------|
| Ascend950 (arch35) | float16, float32 | float16, float32 | 与 input_x 相同 |

> 说明：A2（Ascend910B）仅有 TBE 实现，**无 AscendC 算子**；本算子是 arch35 (Ascend950) 首个
> AscendC 实现，功能对齐 A2 TBE。input_x 与 target 的 dtype 必须一致（float16→float16、
> float32→float32），不支持混合 dtype。

## 约束说明

以下约束均在实现中有对应校验（正例接受 / 反例拒绝），与 A2 TBE 行为一致：

| # | 约束 | 正例（接受） | 反例（拒绝，返回 GRAPH_FAILED） | 校验位置 |
|---|------|-------------|-------------------------------|---------|
| 1 | dtype ∈ {float16, float32} 且 input_x/target/loss 同 dtype | fp16+fp16、fp32+fp32 | bf16/int；fp16+fp32 混合 | def.cpp DataType + 框架 binary 匹配 |
| 2 | **input_x 与 target shape 完全相同（非广播）** | (32,64)+(32,64) | (32,64)+(32,128)；rank 不同 | infershape shape-equal 校验 |
| 3 | **eps ≠ 0** | 1e-8、1e-7 | eps=0 | tiling（对齐 A2 `if eps==0: raise`） |
| 4 | reduction ∈ {none, sum, mean} | "none"/"sum"/"mean" | "bogus" 等非法字符串 | tiling strcmp 三分支 + else 拒绝 |
| 5 | 非空 tensor | 任意非空 shape | 空 tensor（元素数 0） | tiling `totalIdx==0` 拒绝（对齐 A2 无空 tensor 路径） |

> **非广播说明**：A2 TBE 的 compute 层虽调用 `tbe.broadcast`，但其入口有硬校验
> `if not operator.eq(shape_input, shape_target): raise "All input shape must be equal."`
> （canndev `.../tbe/impl/poisson_nll_loss.py` L134-135），**A2 实际不支持广播**（compute 层
> broadcast 因此为恒等死代码）。A5 保持同契约：要求 input_x/target 同 shape，infershape 显式
> 校验并在不等时返回 GRAPH_FAILED。

## 使用示例

```python
import torch

input_x = torch.rand(3, 5) * 4.0        # 非负预测值
target = torch.rand(3, 5) * 3.0         # 与 input_x 同 shape

# 默认参数（log_input=True, full=False, eps=1e-8, reduction="mean"）
loss = torch.nn.functional.poisson_nll_loss(input_x, target)

# 自定义参数
loss = torch.nn.functional.poisson_nll_loss(
    input_x, target,
    log_input=False,
    full=True,
    eps=1e-7,
    reduction="sum",
)
```

> 注：PyTorch 通过原生 `aten::poisson_nll_loss`（`torch.nn.functional.poisson_nll_loss` /
> `torch.nn.PoissonNLLLoss`）暴露，无 `torch_npu.npu_poisson_nll_loss` 自定义绑定。

## 实现说明

- **范式**: arch35 采用**手写 elementwise + 两阶段确定性归约**（经典 SIMD/MemBase 高层 API：
  Exp/Ln/Mul/Sub/Adds/Muls/Compare/Select），**非 DAG、非 regbase**。
- **编译期分发**: tiling key 仅 dtype × BUFFER_MODE（单/双缓冲）共 4 个模板实例；
  reduction/log_input/full/eps 为运行时 tilingData 字段。
- **Tiling 策略**: 按元素总数分核（`CeilDiv(total, coreNum)`），UB 内按 `ubFactor` 动态分 tile
  循环处理（非固定大小）；totalNum > 1024 时启用 double buffer。
- **归约**: reduction=sum/mean 用两阶段确定性归约（各核 fp32 部分和写独占 32B workspace 块 →
  SyncAll → block0 固定序求和），**无 atomic 累加，结果 bitwise 可复现**。
- **精度保证**: float16 输入内部提升到 float32 计算，输出再转回 float16；归约中间累加恒 fp32。

## 参考

- PyTorch 文档: [torch.nn.PoissonNLLLoss](https://pytorch.org/docs/stable/generated/torch.nn.PoissonNLLLoss.html)
- A2 TBE 实现: `/home/zl/canndev/ops/built-in/tbe/impl/poisson_nll_loss.py`
