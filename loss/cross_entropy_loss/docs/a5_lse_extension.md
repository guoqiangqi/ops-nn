# A5：在原 CrossEntropyLoss 接口中选择 loss / LSE 模式

本扩展仍注册 `CrossEntropyLoss` 与 `CrossEntropyLossGrad`，不注册 V2 算子，不使用框架侧直接 kernel launch。
新增模式仅适用于 Ascend950（A5）。A2/A3、Ascend350/960DT 不启用本扩展。

## 接口与兼容性

A5 生成的 `aclnnCrossEntropyLossGetWorkspaceSize` 在 `returnZloss` 后、输出参数前追加：

```cpp
bool returnLogProb; // 默认模式传 true
bool returnLse;     // 默认模式传 false
```

A5 生成的 `aclnnCrossEntropyLossGradGetWorkspaceSize` 在 `lseSquareScaleForZloss` 后、输出参数前追加：

```cpp
bool inputIsLogProb; // 默认模式传 true；false 表示 logProb 槽传入原始 logits
```

这改变 A5 ACLNN C ABI；属性具有默认值不代表旧二进制调用可以省略 C 参数。
必须配套修改 op-plugin 的 schema、输出分配、ACLNN 调用和 autograd 绑定并重新构建 torch_npu。
旧 torch_npu 二进制不能直接调用扩展后的 A5 ACLNN 动态库。
两阶段接口的第二段执行函数名称和签名不变。

A5 编译通过独立的 `*_a5_def.cpp` 选择扩展注册；其他目标仍编译原定义。
Host、graph proto 与 device 选择均按准确的 `ascend950` 判断，不按共享 arch35 架构判断。
A5 新模式的 runtime tiling 再检查准确 SoC。

## 前向模式

| return_log_prob | return_lse | loss | log_prob | zloss | lse_for_zloss |
| --- | --- | --- | --- | --- | --- |
| true | false | 原 dtype / 原 reduction | 原 `[N,C]` | 原预留行为 | 原预留行为 |
| false | true | FP32 `[N]` | input dtype `[0]` | input dtype `[0]` | FP32 `[N]` |
| true | true | FP32 `[N]` | input dtype `[N,C]` | input dtype `[0]` | FP32 `[N]` |
| false | false | FP32 `[N]` | input dtype `[0]` | input dtype `[0]` | FP32 `[0]` |

输入为连续 ND `[N,C]`，FP16/BF16/FP32；标签为 `[N]`，INT32/INT64。
非默认模式目前只支持 `reduction="none"`、无类别 weight、label_smoothing=0、z-loss 关闭。
不满足时明确拒绝，不静默忽略参数。原模式保留原支持范围。
原实现中的 zloss/LSE 预留输出不因本扩展被宣称为已实现的 z-loss 功能。

LSE 模式复用原 BigC 的 FP32 最大值、指数和二分求和。
逐行计算 LSE，再读取正确类别的 logit，写 FP32 loss。
关闭 log_prob 时不执行第三次全词表扫描与完整 log_prob 写出。
开启 log_prob 时最终将它转换回输入 dtype。
忽略标签行 loss 为零，LSE 仍是该行真实 LSE；越界且不等于 ignore_index 的标签输出 NaN。

## 反向模式

`input_is_log_prob=true` 保留原反向：读取 log_prob，上游与原输入保持原 dtype 约束。

`input_is_log_prob=false`：

| 输入或输出 | 形状与 dtype |
| --- | --- |
| grad_loss | FP32 `[N]` |
| log_prob 参数槽 | 实际传 logits，FP16/BF16/FP32 `[N,C]` |
| target | INT32/INT64 `[N]` |
| lse_for_zloss 参数槽 | 前向的 FP32 LSE `[N]`，必传 |
| weight / grad_zloss | 不传 |
| x_grad | 与 logits 同形状、同 dtype |

读取调用方提供的 LSE，不在算子中重算 LSE 或 LM head GEMM。
FP32 计算 `exp(logit - LSE)`，正确类别减一，再乘 FP32 上游，最后舍入为输出 dtype。
忽略标签行直接写零，避免上游 NaN 污染；越界的非忽略行写 NaN。
使用下一词表 tile 预取与固定长度向量循环，避免完整 FP32 probability 临时矩阵。
直接 ACLNN 调用允许 x_grad 与 logits 完全同址；调用方必须确保形状、连续性及读写顺序正确，禁止部分重叠。

## PyTorch 用法

以下用法要求安装配套更新后的 torch_npu，而非只替换 CANN 包：

```python
# 在外层自定义 autograd 的 forward 中，或 torch.no_grad() 环境中调用。
loss, log_prob, zloss, lse = torch_npu.npu_cross_entropy_loss(
    logits, target,
    reduction="none",
    return_log_prob=False,
    return_lse=True,
)

dlogits = torch_npu.npu_cross_entropy_loss_backward(
    grad_loss, logits, target,
    lse_for_zloss=lse,
    reduction="none",
    input_is_log_prob=False,
)
```

算子本身不持有任何 Python Tensor，也不负责保存或重算 logits。LSE 输出由外层框架保存。


```text
前向：hidden_states + weight → GEMM → 临时 logits → CE → loss + LSE
                                      ↓ 用完后可复用缓冲
反向：hidden_states + weight → GEMM → 重算 logits
                                      ↓ CEGrad 读取前向 LSE、标签、grad_loss
                                    dlogits → 后续 GEMM 计算 dHidden / dWeight
```

新模式不会为了自动求导而跨前后向保存整块 logits。
通用 `torch_npu.npu_cross_entropy_loss(logits, target)` 只知道 logits，无法自己重算生成 logits 的 GEMM；
因此配套 op-plugin 对需要自动求导的新模式明确报错，要求在 `torch.no_grad()` 或外层自定义 autograd 的 forward 中调用。
普通旧模式的 `loss.backward()` 保留原绑定，只保存原 log_prob，不额外保存 logits。
通用 GEMM+CE 重计算自动求导不属于本次交付，不把“保存 logits 替代 log_prob”宣称为“只保存 LSE”。

例如 `[512,155648]` 的 BF16 logits/log_prob 各为 152 MiB，FP32 LSE 为 2 KiB。
只省掉 log_prob 输出不意味着前向不需要临时 logits；最终峰值还取决于框架缓冲的生命周期与重算策略。

## 构建与测试

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --pkg --soc=ascend950 \
  --ops=cross_entropy_loss,cross_entropy_loss_grad \
  --vendor_name=ce_lse_a5 -j4
```

先使用独立 vendor / Python 构建目录验证，勿在旧 torch_npu 仍运行时替换其依赖的 CE 动态库。
ST：`pytest loss/cross_entropy_loss/tests/st/test_cross_entropy_loss_lse_a5.py -x`。
未更新 torch_npu 时该测试会 skip；不能把 skip 当作通过。
隔离诊断可通过 `CE_TEST_ADAPTER` 指定使用相同参数的测试桥；这只验证 CANN 接口和计算，不代替完整 torch_npu 构建验收。

本文件说明功能契约；精度、性能和平台验证范围以实际测试记录为准。
扩展 C ABI 的社区接口方案仍需依照 CONTRIBUTING.md 通过 Issue / SIG 评审。
