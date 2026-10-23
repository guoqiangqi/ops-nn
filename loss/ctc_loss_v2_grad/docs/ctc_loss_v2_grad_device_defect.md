# CTCLossV2Grad 设备侧缺陷记录（arch35 / Ascend950）

> 本文档记录一个**早于参考补齐工作存在**的设备侧计算缺陷。参考（golden）已验证正确，
> 不会为迁就该缺陷而修改参考数学语义。

## 1. 现象

`grad` 在 **t = 0** 处，个别 `(batch, class)` 元素偏差巨大（相对误差 >100%），其余元素
（t ≥ 1 全部，以及 t = 0 的多数元素）与参考一致到 fp32 量级（≤ 3.3e-7）。

典型值（fp32，T=9,N=3,C=7，`input_lengths=(9,9,9)`，`target_lengths=(4,2,3)`，`blank=0`）：

| 位置 | 参考值 | 设备值 |
|---|---|---|
| t=0, b=1, c=4 | -0.398919 | +0.151930 |

设备值恰好等于梯度公式的**第一项** `exp(log_probs) * grad_out`，即第二项
`exp(res + nll - log_probs)` 被当作 0 —— 说明该位置的 `res`（`temp_grad`）仍为 `-inf`，
**从未被写入**。

## 2. 触发条件

失败位置恒满足：

1. `t == 0`；
2. 该 class `c` 在该 batch 的 `target_prime` 序列中**最后一次出现的 `s`**（`target_prime[s]`
   定义：`s` 为偶数 → `blank`，`s` 为奇数 → `targets[b][s>>1]`）。

即 `temp_grad[c]` 的**最后一次 log-sum-exp 累加丢失**。若某 class 在序列中出现多次，
前面的 `s` 已把 `temp_grad[c]` 写成有限值，缺陷被掩盖 → 用例"碰巧"通过。
这解释了为何既有用例大多通过：**取决于随机 targets 是否产生重复符号**，而非算子正确。

## 3. 定位证据

### 3.1 算法本身正确
按 `op_kernel/arch35/ctc_loss_v2_grad.h` 逐行复刻 `LogBetaCompute` →
`UpdateLcabCompute` → `CalGradCompute` 三段为**串行 CPU 模拟**（无并发），
结果与 `torch.ops.aten._ctc_loss_backward` 一致到 **5.7e-7**。
→ kernel 的数学推导与实现逻辑没有问题。

### 3.2 设备在读过期的 `log_beta`
将上述复刻的循环序故意改错——把 `s` 放到外层、`t` 放到内层，使
`log_beta[t+1][s+1]` / `log_beta[t+1][s+2]` 读到**尚未更新**的值（仍为 `-inf`）——
得到的结果**精确复现设备输出 0.1519296**。

对比：
| 计算方式 | t=0,b=1,c=4 结果 |
|---|---|
| 正确循环序复刻（`t` 外 `s` 内，模拟 `asc_syncthreads` 齐步） | -0.3989196 |
| 错误循环序复刻（读过期 `log_beta`） | +0.1519270 |
| **设备实测** | **+0.1519296** |
| aten 参考 | -0.3989190 |

### 3.3 参考值由独立数值裁判确认
`aten._ctc_loss_backward` 返回的是**对 pre-softmax logits** 的梯度（非对 `log_probs`）。
以 `raw --log_softmax--> log_probs --ctc_loss--> nll` 全链路对 `raw` 做
autograd / 有限差分，结果 **-0.39891901**，与 aten 的 **-0.39891905** 一致到 7 位有效数字。
→ 参考值正确，设备值错误。

### 3.4 可疑代码点
`LogBetaCompute` 的形参未加 `volatile`：

```cpp
// LogBetaCompute —— logBetaGm 无 volatile
__gm__ T* logAlphaGm, __gm__ T* gradGm, __gm__ float* logBetaGm, __gm__ float* tempGradGm,

// UpdateLcabCompute —— 同一块 buffer 声明为 volatile
__gm__ volatile float* logBetaGm, __gm__ volatile float* tempGradGm,
```

`LogBetaCompute` 的反向递推存在**跨线程读**：线程 `s` 读
`logBetaGm[(t+1)*alphaLength + s+1]` 与 `[... + s+2]`（由线程 `s+1` / `s+2` 写入），
仅依赖循环内的 `asc_syncthreads()` 同步。缺少 `volatile` 时编译器可将该全局内存读
提升/缓存到寄存器，跨越屏障后仍用旧值，与 3.2 观测一致。

> 以上为基于源码与黑盒行为的推断。精确根因需设备侧用 workspace dump
> （`logBetaGm` / `tempGradGm` 实际内容）确认，本次未改动 kernel 代码。

## 4. 缺陷早于本次改动（关键）

使用**仓库完全未修改的** `tests/assets/golden.py` 与 `tests/assets/input.py`
（即本次提交前的版本），仅把既有 CSV 用例的 `testcase_name` 改为
`CTCLossV2Grad_probe_0`（`input.py` 的随机 seed = `md5(testcase_name)`，改名即换数据），
形状/dtype/属性全部不变：

```
testcase_name = CTCLossV2Grad_probe_0
shapes/dtypes/attrs 同 CTCLossV2Grad_test_base_fp32_case1
→ 设备 DYN_GOLD: FAIL
→ 超差元素 RealIndex 9 = (t=0, b=1, c=2)
```

该失败点与第 2 节触发条件的预测**完全吻合**（b=1 的 `target_prime = [0,2,0,3,0]`，
`c=2` 仅在 `s=1` 出现一次）。

→ **缺陷与本次参考补齐无关**；既有 5 个用例通过属随机数据未命中触发条件。

## 5. 受影响用例

`tests/st/arch35/ttk_aclnn_ctc_loss_backward_st.csv` 中 3 例命中触发条件、当前 FAIL：

| 用例 | 失败位置 | 该 batch 的 target_prime |
|---|---|---|
| `aclnnCtcLossBackward_base_fp32_case1` | t=0, b=1, c=4 | `[0,4,0,2,0]`，c=4 仅在 s=1 |
| `aclnnCtcLossBackward_targets_1d_case4` | t=0, b=2, c=3 | `[0,3,0,7,0,1,0]`，c=3 仅在 s=1 |
| `aclnnCtcLossBackward_int64_targets_case6` | t=0, b=1, c=1 | `[1,2,1,0,1]`，c=1(=blank) 最后一次在 s=4 |

这 3 例的输入**完全合法**（`log_probs` 为 `log_softmax` 输出；`targets ∈ [0,C)`；
`max(input_lengths) ≤ T`；`target_lengths ≤ S`；`nll`/`log_alpha` 来自同一次合法前向；
通过 aclnn L2 全部参数校验）。按"不放宽容差、不删除合法用例、不让参考复制设备错误"的
要求，这 3 例**保持启用**，以如实暴露缺陷。

## 6. 复现方式

```bash
# 在 ops-test-kit 目录下
python3 -m ttk aclnn \
  -i <ops-nn>/loss/ctc_loss_v2_grad/tests/st/arch35/ttk_aclnn_ctc_loss_backward_st.csv \
  -t aclnnCtcLossBackward_base_fp32_case1 \
  --plugin <ops-nn>/loss/ctc_loss_v2_grad/tests/assets/ --single-log
```

## 7. 另一个已修复项：`log_alpha` 无效列未初始化

`torch.ops.aten._ctc_loss` 只写入每个 batch 自己的有效列 `[0, 2*target_lengths[b]+1)`，
其余列**保持未初始化内存**（实测出现 `7.9e+34` 量级脏值）。aten 反向不读这些位置，
但 NPU kernel 按声明整宽 `2*S+1`（`S = max(target_lengths)`）读取 → 会消费脏值。

已在 `tests/assets/golden.py`（`_sanitize_log_alpha`）与 `tests/assets/input.py` 中，
按**数学定义**把无效列清为 `-inf`（不可达状态概率为 0，取对数即 `-inf`）。
这是修正输入合法性，不是放宽比对。既有 `input.py` 同样存在此隐患，只是脏值碰巧
极小（`2.3e-38`）而未暴露。
