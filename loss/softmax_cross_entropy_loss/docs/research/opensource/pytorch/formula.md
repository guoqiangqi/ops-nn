# cross_entropy_loss 算子公式（PyTorch）

## 概述

cross_entropy_loss 是分类任务的损失算子（损失函数类）：logits 经数值稳定的 log_softmax 变换为对数概率后，按目标类别做加权负对数似然（nll_loss），并按 reduction 归约。组合结构 `cross_entropy_loss = nll_loss ∘ log_softmax`（LossNLL.cpp:658-664），与 CANN SoftmaxCrossEntropyLoss、ONNX SoftmaxCrossEntropyLoss 同族。公式从子算子 CUDA kernel（softmax_warp_forward、cunn_SoftMaxForward、nll_loss_forward 系列）直接提取，CPU kernel 同构。

---

## 输入输出规格

| 张量/属性 | 形状 | 数据类型 | 含义 |
| :--- | :--- | :--- | :--- |
| input（self）$x$ | $(C)$ / $(N,C)$ / $(N,C,d_1,\dots,d_K)$ | float32/float64（fp16/bf16 限 CUDA 路径） | 未缩放 logits，类别维 dim=1（1-D 输入 dim=0） |
| target $y$ | $(N)$ / $(N,d_1,\dots,d_K)$（索引）或同 $x$（概率） | int64 / float | 类别索引 $[0,C)$ 或类别概率分布 |
| weight $w$（可选） | $(C,)$ | 同 $x$ | 逐类缩放权重 |
| reduction | — | none/mean/sum | 归约方式，默认 mean（native_functions.yaml:9445） |
| ignore_index | — | SymInt，默认 $-100$ | 命中即置 0 且不计入归一化分母 |
| label_smoothing $\varepsilon$ | — | float $\in[0,1]$，默认 $0$ | 标签平滑系数 |
| loss $\ell$ | 逐样本形状或标量 | 同 $x$ | 交叉熵损失 |

---

## 数学公式

### 核心计算公式

设 $x_{ij}$ 为第 $i$ 个样本第 $j$ 类的 logit，$C$ 为类别数，$y_i$ 为目标索引。

**第 1 步：log_softmax 子算子**（softmax_warp_forward，PersistentSoftmax.cuh:151-207；cunn_SoftMaxForward + LogSoftMaxForwardEpilogue，SoftMax.cu:776-787、44-46）

$$
m_i = \max_{j} x_{ij}
$$

$$
s_i = \sum_{j=1}^{C} \exp\left(x_{ij} - m_i\right)
$$

$$
\text{logp}_{ij} = x_{ij} - m_i - \log\left(s_i\right)
$$

**第 2 步：nll_loss 子算子**（nll_loss_forward_no_reduce_cuda_kernel，Loss.cu:173-183）

逐样本损失（reduction=none）：

$$
\ell_i = \begin{cases} 0, & y_i = \text{ignore\_index} \\[4pt] -\, w_{y_i} \cdot \text{logp}_{i,\,y_i}, & \text{否则} \end{cases}
\qquad \left( w_j \equiv 1 \text{ 当 weight 未定义，Loss.cu:181} \right)
$$

展开第 1 步即与 TF 稀疏版同构：

$$
\ell_i = w_{y_i} \cdot \left( m_i + \log\left(\textstyle\sum_{j=1}^{C} e^{x_{ij} - m_i}\right) - x_{i, y_i} \right)
$$

**第 3 步：归约**（nll_loss_forward_reduce_cuda_kernel_2d，Loss.cu:239-269）

$$
\ell^{\text{none}} = [\ell_1, \dots, \ell_N], \qquad
\ell^{\text{sum}} = \sum_{i=1}^{N} \ell_i, \qquad
\ell^{\text{mean}} = \frac{\sum_{i=1}^{N} \ell_i}{\text{total\_weight}}
$$

其中归一化分母（无 weight 时为非忽略样本数，LossNLL.cpp:288-289；有 weight 时为权重和，Loss.cu:248）：

$$
\text{total\_weight} = \sum_{i\,:\,y_i \neq \text{ignore\_index}} w_{y_i}
\qquad \left( \text{无 weight}: \; \#\{i : y_i \neq \text{ignore\_index}\} \right)
$$

### 概率目标分支（soft target，LossNLL.cpp:498-564）

当 $\text{target}$ 与 $x$ 同形且为浮点时（LossNLL.cpp:640-649）：

$$
\tilde{l}_{ij} = l_{ij} (1-\varepsilon) + \frac{\varepsilon}{C}
\quad (\varepsilon>0 \text{ 时，LossNLL.cpp:519})
$$

$$
\ell_i = -\sum_{j=1}^{C} \tilde{l}_{ij} \cdot \text{logp}_{ij}
\qquad (\text{weight 存在时乘 } w_j \text{ 并相应归一，LossNLL.cpp:534-544})
$$

mean 归约按批归一：$\ell^{\text{mean}} = \sum_i \ell_i / N$（LossNLL.cpp:554）。

### 标签平滑分支（索引目标 + $\varepsilon>0$，LossNLL.cpp:566-630）

$$
\ell = (1-\varepsilon) \cdot \ell^{\text{nll}} + \frac{\varepsilon}{C} \cdot \ell^{\text{smooth}}
$$

其中平滑项为逐行负对数概率和（带 ignore 掩码，LossNLL.cpp:587-593）：

$$
\ell^{\text{smooth}}_i = \begin{cases} 0, & y_i = \text{ignore\_index} \\[4pt] -\sum_{j=1}^{C} \text{logp}_{ij}, & \text{否则} \end{cases}
$$

mean 归约：无 weight 除以非忽略样本数（LossNLL.cpp:616-617）；有 weight 除以非忽略样本的目标权重和（LossNLL.cpp:611-613）。

### 符号定义

| 符号 | 含义 | 取值范围/约束 |
| :--- | :--- | :--- |
| $N$ | batch（或展平后样本数） | $\geq 0$；mean 归约空 batch → NaN |
| $C$ | 类别数 | $\geq 1$；CUDA warp 路径要求 $C \leq 2048$ |
| $x_{ij}$ / $m_i$ / $s_i$ | logits / 行最大值 / 行指数和 | $s_i \in [1, C]$ |
| $\text{logp}_{ij}$ | log_softmax 输出 | $\leq 0$ |
| $y_i$ | 目标索引 | $[0, C)$ 或 ignore_index；越界即报错/断言 |
| $w_j$ | 逐类权重 | 未定义时恒 1 |
| $\varepsilon$ | 标签平滑系数 | $[0, 1]$（LossNLL.cpp:651） |
| $\ell_i$ / $\ell$ | 逐样本损失 / 归约损失 | — |

### 常量系数

| 符号 | 值 | 说明 | 源码来源 |
| :--- | :--- | :--- | :--- |
| ignore_index 默认值 | $-100$ | 哨兵值，取 batch 外负数保证不与合法类冲突 | `aten/src/ATen/native/native_functions.yaml:9445` |
| label_smoothing 默认值 | $0.0$ | 关闭平滑 | `aten/src/ATen/native/native_functions.yaml:9445` |
| 默认权重 $w_j$ | $1$ | weight 未定义时的隐式值 | `aten/src/ATen/native/cuda/Loss.cu:181` |
| warp 路径阈值 | $C \leq 2048$ 且行字节 $\leq 8192$ | kernel 档位选择（非数学常量） | `aten/src/ATen/native/cuda/SoftMax.cu:1125` |
| warp 分批上限 | $2^{30}$ 样本/chunk | launch 分批 | `aten/src/ATen/native/cuda/SoftMax.cu:1127` |
| nll 线程数 | $\mathrm{clamp}(2^{\mathrm{round}(\log_2(N/16))}, 32, 1024)$ | launch 启发式 | `aten/src/ATen/native/cuda/Loss.cu:147-149` |
| 级联求和级数 | 8 | CPU 归约误差控制 | `aten/src/ATen/native/LossNLL.cpp:240` |

### 数值稳定性处理

1. **减最大值防 exp 溢出**（PersistentSoftmax.cuh:151-165；SoftMax.cu:776-783）：$x - m \leq 0$，exp 上界为 1；$s_i \geq 1$（至少一项 $e^0=1$）保证 log 有限。
2. **logsum 预计算**（SoftMax.cu:41-42）：`log(sum)` 在 epilogue 构造时算一次，逐元素输出只做两次减法。
3. **累加精度提升**：CUDA 以 `acc_type<scalar_t, true>`（half/bfloat16 → float）累加 $s_i$、$\sum \ell_i$、total_weight（SoftMax.cu:1121、Loss.cu:236-237、389）。
4. **CPU 减法顺序**（LogSoftmaxKernelImpl.h:93-104 注释）：输出按 `x - max - logsum` 顺序计算，先减大数再减小数，避免大数吃小数（pytorch issue #11752）。
5. **越界槽位填 $-\infty$**（PersistentSoftmax.cuh:116）：warp kernel 中 $C$ 非整循环时的 padding，不参与 max/exp。
6. **全忽略防护**：mean 分母为 0 时按 IEEE 除法产出 NaN（Loss.cu:265 除以 acc_weight[0]）；1-D kernel 显式判 weight==0 → NaN（Loss.cu:206-208）。

### 源码位置关联

| 公式步骤 | 源码位置 | 关键代码 |
| :--- | :--- | :--- |
| 组合分解 | `aten/src/ATen/native/LossNLL.cpp:658-664` | `at::nll_loss_nd_symint(at::log_softmax(self, class_dim, self.scalar_type()), target, weight, reduction, ignore_index)` |
| 行最大值 $m_i$（warp） | `aten/src/ATen/native/cuda/PersistentSoftmax.cuh:122-151` | `max_value[i] = max(...) ; warp_reduce<..., Max>(max_value)` |
| 行和 $s_i$（warp） | `aten/src/ATen/native/cuda/PersistentSoftmax.cuh:153-194` | `sum[i] += std::exp(elements[i][it] - max_value[i]); warp_reduce<..., Add>(sum)` |
| logp 写出（warp） | `aten/src/ATen/native/cuda/PersistentSoftmax.cuh:201-207` | `sum[i] = std::log(sum[i]); dst[...] = elements[i][it] - max_value[i] - sum[i]` |
| 行最大值/行和（block） | `aten/src/ATen/native/cuda/SoftMax.cu:776-785` | `ilpReduce<MaxFloat,...>` → `blockReduceWarp<Max,...>`；`ilpReduce<SumExpFloat,...>` → `blockReduceWarpInverse<Add,...>` |
| logp 写出（block） | `aten/src/ATen/native/cuda/SoftMax.cu:44-46` | `return static_cast<OutT>(input - max_input - logsum);`（logsum=std::log(sum)，:42） |
| CPU logp 写出 | `aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h:98-104` | `vec::map([tmp_sum, max_input](Vec x){ return x - Vec(max_input) - Vec(tmp_sum); }, ...)` |
| 逐样本 nll（no_reduce） | `aten/src/ATen/native/cuda/Loss.cu:173-183` | `if (cur_target == ignore_index) { output[index] = 0; continue; } ... output[index] = -cur_weight * input[index][cur_target];` |
| CPU 逐样本 nll | `aten/src/ATen/native/LossNLL.cpp:191-210` | `output_acc[i] = -input_acc[i][cur_target] * cur_weight;` |
| sum/mean 归约（CUDA） | `aten/src/ATen/native/cuda/Loss.cu:262-269` | `if (size_average) { *output = sh_inputs[0] / acc_weight[0]; } else { *output = sh_inputs[0]; }` |
| total_weight（CPU） | `aten/src/ATen/native/LossNLL.cpp:288-292` | `total_weight_val = batch_size - num_ignored` 或权重部分和累计 |
| 概率目标 | `aten/src/ATen/native/LossNLL.cpp:549-562` | `-(input * target).sum(class_dim)` 及 mean/sum 分支 |
| 标签平滑合成 | `aten/src/ATen/native/LossNLL.cpp:629` | `return (1 - label_smoothing) * nllloss + ret * (label_smoothing / n_classes);` |

### 多 dtype 分支

kernel 数学公式统一，dtype 差异在累加精度与分发范围：

| dtype | 累加类型 | 说明 |
| :--- | :--- | :--- |
| float32 | float（同型） | 基准路径 |
| float64 | double | CUDA 2D nll 归约 accscalar_t=double（Loss.cu:389） |
| float16 | float（`acc_type<Half, true>`） | exp/sum/loss 累加全在 float；CPU log_softmax 同样以 float 中间量（LogSoftmaxKernelImpl.h:24-29 经 vec_scalar_t/half→float 转换） |
| bfloat16 | float | 同上 |

**分支形态**（非 dtype）：
- 索引目标：$\ell_i = -w_{y_i}\,\text{logp}_{i,y_i}$（主公式）
- 概率目标：$\ell_i = -\sum_j l_{ij}\,\text{logp}_{ij}$（标签取 one-hot 时两者一致）
- 标签平滑：$(1-\varepsilon)\,\ell^{\text{nll}} + \frac{\varepsilon}{C}\,\ell^{\text{smooth}}$
