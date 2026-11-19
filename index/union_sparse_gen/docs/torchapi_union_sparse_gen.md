# union_sparse_gen

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/index/union_sparse_gen)。

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：将同一请求内每组最多8个查询显式选择的KV（Key/Value，键和值）块合并，返回升序去重块索引、实际并集块数和逐KV位置的查询位掩码，用于稀疏注意力元数据预处理。

- 计算公式：

设每组查询数为$W$、KV块大小为$Y$。各请求按有效查询长度连续分组，每组最多$W$个查询，不跨请求合并。

以下公式描述单个稀疏头的一组查询。设组内有$n$个有效查询，第$i$个查询选中的有效KV块集合为$S_i$。构造$S_i$时，按逐行块数读取输入前缀，长度限制在[0,K]内，$K$为每行块索引容量；负编号和完全超出有效KV范围的块编号不参与计算。块编号相对于该请求的KV起点。

升序去重并集$D$及实际并集块数$C$为：

$$
D=\operatorname{sort}\left(\bigcup_{i=0}^{n-1}S_i\right),\qquad C=|D|.
$$

设$d_r=D[r]$，块内偏移$t$对应的KV位置为$p=Yd_r+t$，其中$0\le r<C$、$0\le t<Y$。请求$b$的有效查询长度和有效KV长度分别为$Q_b$、$V_b$；$q_i$是组内查询$i$在该请求内从0开始的位置。掩码类型$m$决定可见KV位置的右边界$E_i$，该边界本身不包含在可见范围内：

| 掩码类型$m$ | 可见边界$E_i$ |
|---|---|
| 0：非因果 | $E_i=V_b$ |
| 1：右下对齐因果 | $E_i=V_b-Q_b+q_i+1$ |

按并集块顺序展开的查询位掩码$M$为：

$$
M[rY+t]=\sum_{i=0}^{n-1}2^i\,\mathbf{1}[d_r\in S_i]\,\mathbf{1}[p<E_i].
$$

$\mathbf{1}[\cdot]$表示条件成立取1，否则取0。因此，$M$的第$i$位表示查询$i$是否选择且可见该KV位置。非因果模式同样保留查询选择关系和有效KV边界；因果边界不大于0时，对应查询位均为0。两种模式不改变块并集和块数，合法选中块即使掩码全为0也保留。

输入shape分别为[H,T,K]和[H,T]，其中$H$为稀疏头数，$T$为查询存储行数，$B$为请求数。输出shape依次为[H,G,U]、[H,G]和[H,G,UY]，组数$G$、最大逻辑块数$L_{\max}$和每组输出容量$U$为：

$$
\begin{aligned}
G&=\sum_{b=0}^{B-1}\left\lceil\frac{Q_b}{W}\right\rceil,\\
L_{\max}&=\max\left(1,\left\lceil\frac{V_0}{Y}\right\rceil,\ldots,\left\lceil\frac{V_{B-1}}{Y}\right\rceil\right),\\
U&=\min(WK,L_{\max}).
\end{aligned}
$$

无请求时$G=0$、$L_{\max}=1$。每组只在前$C$个位置写入$D$，其余块索引填-1；未使用和越界KV位置的掩码填0。有效长度优先取实际长度Tensor，否则取对应前缀和差分；长度输入的组合要求见约束说明。

## 函数原型

```python
cann_ops_nn.union_sparse_gen(
    sparse_block_idx,
    sparse_block_count,
    cu_sqlen_q=None,
    cu_sqlen_kv=None,
    seq_used_q=None,
    seq_used_kv=None,
    *,
    block_shape=(1, 128),
    union_size=8,
    mask_type=0,
    max_q_seqlen=-1,
    max_kv_seqlen=-1,
    layout_sparse_pattern=4,
    is_input_idx_sorted=True,
    residual_block_mode=0,
) -> Tuple[Tensor, Tensor, Tensor]
```

完整构建包的模块名为`cann_ops_nn`；选择性构建包的模块名为`cann_ops_nn_custom`，接口参数一致。`*`之后的属性须以关键字传入。四个长度Tensor可选，但需满足[约束说明](#约束说明)中的组合要求。

稀疏输入和输出位于NPU（Neural Processing Unit，神经网络处理器），长度元数据位于CPU（Central Processing Unit，中央处理器）。

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|---|---|---|---|---|---|
| sparse_block_idx | Tensor | 必选 | 设备上的块索引，用于构造选中块集合$S_i$，shape为[H,T,K]。 | int32 | 3 |
| sparse_block_count | Tensor | 必选 | 与块索引位于同一设备，指定构造$S_i$时读取的有效前缀长度，shape为[H,T]。 | int32 | 2 |
| cu_sqlen_q | Tensor | 可选 | CPU上的查询前缀和，shape为[B+1]，用于查询存储定位；默认None，省略时按等宽槽位定位。 | int32、int64 | 1 |
| cu_sqlen_kv | Tensor | 可选 | CPU上的KV前缀和，shape为[B+1]；默认None，省略时必须提供seq_used_kv。 | int32、int64 | 1 |
| seq_used_q | Tensor | 可选 | CPU上的实际查询长度$Q_b$，shape为[B]；默认None，存在时优先于查询前缀和差分。 | int32、int64 | 1 |
| seq_used_kv | Tensor | 可选 | CPU上的实际KV长度$V_b$，shape为[B]；默认None，存在时优先于KV前缀和差分。 | int32、int64 | 1 |
| block_shape | Tuple[int,int] | 可选 | 查询/KV块大小，默认(1,128)且仅支持该取值；第二个元素对应$Y$。 | - | - |
| union_size | int | 可选 | 对应$W$，默认8且仅支持8。 | - | - |
| mask_type | int | 可选 | 对应$m$，默认0；支持0（非因果）和1（右下对齐因果）。 | - | - |
| max_q_seqlen | int | 可选 | 默认-1，取值不小于-1；正值约束$Q_b$，无查询前缀和时还指定等宽槽位的宽度。 | - | - |
| max_kv_seqlen | int | 可选 | 默认-1，取值不小于-1；兼容属性，不替代或限制$V_b$。 | - | - |
| layout_sparse_pattern | int | 可选 | 默认4且仅支持4，表示输入稀疏模式采用[H,T,K]布局。 | - | - |
| is_input_idx_sorted | bool | 可选 | 有效前缀排序承诺，默认True且仅支持True。 | - | - |
| residual_block_mode | int | 可选 | 默认0且仅支持0；从显式列表构造$S_i$，不自动补尾块。 | - | - |

## 返回值说明

按下表顺序返回三个设备上的Tensor：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|---|---|---|---|---|---|
| union_sparse_idx | Tensor | 必选 | 对应$D$，shape为[H,G,U]；升序去重块索引，未使用位置填-1。 | int32 | 3 |
| union_sparse_count | Tensor | 必选 | 对应$C$，shape为[H,G]；保存各组实际并集块数。 | int32 | 2 |
| exact_mask | Tensor | 必选 | 对应$M$，shape为[H,G,UY]；第$i$位对应组内查询$i$，未使用和越界KV位置为0。 | int32 | 3 |

## 约束说明

- 支持单算子模式调用。块索引和块数位于同一NPU，均为int32；H>0、K>0，shape分别为[H,T,K]和[H,T]。
- 仅支持block_shape=(1,128)、union_size=8、mask_type为0或1、layout_sparse_pattern=4、is_input_idx_sorted=True、residual_block_mode=0。有效输入前缀必须非降序，允许重复；非法块编号忽略。
- 长度Tensor必须位于CPU，采用int32或int64。前缀和元素须在非负INT64范围内，seq_used_q和seq_used_kv元素须在非负INT32范围内；公共入口校验后把前缀和转为NPU上的int64，把实际长度转为NPU上的int32。
- Q/KV分别根据是否提供前缀和选择存储方式。有查询前缀和时，必须从0开始、非降序、末项等于T；无查询前缀和时，seq_used_q和正数max_q_seqlen必传，T=B×max_q_seqlen，且max_q_seqlen不大于INT32_MAX。
- 实际长度优先于对应前缀和差分；同时提供时，实际长度不得超过对应差分容量。无KV前缀和时，seq_used_kv必传，实际KV长度不受查询槽宽限制。
- 两个max属性均不小于-1；正数max_q_seqlen限制实际查询长度。max_kv_seqlen不替代或限制实际KV长度，不要求有效KV长度大于或等于有效查询长度。
- 公共入口根据CPU长度自动计算$G$、$L_{\max}$和$U$，并分配输出。$L_{\max}$不大于INT32_MAX；输入和输出元素个数及字节数不能超出INT64范围。
- 首次调用可能即时编译C++桥接，需要可用的C++编译器和ninja。安装算子包及PyTorch扩展后使用；缺少ninja时可在当前环境执行`python -m pip install ninja`。
- 低层`torch.ops.cann_ops_nn.union_sparse_gen_launch`不属于本页公共接口原型：其长度Tensor均须位于同一NPU，前缀和必须为int64、实际长度必须为int32，且必须显式提供准确的G和Lmax。低层几何默认值-1仅用于检测遗漏，不请求自动推导。

## 确定性计算

默认支持确定性计算。

## 调用示例

```python
import torch
import torch_npu

try:
    from cann_ops_nn import union_sparse_gen
except ImportError:
    from cann_ops_nn_custom import union_sparse_gen

# 稀疏输入在NPU，长度元数据在CPU。
idx = torch.tensor([[[0], [0]]], dtype=torch.int32, device="npu:0")
count = torch.ones((1, 2), dtype=torch.int32, device="npu:0")
cu_q = torch.tensor([0, 2], dtype=torch.int64)
cu_kv = torch.tensor([0, 128], dtype=torch.int64)

# 右下对齐因果模式：两个查询分别可见127、128个KV位置。
union_idx, union_count, mask = union_sparse_gen(
    idx, count, cu_q, cu_kv, mask_type=1,
)
assert union_idx.cpu().tolist() == [[[0]]]
assert union_count.cpu().tolist() == [[1]]
assert torch.all(mask[0, 0, :127] == 3)
assert mask[0, 0, 127].item() == 2

# 不传前缀和时使用等宽查询槽位，实际长度仍由seq_used指定。
used_q = torch.tensor([2], dtype=torch.int32)
used_kv = torch.tensor([128], dtype=torch.int32)
_, _, noncausal_mask = union_sparse_gen(
    idx, count, seq_used_q=used_q, seq_used_kv=used_kv,
    max_q_seqlen=2, mask_type=0,
)
assert torch.all(noncausal_mask == 3)
```
