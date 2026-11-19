# UnionSparseGen

简体中文 | [English](./README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
|---|:---:|
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：将同一请求内的多行显式KV（Key/Value，键和值）块列表合并为升序去重并集，同时给出并集块数和逐KV位置的查询位掩码，用于稀疏注意力元数据预处理。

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

## 参数说明

下表对应算子原型。ACLNN和PyTorch调用层的长度输入与几何参数要求见各自接口文档。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| sparse_block_idx | 输入 | 用于构造选中块集合$S_i$的块索引，shape为[H,T,K]。 | INT32 | ND |
| sparse_block_count | 输入 | 构造$S_i$时读取的有效前缀长度，shape为[H,T]。 | INT32 | ND |
| cu_sqlen_q | 可选输入 | 查询存储前缀和，shape为[B+1]；用于查询存储定位，未提供实际查询长度时还决定$Q_b$。 | INT64 | ND |
| cu_sqlen_kv | 可选输入 | KV存储前缀和，shape为[B+1]；未提供实际KV长度时决定$V_b$。 | INT64 | ND |
| seq_used_q | 可选输入 | 实际查询长度$Q_b$，shape为[B]，优先于查询前缀和差分。 | INT32 | ND |
| seq_used_kv | 可选输入 | 实际KV长度$V_b$，shape为[B]，优先于KV前缀和差分。 | INT32 | ND |
| union_sparse_idx | 输出 | 升序去重块并集$D$，shape为[H,G,U]，补齐值为-1。 | INT32 | ND |
| union_sparse_count | 输出 | 并集块数$C$，shape为[H,G]。 | INT32 | ND |
| exact_mask | 输出 | 逐KV位置的查询位掩码$M$，shape为[H,G,UY]，补齐值为0。 | INT32 | ND |
| block_shape | 可选属性 | 查询/KV块大小，默认[1,128]且仅支持该取值；第二个元素对应$Y$。 | ListInt | - |
| union_size | 可选属性 | 对应$W$，默认8且仅支持8。 | INT64 | - |
| mask_type | 可选属性 | 对应$m$，默认0；支持0（非因果）和1（右下对齐因果）。 | INT64 | - |
| totalq_union_num | 可选属性 | 对应$G$；默认-1，由可用长度值推导；显式值必须为准确的非负组数。 | INT64 | - |
| max_logical_blocks | 可选属性 | 对应$L_{\max}$；默认-1，由可用长度值推导；显式值必须为准确的正整数。 | INT64 | - |
| max_q_seqlen | 可选属性 | 默认-1，取值不小于-1；正值约束$Q_b$上界，无查询前缀和时还指定等宽槽位的宽度。 | INT64 | - |
| max_kv_seqlen | 可选属性 | 默认-1，取值不小于-1；兼容属性，不参与$V_b$计算，也不限制有效KV长度。 | INT64 | - |
| layout_sparse_pattern | 可选属性 | 稀疏模式布局，默认4且仅支持4，表示输入采用[H,T,K]布局。 | INT64 | - |
| is_input_idx_sorted | 可选属性 | 有效输入前缀的排序承诺，默认True且仅支持True。 | BOOL | - |
| residual_block_mode | 可选属性 | 默认0且仅支持0；按显式选中块构造$S_i$，不自动补块。 | INT64 | - |

## 约束说明

- 当前支持查询块大小1、KV块大小128、每组8个查询、有序显式列表，以及非因果和右下对齐因果掩码。
- 各请求独立分组。输入有效前缀必须非降序，允许重复块编号；超出该请求有效KV范围的块编号不参与并集。
- 查询和KV各自根据是否提供前缀和选择存储方式。无查询前缀和时，实际查询长度和正数查询槽宽必须提供；无KV前缀和时，实际KV长度必须提供。
- 实际长度优先于前缀和差分；同时提供时，实际长度不能超过对应存储长度。等宽查询槽位中的有效长度可以不同。
- $H>0$、$K>0$；最大逻辑块数不大于INT32_MAX；输入和输出元素个数及字节数不得超出INT64范围。输出容量由$U$自动确定，不按实际重叠率预估，也不截断合法结果。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|---|---|---|
| aclnn API | [test_aclnn_union_sparse_gen](./examples/test_aclnn_union_sparse_gen.cpp) | 通过[aclnnUnionSparseGen](./docs/aclnnUnionSparseGen.md)接口调用算子。 |
| GE图模式 | - | 通过[算子IR](./op_graph/union_sparse_gen_proto.h)构图。 |
| PyTorch API | - | 通过[union_sparse_gen](./docs/torchapi_union_sparse_gen.md)接口调用算子。 |
