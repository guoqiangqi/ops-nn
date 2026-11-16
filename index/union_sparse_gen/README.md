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

- 计算流程与公式：

设输入块索引为$X$、逐行有效块数为$N$，输出并集索引、并集块数和位掩码依次为$D$、$C$、$M$。$H$为稀疏头数，$T$为查询存储行数，$K$为每行块索引容量，$B$为请求数；$W$为每组查询数，$Y$为KV块大小，$m$为掩码类型。所有块编号和KV位置均相对于所在请求。

请求$b$的有效查询长度、有效KV长度分别记为$Q_b$、$V_b$，查询存储起点记为$A_b$。有效长度优先取已提供的实际长度，否则取对应前缀和的相邻差分。没有查询前缀和时，$A_b=b\times\mathrm{maxQ}$，其中$\mathrm{maxQ}$为等宽查询槽位的宽度。

各请求独立分组，不跨请求合并。组数、最大逻辑块数和静态输出容量为：

$$
\begin{aligned}
G_b&=\left\lceil\frac{Q_b}{W}\right\rceil,\\
G&=\sum_{b=0}^{B-1}G_b,\\
L_{\max}&=\max\left(\{1\}\cup\left\{\left\lceil\frac{V_b}{Y}\right\rceil:0\le b<B\right\}\right),\\
U&=\min(WK,L_{\max}).
\end{aligned}
$$

请求$b$的第$j$组（$0\le j<G_b$）包含$n=\min(W,Q_b-jW)$个有效查询。组内第$i$个查询的位置及输出组号为：

$$
\begin{aligned}
q_i&=jW+i,\qquad r_i=A_b+q_i,\qquad 0\le i<n,\\
g&=\sum_{a=0}^{b-1}G_a+j.
\end{aligned}
$$

先按有效块数读取各行前缀，忽略超出该请求有效KV范围的块编号，得到选中块集合：

$$
\begin{aligned}
c_i&=\min\bigl(K,\max(0,N[h,r_i])\bigr),\\
S_i&=\left\{X[h,r_i,k]:0\le k<c_i,\ 0\le X[h,r_i,k]<\left\lceil\frac{V_b}{Y}\right\rceil\right\}.
\end{aligned}
$$

再取升序去重并集。设实际并集块数为$c$，第$r$个输出块为$d_r$：

$$
\begin{aligned}
(d_0,\ldots,d_{c-1})&=\operatorname{sort}\left(\bigcup_{i=0}^{n-1}S_i\right),\\
C[h,g]&=c,\\
D[h,g,r]&=d_r\qquad(0\le r<c).
\end{aligned}
$$

最后把每个块展开为$Y$个KV位置。令$p=Yd_r+t$，$0\le t<Y$；$\mathbf{1}[\cdot]$表示条件成立取1，否则取0。位掩码的第$i$位记录组内查询$i$是否选择且可见该位置：

$$
\chi_m(i,p)=
\begin{cases}
1,&m=0,\\
\mathbf{1}[p<V_b-Q_b+q_i+1],&m=1,
\end{cases}
$$

$$
M[h,g,Yr+t]=\sum_{i=0}^{n-1}2^i\,
\mathbf{1}[d_r\in S_i]\,
\mathbf{1}[0\le p<V_b]\,
\chi_m(i,p).
$$

$m=0$为非因果模式，仍保留各查询的选择关系与有效KV边界；$m=1$进一步应用右下对齐因果约束。两种模式的块并集和块数相同，合法选中块即使掩码全为0也保留。$D$未使用的位置填-1，$M$未使用的位置和越界KV位置填0。

输出shape依次为$[H,G,U]$、$[H,G]$、$[H,G,UY]$。例如有效查询长度为3，三个查询选择`[0,2]`、`[0]`、`[1,2]`，有效KV长度为259，则并集为`[0,1,2]`，三个块的查询归属位依次为3、4、5。块2只有前三个位置有效：非因果掩码为`[5,5,5]`，因果掩码为`[5,4,4]`，其余位置为0。

## 参数说明

下表对应算子原型。ACLNN和PyTorch调用层的长度输入与几何参数要求见各自接口文档。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|---|---|---|---|---|
| sparse_block_idx | 输入 | 块索引$X$，shape为[H,T,K]。 | INT32 | ND |
| sparse_block_count | 输入 | 有效前缀长度$N$，shape为[H,T]。 | INT32 | ND |
| cu_sqlen_q | 可选输入 | 查询存储前缀和，shape为[B+1]；决定$A_b$，未提供实际查询长度时还决定$Q_b$。 | INT64 | ND |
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
| max_q_seqlen | 可选属性 | 默认-1，取值不小于-1；正值约束$Q_b$上界，无查询前缀和时还对应槽宽$\mathrm{maxQ}$。 | INT64 | - |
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
