# DynamicAUGRU 中 T、B、I、H 及完整计算过程说明

本文用于解释 `DynamicAUGRU_Detailed_Design.md` 中 `T`、`B`、`I`、`H` 的数学含义，以及 DynamicAUGRU 从输入投影、门计算、attention 调整到序列控制的完整计算过程。

为避免不同阅读器对公式的渲染差异，本文不使用 LaTeX。所有公式都用纯文本代码块表示。

## 1. T、B、I、H 的含义

`T`、`B`、`I`、`H` 都是张量轴的长度，也就是运行时取正整数的 shape 参数：

| 符号 | 含义 | 对应下标范围 |
| --- | --- | --- |
| `T` | 时间轴长度，即输入序列包含的最大时间步数 | `t = 0 ... T-1` |
| `B` | batch size，即一次处理的序列数量 | `b = 0 ... B-1` |
| `I` | 每个时间步的输入特征数 | `i = 0 ... I-1` |
| `H` | 隐藏状态的特征数，也可以理解为隐藏单元数 | `h = 0 ... H-1` |

更细致地说：

- `T` 和 `B` 主要表示“有多少个时间步”和“有多少条序列”。
- `I` 和 `H` 除了是张量轴长度，还分别表示输入向量和隐藏向量的特征维数。
- `[T,B,I]` 是一个 rank 为 3 的张量；`T`、`B`、`I` 是它三个轴各自的长度。

例如：

```text
T = 20
B = 32
I = 128
H = 64
```

它表示：

```text
一次输入 32 条序列；
每条序列最多包含 20 个时间步；
每个时间步用 128 个数描述；
AUGRU 用 64 个数保存每条序列当前的隐藏状态。
```

这里的 `T` 表示时间步数，不表示矩阵转置。

## 2. 如何理解输入 `[T,B,I]`

输入张量为：

```text
x.shape = [T, B, I]
```

单个元素使用三个下标访问：

```text
x[t, b, i]
```

其中：

```text
t：第几个时间步
b：batch 中第几条序列
i：输入向量的第几个特征
```

冒号 `:` 表示取对应轴的全部元素。例如：

```text
x[t, b, :]
```

表示第 `b` 条序列在第 `t` 个时间步的完整输入向量：

```text
x[t,b,:]
=
[x[t,b,0], x[t,b,1], ..., x[t,b,I-1]]
```

它包含 `I` 个数，因此：

```text
x[t,b,:].shape = [I]
```

而：

```text
x[t,:,:]
```

表示第 `t` 个时间步整个 batch 的输入，因此：

```text
x_t       = x[t,:,:]
x_t.shape = [B, I]
```

可以把 `x_t` 想象成下面的矩阵：

```text
                 I 个输入特征
             <---------------->
第 0 条序列   [ x x x ... x x x ]
第 1 条序列   [ x x x ... x x x ]
...           [                 ]
第 B-1 条序列 [ x x x ... x x x ]

总 shape = [B, I]
```

当前设计设置了：

```text
time_major = true
```

所以时间轴 `T` 放在最前面：

```text
[T, B, I]
```

如果采用 batch-major，通常会写成 `[B,T,I]`，但当前实现不支持这种排列。

## 3. 主要输入和输出的 shape

当 `T=20`、`B=32`、`I=128`、`H=64` 时：

```text
x             [20, 32, 128] = [T, B, I]
weight_input  [128, 192]    = [I, 3H]
weight_hidden [64, 192]     = [H, 3H]
weight_att    [20, 32]      = [T, B]
bias_input    [192]         = [3H]
bias_hidden   [192]         = [3H]
seq_length    [32]          = [B]
init_h        [1, 32, 64]   = [1, B, H]
outputs       [20, 32, 64]  = [T, B, H]
```

这里：

```text
3H = 3 * 64 = 192
```

`3H` 用来同时容纳更新门、重置门和候选状态三组结果。

## 4. 一个时间步的整体流程

在第 `t` 个时间步，AUGRU 使用两个主要输入：

```text
x_t    = 当前时间步的输入
h_prev = 上一个时间步的隐藏状态
```

它们的 shape 分别是：

```text
x_t.shape    = [B, I]
h_prev.shape = [B, H]
```

首先进行两次独立的线性投影：

```text
gx = x_t    * W_input  + bias_input
gh = h_prev * W_hidden + bias_hidden
```

上面两行中的 `*` 表示矩阵乘法。结果为：

```text
gx.shape = [B, 3H]
gh.shape = [B, 3H]
```

然后把两个 `3H` 结果分别切成三组，每组包含 `H` 个特征：

```text
z：update gate，更新门
r：reset gate，重置门
n：candidate，候选状态相关投影
```

再计算门、候选隐藏状态和 attention 调整后的更新门，最后得到当前隐藏状态。

整体数据流如下：

```text
x_t ------> 输入投影 ----+
                         +--> 门计算 --> attention 调整 --> h_t
h_prev ---> 隐藏投影 ----+                              |
                                                         |
                                                         +--> 下一时间步的 h_prev
```

## 5. 输入投影如何计算

输入投影公式为：

```text
gx = x_t * W_input + bias_input
```

各张量的 shape 为：

```text
x_t.shape        = [B, I]
W_input.shape    = [I, 3H]
bias_input.shape = [3H]
gx.shape         = [B, 3H]
```

矩阵乘法的 shape 规则为：

```text
[B, I] * [I, 3H] = [B, 3H]
```

中间的 `I` 必须相等，并在点积中被求和；输出保留外侧的 `B` 和 `3H`。

具体到一个输出元素：

```text
gx[b,k]
=
x[t,b,0]     * W_input[0,k]
+ x[t,b,1]   * W_input[1,k]
+ ...
+ x[t,b,I-1] * W_input[I-1,k]
+ bias_input[k]
```

其中：

```text
b = 0 ... B-1
k = 0 ... 3H-1
```

也就是说，对于 batch 中的每一条序列：

```text
一个长度为 I 的输入向量
        *
一个 [I,3H] 的权重矩阵
        =
一个长度为 3H 的投影结果
```

不同 batch 样本不会相互混合。`B` 只是把 `B` 条独立计算堆叠成一个矩阵，以便一起执行。

## 6. 为什么投影结果是 `3H`

AUGRU 同时需要为三个部分生成线性投影：

```text
更新门 z
重置门 r
候选状态 n
```

每一部分都需要 `H` 个数，因此一共需要：

```text
H + H + H = 3H
```

可以把 `W_input` 理解成三个权重矩阵横向拼接：

```text
W_input = [ W_xz | W_xr | W_xn ]
```

各部分的 shape 为：

```text
W_xz.shape = [I, H]
W_xr.shape = [I, H]
W_xn.shape = [I, H]
```

拼接后：

```text
W_input.shape = [I, 3H]
```

输入投影结果也可以理解成三组横向拼接：

```text
gx = [ gx_z | gx_r | gx_n ]
```

每一组的 shape 都是：

```text
gx_z.shape = [B, H]
gx_r.shape = [B, H]
gx_n.shape = [B, H]
```

如果 `H=64`，那么 `3H=192`。当 `gate_order=zrh` 时，可以这样切分：

```text
gx[:, 0:64]    -> gx_z
gx[:, 64:128]  -> gx_r
gx[:, 128:192] -> gx_n
```

具体切分顺序由 `gate_order` 决定：

```text
gate_order = zrh：
0:H   -> z
H:2H  -> r
2H:3H -> n

gate_order = rzh：
0:H   -> r
H:2H  -> z
2H:3H -> n
```

候选部分 `n` 始终位于最后一段。

## 7. 隐藏状态投影如何计算

上一个时间步的隐藏状态为：

```text
h_prev.shape = [B, H]
```

隐藏投影权重为：

```text
W_hidden.shape = [H, 3H]
```

隐藏投影计算为：

```text
gh = h_prev * W_hidden + bias_hidden
```

shape 变化为：

```text
[B, H] * [H, 3H] = [B, 3H]
```

具体到一个输出元素：

```text
gh[b,k]
=
h_prev[b,0]     * W_hidden[0,k]
+ h_prev[b,1]   * W_hidden[1,k]
+ ...
+ h_prev[b,H-1] * W_hidden[H-1,k]
+ bias_hidden[k]
```

隐藏投影结果同样拆成：

```text
gh_z.shape = [B, H]
gh_r.shape = [B, H]
gh_n.shape = [B, H]
```

至此，输入侧和隐藏侧分别产生：

```text
输入侧：gx_z、gx_r、gx_n
隐藏侧：gh_z、gh_r、gh_n
```

## 8. 更新门 z

更新门的计算为：

```text
z = sigmoid(gx_z + gh_z)
```

各张量的 shape 都是：

```text
gx_z.shape = [B, H]
gh_z.shape = [B, H]
z.shape    = [B, H]
```

逐元素展开：

```text
temp[b,h] = gx_z[b,h] + gh_z[b,h]
z[b,h]    = sigmoid(temp[b,h])
```

`sigmoid` 把任意实数压缩到 `0` 和 `1` 之间：

```text
很大的负数 -> 接近 0
0           -> 0.5
很大的正数 -> 接近 1
```

所以 batch 中每条序列的每个隐藏特征都有一个独立的更新门值。不是每条序列只有一个 `z`，而是每条序列包含 `H` 个 `z`。

## 9. 重置门 r

重置门的计算为：

```text
r = sigmoid(gx_r + gh_r)
```

各张量的 shape 为：

```text
gx_r.shape = [B, H]
gh_r.shape = [B, H]
r.shape    = [B, H]
```

逐元素展开：

```text
r[b,h] = sigmoid(gx_r[b,h] + gh_r[b,h])
```

`r` 用于控制隐藏状态投影中的候选部分有多少参与候选状态计算。

## 10. hidden_new 和 new 的区别

设计文档中的计算为：

```text
hidden_new = gh_n
new = tanh(gx_n + r * hidden_new)
```

这里第二行中的 `*` 表示逐元素乘法，不是矩阵乘法。

各张量的 shape 为：

```text
hidden_new.shape = [B, H]
r.shape          = [B, H]
gx_n.shape       = [B, H]
new.shape        = [B, H]
```

逐元素计算为：

```text
hidden_new[b,h] = gh_n[b,h]

candidate_pre[b,h]
=
gx_n[b,h] + r[b,h] * hidden_new[b,h]

new[b,h] = tanh(candidate_pre[b,h])
```

`tanh` 会把结果压缩到大约 `-1` 到 `1` 之间。

需要特别区分：

```text
hidden_new = 隐藏侧的 candidate 线性投影 gh_n
new        = 经过重置门和 tanh 后得到的候选隐藏状态
```

虽然名字是 `hidden_new`，但它并不是这个时间步最终的新隐藏状态。

## 11. attention 的 shape 和广播

attention 输入为：

```text
weight_att.shape = [T, B]
```

其中：

```text
weight_att[t,b]
```

表示第 `b` 条序列在第 `t` 个时间步的一个 attention 标量。

取出第 `t` 个时间步：

```text
attention_t       = weight_att[t,:]
attention_t.shape = [B]
```

但更新门的 shape 是：

```text
z.shape = [B, H]
```

因此 attention 会在隐藏轴上广播。概念上相当于先扩展成：

```text
attention_t[:,None].shape = [B, 1]
```

然后让每条序列的同一个 attention 标量作用于全部 `H` 个隐藏特征：

```text
第 b 条序列的 attention_t[b]
    |
    +--> 隐藏特征 0
    +--> 隐藏特征 1
    +--> ...
    +--> 隐藏特征 H-1
```

这里的 attention 是每个 `(t,b)` 一个标量，而不是每个 `(t,b,h)` 一个标量。

## 12. attention 如何调整更新门

计算公式为：

```text
update_att = (1 - attention_t) * z
```

这里的 `*` 是逐元素乘法，并对 attention 使用隐藏轴广播。

逐元素展开为：

```text
update_att[b,h]
=
(1 - weight_att[t,b]) * z[b,h]
```

结果 shape 为：

```text
update_att.shape = [B, H]
```

公式中没有对 `weight_att` 再执行 sigmoid，而是直接使用上游传入的 attention 值。

如果上游给出的 attention 通常处于 `0` 到 `1` 之间，则：

```text
attention 接近 0：update_att 接近原始更新门 z
attention 接近 1：update_att 接近 0
```

## 13. 未应用序列控制前的隐藏状态

未应用 `seq_length` 或 mask 之前，当前隐藏状态计算为：

```text
h_calc = new + update_att * (h_prev - new)
```

这里都是逐元素运算。各张量的 shape 为：

```text
new.shape        = [B, H]
update_att.shape = [B, H]
h_prev.shape     = [B, H]
h_calc.shape     = [B, H]
```

对单个元素展开：

```text
h_calc[b,h]
=
new[b,h]
+ update_att[b,h] * (h_prev[b,h] - new[b,h])
```

把公式展开，可以得到完全等价的形式：

```text
h_calc
=
(1 - update_att) * new
+ update_att * h_prev
```

这能更直观地看出：`h_calc` 是候选状态 `new` 和上一状态 `h_prev` 的混合结果。

根据当前实现的公式：

```text
update_att = 0：
h_calc = new

update_att = 1：
h_calc = h_prev

update_att 在 0 和 1 之间：
h_calc 是 new 和 h_prev 的加权混合
```

因此：

```text
update_att 越小 -> 越偏向当前候选状态 new
update_att 越大 -> 越保留上一状态 h_prev
```

不同 GRU 文献可能采用方向相反的更新门定义。这里必须以当前 DynamicAUGRU 设计文档中的公式为准。

## 14. 一个完整时间步的 shape 变化

以如下参数为例：

```text
B = 32
I = 128
H = 64
3H = 192
```

当前输入和上一状态为：

```text
x_t    [32, 128]
h_prev [32, 64]
```

输入投影：

```text
[32,128] * [128,192]
    ->
gx [32,192]
```

隐藏状态投影：

```text
[32,64] * [64,192]
    ->
gh [32,192]
```

切分后：

```text
gx_z [32,64]
gx_r [32,64]
gx_n [32,64]

gh_z [32,64]
gh_r [32,64]
gh_n [32,64]
```

门、候选状态和最终计算结果：

```text
z          [32,64]
r          [32,64]
hidden_new [32,64]
new        [32,64]
update_att [32,64]
h_calc     [32,64]
```

因此，一个时间步会为 batch 中的每一条序列产生一个长度为 `64` 的隐藏状态向量。

## 15. 多个时间步如何串联

初始状态输入为：

```text
init_h.shape = [1, B, H]
```

实际初始状态取：

```text
h_prev = init_h[0,:,:]
```

因此：

```text
h_prev.shape = [B, H]
```

最前面的 `1` 不是时间轴 `T`。当前设计是单向计算，因此初始状态接口保留了一个长度为 `1` 的前导轴。

如果没有提供 `init_h`，则：

```text
h_prev = shape 为 [B,H] 的全 0 矩阵
```

之后按照时间顺序执行：

```text
t = 0：
使用 x[0,:,:] 和初始状态，得到 h_0

t = 1：
使用 x[1,:,:] 和 h_0，得到 h_1

t = 2：
使用 x[2,:,:] 和 h_1，得到 h_2

...

t = T-1：
使用 x[T-1,:,:] 和 h_(T-2)，得到 h_(T-1)
```

完整伪代码为：

```text
h_prev = init_h[0,:,:] 或全 0

for t in 0 ... T-1:
    x_t = x[t,:,:]

    gx = x_t * W_input + bias_input
    gh = h_prev * W_hidden + bias_hidden

    按 gate_order 拆分 gx 和 gh

    z = sigmoid(gx_z + gh_z)
    r = sigmoid(gx_r + gh_r)

    hidden_new = gh_n
    new = tanh(gx_n + r * hidden_new)

    attention = weight_att[t,:]
    update_att = (1 - attention) * z

    h_calc = new + update_att * (h_prev - new)

    result = 应用 seq_length 或 mask 后的状态

    输出当前时间步的结果
    h_prev = result
```

因为当前时间步读取上一个时间步刚产生的隐藏状态，所以 `T` 轴上的计算必须串行。

但在一个固定时间步内：

- `B` 条序列之间相互独立。
- `H` 个特征上的大量逐元素运算可以并行。

## 16. 为什么输入投影可以一次计算所有时间步

数学上，输入投影按时间步写成：

```text
x_t [B,I] * W_input [I,3H]
```

实际实现会先把 `T` 和 `B` 合并：

```text
x:
[T,B,I]
    ->
[T*B,I]
```

然后一次执行矩阵乘法：

```text
[T*B,I] * [I,3H]
    ->
[T*B,3H]
```

再把结果解释为：

```text
[T,B,3H]
```

例如：

```text
T = 20
B = 32
I = 128
H = 64
```

则：

```text
x reshape：
[20,32,128] -> [640,128]

输入矩阵乘法：
[640,128] * [128,192] -> [640,192]

结果 reshape：
[640,192] -> [20,32,192]
```

这是可行的，因为每个时间步的输入投影只依赖 `x_t`，不依赖上一个隐藏状态。

但隐藏投影：

```text
h_prev * W_hidden
```

必须在每个时间步重新计算，因为当前 `h_prev` 是上一个时间步刚产生的结果。

所以实现策略是：

```text
输入投影：所有 T 个时间步一次计算
隐藏投影：按照 t 逐时间步计算
```

## 17. seq_length 的含义

不同序列的真实长度可能不同，但张量必须使用统一的时间轴 `T`。

例如：

```text
T = 5
B = 2

seq_length = [5, 3]
```

表示：

```text
第 0 条序列的真实长度为 5
第 1 条序列的真实长度为 3
```

有效位置如下：

| 时间步 | 第 0 条序列 | 第 1 条序列 |
| --- | --- | --- |
| `t=0` | 有效 | 有效 |
| `t=1` | 有效 | 有效 |
| `t=2` | 有效 | 有效 |
| `t=3` | 有效 | 无效 |
| `t=4` | 有效 | 无效 |

判断条件为：

```text
t < seq_length[b]
```

时间下标从 `0` 开始，所以长度为 `3` 时，有效位置是 `t=0、1、2`。

在 INT32 length 模式下：

```text
如果 t < seq_length[b]：
    result[b,:] = h_calc[b,:]

否则：
    result[b,:] = h_prev[b,:]
```

超过真实长度后不会再更新隐藏状态。上例中第 1 条序列的状态变化为：

```text
t=0 -> 得到 h_0
t=1 -> 得到 h_1
t=2 -> 得到 h_2
t=3 -> 无效，继续输出 h_2
t=4 -> 无效，继续输出 h_2
```

因此：

```text
T
```

是输入张量统一的时间轴长度，也可以理解为当前 batch 的最大填充长度；而：

```text
seq_length[b]
```

是第 `b` 条序列自己的真实有效长度。

## 18. mask 模式

兼容旧图时也可以传入：

```text
mask.shape = [T, B, H]
```

状态选择公式为：

```text
result
=
h_prev + mask[t,b,:] * (h_calc - h_prev)
```

其中 `*` 表示逐元素乘法。

如果 mask 元素为 `1`：

```text
result = h_calc
```

如果 mask 元素为 `0`：

```text
result = h_prev
```

两种序列控制输入的区别为：

```text
seq_length [B]：
每条序列只有一个真实长度，整个 H 轴一起判断是否有效。

mask [T,B,H]：
每个时间步、每条序列、每个隐藏特征分别提供一个 mask 值。
```

新路径推荐使用 INT32 `seq_length[B]`，因为不需要额外生成和搬运 `[T,B,H]` mask。

## 19. 三种序列控制模式

最终状态 `result` 根据模式按如下方式选择：

```text
无序列控制：
result = h_calc

INT32 length：
如果 t < seq_length[b]：
    result[b,:] = h_calc[b,:]
否则：
    result[b,:] = h_prev[b,:]

FP16 mask：
result = h_prev + mask[t,b,:] * (h_calc - h_prev)
```

无论选择哪种模式，最终都会执行：

```text
h_prev = result
```

然后进入下一个时间步。

## 20. 七个输出如何形成

每个时间步都会得到若干 shape 为 `[B,H]` 的结果。把全部 `T` 个时间步堆叠起来，就得到 `[T,B,H]` 输出：

| 输出 | Shape | 含义 |
| --- | --- | --- |
| `y` | `[T,B,H]` | 应用序列控制后的隐藏状态序列 |
| `output_h` | `[T,B,H]` | 同样的隐藏状态序列，不只是最终时间步 |
| `update` | `[T,B,H]` | 原始更新门 `z` |
| `update_att` | `[T,B,H]` | attention 调整后的更新门 |
| `reset` | `[T,B,H]` | 重置门 `r` |
| `new` | `[T,B,H]` | 候选隐藏状态 |
| `hidden_new` | `[T,B,H]` | 隐藏侧 candidate 线性投影 `gh_n` |

在每个时间步，写回关系可以概括为：

```text
y[t,:,:]          = result
output_h[t,:,:]   = result
update[t,:,:]     = z
update_att[t,:,:] = update_att
reset[t,:,:]      = r
new[t,:,:]        = new
hidden_new[t,:,:] = hidden_new
```

需要注意：当某条序列已经进入无效时间步时：

- `y` 和 `output_h` 会保持上一隐藏状态。
- `update`、`update_att`、`reset`、`new`、`hidden_new` 仍会按照当前位置的输入正常计算并输出。

## 21. 完整计算的纯文本公式

对于每个时间步 `t`：

```text
gx = x_t * W_input + bias_input
gh = h_prev * W_hidden + bias_hidden

z = sigmoid(gx_z + gh_z)
r = sigmoid(gx_r + gh_r)

hidden_new = gh_n
new = tanh(gx_n + r * hidden_new)

update_att = (1 - attention_t) * z

h_calc = new + update_att * (h_prev - new)
```

然后执行序列状态选择：

```text
无序列控制：
result = h_calc

INT32 length：
result[b,:] = h_calc[b,:]，当 t < seq_length[b]
result[b,:] = h_prev[b,:]，当 t >= seq_length[b]

FP16 mask：
result = h_prev + mask[t,b,:] * (h_calc - h_prev)
```

最后：

```text
写回当前时间步的七个输出
h_prev = result
进入下一个时间步
```

## 22. 一句话总结

DynamicAUGRU 在每个时间步先把当前输入从 `I` 维投影到 `3H` 维，再把上一隐藏状态从 `H` 维投影到 `3H` 维；将两个投影拆成更新门、重置门和候选状态三组，计算候选隐藏状态，使用 attention 调整更新门，再把候选状态和上一状态混合，最后根据 `seq_length` 或 mask 决定是否接受本次更新，并将结果传给下一个时间步。
