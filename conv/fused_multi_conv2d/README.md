# FusedMultiConv2d

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| MC62CM12AA（5102） | √ |

## 功能说明

融合两个连续的二维卷积，支持偏置、逐层定标和 ReLU，中间结果保留在片上。

令 $X_0=x$，第 $l$ 层卷积（$l=1,2$）为：

$$
Z_l(n,o,h,w)=B_l(o)+\sum_{c,u,v}F_l(o,c,u,v)
X_{l-1}(n,c,h s_l-p_{h,l}+u,w s_l-p_{w,l}+v)
$$

$$
X_l=R_l\bigl(Q_l(Z_l)\bigr),\qquad y=X_2
$$

其中，$F_l$ 为 `filters[l-1]`；$B_l$ 为对应偏置，无偏置时为零；$Q_l$ 表示定标和数据类型转换；$R_l$ 根据 `enable_relu[l-1]` 执行 ReLU 或恒等映射。越界输入按零填充。

输出空间维度为：

$$
H_l=\left\lfloor\frac{H_{l-1}+2p_{h,l}-K_{h,l}}{s_l}\right\rfloor+1,\qquad
W_l=\left\lfloor\frac{W_{l-1}+2p_{w,l}-K_{w,l}}{s_l}\right\rfloor+1
$$

## 参数说明

列表中第 $i$ 项对应第 $i+1$ 层卷积。

| 参数名 | 输入 / 输出 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| x | 输入 | 输入张量，形状为 `[N,Cin,H,W]`。 | FLOAT16、INT8 | NCHW |
| filters | 输入 | 两张卷积核；逻辑形状分别为 `[Cout1,Cin,Kh1,Kw1]`、`[Cout2,Cout1,Kh2,Kw2]`。 | FLOAT16、INT8 | FRACTAL_Z，保留原始逻辑形状和格式 |
| bias | 输入 | 每层偏置，形状为 `[Cout_i]`，由 `bias_mask` 控制使用。 | FLOAT16、INT32 | ND |
| scale | 输入 | 每层出口定标表，形状为 `[Cout_i]`；UINT64 低 32 位保存 FLOAT32 系数位型。 | UINT64 | ND |
| relu_weight | 输入 | 每层 ReLU 斜率表，当前不使用。 | FLOAT | ND |
| y | 输出 | 输出张量，形状为 `[N,Cout2,H2,W2]`。 | FLOAT16、INT8 | NCHW |

| 属性名 | 类型 | 必填 | 默认值 | 描述 |
| --- | --- | :---: | --- | --- |
| bias_mask | ListBool | 是 | — | 两项，分别表示每层是否带偏置。 |
| dtype | Int | 否 | -1 | 输出类型：-1 跟随 x，1 为 FLOAT16，2 为 INT8。 |
| strides | ListInt | 否 | `[1,1,1,1]` | `[H1,W1,H2,W2]`。 |
| pads | ListInt | 否 | `[0,0,0,0,0,0,0,0]` | `[上1,下1,左1,右1,上2,下2,左2,右2]`。 |
| dilations | ListInt | 否 | `[1,1,1,1,1,1,1,1]` | 每层四项，按 N、C、H、W 排列。 |
| groups | ListInt | 否 | `[1,1]` | 每层分组数。 |
| data_format | ListInt | 否 | `[0,0]` | 每层格式：0=NCHW，1=NHWC。 |
| offset_x | ListInt | 否 | `[0,0]` | 每层输入量化偏移。 |
| round_mode | ListInt | 否 | `[0,0]` | 每层舍入模式：0=rint，1=round。 |
| pad_mode | ListInt | 否 | `[0,0]` | 每层补边模式：0=SPECIFIC，1=SAME，2=VALID，3=SAME_UPPER，4=SAME_LOWER，5=NOTSET。 |
| enable_hf32 | ListBool | 否 | `[false,false]` | 每层是否启用 HF32。 |
| enable_relu | ListInt | 否 | `[1,1]` | 每层 ReLU 模式：0=关闭，1=普通 ReLU。 |
| fixed_shift_value | ListInt（私有） | 否 | `[0,0]` | 每层定点定标值 S；FLOAT16 通路使用两项，A16W8 仅使用首项。 |

## 约束说明

- 仅支持两个卷积，四个输入列表均包含两项；两层卷积核的数据类型相同。
- `x`、`y` 为静态四维 NCHW；filter 的原始格式支持 NCHW、NHWC、HWCN，核尺寸从原始形状读取。
- 支持的数据类型组合如下，未使用的列表项仍保留实例。

| x | filters | 中间结果 | bias | y |
| --- | --- | --- | --- | --- |
| FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 |
| INT8 | INT8 | INT8 | INT32 | INT8 |
| INT8 | INT8 | INT8 | INT32 | FLOAT16 |
| FLOAT16 | INT8 | INT8 | INT32 | FLOAT16 |

- 每层 H、W 步长相等且为正；padding 非负，上下对称、左右对称。
- `dilations`、`groups`、`data_format`、`offset_x`、`round_mode`、`pad_mode`、`enable_hf32` 仅支持默认值；`enable_relu` 每项仅支持 0 或 1。
- FLOAT16 定点通路的 S 范围为 `[0,58]`，累加器定标为 $2^{58-S}$；A16W8 首项 S 范围为 `[0,29]`。
- `Cin` 同时满足输入和权重的 C0 对齐，`Cout1` 满足中间结果的 C0 对齐，C0 为 `32 / 元素字节数`；`Cout1`、`Cout2` 均不超过 512，`Cout2` 无 C0 对齐要求。
- 卷积输出尺寸为正，分块及缓冲占用满足 L1、L0A、L0B、L0C 容量和指令字段范围。
