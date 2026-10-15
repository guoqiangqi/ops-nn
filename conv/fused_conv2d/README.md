# FusedConv2d

两个背靠背的卷积在片上融合：conv1 的输出留在 L1，conv2 直接从那块 L1 上 img2col，
**中间结果不落 GM**。这就是这个算子存在的全部意义，也是它对形状范围的唯一实质约束。

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>MC62CM12AA（5102）</term> | √ |
| <term>Ascend 950PR/Ascend 950DT</term> | × |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

**只有 5102，而且这不是移植工作量的问题，是累加器不对称。** dav-510r2 的 `mad()`
只存在 int32 L0C 目的地这一种形态 —— 没有浮点累加器；Ascend950 的 dav-c310-cube
恰好是镜像，只有浮点、没有 int32。同一个融合思路在两颗芯片上必然是两个算子。
编译期（`op_kernel/arch35/*.h` 的 `#error`）和运行期（tiling 查 `NpuArch`）各有一道门禁。

## 功能说明

```
x --conv1--> int32 --量化/反量化 + 可选 ReLU--> mid（全程留在 L1）
  --conv2--> int32 --量化/反量化 + 可选 ReLU--> y（NCHW，直接到 GM）
```

**四条通路，由 dtype 组合唯一确定：** x、两张 filter 和 y 的 dtype 必须组成下表
中的一种。`scale` 的实例恒存在（list 恒长），**哪一张会被读、按什么方式读，完全
由这个组合决定** —— 不需要也无法靠「传没传」来选。

`scale[i]` = `scale` list 的 instance i，也就是 conv_{i+1} 出口的定标表。

| | x / filter | mid | y | bias | conv2 出口 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| fp16 定点 | float16 | fp16 | float16 | float16 | DEQF16，定标 `fixed_shift[1]`（2 的幂）；`scale` 的两个实例是纯占位 |
| int8 量化 | int8 | int8 | int8 | int32 | VREQ8，`scale[1]`，per-channel |
| **int8 进 / fp16 出** | int8 | int8 | **float16** | int32 | **VDEQF16，`scale[1]`，per-channel** |
| **fp16×int8 / fp16 出** | x=float16，filter=int8 | **int8** | **float16** | int32 | conv1 **VREQ8，`scale[0]`，per-channel**；conv2 VDEQF16 |

第三条的 conv1 和第二条**一模一样**（VREQ8 出 int8 的 mid，`scale[0]` 是 `[Cout1]`），只有
conv2 的出口不同：int32 累加器按通道乘一个 fp32 系数、转成 fp16。L1 占用也只多
一张 `Cout2 × uint64` 的表。

第四条使用 5102 的 A16W8 Cube：conv1 是 `fp16 × int8 -> int32`，随后通过
`scale[0]`（`[Cout1]`）的 VREQ8 在 Fixpipe 中逐通道量化成 int8 mid；conv2 再执行
`int8 × int8 -> int32`，最后通过 `scale[1]`（`[Cout2]`）的 VDEQF16 逐通道转成 fp16。
两张表都常驻 L1，中间张量仍不落 GM。A16W8 的硬件 shift 范围是 `[0, 29]`，
由独立私有属性 `a16w8_shift` 控制，避免改变原 fp16×fp16 通路 `fixed_shift[0]=42` 的契约。

依据不是推测：dav_m510 的 fixpipe 把 DEQF16 / VDEQF16 硬断言成 `SrcT = int32_t`、
`DstT = half`（`kernel_operator_fixpipe_impl.h:573`），而 CANN 自己的 conv 在
`GetQuantPreInt32` 里对 `OutputT == half` 给的正是这两个
（`conv/common/op_kernel/arch35/conv_instr_impl.h:309`）。

**通路只由 dtype 组合选择**（四条仅靠 x/filter/y 的 dtype 就两两可分，这正是
`fused_conv2d_binary.json` 四条 op_list 的分法）。四个 list 恒长之后，「传了哪几张
定标表」不再携带任何信息，于是它从**判据**变成了**结论**。`scale` 的两个实例占端口
5、6（`relu_weight` 占 7、8）。四条通路里哪一张表会被读由 dtype 组合算出来；
int8→fp16 和 A16W8 必须传 q1+dq2。缺表、多传表或长度不是对应 Cout，host tiling
都会拒绝。原来的两个 per-tensor float quant_scale attr 已删除。

两个 bias 都经 BT（C2）表在第一条 mmad 之前进 L0C，也就是加在**累加器的量纲**上，
落在量化和 ReLU 之前 —— 正好是 conv + bias → scale → relu。两次 ReLU 由 Fixpipe 的
`reluEn` 随路做，NCHW 的输出排布由 Fixpipe 的 `CO2Layout::COLUMN_MAJOR` 直接写出。

**整个算子是纯 cube 的**：NCHW→NC1HWC0 由 MTE2 的 Dn2Nz 在 GM→L1 的路上做掉，
一条向量指令都没有，核类型是 `KERNEL_TYPE_AIC_ONLY`。

### 一个必须记牢的方向

fp16 通路的定标语义是 **累加器 = 真值 × 2^(58 − S)**，S 就是私有属性 `fixed_shift`。
**S 越大，定标越小** —— 和「shift 越大精度越高」的直觉正好相反。写反了不报任何错，
只是累加器溢出、结果的符号退化成掷硬币。依据是 DEQF16 模式下 fixpipe 把 `deqScalar`
整个丢掉、只按 shift 现搭一个指数为 127−(58−S) 的 float
（`dav_m510/kernel_operator_fixpipe_impl.h:77 SetDeqScalarDepOnMode`）。

缺省 42（即 F = 16）是厂商在 5102 上的工作点，有三处独立佐证，见
`op_host/op_tiling/fused_conv2d_tiling.cpp` 中的 `PrivateAttr` 注册及 `op_host/fused_conv2d_attrs.h`。

## 支持的形状范围

形状是**运行期**的：一个二进制服务所有形状，由 tiling 现算几何。

必须同时满足（不满足的 tiling 会拒绝并在 `OP_LOGE` 里说明是哪一条）：

| 约束 | 说明 |
| :-- | :-- |
| **L1 装得下** | `fm + mid + w1 + w2 + bias + scale tables` 全部常驻 L1。这是「中间结果不落 GM」的代价，也是形状范围的主约束。 |
| 输入/权重/mid 各自满足 C0 对齐 | C0 = 32/该张量元素宽度。常规通路三者相同；A16W8 通路的 x C0=16，而两张 int8 filter 和 mid 的 C0=32，因此 `Ci` 必须同时可被 16、32 整除，`Cout1` 可被 32 整除。 |
| `Cout1 % 16 == 0` | mid 要被 conv2 当 NC1HWC0 读，通道必须整分成 C0 一组。**`Cout2` 没有这条** —— 它只出现在 conv2 的出口，fixpipe 给多少写多少。 |
| `Cout1 <= 512`，`Cout2 <= 512` | 一个 BT 槽 512 个 entry。 |
| ~~M 的 16 对齐~~ | **这条没有了。** M 按扁平位置切，可以切到行内 —— 见下面「M 切到行内」。`Ho2 = Wo2 = 14` 这类以前无解的形状现在能跑。 |
| 16 位字段 | `m1Max`（= `min(midRows, Ho1) × wSubMax`）和 `xRows × wInMax` 都要 ≤ 65535（img2col 的 `mStartPt` / Dn2Nz 的 `nValue`）。 |

在这个范围内，下面这些都随便变：batch、Ci/Cout1/Cout2、Hi/Wi（方的非方的都行）、
**两个卷积各自的 kernel**（1x1 / 2x2 / 3x3 / 5x5 / 7x7 / 1x3 / 3x1 / 3x5……，
两层不必一样大）、两个卷积各自的 stride、H 和 W 各自的 pad。

### 两层的 kernel 可以不一样大

两张 filter 分别保留自己的逻辑 shape 和 origin format。Kh/Kw 从各自的逻辑
H/W 轴读取，Cout2 从第二张 filter 的逻辑 N 轴读取；无需 kernel_size 属性。
即使 1×9 和 3×3 的 FRACTAL_Z 物理 shape 相同，也能准确区分两者。

在此之前两层共用一对 `kh/kw`，`1x1` 接 `3x3` 这种组合**根本表达不出来** —— 而它
恰好是这个算子最划算的一种，因为 halo 全在 conv2 那一侧：

| | conv1 3x3 + conv2 3x3 | conv1 **1x1** + conv2 3x3 |
| :-- | --: | --: |
| 一个 band 要几行 mid | `s2*(hb-1) + 3` | `s2*(hb-1) + 3` |
| 要灌几行 x | `s1*(midRows-1) + 3` | `s1*(midRows-1) + **1**` |
| conv1 的重复计算 | 每个 band 多算 `kh1-1` 行 | **0** |
| k1 | `Ci*9` | `Ci*1` |

拿 `x[1,128,44,80]`、`Cout1=Cout2=128`、A16W8、两层 stride 1 pad 保尺寸这个形状
实测几何（`fc2d_geom`）：

| | conv1 3x3 | conv1 1x1 |
| :-- | --: | --: |
| hb / chunkTotal | 4 / 11（8 个核里 6 个在干活） | 2 / 22（8 个核铺满） |
| L1 | 523,264 字节（50%） | 289,792 字节（28%） |
| tileK1 / tileK2 | 32 / 96 | 32 / 192 |

L1 从 50% 降到 28% 是两笔：conv1 的权重小了 9 倍，x 的 staging 行数从 `midRows+2`
降到 `midRows`。腾出来的 L1 直接换成了更小的 `hb` —— 于是 `chunkTotal` 从 11
（`ho2=44` 的那个除数陷阱，见下面「geom11」一节）变成 22，**正好被 8 整除**。

实现上要认准每个「窗口跨度」属于哪一层，一共四处：

```
midRows = stride2*(hb-1) + kh2        一个 band 要几行 mid      —— conv2
xRows   = stride1*(midRows-1) + kh1   要灌几行 x                —— conv1
wSubMax = (wseg-1)*stride2 + kw2      一个列段要算多少列 mid    —— conv2
wInMax  = (wSubMax-1)*stride1 + kw1   要灌多少列 x              —— conv1
k1 = Ci*kh1*kw1                       k2 = Cout1*kh2*kw2
```

写串任何一处的后果都是**静默错数**（窗口少一行就少算一圈，多一行就读到上一个
band 的残留），所以 `mixed_kernel_windows_use_the_right_layer` 这条 UT 是按
「把 kh1 和 kh2 对调之后必须红」的标准挑形状的 —— 实测把两处对调，全套 31 条
host UT 里**只有这一条**会红。

### M 切到行内

M 分块的单位是**位置**（扁平的输出下标），不是行。一个子块可以从一行中间开始、
跨到下一行。这件事解开了两类以前无解的形状：

* **超宽 fmap** —— 一行 conv1 输出装不进 L0C 的（`align16(Wo1) × Cout1 > 65536`，
  比如 `Wo1 = 1788`、`Cout1 = 64` 要 114,688 个 int32，超 1.75 倍）。按行切必然无解。
* **行数凑不出 16 对齐的** —— 上一版要求每块的 `rows × Wo` 是 16 的整数倍，于是
  `Wo1 = 1788`（`gran1 = 4`）而 `Ho1` 只有 3 行时,`3 % 4 != 0`,死路一条。

离线扫 129,600 组形状 × dtype，接受数从 **94,076 涨到 112,440**。

靠的是两件事，都由 `tests/ut/op_kernel` 里的对齐探针钉住。探针本身是 CPU 仿真的
结论（3510 上 CANN 有对应断言而 5102 没有），**2026-09-10 由真机确认**：
`base_int8` / `base_fp16` 在 5102 上跑通，而它们的 conv1 子块正是
`[0,+829] [829,+829] … [3316,+828]` —— 起点和长度都不是 16 的整数倍。

* img2col 的 `mStartPt` / `mExtension` 不要求 16 对齐
* fixpipe 写 NZ 时 `mSize` 和 strip 跨距都不要求 16 对齐 —— 所以 conv1 把 `nzStride`
  显式传成 `midM`，和 conv2 img2col 算出来的 `l1H × l1W` 直接是同一个数

### Cout2 放开 16 对齐：L0B 的跨距是 align16(Cout)

这条和上面两条**没有关系**，是同一批改动带出来的另一个坑。L0B 里每前进一段 K，
跨距是 `align16(Cout)` 而不是 `Cout` —— FRACTAL_Z 的 N 维本来就补到 16，
`L0NZ2NZ` 也是按 16 行一组的分形搬过去的。`Cout1` 强制 16 对齐时两个数相等，
所以这处错法在 `Cout2` 放开之前一直看不出来；`Cout2 = 2` 时用 `Cout2` 去乘，算出
来的 L0B 地址既不对、又不落在 512 字节的分形边界上，上板报
`The CUBE instruction is abnormal`（`wide1790` 就是炸在这里）。`mmad` 的 `n` 同理
取对齐值，对照 `conv_iterate_base_impl.h:508` 的 `currentNL0Align`。

用例表里 `3x3 cout2=2 折K` / `3x3 cout2=18 折K` 两条专门钉这个。**关键是让
`tilesPerChunk2 > 1`** —— 只有一段 K 时偏移永远是 0，跨距取错也看不出来，而
小形状默认就是一段。

### 按 W 分核

分核的单位是 **chunk = 一个行带 x 一个列段**，`chunkTotal = N x nchunk x nwseg`，
`blockDim` 就是它（封顶到 aicNum）。

只有行带的时候，`Ho2 = 1` 的形状**一个核都分不出去**。5x1790 -> 3x1788 -> 1x256
那条上板量到 `Block Dim = 1`：mac 18.1us、mte1 15.5us，而两个 conv 单跑各自吃满核
时加起来只有 4.0 / 4.7us —— 同样的字节数、同样的带宽，差的就是分母。

切列之后每个 chunk 只算输出的一块矩形：

```
conv2 出列 [c0, c0+n)  需要 mid 列 [c0*s2 - padW2, (c0+n-1)*s2 - padW2 + kw)
conv1 出那些 mid 列     需要  x  列 [.. * s1 - padW1, ..                    )
```

两头和 `[0, Wo1)` / `[0, Wi)` 求交，交不到的部分就是**这一段自己的**左右补零 ——
和行方向的 `padT/padB` 是同一套算术。恒等式（UT 里逐 chunk 断言）：

```
(wSub + padL2 + padR2 - kw)/s2 + 1 == outCols
(wIn  + padL1 + padR1 - kw)/s1 + 1 == wSub
```

**L1 里放的就是这个子窗口**，所以两个 img2col 只要把 `l1W` 换成 `wIn` / `wSub`，
扁平 M 那一套原封不动 —— 一个 `midReal x wSub` 的矩形在 L1 里本来就是连续的。
5x1790 那条切成 8 段之后 L1 从 963 KB（92%）掉到 161 KB（15%）。

两处必须跟着改的地方：

* **fm 的 Dn2Nz 要一行一条。** 列子区间在 GM 里不连续（行与行之间隔着 `Wi`），
  而 `dstNzC0Stride` 仍然要按整块给，否则两条 C1 strip 会错位。整幅宽度时还是
  一条搞定，走的是原来那支。
* **conv2 的一段 fixpipe 不能跨行。** `y` 是 NCHW，一行写完就跳到下一行的第 0 列。
  所以输出按 `run` 走：整幅宽度时 `rowsPerRun = hb`（一个 run 覆盖整个 band，
  和切列之前逐字相同），切了列时 `rowsPerRun = 1`。

**切列是补救，不是优化。** 它要多算 `kw-1` 列的 halo，每段还要各重灌一次权重，
conv2 的一个 run 缩成一行之后 mmad 的 M 也变小。所以 `PickHb()` 是两趟的：第一趟
按老办法只挑 `hb`，**只要行方向已经喂得满核就到此为止**（老形状的分核方式因此一个
字都不变）；填不满核、或者一条 `hb` 都不成立时才走第二趟把 W 一起搜。

离线扫 112,896 组形状 x dtype：接受数 **83,880 -> 93,989**，其中 40,132 组切了列；
**改前能跑的一个都没退化**（逐组对比过）。

**怎么快速知道某个形状行不行**：harness 里的 `fc2d_geom` 直接回答，它调的就是算子
共用的那个 `PickHb()`，切没切列也一并打出来。

## 算子原型

**原型按 `ExtendConv2d` 重排和扩充**（`conv/extend_conv2d`）。

声明顺序为必要输入 `x/filters`、其他输入 `bias/scale/relu_weight`、输出 `y`、
必要参数 `dtype/bias_mask`、其他参数。其他参数沿用 ExtendConv2d 的卷积属性顺序，
`relu` 对应其 `enable_relu0/1`，放在 `enable_hf32` 之后。filters 仍声明为 DYNAMIC，
两张 filter 必须同时提供；其余三个 list 是否使用由 dtype 和属性决定，实例数仍为 2。

与 ExtendConv2d 相比，有两点需要区分：

* ExtendConv2d 是**一个卷积 + 两条 fixpipe 分支**，它的 `scale0`/`scale1`、
  `dtype0`/`dtype1`、`y0`/`y1` 编的是**输出分支**。
  本算子是**两个串联卷积 + 一个输出**，四个 DYNAMIC list 的 instance i 编的是
  **第 i+1 层卷积**。索引轴的含义不同。
* 两者都保留 filter 的真实逻辑 shape 和 origin format，权重 storage format 是
  FRACTAL_Z。本算子分别读取两层核的逻辑 H/W 和 Cout，不从物理 FZ 维度反推。
  支持的 filter origin format 为 NCHW、NHWC、HWCN；x/y 为 NCHW。

顺带一个值得知道的事实：**ExtendConv2d 已经声明支持 mc62**
（`op_kernel/CMakeLists.txt:13` 的 `COMPUTE_UNITS ascend950 ascend350 mc62`、
`extend_conv2d_mdc_tiling.cpp:25` 的 `NpuArch::DAV_5102`），而且 `conv_base.h` 里
那套 `NPU_ARCH_KEY_FUSE` 的 dtype 表里就有 fp16-x + int8-weight 那几行（A16W8）。
所以这不是把一个 950 独占的算子往我们平台上搬。

```
x            [N, Ci, Hi, Wi]                        float16 / int8   NCHW
filters      DYNAMIC，每层一张核                      float16 / int8   FRACTAL_Z storage，保留逻辑 shape/format
    [0]      [Ci/WC0*kh1*kw1,   Cout1/16, 16, WC0]
    [1]      [Cout1/WC0*kh2*kw2, Cout2/16, 16, WC0]
bias         DYNAMIC，每层一个                        float16 / int32
    [0]      [Cout1]      conv1 的；是不是真的 bias 由 bias_mask 的 entry 0 说
    [1]      [Cout2]      conv2 的；entry 1
scale        DYNAMIC，每层一张出口定标表                uint64（低 32 位是该通道 fp32 系数的位型）
    [0]      [Cout1]      conv1 出口（VREQ8）
    [1]      [Cout2]      conv2 出口；int8 出口是 VREQ8、fp16 出口是 VDEQF16
relu_weight  DYNAMIC，每层一张 ReLU 斜率表              float32
    [0]      [Cout1]      **恒不被读**，见下面「声明了但还不支持」
    [1]      [Cout2]
   ->
y            [N, Cout2, Ho2, Wo2]                   float16 / int8   NCHW
             dtype 由 dtype 属性决定
```

名字上的三处改动，都是跟房间惯例对齐（不是重新发明）：

| 轴 | 现在 | 上一版 | 房间里的情况 |
| :-- | :-- | :-- | :-- |
| per-channel 定标表 | `scale` | `quant` | 13 个算子叫 `scale`（5 个 conv 里 4 个）；叫 `quant` 的只有本算子 |
| 输出 dtype 属性 | `dtype` | `out_dtype` | 21 个算子叫 `dtype`，两个 `quant_conv` 兄弟还都把它排在第一位 |
| 「哪几层带 bias」 | `bias_mask`，**ListBool** | `bias_mask`，Int 位掩码 | 4 个算子用 `output_mask`（ListBool，一位一个被门控的端口） |

**四个 list 都恒长（每层一个实例），「这一层没有」不能用「list 短一截」表达。**
这不是设计选择，是三条实测结论把别的路都堵死了：

1. **DYNAMIC 输入的实例数不能是 0** ——
   `atc: Unsupported_Operator(EZ3002) ... the quantity of dynamic input[bias]
   should be larger than zero`
2. **0 元素张量不能占位** ——
   `atc: Invalid_Argument_Tensor_Input_Shape(E10011) ... Shape values must be
   positive integers`
3. **DYNAMIC list 中间不能留洞** —— 节点输入列表里给空串死在 GE 自己的 `Verify`
   上（`infershape_pass.cc:133`），我们的 infershape 根本不会被调到

所以：哪一层带 bias 由 `bias_mask` 说；哪张定标表会被读由 dtype 组合说；
哪层用斜率表由 `relu` 的模式说。没被选中的实例调用方也得给个张量，算子一次都不读
它 —— 全 fp16 通路那两个 `scale` 实例和**所有通路**的两个 `relu_weight` 实例就是
纯占位。

> 注意这三条约束只管 **DYNAMIC**。`OPTIONAL` 输入是可以真的缺席的
> （节点输入列表里给空串，`GetOptionalInputShape` 返回 `nullptr`），而且**空槽
> 可以在中间** —— 正是杀死 DYNAMIC 的那个形状。所以如果哪天觉得「调用方必须传
> 占位张量」这个代价不划算，把 bias/scale 改回编号 OPTIONAL 端口（ExtendConv2d
> 就是那么做的）能让 `bias_mask` 和占位张量一起消失，代价是融第三层卷积要动 IR。

其中 `WC0 = 32 / sizeof(filter element)`。A16W8 通路的两张 filter 都是 int8，
所以 `WC0=32`；x 自身的 Dn2Nz 搬运仍按 fp16 的 C0=16。

图输入 filter 使用逻辑 NCHW shape [Cout,Cin,Kh,Kw] 和 NCHW 数据，GE 在算子
输入处转换到 FRACTAL_Z。已经打包的低层调用必须同时提供准确的 origin shape/format
和 FZ storage shape，不能把物理 shape 当作逻辑 shape。kernel 继续读取 FZ 权重字节。
这个图入口会引入权重 TransData，性能需要对新 OM 单独测量。

harness 的 case ABI 升为 7：filter1/filter2 记录保存逻辑 NCHW 数据和 shape；版本 6
的预打包数据必须重新生成，旧 OM 也必须重新编译。输出逻辑通道数始终为真实 Cout2，
例如 Cout2=2 的结果不会因 FZ 补齐变为 16 个通道。

**kernel 入口是 8 个实参**（一个 DYNAMIC list 一个形参）：

```c
fused_conv2d(x, filters, bias, scale, relu_weight, y, workspace, tiling)
```

### 属性

**顺序就是属性下标**（按位置算，中间不能留空）。

| # | 属性 | 类型 | 必填 | 缺省 | 说明 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 0 | `dtype` | int | **必填** | — | y 的 dtype，取值就是 `ge::DataType`（fp16=1 / int8=2） |
| 1 | `bias_mask` | **list_bool** | **必填** | — | 每层一项，entry i = conv_{i+1} 带 bias |
| 2 | `strides` | list_int | 可选 | [1, 1] | `[stride1, stride2]`，每层 H/W 共用一个正整数步长 |
| 3 | `pads` | list_int | 可选 | [0, 0, 0, 0] | `[p1, p2]`，或 `[padH1, padW1, padH2, padW2]`；每层上下、左右分别对称补边 |
| 4 | `dilations` | list_int | 可选 | [1,1,1,1] | **声明了但还不支持**，非全 1 当场拒 |
| 5 | `groups` | int | 可选 | 1 | **声明了但还不支持** |
| 6 | `data_format` | string | 可选 | "NCHW" | **声明了但还不支持** |
| 7 | `offset_x` | int | 可选 | 0 | **声明了但还不支持** |
| 8 | `round_mode` | string | 可选 | "rint" | **声明了但还不支持** |
| 9 | `pad_mode` | string | 可选 | "SPECIFIC" | **声明了但还不支持** |
| 10 | `enable_hf32` | bool | 可选 | false | **声明了但还不支持** |
| 11 | `relu` | list_int | 可选 | [1, 1] | 每层一个 **ReluMode**，见下 |

#### 私有定标属性

`fixed_shift` 与 `a16w8_shift` 不属于公开原型，不出现在 OpDef、GE proto 或
binary 配置的公开属性表。参考 ExtendConv2d，由 `IMPL_OP_INFERSHAPE` 注册
`PrivateAttr`，上游解析或融合阶段写入 GE 节点，tiling 校验后写入
`fixedShift1/fixedShift2`，kernel 的数值语义保持不变。

| 私有属性 | 类型 | 注册缺省 | 语义 |
| :-- | :-- | :-- | :-- |
| `fixed_shift` | list_int | [42, 42] | 每层一个 A16W16 定标 S，范围 [0, 58]；conv2 保留原值 |
| `a16w8_shift` | int | 29 | A16W8 conv1 独立的 29 位定标，范围 [0, 29] |

ONNX 插件继续接受这两个同名配置，并通过 `SetAttr` 写入私有属性。省略时使用
上述注册缺省；非 ONNX 融合阶段也应写入同名属性。它们不由 shape/dtype 自动推导，
输入数值和部分和范围决定合适的定标值。静态 AscendC 编译的 `RuntimeAttrs` 顺序是：
12 项公开属性、SDK 注入的 `ascendc_op_para_size`（下标 12），再按注册顺序追加
`fixed_shift`（13）与 `a16w8_shift`（14）。SDK 保留项不属于公开原型，也不需要调用方
传入。共用的 `fused_conv2d_attrs.h` 显式预留该位置，与 ExtendConv2d 的
14 项公开属性、保留位 14、私有 shift 位 15 的约定一致。

Tiling 接受至少 15 项的静态布局（SDK 可继续追加运行时私有字段），或 13 项且两项私有配置均缺省的布局；
拒绝缺少 SDK 保留位的旧 14 项布局。`RuntimeAttrs` getter 不做类型校验，漏掉该位置
会把 SDK 的整数错误地当成 shift 列表。实际 ATC 已复现：图上仍显示 `[42,42]` / `29`，
序列化 tiling 却变成 fp16 的 `0/42`、A16W8 的 `2/42`。因此验证必须检查实际编译所得
`tiling_data` 的 `fixedShift1/fixedShift2`，仅检查图属性或手工属性 fixture 不足以覆盖此路径。

#### `relu` 是模式，不是开关

值就是硬件的 `ReluMode` 枚举
（`cann-9.2.0/.../utils/kernel_utils_mode.h:54`）：

```cpp
enum class ReluMode { NO_RELU = 0, NORMAL_RELU = 1, SCALAR_RELU = 2, VECTOR_RELU = 3 };
```

**今天 tiling 只放过 0 和 1，2/3 一律拒**（斜率还没在 kernel 里落地）。

为什么不做成「`relu` 布尔 + 另一个 `relu_weight_mask` 布尔」：那两个属性合起来
编码的正好就是这个四态枚举，而且会多出「`relu=false` 而 `relu_weight_mask=true`」
这种自相矛盾的状态。ExtendConv2d 用的是「`enable_relu` 布尔 + 斜率张量在不在 +
斜率长度」（`conv2d_v2_base_tiling_check_attrs.cpp:382-404`：absent → NORMAL、
len 1 → SCALAR、len > 1 → VECTOR），但我们的 `relu_weight` 是**恒长** DYNAMIC
list，表达不了「不在」，所以那套编码在这里不成立。

#### 必填 / 可选的判据

**缺省值对一个不知道这个属性存在的调用方是不是对的。**

`strides` 和 `pads` 有明确的缺省语义：省略表示两层卷积的步长均为 1，且两层均
不补边。需要其他几何时显式指定；该约定在 OpDef、GE IR、ONNX parser、InferShape
和 tiling 中保持一致。给了列表就必须合法：`strides` 正好两项且均为正整数，`pads`
正好两项或四项且均为非负整数；空列表、其他长度或超出 int 范围的值均拒绝，不能
当成省略来补默认值。

dtype 与 bias_mask 仍必填：

* `dtype` 漏传按 fp16 出口走，而「x int8 + y fp16」**恰好是合法的 s8f16 通路**
  —— 想要 int8 出口的调用方会静默拿到一个 fp16 出口的 om，conv2 的出口从 VREQ8
  变成了 VDEQF16，而 om 本身编得过去。
* `bias_mask` 漏传按「两层都有」走。而 bias list 恒长、调用方**必须**传两个张量，
  那两个占位张量的长度恰好就是 `Cout1`/`Cout2`（形状校验因此也过得去）—— 于是
  不想要 bias 的调用方会**静默多加一次 bias**。

公开 `relu` 的缺省是两层都做普通 relu。私有 `fixed_shift` 和 `a16w8_shift`
分别保持厂商在 5102 上的工作点与 A16W8 的定点范围，传值规则见上表。

**`fixed_shift` / `relu` / `bias_mask` 给了就必须正好一层一项，短列表不会被补成
缺省。** 那样调用方给的值会被悄悄丢掉，而这三个属性写错都不报错 ——
`fixed_shift` 会让累加器溢出、结果的符号退化成掷硬币；`relu` 多做一次只是把负数
钳成 0；`bias` 多加一次只是数值不对。（`pads` 容忍短形式是因为它的短形式有明确
语义：H 和 W 同值。这三个没有。）

#### `bias_mask` / `relu` 为什么能用 ListBool / 读得到

上一版这里写着「`ListBool` 在 OpDef 里声明得出来（`op_def.h:340`），但 tiling 侧
**读不到** —— `gert::RuntimeAttrs` 只有 `GetListInt` / `GetListFloat` / `GetBool`，
没有 `GetListBool`」。**那个结论是错的**，只查了有没有 `GetListBool` 这个方法名、
没查有没有别的路。走的是通用指针 + 手工转换：

```cpp
// norm/batch_norm_grad/op_host/batch_norm_grad_tiling_infer_base.cpp:362
auto outputMask = attrs->GetAttrPointer<gert::ContinuousVector>(PARAM_ATTRS_OUTPUT_MASK);
OP_CHECK_IF(outputMask->GetSize() != 3, ...);
auto outputMaskData = static_cast<const bool*>(outputMask->GetData());
enableDx = static_cast<bool>(outputMaskData[0]);
```

`layer_norm_grad_v3` 同样写法。整条链都通：UT faker 用
`AnyValue::CreateFrom<std::vector<bool>>`、onnx 插件用
`Operator::SetAttr(name, std::vector<bool>)`（`graph/operator.h:347`）、tiling 侧
用上面那个。所以 `bias_mask` 改成了 ListBool（和房间的 `output_mask` 同形，也不用
再做位运算）。

`relu` 反而**不能**是 ListBool —— 它现在是四态的 ReluMode，装不进布尔。

#### 「声明了但还不支持」那七个

tiling 侧 `CheckReservedAttrs` 逐个拒非缺省值并给明确报错，**不是静默忽略** ——
忽略会让调用方以为自己开了空洞卷积 / 分组卷积，而算子按 1 算，板上只表现为数值
不对。

先例就是 ExtendConv2d 自己：它的 `enable_hf32` / `enable_relu0` / `enable_relu1` /
`dual_output` 文档上都写着「Must be false」，拦在一个三行的
`CheckExtendConv2DUnsupportCase` 里（`conv_forward_infershape.cpp:1095-1099`）。
查过了：这种「保留属性」的成本就是**一个 guard 函数 + 一个下标常量**，不会串进
tiling 的其它地方。

一个警告：**CANN 自己给 ExtendConv2D 读 `enable_hf32` 的那条路是坏的。**
`EXTENDCONV_ATTR_ENABLE_HF32_INDEX = 8`（`conv2d_v2_tiling_utils.h:69`）声明了零
引用，唯一调用点无条件传 Conv2DV2 的 index 7（`conv2d_v2_base_tiling.cpp:377`），
而对 ExtendConv2D 来说 7 是 `pad_mode`、一个 String，被 `GetBool` 读。只因为
`GetConvParasHf32Mode` 在非全 fp32 时提前返回才没炸。这是「两张平行 index 表」
这种写法的典型腐烂方式 —— 本算子的属性下标只有一张 constexpr 表、零个裸
`GetInt(n)`，不会复现它。

#### 没有采纳 ExtendConv2d 的哪些东西

| 项 | 为什么不要 |
| :-- | :-- |
| `clip_value0/1` | **全仓是死的。** ExtendConv2d 自己只是把指针取出来打了条 debug log（`conv2d_v2_base_tiling_check_attrs.cpp:390,406-408`），不设任何 tiling 字段，arch35 kernel 里没有 clip 逻辑；`ClipReluMode::CLIP_RELU` 全仓一次都没被设过。MC62 虽然是唯一有真 clip SPR 的 arch（`dav_m510:29 set_fix_clip_relu`），但它**只能是标量**（`FixpipeParamsArch3510` 里没有 clip 张量指针），而且 `dav_m510:610-613` 断言 CLIP_RELU 要求 `preReluMode == NORMAL_RELU` —— clip 和斜率**互斥**。照搬它「out_channels or 1」的声明等于在原型上写一个硬件做不到的承诺 |
| `offset_w` | ExtendConv2d 文档写「未使用」，tiling 非空就拒。连它自己 proto 的文档块都把名字写成 `offset`（`extend_conv2d_proto.h:31` vs `:164`），照抄会把这个错一起抄过来 |
| `y1` / `dual_output` / `dtype1` / `enable_relu0/1` | 这些是「两个输出分支」的东西，本算子单输出。真要有「第二个输出」，它该是**中间张量**（conv1 的输出）而不是同一个卷积的第二条 fixpipe —— 那是另一张单子 |

`relu_weight` 则是**采纳了的**：硬件支持，而且 `preReluMode` 在 dav_m510 出现 26 次、
在 dav_3510 和 dav_c220 是 0 次，`set_relu_alpha` 只有 dav_m510 有 —— **MC62 是全仓
唯一真正实现它的 arch**。落地时还有三件已经查清的事，记在
`op_host/fused_conv2d_def.cpp` 的 `relu_weight` 声明处。

### A16W8 目标 shape 的 tiling

目标 shape 两层都是 3×3、stride=2、pad=1、dilation=1。按 5102 的 1 MiB L1
约束，host tiling 选择：

```text
hb=4, nwseg=1, chunkTotal=22, chunksPerCore<=3
midRows=9, tileK1=32, tileK2=32
l0bChunks1=1, l0bChunks2=2   # geom13：conv2 的整套权重装得进整个 L0B 但装不进半个 -> 两段 ping-pong
L1=1,019,904 / 1,048,576 bytes
```

这是全宽行带，不切 W，因此没有列 halo，也不会把 conv2 的输出拆成逐行 Fixpipe；
22 个 row-band 均匀分给 8 个 AIC，每核 2～3 个 chunk。两张 filter 各自在对应卷积
相位整套驻留 L0B（共享同一 L0B，非同时驻留）；每个 band 的 x、int8 mid、bias 与
两张 per-channel scale 表都在 L1 内完成复用。
CPU 仿真环境按 512 KiB L1 建模，会保守退化为 `hb=1, nwseg=1, chunkTotal=88`；
测试分别钉住仿真几何与板侧 1 MiB 策略，避免把仿真资源上限误当成硬件策略。

### L0B 双缓冲：权重的 L1->L0B 和上一段的 mmad 同时在飞

geom13 之前，**L0B 是整个 kernel 唯一一个单缓冲的级**。`l0bFree` / `l0bReady` 是
`SEvent`（单 ID），`L0NZ2NZ(l0b, ...)` 的目标没有槽号，于是每个权重段的边界都是一条
硬串行：

```
[上一段的 MMA 退休] -> l0bFree -> L0NZ2NZ 灌一整块 -> l0bReady -> [下一段的 MMA 发射]
                                  ↑ 这段时间 CUBE 完全空
```

`bb_Conv_179_Conv_184`（x[4,256,16,24] int8、两层 3x3）上这笔有多大：

| | |
| :-- | --: |
| 每核灌载 | (9+9) 段 x 65,536 B = 1,179,648 B |
| 折合（MTE1 190 B/cyc @1.6 GHz） | **3.88 us** |
| 实测 `mac_exe_time` | 22.447 us |
| 纯 MMA 发射（29,952 tile-op @1.6 GHz） | 18.72 us |
| **差** | **3.73 us** |

3.73 对 3.88，差 4%。**停顿藏在 `mac_exe_time` 里面** —— profiler 把 MMA 等操作数的
时间算进了 cube 忙时，所以从六管数据上看 MTE1 像是「被完全遮住」，实际它正卡在
mmad 之间。chrome://tracing 上看就是 CUBE 行那些等间距的白隙。

geom13 的做法：**让每段只占半个 L0B**，第二个槽就能同时装下一段。

* `PickL0bChunks` 先按 `L0B_SLOT_BYTES = L0B_BYTES / 2` 找段；装不下才退回整个 L0B、
  单缓冲（`l0bPP* = 0`，逐字退回 geom12）。**ping-pong 是性能优化，不该让任何一个
  本来能过的形状被拒。**
* `l0bFree` / `l0bReady` 换成 `DEvent`。**信用账一个字没改** —— 每个 band 仍然净取一个
  `l0bFree`，由 chunk 循环末尾那条 `set()` 归还，所以 DEvent 的 wait/set 计数逐 band
  配平、两个 ID 的奇偶不会错位。
* 段环里 mmad **落后灌载一段**：本轮灌第 `l0bLoadChunkIdx` 段，发的是第 `l0bMadChunkIdx = l0bLoadChunkIdx - lag` 段的 mmad。

**故意不动 `PickTileK` 的 `ckMax`**（它仍按整个 L0B 算）。把 ckMax 也减半会让一部分
形状换 tileK（`62.0_199.0` / `192_295` 的 128 -> 64、`460_462` 的 192 -> 96），而 tileK
变了 mMax 跟着变、M 子块数跟着变 —— 等于顺手改了几何。代价是 15 个（层, 用例）对
因为一个 tile 就超过半个 L0B 而退回单缓冲。

34 个板上形状实测：`hb` / `nwseg` / `chunkTotal` / `blockDim` / `chunksPerCore` /
最忙核 tile-ops / 滚动档 **全部逐字不变**，只有段数和段长变；`49.0_54.0` 和
`179_184` 的 `l1Used` 还降了（滚动权重缓冲跟着段长减半）。68 个（层, 用例）对里
38 个开了 ping-pong，模型估算可回收 40.55 us（`179_184` 上 3.66 us = 10.2%）。

**一条让路规则。** `MakeFmLoadSpec` 的通道流式加载要求 `l0bChunks1 == 1`，而
ping-pong 会把 conv1 折成两段。两者只能要一个：流式加载省的是一整笔 fm 的 GM 读，
ping-pong 省的是一次 L1->L0B（几十 KB，而且走 MTE1 不是 MTE2）。前者大一个量级，
所以 `nwseg > 1` 时 conv1 退回单段。只有靠切列才放得进 L1 的极宽形状会走到这里，
34 个板上形状全是 `nwseg == 1`、一个都不受影响。

**正确性是怎么钉住的。** 把 `l0bSrc1` 改成常量 0（两个槽落到同一块）之后，
`int8_all_shapes_bitexact` 和 `s8f16_all_shapes_bitexact` 两条数值测试立刻变红 ——
各 38 个形状逐位比对，踩到别的段的权重藏不住。

### 常驻权重也按段灌：第一条 mmad 不再等整套 w1 落地

L0B 双缓冲把 **mmad 之间**的空隙接上了之后，179_184 剩下的最大一块暴露开销挪到了
**开头那笔 MTE2**：前缀里有一条阻塞的整套 `GM2L1(w1l1, w1, …)`，而且排在
`PipeBarrier<PIPE_ALL>` 之前 —— 于是第一条 mmad 要等**全部** w1 落地。

```
179_184  conv1 权重  align16(256) x (256*3*3) x 1B = 589,824 B  ->  3.07us
         第一条 mmad 真正需要的  第 0 段 32,768 B        ->  0.17us
```

整套常驻这件事本身是对的（权重读很多遍，滚动反而要重读），错的是**一次发完**。
现在改成按 L0B 段发，和「按段滚动」那一支共用 `wReady` / `wFree`，两点不同：

* **L1 落点是各段各自的位置** `w1l1[c * segElems]`，不是滚动那两个槽。常驻不覆盖，
  所以段与段之间没有写后写的冲突；
* **整个 kernel 只发一轮**。第一遍 `l0bLoadChunkIdx` 扫过去的时候逐段等（`landing`），扫完
  `w1DoneCnt == l0bChunks1` 之后整套已经在 L1 里，后面每一遍（`conv1MTileIdx` /
  下一个 chunk）直接读，一条事件都不发。

`l0bChunks1 == 1` 时一段就是整套，拆不出东西来，保持原样一次灌完。

发射的位置是刻意的，**排在 fm 后面、w2 前面**：

* 在 fm 后面 —— MTE1 的第一条是 `L0NZ2NZ`、第二条才是 `img2col`，而 `img2col` 等的
  是 fm。把权重抢到 fm 前面，`img2col` 就晚一个段的时间，第一条 mmad 反而不会更早
  （它两个操作数都要）；
* 在 w2 前面 —— MTE2 是**顺序**流水。整套 w2 排在前面，第一条 `L0NZ2NZ` 就得等完
  一整套 w2，和 `delayW2` 那段注释说的是同一件事。

#### 为什么 `wFree` 不能省

`wFree` 在滚动那一支里的作用是「这个槽可以覆盖」，而常驻各段各自的位置、谁也不覆盖
谁 —— 看上去就不需要它了。**不对。** 它真正挡住的是：MTE2 跑到 MTE1 前面两段以上，
把 `wReady` 的同一个 ID 连 `set` 两次。`DEvent` 是两个二值 flag 轮换，第二次 `set`
落在一个已经置位的 flag 上，**丢掉**，于是后面某个 `wait` 永远等不到。表现是 8 个核
整齐停在同一条指令上、报 aicore timeout。

这类错 **CPU 仿真一条都看不见**（它不建模 set/wait 的信用），所以判据不在 UT 里，
在一个离线重放工具里：按 `DEvent` 的真实语义把 MTE2 / MTE1 两条顺序流水交错跑一遍，
查三件事 —— 没有「连 set 两次」、没有两条都卡住的死锁、收尾回到初值（`wReady` 归零、
`wFree` 两个信用，这样 conv2 才能接着用同一对事件）。34 个板上形状全过，其中 19 条
走新路径；把 MTE2 侧的 `wFree.wait()` 去掉再跑，**恰好**那 19 条变红、另外 15 条不动。

账（每个 `l0bLoadChunkIdx` 第一遍）：

```
wReady   2(头) + (l0bChunks1-2)(尾) 个 set   对   l0bChunks1 个 wait
wFree    2(头) + (l0bChunks1-2)(尾) 个 wait  对   l0bChunks1 个 set
```

**几何一个字节都没动** —— 没有新的 tiling 字段，`FC2D_GEOM_REV` 不变，blob 长度不变。
这是纯 kernel 侧的发射顺序改动。段落点是否精确盖满整套权重由 host UT
`accepts_every_generalised_shape` 里那条 `l0bChunks * l0bChunkK == k` 钉住（94 组
形状 x dtype 全查）；数值本身由 kernel UT 的 38 形状逐位相等覆盖 —— 段偏移写错的话
它第一个红。

### L0C 双缓冲：conv1 的 fixpipe 和下一个子块的 mmad 同时在飞

原来 conv1 一个 M 子块的账是「mmad… -> 排空 -> fixpipe -> 排空 -> 下一个子块的
mmad」：`fixFree` 只有一个信用，L0C 只有一块。`a16w8_target` 上板量出来 fixpipe
那条管 **9.14us 一点都没被盖住**（total 61.85us）。

现在 conv1 的子块在**两个 L0C 槽**之间乒乓，`fixFree` / `fixReady` 各两个事件 ID：
子块 i 的 fixpipe 在读槽 `i&1` 的同时，子块 i+1 已经可以往另一个槽发 mmad。
CANN 自己的 conv2d_v2 就是这么做的（`conv_iterate_impl.h:907-910` 的
`cl0PingPongFlag` + `L0C_HALF_SIZE`，由 `pBufferFlag & 0x04` 开关）。

**只有装得下才开，装不下一个字节都不改**（`shape.h` 里的 `l0cStride`）：

| | mMax1 被谁限住 | l0c1 = align16(mMax1)·align16(cout1) | |
| :-- | :-- | --: | :-- |
| `a16w8_target` | **L0A 一槽**（A 是 fp16，32 KiB 只装 512 个位置） | 512·64 = 32,768 | 两个槽刚好 = L0C，**开** |
| `base` / `base_bias` / `wide1790` | L0C 自己 | 1024·64 = 65,536 | 装不下两个，**退回单缓冲** |

所以这条路对目标 shape 是**免费**的 —— mMax 不动、M 分块数不动、一条指令都不多；
而真机上原有的三条 int8/fp16 形状走的是单缓冲那一支，指令流逐字不变（kernel
在循环之前永久扣住一个 `fixFree` 信用，把可用信用从 2 收回 1）。

conv2 不乒乓：它的 `l0c2` 可以比一个槽更宽（`a16w8_target` 是 40,960 > 32,768），
所以它仍然坐在槽 0、一次占掉**全部**槽的信用。它每个 chunk 只有一两条 fixpipe。

`tests/ut/op_kernel` 里两条「1x1 超宽」形状分别钉住这两支 —— 加它们之前**整张表
的 conv1Tile.n 全是 1**，「一个子块的 fixpipe 和下一个子块的 mmad 重叠」这件事一次都没
被走到（`PickHb` 的代价函数总挑最小的 midRows，所以只有把图拉宽才切得出多个子块）。

### 什么形状值得融合 —— 20 对真机数据

2026-09-18 拿一个真实网络的 **20 对**背靠背 A16W8 卷积上板量了一遍（融合版 + 两个
卷积各自单跑，六条管线全量）。这一节的数字都来自那一次。

#### 先把尺子标准

cube 一周期发一条 mmad，**一条 mmad 吃多少 K 取决于 A 侧的宽度**：

| A 侧 | mmad | 一条指令的 MAC 数 |
| :-- | :-- | --: |
| int8 | 16x16x32 | 8192 |
| fp16 | 16x16x16 | 4096 |

标定：`bb_Conv_179_Conv_184` 单跑的两个 int8 卷积一共 221,184 条 tile-op，8 核均分
27,648 条，实测 `mac_exe_time` **20.179us** —— 正好 **1.370 GHz**，也就是说那两个
卷积跑在 **cube 峰值（8 x 8192 x 1.37G = 89.8 TMAC/s）的 100%** 上。
（早先 README 写的 "~1.1GHz / 72 TMAC/s" 是拿 `total` 当 `mac` 算的，偏低。）

还有两条从这批数据里读出来的：

* `mac_exe_time` 是**最忙那个核**的 cube 忙碌周期 / 1.37GHz，不是全部核的平均。
* **A16W8 的 conv1 花两倍的 cube 时间**：它的 A 是 fp16 的 x，走 16x16x16 那一支。
  这不是实现选择，是 cube 的属性 —— 单独跑一个 a16w8 conv1 也一样。conv2 的 A 是
  int8 的 mid，走 32 那一支。

`CoreCostCycles()`（共用头里）就是按这把尺子写的模型，五条管线求和（为什么是求和不是取大见下一节）。20 个形状
上的误差是 **-13% ~ +1%**。

#### 数据

「峰值%」= 单跑那两个卷积做到了 int8 cube 峰值的百分之几。

| 形状 | 单跑 | 融合 | 比 | 单跑 mac | 融合 mac | 峰值% | 模型 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `132_134` | 182.43 | 87.42 | **0.48** | 72.20 | 64.04 | 42% | 68.8 |
| `446_448` | 32.09 | 26.25 | **0.82** | 25.31 | 18.85 | 46% | 20.6 |
| `2.0_4.0`(=`a16w8_target`) | 68.28 | 56.02 | **0.82** | 44.72 | 38.38 | 39% | 42.2 |
| `452_454` | 21.54 | 17.81 | **0.83** | 12.07 | 9.95 | 48% | 9.7 |
| `460_462` | 20.41 | 17.47 | **0.86** | 5.09 | 5.99 | 28% | 8.1 |
| `448_450` | 34.14 | 30.10 | **0.88** | 26.78 | 19.17 | 46% | 18.9 |
| `450_452` | 30.83 | 28.28 | **0.92** | 20.60 | 19.26 | 48% | 18.8 |
| `458_460` | 18.64 | 17.81 | **0.96** | 7.16 | 8.44 | 35% | 7.9 |
| `162_167` | 56.51 | 58.62 | 1.04 | 50.76 | 42.87 | 60% | 42.0 |
| `184_189` | 59.40 | 67.21 | 1.13 | 49.93 | 45.02 | 61% | 43.7 |
| `62.0_199.0` | 14.92 | 17.19 | 1.15 | 2.96 | 5.47 | 87% | 5.6 |
| `456_458` | 15.44 | 18.12 | 1.17 | 7.88 | 7.90 | 39% | 7.3 |
| `192_295` | 12.50 | 14.79 | 1.18 | 5.26 | 7.08 | 85% | 6.7 |
| `454_456` | 16.02 | 19.35 | 1.21 | 9.93 | 11.80 | 46% | 11.6 |
| `32.0_37.0` | 42.29 | 60.39 | 1.43 | 36.31 | 42.22 | 48% | 71.5 |
| `22.0_27.0` | 28.59 | 45.36 | 1.59 | 23.99 | 33.28 | 48% | 59.1 |
| `152_157` | 25.47 | 41.95 | 1.65 | 21.10 | 32.15 | 96% | 32.0 |
| `179_184` | 27.39 | 47.81 | 1.75 | 20.18 | 34.02 | 100% | 33.6 |
| `49.0_54.0` | 30.91 | 62.92 | 2.04 | 23.68 | 42.65 | 49% | 42.0 |
| `54.0_59.0` | 37.71 | 79.11 | 2.10 | 23.96 | 51.40 | 72% | 50.5 |

`22.0_27.0` 那一行的 geom9 后来上板量了，结果是**退了 9us**（45.36 -> 54.40）。
下一节就是这件事。

### 代价函数为什么是「求和」不是「取大」—— 一次真机回退换来的

geom9 把 `PickHb` 的代价函数换成了 `max(cube, MTE1, MTE2)`，在 `bb_Conv_22.0_Conv_27.0`
上选了 `hb=11 nwseg=2`（切列，chunkTotal 正好铺满 8 个核）。六管对照：

| | geom8 `hb=4 nw=1` | geom9 `hb=11 nw=2` | |
| :-- | --: | --: | :-- |
| mac | 33.276 | **22.546** | cube 确实省了 10.7us，这一半的预测是对的 |
| fixpipe | 3.887 | **11.206** | geom9 **完全没有这一项** |
| mte2 | 5.016 | **12.034** | geom9 **低估一倍** |
| mte1 | 13.037 | 15.064 | |
| scalar | 5.680 | 7.380 | geom9 也没有这一项 |
| **total** | **45.360** | **54.400** | |

`max` 的毛病就在这里：**漏掉一项，它就被骗过去。** 它只看见 cube 从 33.6 降到
22.5，就选了后者。

切列会**同时**打碎三样东西，而 geom9 只给第一样定了价、还定错了：

1. **MTE2 读**：`currentBand.wIn != wi` 时 `LoadFmChannels` 落到逐行慢路，每行每通道一次
   跨步读。这里是 15 x 128 = 1,920 次 84 字节。geom9 按**字节**定价（20 B/cyc），
   而它实际是按**请求数**走的 —— 每次约 8 个周期的固定开销。
2. **fixpipe 写**：`rowsPerRun` 变 1、`nRun` 变 `hb`。而且 y 是 NCHW，**一条 run
   要对每个输出通道各发一次 GM 写**，每次只有 `mRun * 2` 字节连续。geom8 是
   2 x 1 x 128 = 256 次 640 字节，geom9 是 11 x 1 x 128 = **1,408 次 80 字节**。
3. **mmad 的 M**：`mRun` 从 320 缩到 40（补零到 48）。

geom10 的三处改动：

* **fixpipe 进代价函数**，conv1 写 L1（纯带宽）和 conv2 写 GM（按输出通道发请求）
  分开定价。
* **MTE2 要算权重**。19 个实测点里 **14 个是权重主导**的 —— `460_462` 的权重
  1008 KB 对 fm 58 KB，而 geom9 只算了 fm。加上之后这 14 个点落在实测的
  0.94 ~ 1.20 倍之内。权重是**每个核读一次**（内核前导里的 `GM2L1`，
  `w*Stage == 0` 时整套常驻 L1），不乘 `chunksPerCore`。
* **代价从取大改成求和**。求和对每一条管线单调，漏一项只会让代价整体偏低一个
  常数，不会让排序翻过来。它确实高估了重叠（实测 `total / sum(五管)` 在 0.47 到
  0.83 之间），但**这是排序函数，不是时间预测器** —— 一致的倍率偏差不影响选择。

geom10 在 `22.0_27.0` 上选 `hb=2 nwseg=1`：不切列，`chunkTotal=22` 铺满 8 个核、
每核 3 个。20 个 bb 形状里只有它和 `32.0_37.0` 变了，其余 18 个和 profile.json 的
24 个板上形状/dtype 组合**逐字不变**（含 `a16w8_target`）。

### geom11：不要拿 ±30% 的模型去分 0.36% 的差

geom10 给 `22.0_27.0` 选的是 `hb=2 nwseg=1`，而它赢实测过的 `hb=4`（45.36us）只赢
**0.36%**（80,965 对 81,259 周期）—— 这个代价函数自己在 20 个形状上的 `meas/pred`
跨度是 **1.38 倍**。用 ±30% 的模型去分 0.36%，是 geom9 翻车的同一类局面。

更要紧的是一次敏感度检查：**反切列的壁垒是联合承重的，两根柱子都很薄。**

| 拿掉什么 | `hb=4` 对 `hb=11 nw=2` |
| :-- | :-- |
| 什么都不拿 | `hb=4` 赢 13.6% |
| 删掉整个 fixpipe 项 | `hb=4` 只赢 **1.8%** |
| 再把 `MTE2_ROW_REQ_CYC` 从 8 降到板上反推的 6.55 | **`hb=11 nw=2` 反赢 1.9%，回退重演** |

而 fixpipe 的三个系数是**不可辨识**的：两个独立的最小二乘在同一函数形式上分别解出
GM 字节项系数为**负**和 **1927 B/cyc**，符号随加权翻转。全部 21 个实测点里只有
**一个** `nwseg > 1`。

geom11 因此加了两条**没有数据支持、只降风险**的护栏，外加一条有数据支持的修正：

* **A1（数据支持）** MTE2 里滚动权重的重读倍数从一刀切 `×2` 改成「消费它的 M 子块
  数」（w1 乘 `conv1Tile.n`，w2 乘 `nRun*conv2Tile.n`）—— 和 MTE1 里那个倍数本来就是同一条规则，
  同一个函数里两种算法总有一种错。MTE2 这一管的相对误差 RMS 从 **29.9% 降到 15.9%**
  （`179_184` 从 +74.6% 降到 −8.4%），而且**不改变任何一个形状的选择**。
* **B1（护栏）** 2% 近似并列带里改用确定性键裁决：`chunksPerCore 小 → nwseg 小 → hb 大`。
  `chunksPerCore` 小优先的理由是：模型里唯一剩下的结构性歧义（常驻权重每核读一次还是每
  chunk 读一次）在 `chunksPerCore` 上单调，取低 `chunksPerCore` 等于选那个「在两种假设下都成立」的候选。
* **B2（护栏）** `nwseg > 1` 要比最好的 `nwseg == 1` 便宜 **≥20%** 才进候选集；
  **没有合法的 `nwseg == 1` 时无条件放行**（`wide1790` 那条 L1 救命通道）。20% 的
  来历：唯一能量的那次 A/B 上，模型说切列贵 13.6%、板上贵 19.9%，**模型低估切列
  惩罚 6.3 个百分点**，20% 约是三倍余量。它是唯一一条不依赖上面那两个定不住的
  常数的壁垒。

结果：20 个 bb 形状里 **19 个选中的就是上过板的那个几何**（geom10 是 18 个），
profile.json 的 28 条配置**逐行不变**。158 万点合成网格上没有任何形状从能跑变不能跑。

仍然有一个盲区：**`32_37` 选的 `hb=2` 没上过板**（模型说比实测的 `hb=4`/60.39us
便宜 10.6%，逐管外推 55.4us）。这是目前最大的单点风险。

**这次的结构性修复不在代价函数里，在测试里。** geom9 出事的真正原因是：换代价函数
的时候没有任何一步检查过「它在已有的实测点上还排得对不对」—— 只验了它选出来的
几何的 cube 项，而 cube 恰好是它唯一算对的那一项。现在
`cost_function_matches_measured_ranking` 这条 UT 直接把真机实测的排序钉住：
`22.0_27.0` 的 `hb=4 nw=1`（45.36us）代价必须低于 `hb=11 nw=2`（54.40us）。
谁再动 `CoreCostCycles`，这条先红。

#### 结论一：分界线是「单跑离 cube 峰值有多远」

`total/mac` 在好用例和坏用例里是一样的（1.3~1.5），**重叠度不是区别所在**。区别全
在 `mac` 本身，而它可以精确分解：

```
融合 mac / 单跑 mac  =  (融合的 cube 下界 / cube 峰值下界) x (单跑做到的峰值%)
```

第一项对这里几乎所有 3x3 形状都是 **1.6 左右**（conv1 的 fp16 penalty 2x 乘上它占
总 MAC 的份额，再乘 band halo 的 1.1）。所以整件事由第二项决定：

* 单跑只做到峰值 **28%~50%** -> 融合赚（`132_134` ... `450_452`，8 个全在这一档）
* 单跑做到 **60% 以上** -> 融合亏（`162_167` 60% 起，一路到 `179_184` 100%）

换句话说：**CANN 的单算子在这个形状上调得越好，融合越没戏。** 这不是可以优化掉的
——`179_184` 的两个卷积已经跑在 cube 峰值上，任何多出来的 cube 工作都是净亏。

#### 结论二：算术强度**不是**好判据（推翻上一版）

上一版 README 写「算术强度是最好的单一判据」。这批数据直接否掉了：

| 形状 | 算术强度 | 融合下界 / 不融合下界 | 实测比 |
| :-- | --: | --: | --: |
| `460_462` | 最低的一档 | 3.92 | **0.86（赚）** |
| `458_460` | 同上 | 1.81 | **0.96（赚）** |
| `452_454` | 低 | 1.17 | **0.83（赚）** |
| `152_157` | 中 | 1.06 | 1.65（亏） |

按 cube 下界算，`460_462` 应该亏 3.9 倍，实测赚 17%。原因在 `total` 和 `mac` 的差：
它单跑 20.41us 里只有 5.09us 是 cube，剩下 15.3us 是**每个算子各自的固定开销**
（标量、启动、尾块）。融合把两次固定开销并成一次，省下来的比多算的 cube 还多。
这一档形状（cube 只占 total 的四分之一）**越小越该融**，和算术强度正好相反。

#### 所以 tiling 现在仍然不判断值不值 —— 而且**暂时也不该判断**

判据本身是有的（上面的分解），但它需要两个 tiling 拿不到的量：

1. **单跑那两个卷积会做到峰值的几成** —— 从 28% 到 100%，这是 CANN 另一个算子的
   实现质量，形状里读不出来。
2. **算子的固定开销** —— 小形状上它是决定性的，而它不是形状的函数。

拿一个只看 cube 下界的判据去拒形状，会把 `458_460` / `460_462` 这两条**实际在赚**
的拒掉。所以这个缺口是有意留着的：写错方向的判据比没有判据更糟。

要补的话，正确的做法是让上层（图优化/调优器）拿实测数据决定融不融，tiling 只回答
「装不装得下」。

## 实现要点

### 几何只有一份，而且算在 host 上

`op_kernel/fused_conv2d_shape.h` 是**唯一**的几何出处：`DeriveWithHb()` 从形状推出
L1 地址表、两张 M 分块表、K 切分、L0B 折几段。**只有 host 的 tiling 调它**，
算完用 `Flatten()` 摊成 `FlatGeom` 逐字段下发；kernel 把每个字段读成 `const` 局部量
直接用，一次除法都不做。

这不是风格问题。更早的一版 host 和 kernel 各写一份 `HB`，改 kernel 时漏了 host 那份，
tiling 发下「一共 8 个 chunk」而 kernel 按自己的 24 个分带 —— 每个核只算了 1/3，
输出正好写了 1/3，上板才发现；而 tiling UT 里断言的还是错的那个 8，全绿放过。

**为什么不让 kernel 自己再推一遍。** 上一版就是那样的（两边同一个 `DeriveWithHb()`，
功能上完全等价），上板量出来 **scalar 时间 3.8us -> 18.9us**：

| 上一版每次 launch 在 device 上做的 | 现在 |
| :-- | :-- |
| 两轮 `PickTileK`，各试几十个候选、每个候选四五个整数除法 | host 做完，发一个 `tileK` |
| 两轮 `PickL0bChunks` | 同上 |
| 逐 band 跑一遍合法性校验 | host 做完 |
| 每个 chunk 现搭两张 129 个 int 的分块表，按值返回 516 字节 | 三个标量 + 两次乘法（`TileSpec` / `TileRows` / `TileRow0`） |
| 一次 launch 五百多个标量除法 | 每个 chunk 三个（`MakeTileSpec`），加起来个位数 |

留在 device 上现算的只有逐 band 的窗口算术（四个 pad、行数、conv1 的 M 分块）——
它随 chunk 变，本来就不是常量，而且只有加减乘。见 `MakeBandLite()`。

字段清单只有一张：共用头里的 `FC2D_FLAT_FIELDS`。tiling 的下发、kernel 的解包、
kernel UT 那份手抄的 tiling 结构体、tiling UT 的解码镜像，四处都由它展开 ——
漏一个字段或写错一个名字都编不过，不会变成「读到相邻字段的值、不报错只算错」。

### img2col：一次性上下文 + 每条指令只改三个字段

第二笔 scalar 开销在热路径上。上一版每条 `img2col` 前面都要重做：

* `SetFmatrix`（l1H / l1W / 四个 pad 打成一个 64 位寄存器）
* `SetLoadDataPaddingValue`
* `SetLoadDataRepeat`
* 填满一个 `LoadData3DParamsV2`（二十多个字段）
* 然后 `LoadData` 内部**又**发一遍 `SetFmatrix` 和 `SetPadding`
  （`defaultConfig = {true, true}`，见 `kernel_operator_mm_base_impl.h:175`）

形状写死的时候这些全是立即数，编译器折成两三条 `set_*`；形状变成运行期参数之后，
每条指令前面就多出五组寄存器打包，而一个核一个 band 要发一百多条 `img2col`。

现在拆成 `LOAD3D_BEGIN`（每个相位一次：一个 band 的 conv1、一个 band 的 conv2）和
`LOAD3D_RUN`（每条指令只改 `mExtension` / `mStartPt` / `kStartPt` 三个 16 位字段），
走 5102 的 bitmode 入口 `LoadData<A2, A1, T>(dst, src, Load3DBitModeParam)` ——
那条入口不碰 fmatrix / padding，正是为这种用法准备的，CANN 自己的 arch35 conv
就是这么写的（`conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h:110`）。

安全性：整个 CANN 9.2.0 的 m510 分支里写 `set_fmatrix` / `set_padding` /
`set_l3d_rpt` 的只有三个函数，L0B 的 load2d、DataCopy、Fixpipe 都不碰它们；而每个
`LOAD3D_BEGIN` 前面要么是 `PipeBarrier<PIPE_ALL>`（chunk 边界），要么是
`midReady.wait()` —— 改这三个寄存器时上一个相位的 img2col 一条都没有在飞。

两项合起来，device 侧的静态指令数 **5096 -> 2271**（fp16；int8 5051 -> 2223）。
静态指令数不等于 scalar 耗时 —— 真正的数字要上板量。

### 融合点的布局恒等式

conv1 的 fixpipe 把 mid 写成 NZ，conv2 的 img2col 把它当一张平铺的 NC1HWC0 图读。
两者是同一批字节，而且**不要求** `midReal × Wo1` 是 16 的整数倍。上一版靠共用头里的
`gran1` 强制这条行粒度；M 切到扁平位置之后那个机制整个去掉了（`MakeTileSpec` 的 `gran`
实参现在恒为 1），对应的 `RJ_HB_GRAN` / `RJ_MID_GRAN` 两个拒绝码也已经删除。

### band 的 pad 都是运行期的

`padB2` 不恒为 0。上一版按固定形状证明过「最后一个 band 正好贴着 conv1 输出的底边」，
那只在 `pad2 <= (Ho1 + 2*pad2 - kh) % stride2` 时成立 —— `stride2 = 1` 就永远不成立。
所以四个 pad 全部现算。

## 验证

```bash
bash build.sh -u --ophost   --ops=fused_conv2d --soc=mc62 --ut_mode=fast -j8
bash build.sh -u --opkernel --ops=fused_conv2d --soc=mc62 --ut_mode=fast --ut_timeout=1800 -j8
bash build.sh          --ops=fused_conv2d --soc=mc62 -j8     # 出包（设备侧编译）
```

**四条通路在 CPU 仿真里的数值覆盖不同，这一点必须先说清楚：**

- **int8 通路数值可验，而且是逐位可验。** `s8×s8→s32` 的 mad 和 `int32→int8` 的
  fixpipe(VREQ8) 在 CANN 的 CPU 模型里都有实现，整条链能跑完并和 golden 逐字节比。
  `int8_all_shapes_bitexact` 在 47 个泛化形状上做这件事。
- **fp16 通路数值验不了。** f162s32 在这个 CANN 里根本没有 CPU 模型 —— 翻遍所有
  `libcpudebug.so`，int32 目的的 mad 只配 int8 源。符号能链上（stubreg 里有同名追踪桩），
  但注册表槽为空时**静默跳过**。所以 `MMAD` 在仿真下遇到 half 操作数时显式跳过并计数，
  而不是假装算。`fp16_all_shapes_plumbing` 因此只验「输出一个都不漏写」。
  **fp16 的数值必须上板验**（harness 的 `fc2d.py`）。
- **A16W8 混合通路也没有完整 Cube 数值模型。** 目标 shape 会完整执行所有搬运、
  事件、两张 scale 表、两次 Fixpipe 和输出覆盖；conv1 的 f16×s8 MMAD 在 CPU 仿真中
  显式跳过。`per_channel_vreq8_to_l1_nz` 另行构造已知 L0C 累加器，逐元素验证
  per-channel VREQ8 数值及 NZ 布局。完整卷积数值仍需上板验证。

四条通路共用同一套搬运框架、L1 地址表和分带逻辑；元素宽度、C0、filter 布局与
Fixpipe 模式由各通路参数化。int8/s8f16 的逐位相等验证了泛化 shape 的数值和寻址；
fp16 与 A16W8 测试覆盖各自独立的 strip、scale 表和输出路径。

| 测试 | 覆盖 |
| :-- | :-- |
| `int8_all_shapes_bitexact` | 47 个形状，整条链逐位相等 |
| `s8f16_all_shapes_bitexact` | 同样 47 个形状，int8 进 / fp16 出**也是逐位相等**（乘累加还是 s8s8→s32，CPU 模型有；出口 VDEQF16 也验得了）|
| `fp16_all_shapes_plumbing` | 同样 47 个形状，输出无漏写 |
| `a16w8_target_shape_plumbing` | 目标 shape：`[1,32,352,640] -> [1,64,176,320] -> [1,64,88,160]`，完整通路无漏写 |
| `FusedConv2dMovement.per_channel_vreq8_to_l1_nz` | 逐通道 VREQ8 数值和 L1 NZ 排布逐元素精确比对 |
| `real_entry_abi` | 走出包用的那个入口，钉住 tiling 结构体的解包代码 |
| `geometry_is_single_sourced` | 摊平那条路（`Flatten` + `MakeBandLite` + `TileRows`）和展开那条路（`Geometry` + `MakeBand` + `MakeTiles`）逐字段相等，逐 band 校验覆盖/对齐 |
| `FusedConv2dMovement.*` | 12 个搬运/指令探针，含 q1 的 L1 NZ 与 q2 的 NCHW per-channel VREQ8 精确检查 |
| `FusedConv2dMovement.vreq8_rounds_in_fp32` | VREQ8 的乘法做在 fp32 上、两次舍入都是 round-half-to-even —— 见下面「重量化的舍入模型」|
| `FusedConv2dTiling.*` | 31 个：47 个泛化 shape、A16W8 目标 shape、scale 条件必传、几何一致性和拒绝用例 |
| `FusedConv2dTiling.flat_geometry_round_trips` | 下发的 71 个几何字段逐个回读，钉住 host `TILING_DATA_FIELD_DEF` 清单和 `FC2D_FLAT_FIELDS` 一致 |

形状清单在 `tests/ut/op_kernel/fused_conv2d_cases.h`，kernel UT 和 tiling UT 共用同一份。

### 重量化的舍入模型：fp32，而且是**两次**舍入

VREQ8 的 `deqScalar` 是 fp32、累加器是 int32，而这个乘法**实测**就是在 fp32 上做的
（实测对象是 CPU 功能模型，范围见本节末尾）。于是
`acc * scale` 这一步上有两次 round-half-to-even：精确积先被舍到 fp32，再被舍到整数。
第一次可能正好把精确积压到 `.5` 边界上，第二次就只看「哪边是偶数」，方向和精确积
原来偏哪边无关。

```
acc = 47826, scale = 729 * 2^-19 (0x3AB64000)
  精确积 = 66.5 + 2^-18   <- 正好是 fp32 的 66.5 与 66.5+2^-17 的中点
  -> fp32 舍到 66.5（尾数末位为 0）-> 整数舍到 66    <- 实测
  用 double 一步算：66.500003814697266 -> 67          <- 差 1
```

golden 因此**必须**在 fp32 上算这个乘法（`int8path::Req8`）。用 double 更精确，但更精确
不等于对 —— golden 要复现的是那条数据通路，不是数学上的理想值。

这个 scale 下每约 10 万个相邻 `acc` 撞上一个分歧点，所以撞上的概率和 mid 的元素数
成正比 —— **但只是概率，不是尺寸阈值**：

| 形状 | mid 元素数 | 分歧点 |
| :-- | --: | --: |
| `1x1 超宽 c1=128 单缓冲` | 540,672 | 0 |
| `1x1 超宽 c1=64 双重舍入` | 532,480 | **2** |

每条形状的 scale 和 acc 分布都不同，撞不撞得上没有别的判据。撞上的那 2 个 mid 元素
（ch24 row4 col349、ch42 row2 col172）在 1x1 的 conv2 下把这两个位置的**全部** cout2
通道都带偏：int8 出口 3 个点不一致、s8f16 出口 26 个点。

加这一条之前那 36 个形状**一个分歧点都没有**（穷举过，两个出口都是 0）—— 也就是说
那 36 个形状对「double 还是 fp32」这个问题逐字节无差别，所以这个错误在整表绿灯下
一直藏着，而换成 fp32 对它们也是逐字节的空操作。

`vreq8_rounds_in_fp32` 把这个模型钉死：同一组 `acc`/`scale` 直接喂给 VREQ8，1024 个
格子里 64 个是 fp32/double 的分歧点，模型给的逐个等于 fp32 那一列，和 double 那一列
全部不等。

**这条结论的证据到哪为止，说清楚。** 上面测的是 CANN 9.2.0 的 **CPU 功能模型**
（MC62 的 `libcpudebug.so`），不是真机。真机的重量化乘法器也可能把 11 位有效位的
scale 和 24 位的 acc 乘成精确积再只舍一次 —— 那样真机会和 double 一致，反倒是 CPU
模型是特例。两者分歧的密度在 1e-5 量级，任何带容差的上板比对都看不见它，所以要判定
只有一条路：把 `vreq8_rounds_in_fp32` 里那组 `acc`/`scale` 原样放到板上跑一遍。
在那之前，UT 的判据是 CPU 模型，golden 就按 CPU 模型写；真机哪天给出不同的答案，
第一个变红的就是这条探针 —— 它就是为此存在的。
