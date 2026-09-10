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

**三条通路。入口由 x 的 dtype 选，出口由「传没传 `dequant_scale2`」选：**

| | x / filter | mid | y | bias | conv2 出口 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| fp16 定点 | float16 | fp16 | float16 | float16（可选） | DEQF16，定标 `fixed_shift2`（2 的幂） |
| int8 量化 | int8 | int8 | int8 | int32（可选） | REQ8，`quant_scale2`，per-tensor |
| **int8 进 / fp16 出** | int8 | int8 | **float16** | int32（可选） | **VDEQF16，`dequant_scale2`，per-channel** |

第三条的 conv1 和第二条**一模一样**（REQ8 出 int8 的 mid，`quant_scale1`），只有
conv2 的出口不同：int32 累加器按通道乘一个 fp32 系数、转成 fp16。L1 占用也只多
一张 `Cout2 × uint64` 的表。

依据不是推测：dav_m510 的 fixpipe 把 DEQF16 / VDEQF16 硬断言成 `SrcT = int32_t`、
`DstT = half`（`kernel_operator_fixpipe_impl.h:573`），而 CANN 自己的 conv 在
`GetQuantPreInt32` 里对 `OutputT == half` 给的正是这两个
（`conv/common/op_kernel/arch35/conv_instr_impl.h:309`）。

**通路由输入的有无来选，不是属性。** `InferDataType` 用
`GetOptionalInputDataType(5)` 判 `dequant_scale2` 有没有实例化就够了 —— 属性列表
一个字都不用动，而那是 100024（「算子没找到」）的高发区。

两个 bias 都经 BT（C2）表在第一条 mmad 之前进 L0C，也就是加在**累加器的量纲**上，
落在量化和 ReLU 之前 —— 正好是 conv + bias → quant → relu。两次 ReLU 由 Fixpipe 的
`reluEn` 随路做，NCHW 的输出排布由 Fixpipe 的 `CO2Layout::COLUMN_MAJOR` 直接写出。

**整个算子是纯 cube 的**：NCHW→NC1HWC0 由 MTE2 的 Dn2Nz 在 GM→L1 的路上做掉，
一条向量指令都没有，核类型是 `KERNEL_TYPE_AIC_ONLY`。

### 一个必须记牢的方向

fp16 通路的定标语义是 **累加器 = 真值 × 2^(58 − S)**，S 就是属性 `fixed_shift`。
**S 越大，定标越小** —— 和「shift 越大精度越高」的直觉正好相反。写反了不报任何错，
只是累加器溢出、结果的符号退化成掷硬币。依据是 DEQF16 模式下 fixpipe 把 `deqScalar`
整个丢掉、只按 shift 现搭一个指数为 127−(58−S) 的 float
（`dav_m510/kernel_operator_fixpipe_impl.h:77 SetDeqScalarDepOnMode`）。

缺省 42（即 F = 16）是厂商在 5102 上的工作点，有三处独立佐证，见
`op_host/fused_conv2d_def.cpp` 里 `fixed_shift1` 那段注释。

## 支持的形状范围

形状是**运行期**的：一个二进制服务所有形状，由 tiling 现算几何。

必须同时满足（不满足的 tiling 会拒绝并在 `OP_LOGE` 里说明是哪一条）：

| 约束 | 说明 |
| :-- | :-- |
| **L1 装得下** | `fm + mid + w1 + w2 + bias` 全部常驻 L1。这是「中间结果不落 GM」的代价，也是形状范围的主约束。 |
| `Ci % C0 == 0`，`Cout1 % C0 == 0` | C0 = 32/元素宽度，即 fp16 16、int8 32。 |
| `Cout1 % 16 == 0` | mid 要被 conv2 当 NC1HWC0 读，通道必须整分成 C0 一组。**`Cout2` 没有这条** —— 它只出现在 conv2 的出口，fixpipe 给多少写多少。 |
| `Cout1 <= 512`，`Cout2 <= 512` | 一个 BT 槽 512 个 entry。 |
| ~~M 的 16 对齐~~ | **这条没有了。** M 按扁平位置切，可以切到行内 —— 见下面「M 切到行内」。`Ho2 = Wo2 = 14` 这类以前无解的形状现在能跑。 |
| 16 位字段 | `midRows × Wo1` 和 `xRows × Wi` 都要 ≤ 65535（img2col 的 `mStartPt` / Dn2Nz 的 `nValue`）。 |

在这个范围内，下面这些都随便变：batch、Ci/Cout1/Cout2、Hi/Wi（方的非方的都行）、
kernel（1x1 / 2x2 / 3x3 / 5x5 / 7x7 / 1x3 / 3x1 / 3x5……）、两个卷积各自的 stride、
H 和 W 各自的 pad。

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

```
x        [N, Ci, Hi, Wi]                        float16 / int8   ND（字节序就是 NCHW）
filter1  [Ci/C0*kh*kw, Cout1/16, 16, C0]        float16 / int8   ND（字节序就是 FRACTAL_Z）
bias1    [Cout1]                     可选        float16 / int32
filter2  [Cout1/C0*kh*kw, Cout2/16, 16, C0]     float16 / int8   ND
bias2    [Cout2]                     可选        float16 / int32
dequant_scale2 [Cout2]               可选        uint64（低 32 位是该通道 fp32 系数的位型）
   ->
y        [N, Cout2, Ho2, Wo2]                   float16 / int8   ND（字节序就是 NCHW）
         dtype：带了 dequant_scale2 就是 fp16，否则和 x 同
```

所有张量声明成 `FORMAT_ND` 是**刻意的**：kernel 依赖的正是这个确切的字节排布，
声明成 `FORMAT_NCHW` / `FORMAT_FRACTAL_Z` 会给框架插入布局变换的机会，一插就全错。

属性（全部 OPTIONAL，缺省值就是这个算子上一版写死的那套，老调用方不用改）：

| 属性 | 类型 | 缺省 | 说明 |
| :-- | :-- | :-- | :-- |
| `fixed_shift1` / `fixed_shift2` | int | 42 | fp16 定点通路的定标 S，范围 [0, 58] |
| `relu1` / `relu2` | bool | true | 每层的 ReLU 开关 |
| `quant_scale1` / `quant_scale2` | float | 1.0 | int8 通路的 per-tensor 重量化系数。**1.0 是不安全的缺省**：累加器量级在 1e6~1e7，用 1.0 会让输出整片贴在 ±127 上。调用方必须按自己数据的动态范围标定。 |
| `kernel_size` | list_int | [3, 3] | [kh, kw]，两层共用 |
| `strides` | list_int | [1, 2] | [stride1, stride2] |
| `pads` | list_int | [1, 1] | [p1, p2]，或 [padH1, padW1, padH2, padW2]。非方核必须用长度 4 的那种。 |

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

现在拆成 `IMG2COL_BEGIN`（每个相位一次：一个 band 的 conv1、一个 band 的 conv2）和
`IMG2COL_RUN`（每条指令只改 `mExtension` / `mStartPt` / `kStartPt` 三个 16 位字段），
走 5102 的 bitmode 入口 `LoadData<A2, A1, T>(dst, src, Load3DBitModeParam)` ——
那条入口不碰 fmatrix / padding，正是为这种用法准备的，CANN 自己的 arch35 conv
就是这么写的（`conv/common/op_kernel/arch35/conv_instr_m_mode_impl.h:110`）。

安全性：整个 CANN 9.2.0 的 m510 分支里写 `set_fmatrix` / `set_padding` /
`set_l3d_rpt` 的只有三个函数，L0B 的 load2d、DataCopy、Fixpipe 都不碰它们；而每个
`IMG2COL_BEGIN` 前面要么是 `PipeBarrier<PIPE_ALL>`（chunk 边界），要么是
`midReady.wait()` —— 改这三个寄存器时上一个相位的 img2col 一条都没有在飞。

两项合起来，device 侧的静态指令数 **5096 -> 2271**（fp16；int8 5051 -> 2223）。
静态指令数不等于 scalar 耗时 —— 真正的数字要上板量。

### 融合点的布局恒等式

conv1 的 fixpipe 把 mid 写成 NZ，conv2 的 img2col 把它当一张平铺的 NC1HWC0 图读。
两者是同一批字节，当且仅当 **`midReal × Wo1` 是 16 的整数倍**。共用头里的 `gran1`
就是为这条存在的，每个 band 都会校验。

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

**两条通路在 CPU 仿真里的地位完全不同，这一点必须先说清楚：**

- **int8 通路数值可验，而且是逐位可验。** `s8×s8→s32` 的 mad 和 `int32→int8` 的
  fixpipe(REQ8) 在 CANN 的 CPU 模型里都有实现，整条链能跑完并和 golden 逐字节比。
  `int8_all_shapes_bitexact` 在 28 个泛化形状上做这件事。
- **fp16 通路数值验不了。** f162s32 在这个 CANN 里根本没有 CPU 模型 —— 翻遍所有
  `libcpudebug.so`，int32 目的的 mad 只配 int8 源。符号能链上（stubreg 里有同名追踪桩），
  但注册表槽为空时**静默跳过**。所以 `MMAD` 在仿真下遇到 half 操作数时显式跳过并计数，
  而不是假装算。`fp16_all_shapes_plumbing` 因此只验「输出一个都不漏写」。
  **fp16 的数值必须上板验**（harness 的 `fc2d.py`）。

两条通路共用同一套搬运、同一张 L1 地址表、同一个分带，只有 C0 和 fixpipe 的量化模式
不同。所以 int8 逐位相等 = 这些形状的**寻址**被验过了；fp16 再跑一遍覆盖的是另一套
strip 划分下的地址。

| 测试 | 覆盖 |
| :-- | :-- |
| `int8_all_shapes_bitexact` | 28 个形状，整条链逐位相等 |
| `s8f16_all_shapes_bitexact` | 同样 28 个形状，int8 进 / fp16 出**也是逐位相等**（乘累加还是 s8s8→s32，CPU 模型有；出口 VDEQF16 也验得了）|
| `fp16_all_shapes_plumbing` | 同样 28 个形状，输出无漏写 |
| `real_entry_abi` | 走出包用的那个入口，钉住 tiling 结构体的解包代码 |
| `geometry_is_single_sourced` | 摊平那条路（`Flatten` + `MakeBandLite` + `TileRows`）和展开那条路（`Geometry` + `MakeBand` + `MakeTiles`）逐字段相等，逐 band 校验覆盖/对齐 |
| `FusedConv2dMovement.*` | 8 个搬运探针（Dn2Nz / img2col K 序 / 权重路径 / fixpipe / L0C→GM / mmad 参数 / int8 语义 / REQ8） |
| `FusedConv2dTiling.*` | 14 个：28 形状 × 2 dtype 全部接受且几何一致，外加 9 类拒绝 |
| `FusedConv2dTiling.flat_geometry_round_trips` | 下发的 56 个几何字段逐个回读，钉住 host 那张手写的 `TILING_DATA_FIELD_DEF` 清单和 `FC2D_FLAT_FIELDS` 一致 |

形状清单在 `tests/ut/op_kernel/fused_conv2d_cases.h`，kernel UT 和 tiling UT 共用同一份。
