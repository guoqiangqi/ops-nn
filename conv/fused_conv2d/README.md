# FusedConv2D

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

只注册 5102 的原因是**累加器不对称**，不是移植工作量。5102 的 cube 没有浮点累加
器：dav-510r2 的 `mad()` 只存在 int32 L0C 目的地这一种形式（int8×int8、
int16×int16、half×half → int32），fp16→fp32 / bf16→fp32 / fp32→fp32 一律被拒绝，
MC62CM12AA.ini 的 `[DtypeMKN]` 也只有整型条目。Ascend950 的 dav-c310-cube 恰好是
镜像：只有浮点，没有 int32。所以同一个融合思路在两颗芯片上必然是两个不同 dtype
的算子；本仓库保留的是 int8 这一个，在 ascend950 上注册它等于宣称一种它的 cube
无法执行的配置。

## 功能说明

- 算子功能：将两个背靠背的 3x3 卷积在片上融合，中间结果不落 GM。

  未融合时 conv1 把整幅输出写回 GM、conv2 再读回来。本算子让 conv1 的输出留在
  L0C，经 Fixpipe 直接送到 L1——并在这一跳上顺带做完 per-channel 重量化——conv2
  从这块 L1 上直接做 img2col。

- 计算公式（$\star$ 表示 2D 卷积，$c_o$ 为输出通道）：

  $$
    \text{acc}_1 = \text{bias1} + \text{filter1} \star \text{x} \\
    \text{mid}  = \text{sat}_{\text{i8}}\big(\text{rne}(\text{acc}_1 \cdot \text{scale1}[c_o]) + \text{offset1}[c_o]\big) \\
    \text{acc}_2 = \text{bias2} + \text{filter2} \star \text{mid} \\
    \text{y}    = \text{sat}_{\text{i8}}\big(\text{rne}(\text{acc}_2 \cdot \text{scale2}[c_o]) + \text{offset2}[c_o]\big)
  $$

  $\text{sat}_{\text{i8}}$ 是有符号饱和到 [−128, 127]，由 scale 表项的 bit[46] 选中。
  两次累加都在 int32 上做且**不可能溢出**（$576 \times 127 \times 127 = 9.29 \times 10^{6} \ll 2^{31}$），
  所以卷积内部没有任何舍入。全算子唯一的舍入是两次 Fixpipe 重量化：

  - $\text{rne}$ 是 **round-half-to-even**（就近偶数：2.5 → 2、3.5 → 4、−2.5 → −2）。
  - $\text{acc}\cdot\text{scale}$ 这个乘积**先被舍到 fp32**，然后才取整到整数。
    这一步是可观测的：参考实现如果用 double 算这个乘积，会在 .5 边界附近与器件
    分歧（实测 516,096 个输出里差 22 个，每个差 ±1）。
  - $\text{offset}$ 加在**取整之后**的整数上，最后才饱和。

  与 fp16 版本的区别不只是 dtype：$\text{mid}$ 不再是"把 fp32 累加值舍成
  fp16"，而是一次真正的 per-channel 重量化到 int8。参考实现必须照此处理，否则
  比对结果无意义。

- 数据通路取自 `conv2d_v2` 的 `conv2d_small_kernel_parallelism.h::ProcessMMode`：
  M = $H_{out} \times W_{out}$ 拍平、M 轴切核、K 分 tile、L0A/L0B 双缓冲、
  bias 走 BT（C2）表。本算子未复用其代码，仅沿用该结构。

- 算子是 cube-only（`KERNEL_TYPE_AIC_ONLY`）：没有任何 vector 计算，也不允许加入
  ——5102 是 MIX_AIC_1_1，cube 和 vector 是同一个核，这里不存在 cube↔vec 交接。

## 参数说明

ABI 顺序是钉死的，`op_host/fused_conv2d_def.cpp`、`op_kernel/fused_conv2d.cpp`
和 kernel UT 三者必须一致。scale1 / scale2 分别插在各自的 bias 之后：

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 特征图，NC1HWC0 拍平为 `[C1*Hi*Wi, C0]`，C0 = 32、C1 = Cin/32 | INT8 | ND |
| filter1 | 输入 | conv1 权重，`[Cout, K]`，K = C1*kh*kw*C0，K 序为 `(c1, kh, kw, c0)` | INT8 | ND |
| bias1 | 输入 | conv1 偏置，`[Cout]`，经 BT（C2）表送入 L0C 作为累加初值 | INT32 | ND |
| scale1 | 输入 | conv1 → mid 的 per-channel 重量化表，`[Cout]`，已打包 | UINT64 | ND |
| filter2 | 输入 | conv2 权重，同 filter1 的 K 序 | INT8 | ND |
| bias2 | 输入 | conv2 偏置，`[Cout]` | INT32 | ND |
| scale2 | 输入 | conv2 → y 的 per-channel 重量化表，`[Cout]`，已打包 | UINT64 | ND |
| y | 输出 | `[Ho*Wo, Cout]`，即 N=1 的 NHWC | INT8 | ND |

所有张量声明为 ND 且 kernel 直接读裸缓冲，这是刻意的：img2col 需要特征图已是
NC1HWC0、权重已是上述 K 序，若声明成 NCHW 会诱导框架插入布局变换，反而破坏
kernel 依赖的排布。

注意一个 C0 在 Ascend 上永远是 **32 字节**，所以 int8 的 C0 = 32、C1 = Cin/32 = 2。
K = Cin·kh·kw = 576 这个数值和 fp16 时相同，但 K 序已经是 2 段 288 而不是 4 段
144——**fp16 时代的 x / filter 二进制不能按 int8 重新解释**，变的是形状而不只是
dtype。

### scale1 / scale2 一条表项是什么

它们是 Fixpipe VREQ8 的 per-channel deq 表，每个输出通道一条 uint64，由**调用方
打包好**传进来；kernel 只把它们原样搬进 L1，既不计算也不修改。位域（实测）：

| 位域 | 含义 |
| :--- | :--- |
| [31:13] | scale 的 fp32 位模式，低 13 位尾数被丢弃，即等效值 = `bitcast<float>(u32 & 0xFFFFE000)`；符号位有效 |
| [45:37] | 有符号 9 位补码 offset，加在**取整之后**的整数上 |
| [46] | 1 = 有符号饱和到 [−128, 127]；0 = 无符号饱和到 [0, 255] |
| 其余 | 0 |

三个容易踩的点：

1. **bit[46] 不会从输出 dtype 推断。** int8 输出必须自己置 1。忘了置位算子照样
   跑完，给出一串看起来完全合理的无符号字节。
2. **[31:13] 只有 19 位**（1 符号 + 8 指数 + 10 尾数）。主机端用 fp32 算出的
   scale 在进硬件前会被截断，所以主机参考实现要么也截断，要么直接只提供 float19
   可精确表示的值，否则会留下一个查不清的残差。
3. ops-nn 其它地方出现的 `0x3F80000000000000` 写法（把 fp32 放在高半部）对这条
   通路是**错的**，实测得 0。

在量化推理里 scale1 通常是折叠后的 $s_{x1}s_{w1}/s_{x2}$、scale2 是
$s_{x2}s_{w2}/s_y$，都在主机侧算好；本算子对它们的来历不作任何假设。

## 约束说明

**当前版本只服务单一 shape**，host tiling 会校验并拒绝其他输入：

- x `[1, 64, 288, 112]` int8（GM 上是 `[64512, 32]`），conv1 为 3x3 / stride 2 / pad 1
- conv2 为 3x3 / stride 1 / pad 1
- y `[1, 64, 144, 56]` int8（GM 上是 `[8064, 64]`）
- bias1 / bias2 int32 `[64]`，scale1 / scale2 uint64 `[64]`

片上驻留的前提（conv1 整块输出留在 L1）只在这一族几何下成立，几何常量集中在
`op_kernel/arch35/fused_conv2d_geometry.h`，且彼此耦合，不可单独改动——其中若干条
是 int8 才有的硬约束，例如 int8 cube 的 K0 = 32 使 fp16 版本的 `TILE_K2 = 48`
直接非法。与其接受无法服务的 shape 再给出错误结果，tiling 选择直接返回
`GRAPH_FAILED`。四张 `[Cout]` 表（bias1/scale1/bias2/scale2）也在 tiling 里校验：
表短了是唯一不会自己暴露的 shape 错误，因为 kernel 无论如何都搬固定的 512 B。

## 调用说明

生成的 aclnn 接口为 `aclnnFusedConv2D`，头文件 `aclnnop/aclnn_fused_conv2_d.h`：

```c
aclnnFusedConv2DGetWorkspaceSize(x, filter1, bias1, scale1, filter2, bias2, scale2, out,
                                 &workspaceSize, &executor);
aclnnFusedConv2D(workspace, workspaceSize, executor, stream);
```

## 验证情况

**已验证：功能正确性，CANN CPU 仿真，全尺寸。**
`tests/ut/op_kernel/test_fused_conv2d.cpp` 在 MC62CM12AA 的 CPU 仿真上跑完整
shape，结果：

```
blockDim=8 chunksPerCore=3 chunkTotal=24  ->  y int8: 0 / 516096 mismatches   RESULT: PASS
```

比对是**逐元素精确相等，没有容差**，而且这是有依据的而非侥幸：两次累加都是 int32
且不会溢出，全算子唯一的舍入是两次 Fixpipe 重量化，golden 把这两次建模到位（含
乘积的 fp32 精度、round-half-to-even 和 offset 的作用位置）。测试先用哨兵值 127
铺满输出缓冲、断言"每一个元素都真的被写过"，再比数值——所以"kernel 什么都没写"
这种失败模式不会伪装成通过（该负控已实测）。

CPU 仿真本身需要给 CANN 9.2.0 打若干补丁才能跑通，细节另行作为 CANN issue 记录，
这里不展开。

**未测量：5102 上的性能。** 本仓库没有 5102 的硬件性能数据，也不在此放推算值。
此外，用未打补丁的 CANN 9.2.0 做设备编译会在融合点那一跳上失败，报
`does not support the given target feature`。这既不是硬件限制，也不需要绕路：
`copy_matrix_cc_to_cbuf` 这个内建在两个架构上的**参数个数不同**——dav-510r2 是 23 个，
dav-c310-cube 是 25 个——而 CANN 自己的
`dav_m510/kernel_operator_fixpipe_impl.h` 发的是 25 个的（3510）形态。以同族的
`copy_matrix_cc_to_gm` 作对照实测：25 参数时 `cc_to_cbuf` 在 dav-510r2 上被拒、在
dav-c310-cube 上通过，23 参数时正好相反，而 `cc_to_gm` 两边都要 25 个。23 参数的形态
在 5102 上确实发出指令（比空 kernel 多两条）。修法是在那个 CANN 头文件里删掉两个
多余实参，与本算子无关，已另行整理为 CANN 问题单。在它合入上游之前，设备编译需要
打过补丁的头文件，本算子的验证目标是 CPU 仿真。

**历史数据：前一代 fp16 算子，另一颗芯片。** 下面这组数字是本算子的 **fp16 前身**
在 **Ascend950PR_9589** 上的 msprof `op_summary` 设备时间（每轮 50 次 launch 丢弃
前 5 次 warmup，3 轮取中位）。保留它只是为了记录"融合"这个想法本身值多少；它
**不描述当前的 int8 / 5102 算子**——dtype、C0、K 序、tile 划分、输出字节数和核数
全都不同：

| （fp16 前身，Ascend950PR_9589） | Task Duration | aicore | Block Num |
| :--- | ---: | ---: | ---: |
| 未融合（conv1 + conv2 各自走 GM，CANN 内置 Conv2DV2） | 17.997 µs | 17.455 µs | 32 |
| FusedConv2D（fp16） | 12.642 µs | 12.370 µs | 24 |

即省 5.355 µs（29.8%）、加速 1.42x；当时流水线占比从两个独立卷积的 MTE1 受限转为
融合后的 MAC 受限（cube 利用率 71.1%）。int8 版本会不会保持这个比例是未知的：它的
搬运字节数大约减半而 MAC 数不变，方向上只会更偏 MAC 受限，但在 5102 上量出来之前
这只是推测，不是结论。

## 已知余量

- 核的利用率目前是满的，不再是余量。5102 有 8 个融合核，host tiling 从平台读
  `GetCoreNumAic()`（不写死核数），24 个 chunk（由 `HB = 6` 推出）按 3 个/核分下去，
  blockDim = 8，正好铺满、没有空转、也没有 chunk 被算两次。
- `HB` 仍是唯一的调度旋钮，但已经没有更好的取值：L0C 容量给出 HB ≤ 8，几何约束又
  要求 HB 为偶数且整除 Ho2 = 144，于是只剩 {6, 8}。HB = 8 得到 18 个 chunk，按
  `ceil(18/8) = 3` 个/核会退化成 6 个核干活、2 个核闲置，比 HB = 6 差。
- int8 把 L1 占用从 fp16 时的 438.5 KB 降到 220.5 KB（共 512 KB），但这些余量买不到
  东西：约束 HB 的一直是 L0C 而不是 L1。
- 真正待办的两件事是把上述 CANN 头文件的参数个数修复推上游，以及在真机上量一次性能。
