# FusedConv2d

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

本算子为 **fp16 输入 → 片上量化 → int8 计算 → fp16 输出**。int8 × int8 → int32 的
mad 形态只有 5102 的 cube 提供，且量化那一步要在同一个核里用向量单元完成
（MC62CM12AA.ini 的 `cube_vector_combine=fuse`），故仅注册 MC62CM12AA。
host tiling 与 kernel 头文件均对此作校验。

## 功能说明

- 算子功能：一层输入量化 + 两个背靠背的 3x3 卷积，全部在片上融合，中间结果不落 GM。

  ```
  x fp16 NCHW --量化--> int8 --conv1 3x3 s1 p1 +bias1 +relu--> mid int8（留在 L1）
              --conv2 3x3 s2 p1 +bias2--> int32 --反量化 +relu--> y fp16 NCHW
  ```

  量化是唯一用到向量单元和 UB 的一步（GM→UB、16x16 vnchwconv 做 NCHW→NHWC、
  乘 scale、取整成 int8、UB→L1）。**两个卷积都是纯 cube**：两个 bias 都经 BT（C2）表
  进 L0C 当累加初值，两次 relu 都由 Fixpipe 的 `reluEn` 随路做掉，NCHW 的输出排布
  由 Fixpipe 的 `CO2Layout::COLUMN_MAJOR` 直接写出，输出侧一条向量指令都没有。

- 计算公式（$\star$ 表示 2D 卷积，$c_o$ 为输出通道）：

  $$
    q          = \text{sat}_{\text{i8}}\big(\text{rne}(\text{fp16}(x \cdot \text{scale\_x}))\big) \\
    \text{acc}_1 = \text{bias1} + \text{filter1} \star q \\
    \text{mid}  = \text{relu}\Big(\text{sat}_{\text{i8}}\big(\text{rne}(\text{acc}_1 \cdot \text{scale1}[c_o])\big)\Big) \\
    \text{acc}_2 = \text{bias2} + \text{filter2} \star \text{mid} \\
    y          = \text{relu}\big(\text{fp16}(\text{acc}_2 \cdot \text{scale2}[c_o])\big)
  $$

- 数值语义：两次累加都在 int32 上完成且不会溢出（$K \le 576$，$576 \times 127 \times 127 \ll 2^{31}$），
  卷积内部没有舍入。全算子的舍入只有三处：

  - **量化**：$x \cdot \text{scale\_x}$ 先舍到 **fp16**（`Muls<half>`），再以
    **round-half-to-even** 取整并饱和到 [−128, 127]（`Cast<int8_t>(CAST_RINT)`）。
    `scale_x` 是 fp32 输入，kernel 会先窄化成 half 再乘 —— 主机端算 golden 时必须
    做同样的窄化，否则两边乘的不是同一个数。
  - **conv1 → mid**：**VREQ8**（int32 → int8 重量化）。$\text{acc}\cdot\text{scale}$ 先舍到 fp32，
    再 round-half-to-even 取整，最后有符号饱和。relu 由 `reluEn` 做在量化之后
    （scale1 > 0，和先 relu 后量化逐位相同）。
  - **conv2 → y**：**VDEQF16**（int32 → half 逐通道反量化）。$|\text{acc}_2| < 2^{24}$，
    所以 int32 → fp32 那一步是精确的。

- **relu 输出的是 −0。** Fixpipe 的 relu 是「保符号置零」：负数出来的位模式是
  `0x8000` 而不是 `0x0000`。数值上 −0 == +0，下游不受影响，但**逐位比对必须照这个
  建模**。这是 golden 里唯一一处照实测行为写、而不是从定义推出来的。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 特征图，`[1, Cin, Hi, Wi]`，**NCHW 字节序** | FLOAT16 | ND |
| scale_x | 输入 | per-tensor 量化乘数，`[1]`。`q = round_half_even(fp16(x · scale_x))` | FLOAT32 | ND |
| filter1 | 输入 | conv1 权重，`[Cin1*kh*kw, Cout1/16, 16, C0]`，即 `[64,32,3,3]` 的 **FRACTAL_Z** | INT8 | ND |
| bias1 | 输入 | conv1 偏置，`[Cout1]`，经 BT（C2）表送入 L0C 作为累加初值 | INT32 | ND |
| scale1 | 输入 | conv1 → mid 的 per-channel 重量化表，`[Cout1]`，已打包 | UINT64 | ND |
| filter2 | 输入 | conv2 权重，`[Cout1/C0*kh*kw, Cout2/16, 16, C0]`，即 `[96,64,3,3]` 的 **FRACTAL_Z** | INT8 | ND |
| bias2 | 输入 | conv2 偏置，`[Cout2]`，同样经 BT 表 | INT32 | ND |
| scale2 | 输入 | conv2 → y 的 per-channel 反量化表，`[Cout2]`，已打包 | UINT64 | ND |
| y | 输出 | `[1, Cout2, Ho2, Wo2]`，**NCHW 字节序** | FLOAT16 | ND |

**FRACTAL_Z 不是额外的负担，是化简。** 它展平之后是
`kf*align16(Cout)*C0 + cout*C0 + cin0`，和 kernel 装进 L0B 的 NZ 块逐字节相同，
所以权重的 GM→L1 是一条连续拷贝，全程没有格式转换。两个 filter 的四个维度都不同
（`[9,4,16,32]` vs `[18,6,16,32]`），互换会被 tiling 拒掉。

所有张量声明为 **ND** 且 kernel 直接读裸缓冲。这不是偷懒:x / y 的字节序就是 NCHW
（4 维 ND 行主序 == NCHW），filter 的字节序就是 FRACTAL_Z（把它的 4 个维度摊开）。
声明成 `FORMAT_NCHW` / `FORMAT_FRACTAL_Z` 会给框架插入布局变换的机会，而 kernel
依赖的正是这个确切排布 —— 变换一插进来就全错。

x 是 NCHW（通道在外），而 img2col 要 NC1HWC0（通道在内），所以量化那一步顺带做
NCHW→NHWC 的转置。Cin = 32 正好是 int8 的一个 C0，NHWC 就是 C1 = 1 的 NC1HWC0。

### scale1 / scale2 的表项格式

每个输出通道一条 uint64，由**调用方打包**传入；kernel 只把它们原样搬进 L1，既不
计算也不修改。位域：

| 位域 | 含义 |
| :--- | :--- |
| [31:13] | scale 的 fp32 位模式，低 13 位尾数被丢弃，即等效值 = `bitcast<float>(u32 & 0xFFFFE000)`；符号位有效 |
| [45:37] | 有符号 9 位补码 offset，加在取整之后的整数上 |
| [46] | 1 = 有符号饱和到 [−128, 127]；0 = 无符号饱和到 [0, 255] |
| 其余 | 0 |

上表是 **scale1**（VREQ8）的格式。**scale2** 走 VDEQF16，只用低 32 位的 fp32 位模式，
没有 offset 也没有饱和位，高 32 位必须为 0。

两点约束：bit[46] 不会从输出 dtype 推断，int8 输出（即 scale1）必须自行置 1；
[31:13] 只有 19 位有效（1 符号 + 8 指数 + 10 尾数），主机端算出的 fp32 scale 在进
硬件前会被截断——两种模式都是如此。

## 约束说明

当前版本只服务单一 shape，host tiling 会校验并拒绝其他输入：

- x `[1, 32, 288, 112]` fp16 NCHW，scale_x `[1]` fp32
- conv1 3x3 / stride 1 / pad 1，filter1 是 `[64,32,3,3]` 的 FRACTAL_Z `[9,4,16,32]`
- mid `[1, 64, 288, 112]` int8，不落 GM
- conv2 3x3 / stride 2 / pad 1，filter2 是 `[96,64,3,3]` 的 FRACTAL_Z `[18,6,16,32]`
- y `[1, 96, 144, 56]` fp16 NCHW
- bias1 int32 `[64]`、scale1 uint64 `[64]`；bias2 int32 `[96]`、scale2 uint64 `[96]`

片上驻留（conv1 整块输出留在 L1）只在这一族几何下成立。几何常量集中在
`op_kernel/arch35/fused_conv2d_geometry.h` 且彼此耦合，不可单独改动。四张 `[Cout]` 表（bias1/scale1 长 64、bias2/scale2 长 96）同样在 tiling 里校验：表短了是唯一不会
自行暴露的 shape 错误，因为 kernel 无论如何都搬固定的 Cout·8 B。

## 调用说明

生成的 aclnn 接口为 `aclnnFusedConv2d`，头文件 `aclnnop/aclnn_fused_conv2d.h`：

```c
aclnnFusedConv2dGetWorkspaceSize(x, filter1, bias1, scale1, filter2, bias2, scale2, out,
                                 &workspaceSize, &executor);
aclnnFusedConv2d(workspace, workspaceSize, executor, stream);
```
