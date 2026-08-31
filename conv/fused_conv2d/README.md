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

本算子为 int8 输入 / int32 累加 / fp16 反量化输出，只有 5102 的 cube 提供这种
mad 形态，故仅注册 MC62CM12AA。host tiling 与 kernel 头文件均对此作校验。

## 功能说明

- 算子功能：将两个背靠背的 3x3 卷积在片上融合，中间结果不落 GM。conv1 的输出留在
  L0C，经 Fixpipe 直接送到 L1，并在这一跳上完成 per-channel 重量化；conv2 从这块
  L1 上直接做 img2col。

- 计算公式（$\star$ 表示 2D 卷积，$c_o$ 为输出通道）：

  $$
    \text{acc}_1 = \text{bias1} + \text{filter1} \star \text{x} \\
    \text{mid}  = \text{sat}_{\text{i8}}\big(\text{rne}(\text{acc}_1 \cdot \text{scale1}[c_o]) + \text{offset1}[c_o]\big) \\
    \text{acc}_2 = \text{bias2} + \text{filter2} \star \text{mid} \\
    \text{y}    = \text{fp16}\big(\text{acc}_2 \cdot \text{scale2}[c_o]\big)
  $$

- 数值语义：两次累加都在 int32 上完成且不会溢出（$576 \times 127 \times 127 \ll 2^{31}$），
  卷积内部没有舍入。全算子唯一的舍入是两次 Fixpipe 转换：

  - conv1 → mid 走 **VREQ8**（int32 → int8 重量化）：$\text{acc}\cdot\text{scale}$ 先舍到
    **fp32**，再以 **round-half-to-even** 取整；$\text{offset}$ 加在取整之后的整数上，
    最后作有符号饱和到 [−128, 127]（由 scale 表项 bit[46] 选中）。
  - conv2 → y 走 **VDEQF16**（int32 → half 逐通道反量化）：$\text{acc}$ 精确转 fp32
    （$|\text{acc}| < 2^{24}$），乘 scale，再舍到 fp16。没有 offset，没有饱和位。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 特征图，NC1HWC0 拍平为 `[C1*Hi*Wi, C0]`，C0 = 32、C1 = Cin/32 | INT8 | ND |
| filter1 | 输入 | conv1 权重，`[Cout1, K1]`，K1 = C1*kh*kw*C0，K 序为 `(c1, kh, kw, c0)` | INT8 | ND |
| bias1 | 输入 | conv1 偏置，`[Cout1]`，经 BT（C2）表送入 L0C 作为累加初值 | INT32 | ND |
| scale1 | 输入 | conv1 → mid 的 per-channel 重量化表，`[Cout1]`，已打包 | UINT64 | ND |
| filter2 | 输入 | conv2 权重，`[Cout2, K2]`，K2 = (Cout1/C0)*kh*kw*C0，同样的 K 序 | INT8 | ND |
| bias2 | 输入 | conv2 偏置，`[Cout2]` | INT32 | ND |
| scale2 | 输入 | conv2 → y 的 per-channel 反量化表，`[Cout2]`，已打包 | UINT64 | ND |
| y | 输出 | `[Ho2*Wo2, Cout2]`，即 N=1 的 NHWC | FLOAT16 | ND |

注意 K1 ≠ K2：conv1 吃 32 通道（K1 = 1·9·32 = 288），conv2 吃 conv1 的 64 通道
（K2 = 2·9·32 = 576）。两个 filter 不可互换，tiling 会分别校验。

所有张量声明为 ND 且 kernel 直接读裸缓冲：img2col 要求特征图已是 NC1HWC0、权重已是
上述 K 序，声明成 NCHW 会诱导框架插入布局变换，反而破坏 kernel 依赖的排布。

一个 C0 在 Ascend 上永远是 32 字节，故 int8 的 C0 = 32；本 shape 的 Cin = 32，
即 C1 = 1，x 只有一段 NC1HWC0 strip。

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

- x `[1, 32, 288, 112]` int8（GM 上为 `[32256, 32]`），conv1 为 3x3 / stride 1 / pad 1
- filter1 `[64, 32, 3, 3]`（GM 上为 `[64, 288]`），mid `[1, 64, 288, 112]` int8，不落 GM
- conv2 为 3x3 / stride 2 / pad 1，filter2 `[96, 64, 3, 3]`（GM 上为 `[96, 576]`）
- y `[1, 96, 144, 56]` fp16（GM 上为 `[8064, 96]`）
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
