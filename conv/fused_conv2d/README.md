# FusedConv2D

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | × |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | × |
| <term>Atlas 200I/500 A2 推理产品</term> | × |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | × |

## 功能说明

- 算子功能：将两个背靠背的 3x3 卷积在片上融合，中间结果不落 GM。

  未融合时 conv1 把整幅输出写回 GM、conv2 再读回来。本算子让 conv1 的输出留在
  L0C，经 Fixpipe 直接送到 L1，conv2 从这块 L1 上直接做 img2col。

- 计算公式：

  $$
    \text{mid} = \text{fp16}\big(\text{bias1} + \text{filter1} \star \text{x}\big) \\
    \text{y}  = \text{bias2} + \text{filter2} \star \text{mid}
  $$

  其中 $\star$ 表示 2D 卷积。注意 $\text{mid}$ 会被舍入到 fp16——中间结果经
  Fixpipe 的 F322F16 通路落到 L1，这是数值上可观测的行为，参考实现必须同样处理。

- 数据通路取自 `conv2d_v2` 的 `conv2d_small_kernel_parallelism.h::ProcessMMode`：
  M = $H_{out} \times W_{out}$ 拍平、M 轴切核、K 分 tile、L0A/L0B 双缓冲、
  bias 走 BT（C2）表。本算子未复用其代码，仅沿用该结构。

## 参数说明

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 特征图，NC1HWC0 拍平为 `[C1*Hi*Wi, C0]` | FLOAT16 | ND |
| filter1 | 输入 | conv1 权重，`[Cout, K]`，K 序为 `(c1, kh, kw, c0)` | FLOAT16 | ND |
| bias1 | 输入 | conv1 偏置，`[Cout]` | FLOAT32 | ND |
| filter2 | 输入 | conv2 权重，同 filter1 的 K 序 | FLOAT16 | ND |
| bias2 | 输入 | conv2 偏置，`[Cout]` | FLOAT32 | ND |
| y | 输出 | `[Ho*Wo, Cout]`，即 N=1 的 NHWC | FLOAT32 | ND |

所有张量声明为 ND 且 kernel 直接读裸缓冲，这是刻意的：img2col 需要特征图已是
NC1HWC0、权重已是上述 K 序，若声明成 NCHW 会诱导框架插入布局变换，反而破坏
kernel 依赖的排布。

## 约束说明

**当前版本只服务单一 shape**，host tiling 会校验并拒绝其他输入：

- x `[1, 64, 288, 112]` fp16，conv1 为 3x3 / stride 2 / pad 1
- conv2 为 3x3 / stride 1 / pad 1
- y `[1, 64, 144, 56]`

片上驻留的前提（conv1 整块输出留在 L1）只在这一族几何下成立，几何常量集中在
`op_kernel/arch35/fused_conv2d_geometry.h`，且彼此耦合，不可单独改动。与其接受
无法服务的 shape 再给出错误结果，tiling 选择直接返回 `GRAPH_FAILED`。

## 调用说明

生成的 aclnn 接口为 `aclnnFusedConv2D`，头文件 `aclnnop/aclnn_fused_conv2_d.h`：

```c
aclnnFusedConv2DGetWorkspaceSize(x, filter1, bias1, filter2, bias2, out,
                                 &workspaceSize, &executor);
aclnnFusedConv2D(workspace, workspaceSize, executor, stream);
```

## 实测数据

Ascend950PR_9589，msprof `op_summary` 设备时间，每轮 50 次 launch 丢弃前 5 次
warmup，3 轮取中位：

| | Task Duration | aicore | Block Num |
| :--- | ---: | ---: | ---: |
| 未融合（conv1 + conv2 各自走 GM，CANN 内置 Conv2DV2） | 17.997 µs | 17.455 µs | 32 |
| **FusedConv2D** | **12.642 µs** | **12.370 µs** | **24** |

节省 5.355 µs（29.8%），加速 1.42x。该对比对本算子偏保守：融合版输出 fp32
（基线输出 fp16，写出字节数为其两倍），且仅用 24 个 core。

精度：相对误差 5.42e-05（max_abs_diff 7.93e-04），参考实现为 CPU fp32 卷积并按
上述公式将中间结果舍入到 fp16。

流水线占比从两个独立卷积的 MTE1 受限（mte1 0.381/0.489 > mac 0.287/0.434）转为
融合后的 MAC 受限（mac 0.504 > mte1 0.453，mte2 0.295，fixpipe 0.073，
cube 利用率 71.1%）——去掉 GM 往返后瓶颈由搬运转向计算。

## 已知余量

`blockDim` 为 24（由 `HB = 6` 推出 24 个 chunk），在 32 核产品上有 8 个核闲置。
调整 `HB` 可改变 chunk 数，是最直接的下一步。
