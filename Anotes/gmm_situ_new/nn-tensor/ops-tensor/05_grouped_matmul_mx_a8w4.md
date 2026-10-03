# grouped_matmul_mx_a8w4（FP8 激活 × packed FP4 Weight 分组矩阵乘）

> A8W4 非对称 GMM：A 为 FP8 E4M3，Weight 为 packed FP4（ZN 布局），AIV prologue 在片上解包。

- 源码路径：`ops-tensor/examples/grouped_matmul/grouped_matmul_mx_a8w4/`
- 运行芯片：Ascend 950（DAV_3510）
- Kernel 入口：`GroupedMatmulMxA8W4Kernel<WeightType_, OutputType_, IsSingleMultiSingle_>`（`grouped_matmul_mx_a8w4.cpp:396`，头文件 `kernel_wqgmm_mix_weight_prologue.h`）
- Blaze 组装（cpp:403-424）：
  - Policy = `GroupedMatmulWithWeightQuantMx`
  - A = `tuple<fp8_e4m3fn_t, fp8_e8m0_t>` + ND / ScaleA-ND；B = `tuple<FP4, fp8_e8m0_t>` + ZN / ScaleB-DN
  - Scheduler = `BlockSchedulerWqgmmNResplit`；Prologue = `GroupedWeightPrologueMx`（AIV 将 packed FP4 解包转换搬入共享 L1）；Kernel = `GmmWeightQuantMxKernel`
- 注意：singleW 与模板布尔语义相反 —— singleW=1（连续存储）→ IsSingleMultiSingle=false（cpp:469-474）。

## 1. 计算流程

```
AIV prologue：packed FP4 weight → 解包转换（FP4→计算格式）+ ScaleB/Bias 前处理 → 搬入共享 L1
AIC：FP8 E4M3 激活 ×（E8M0 ScaleA/ScaleB）MX MMAD → FP16/BF16 输出（+ 可选 bias）
```

- 分组语义：M 轴隐式分组 —— `groupList` 划分 `totalM`（type 0 Offset 末项=totalM / type 1 Count 和=totalM / type 2 Sparse `[G,2]` 非零组前置）；x/y 沿 M 连续拼接，weight/scaleB/bias 按 expert 定位。
- N 向调度：三段 block（main / firstTail / secondTail），须无遗漏覆盖 N 且 count 和 = cubeNumBlocksN（cpp:209-217）；M 向按 baseM 切分并在逻辑 Cube core 间轮转起始 block。ProblemShape 为 `(占位M, K, N, groupNum)`（cpp:438-440）。

## 2. 输入输出（shape 与 dtype）

符号：`G` = groupNum；`scaleK = AlignUp(K,64)/32 = ceil(K/64)*2`（cpp:315）；weight 帧 = `AlignUp(K,32) × AlignUp(N,16)` 元素（cpp:316）。

| tensor | 方向 | shape | dtype | 布局 |
| --- | --- | --- | --- | --- |
| x (a) | 输入 | `[totalM, K]` | fp8_e4m3fn_t | ND |
| weight (b) | 输入 | 每 expert 逻辑 `[K, N]`；存储 `ceil(K/32) × ceil(N/16)` 帧（K0=32, N0=16）/ 2 打包；单 W：G expert 连续拼接；多 W：TensorList G 项 | packed float4_e2m1 / float4_e1m2（2 元素/字节） | ZN |
| scaleA | 输入 | `[totalM, ceil(K/64)*2]` | E8M0 | ScaleA-ND |
| scaleB | 输入 | 每 expert `[N, ceil(K/64)*2]`（生成脚本按 `[scaleK, N]` 生成后转置存储） | E8M0 | ScaleB-DN（转置） |
| bias | 输入（可选） | 每 expert `[N]`，hasBias=0 时为空 | fp16 / bf16（同输出） | ND |
| y (c) | 输出 | `[totalM, N]` | fp16 / bf16 | ND |
| groupList | 输入 | int64 `[G]`（Offset/Count）或 `[G,2]`（Sparse，如 `1;7;3;10;0;0;2;0` → [[1,7],[3,10],[0,0],[2,0]]） | int64 | 原始数组 |

## 3. 关键 tiling 参数（GroupedMatmulMxTilingData）

| 参数 | 说明 |
| --- | --- |
| groupNum / coreNum / kSize / nSize | expert 数 / 逻辑 Cube core 数 / 共用 K、N |
| mainBlockSize/Count + firstTailBlockSize/Count + secondTailBlockSize/Count + cubeNumBlocksN | N 三段调度，约束 `main*cnt + tail1*cnt + tail2*cnt == N` 且三 count 之和 = cubeNumBlocksN |
| baseM | M 方向基础 block 大小 |
| groupListType / hasBias | 0 Offset / 1 Count / 2 Sparse；bias 开关 |

## 4. 数据类型组合与约束

- x 固定 FP8 E4M3；weight `float4_e2m1` 或 `float4_e1m2`；scaleA/scaleB E8M0；输出/bias `float16` 或 `bfloat16`。
- groupListType 0/1/2、singleW 0/1、bias 0/1 全覆盖。
- 约束：`K % 64 == 0`、`N % 64 == 0`（cpp:201-202）；单 W `G ≤ 1024` / TensorList `G ≤ 128`（cpp:203-204）。
- 典型规模：totalM=17~48，n=64~448，k=128~2048（csv 9 例）。
