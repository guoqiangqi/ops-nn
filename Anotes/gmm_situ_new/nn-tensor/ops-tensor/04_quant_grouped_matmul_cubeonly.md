# quant_grouped_matmul_cubeonly（AIC-Only Fixpipe 量化分组矩阵乘）

> INT8/FP8 量化 GMM 的 cube-only 路径：scale 反量化在 Fixpipe 搬出阶段完成，无 AIV 参与。

- 源码路径：`ops-tensor/examples/grouped_matmul/quant_grouped_matmul_cubeonly/`
- 运行芯片：Ascend 950（dav-3510）
- Kernel 入口：`QgmmCubeKernel<AType, BType, CType, BiasType, X2ScaleType, LayoutB>`（`quant_grouped_matmul_cubeonly.cpp:203`，`KERNEL_TYPE_AIC_ONLY`，头文件 `kernel_qgmm_cube.h`）
- Blaze 组装：`MatmulWithScaleFixpipeQuant<0, false, KernelGroupedMmadFixpipeQuant>` + `BlockMmad`（B 用 `tuple<BType, X2ScaleType>`）+ `BlockEpilogueEmpty` + `BlockSchedulerGmmSwatWithTailSplit`（cpp:217-223）

## 1. 计算流程

```
量化 A × B → L0C 累加（int8→int32 / fp8→float）
  → Fixpipe 搬出阶段做 scale 反量化（per-tensor scalar 或 per-channel）+ bias 加法
  → 输出 C
```

- 仅 M 轴分组（`groupType=0` 强制，cpp:467），AIC only。
- scale 模式（`x1QuantMode` / `x2QuantMode`，0=DEFAULT / 1=PERTENSOR / 2=PERCHANNEL）：
  - (DEFAULT, PERCHANNEL)：无 scaleA；scaleB 为 uint64 每通道 `[G, N]`，按 block N 范围截取；
  - (DEFAULT, PERTENSOR)：scaleB 每 group 1 个 scalar；
  - (PERTENSOR, PERTENSOR) double-scale：scaleA × scaleB 每 group 各 1 个 scalar 相乘。
- 特有 `gmmArray`：3×128 int32 —— mList 全 -1（M 取 groupList）、kList=k、nList=n（cpp:312-320）；a/b/c/bias 以 4×u64 的 ListTensorDesc 传地址（cpp:173-182）。

## 2. 输入输出（shape 与 dtype）

符号：`G` = groupNum，`totalM = G*m`。

| tensor | 方向 | shape | dtype | 布局 |
| --- | --- | --- | --- | --- |
| a | 输入 | `[totalM, K]` | int8 / fp8_e4m3 | ND（layoutA 固定 nd） |
| b (weight) | 输入 | per group：ND/DN `k*n`；NZ `ceil(k/16) × ceil(n/c0)`；ZN `ceil(k,c0) × ceil(n,16)`；bBytes = G × 该值 | 同 a | ND / DN / NZ / ZN |
| bias | 输入（可选） | `[G, N]` | int32（int8 输入）/ float32（fp8 输入） | ND |
| scaleA | 输入 | float `[G]`，仅 x1QuantMode=PERTENSOR（double-scale） | float32 | 集中存储 |
| scaleB | 输入 | pertensor：`[G]`（float）；perchannel：`[G, N]`（uint64） | float / uint64 | 集中存储 |
| c | 输出 | `[totalM, N]` | fp16 / bf16（int8 输入）或 fp32 / bf16（fp8 输入） | ND |
| groupList | 输入 | int64 `[G]`（Offset/Length）或 `[G,2]`（Sparse） | int64 | ND |

## 3. 关键 tiling 参数

| 参数 | 说明 |
| --- | --- |
| baseM / baseN / baseK | L0 block 大小 |
| kAL1 / kBL1 | A/B 的 L1 K 切分（= stepKa·baseK / stepKb·baseK，可不等） |
| x1QuantMode / x2QuantMode | 0=DEFAULT / 1=PERTENSOR / 2=PERCHANNEL |
| isBias / dbL0C | bias 开关 / L0C 缓冲 |
| groupType / groupListType / singleW | 仅 0 / 0,1,2 / 仅 1 |

## 4. 数据类型组合与约束

- `int8 × int8 → fp16/bf16`（bias int32，pertensor/perchannel scale）。
- `fp8_e4m3 × fp8_e4m3 → fp32/bf16`（bias float32，pertensor/double-scale/perchannel）。
- 典型规模：G=2，m=16，n=64，k=64（csv 11 例）。
