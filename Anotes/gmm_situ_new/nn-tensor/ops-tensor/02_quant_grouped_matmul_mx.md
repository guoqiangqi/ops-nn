# quant_grouped_matmul_mx（MX 量化分组矩阵乘）

> GMM 的 MX 量化基线实现：输入为 MXFP8/MXFP4 + E8M0 静态 scale，输出高精度 fp16/bf16/fp32（无输出量化）。

- 源码路径：`ops-tensor/examples/grouped_matmul/quant_grouped_matmul_mx/`
- 运行芯片：Ascend 950（dav-3510）
- Kernel 入口：`qgmm_mx_kernel<AType, BType, CType, LayoutA, LayoutB, FullLoadMode>`（`quant_grouped_matmul_mx.cpp:49`，头文件 `kernel_qgmm_mx.h`）
- Blaze 组装：`GroupedMatmulWithScaleMx<FullLoadMode>` + `BlockMmad`（BiasType=float）+ `BlockEpilogueEmpty` + `BlockSchedulerGmmSwatWithTailSplit` + `GemmUniversal`（cpp:59-63）

## 1. 计算流程

```
A（MXFP8/MXFP4 值 + E8M0 scaleA）× B（同位宽 MX 值 + E8M0 scaleB）
  → L0C float 累加（Fixpipe 反量化乘 scale）
  → 可选 float bias
  → 输出 CType（fp16/bf16/fp32）
```

- 分组方向由 `LayoutA` 编译期决定：**layoutA=nd ↔ M 轴分组；layoutA=dn ↔ K 轴分组**（cpp:452-454 强制校验）。
  - M 轴：a 为 G 组 `[m_g, K]` 沿 M 拼接（`totalM = Σm_g`，通常每组等长 m）；golden 为各组 `[m_g, N]` 纵向拼接 `[totalM, N]`。
  - K 轴：a 为单 tensor（G 段 `[m, k_g]` 各自转置后拼接），b 单 `[K, N]` 各组读 K 行段，各组独立输出 stack 成 `[G, m, n]`。
- `groupListType`：0=Offset（累积偏移）/ 1=Length / 2=Sparse `[E,2]`（仅 M 轴；K 轴仅 0/1）。

## 2. 输入输出（shape 与 dtype）

符号：`G` = groupNum；`scaleK = ceil(K/64)*2`；`c0 = FP4 ? 64 : 32`；FP4 两元素打包 1 字节。

| tensor | 方向 | shape | dtype | 布局 |
| --- | --- | --- | --- | --- |
| a | 输入 | M 轴：`[G*m, K]`；K 轴：m·k 元素（G 段 `[m, k_g]` 转置拼接） | mxfp8_e4m3 / mxfp8_e5m2 / mxfp4_e2m1 / mxfp4_e1m2 | ND（M 轴）/ DN（K 轴） |
| scaleA | 输入 | M 轴：`[G*m, ceil(K/64)*2]`；K 轴：`(floor(K/64)+G)*m*2`（存储 `[k/64+G, m, 2]`） | E8M0 | ND |
| b (weight) | 输入 | M 轴单 W：G 个 `[K, N]` 拼接（ND 每组 k·n 元素；NZ 每组 `ceil(K/16) × ceil(N/c0)` 帧）；M 轴多 W：G 项 tensor list（各组 K/N 相同）；K 轴单 W：`[K, N]` | 同 a | ND / DN / NZ / ZN |
| scaleB | 输入 | M 轴：G 组各 `[N, ceil(K/64)*2]`；K 轴：`(floor(K/64)+G)*n*2` | E8M0 | ND |
| bias | 输入（可选） | `[G, N]` | float32 | ND |
| c | 输出 | M 轴：`[G*m, N]`；K 轴：`[G, m, n]` | fp16 / bf16 / fp32 | ND |
| groupList | 输入 | int64 `[G]`（Offset/Length）或 `[G,2]`（Sparse） | int64 | ND |

## 3. 关键 tiling 参数（QgmmTilingData）

| 参数 | 说明 |
| --- | --- |
| baseM / baseN / baseK | L0 tile 大小 |
| kAL1 / kBL1 | A/B 的 L1 K 窗口，较大者须为较小者整数倍 |
| scaleKAL1 / scaleKBL1 | scale 的 L1 K 切分，须相等且 ≥ max(kAL1, kBL1) 并为其整数倍 |
| dbL0C | L0C buffer 数量，1/2 |
| l1BufferStage | L1 buffer 数量，2/3 |
| groupType / groupListType / singleW | 分组轴 / groupList 编码 / weight 单张量或多张量 |
| aFullLoad | A 全载入策略，0/1 |

## 4. 数据类型组合与约束

- 输入：mxfp8_e4m3 / mxfp8_e5m2 / mxfp4_e2m1 / mxfp4_e1m2（A/B 同位宽，E1M2 仅 NZ/ZN 布局）。
- FP4 约束：k 为偶数且 ≠2；非转置 weight（ND/NZ）时 n 为偶数。
- K 轴分组仅支持：MXFP8 + 单 W ND + 无 bias + Offset/Length。
- bias 仅 MXFP4 E2M1 场景可选，float32。
- 输出：float16 / bfloat16 / float32。
- 典型规模：m=16~64，n=33~128，k=64~256（csv 27 例）。
