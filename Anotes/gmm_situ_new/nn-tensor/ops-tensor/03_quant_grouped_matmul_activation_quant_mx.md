# quant_grouped_matmul_activation_quant_mx（GMMAQ：GMM + GeluTanh + MX 动态量化输出）

> 与 `group_matmul_situ_quant` 结构最接近的参考实现：**分组矩阵乘 → 激活 → 在位（situ）MX 动态量化，双输出 Y + YScale**。

- 源码路径：`ops-tensor/examples/grouped_matmul/quant_grouped_matmul_activation_quant_mx/`
- 运行芯片：Ascend 950（dav-3510）
- Kernel 入口：`GmmaqMxKernel<AType, BType, OutType>`（`quant_grouped_matmul_activation_quant_mx.cpp:55`，`KERNEL_TYPE_MIX_AIC_1_2`，头文件 `kernel_qgmm_mx_activation_quant.h`）

## 1. 计算流程

```
MX Grouped MatMul（AIC：float L0C 累加，DualDst Fixpipe 写 UB）
  → AIV×2 按 M 均分 tile：GeluTanh 激活（fp32 计算，中间结果转 bf16）
  → MX 动态量化（沿 N 每 32 元素求 shared exponent；yScale 以每 64 个 N 元素存 2 个 E8M0）
  → 写回 y（FP8/FP4）+ yScale（E8M0）
```

- GeluTanh 公式：`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
- Blaze 组装（cpp:64-70）：
  - Policy = `GroupedMatmulWithScaleMx<0, false, KernelGroupedMmadWithScaleMxActivationQuant>`
  - BlockMmad：A=ND、B=NZ、C/bias=float
  - Epilogue = `BlockEpilogueGeluTanhMxQuant<OutType, float>`
  - Scheduler = `BlockSchedulerGmmSwatWithTailSplit`（融合路径末组不做 tail split，防 yScale 64 元素组被覆盖）
- 启动：`<<<GetAicCoreNum()>>>`（cpp:189）
- 固定语义（cpp:45-47, 77-80）：`groupType=0`（M 轴分组）、`groupListType=1`（Length，每组长度=m）、`singleW=1`、A=ND、Weight=单 tensor FRACTAL_NZ、bias 关闭。
- `epilogueParams = {y, yScale, baseM, baseN, scaleAlg, dstTypeMax}`（cpp:75）

## 2. 输入输出（shape 与 dtype）

符号：`G` = groupNum，`m` = 每组 M，`n` = N，`k` = K；`c0 = FP4 ? 64 : 32`（cpp:157）；`scaleK = ceil(k/64)*2`、`scaleN = ceil(n/64)*2`（cpp:109-112, 160-161）；FP4 两元素打包 1 字节（cpp:114-123）。

| tensor | 方向 | shape | dtype | 布局 |
| --- | --- | --- | --- | --- |
| x | 输入 | `[G*m, K]`（G 组 `[m, K]` 沿 M 拼接） | mxfp8_e4m3 / mxfp4_e2m1 | ND |
| weight | 输入 | 单 tensor，G 组每组 NZ 帧 `ceil(K/16) × ceil(N/c0)`，逻辑每组 `[K, N]` | 同 x | FRACTAL_NZ |
| xScale | 输入 | `[G*m, ceil(K/64)*2]` | E8M0 (fp8_e8m0_t) | ND |
| weightScale | 输入 | G 组每组 `[N, ceil(K/64)*2]` | E8M0 | ND |
| groupList | 输入 | int64 `[G]`，Length 型，各组恒等于 m | int64 | ND |
| c（中间结果） | - | float32 `[G*m, N]` | float32 | ND |
| **y** | 输出 | **`[G*m, N]`**；FP8 = G*m*n 字节，FP4 = (G*m*n+1)/2 字节 | fp8_e4m3fn_t / fp4x2_e2m1_t（与输入同 dtype） | ND |
| **yScale** | 输出 | **`[G*m, ceil(N/64)*2]`**（等价 `(G*m, ceil(N/64), 2)`），总字节 = G*m*ceil(n/64)*2 | E8M0 | ND 行连续 |

### Y / YScale shape 推导要点

- `y`：全部 G 组输出沿 M 拼接后整体量化存储，元素数 `G*m*n`；FP8 按 1 字节/元素、FP4 按 2 元素/字节打包。
- `yScale`：每行（每个 M 行）的 scale 元素数 `scaleN = ceil(N/64)*2`（N 方向每 32 元素一个 shared exponent，但地址粒度为每 64 个 N 元素 2 个 E8M0——E8M0 scale 双 lane 布局），总元素数 `G*m*ceil(N/64)*2`。

## 3. 关键 tiling / 属性参数

| 参数 | 说明 |
| --- | --- |
| baseM / baseN / baseK | L0 计算块大小；UB 约束 `ceil(baseM/2)*baseN <= 128*256`（epilogue doc:250-254） |
| kAL1 / kBL1 | A、weight 在 L1 的 K 切分 |
| scaleKAL1 / scaleKBL1 | scaleA、scaleB 在 L1 的 K 切分 |
| dbL0C | L0C buffer 数量，1/2 |
| l1BufferStage | L1 buffer 数量，2/3 |
| scaleAlg | 1=cuBLAS（FP8 用）；2=FP4 动态 dtype range（FP4 E2M1 用）；0=OCP |
| dstTypeMax | FP4 动态量化目标类型最大值，样例覆盖 0/6/9/12 |

## 4. 数据类型组合与约束

- 输入/输出 dtype 组合（csv 9 例）：`mxfp8_e4m3`（scaleAlg=1，输出 FP8 E4M3）与 `mxfp4_e2m1`（scaleAlg=2，输出 FP4 E2M1）；x/weight/y 同 dtype，scale 全 E8M0。
- 典型规模：G=1/2/3/4，m=16~32，n=32~256，k=64。
- 约束：groupNum ≤ 8、k % 16 == 0、n % 32（FP8）或 % 64（FP4）、baseM ≥ 16（cpp:232-237）。
- 数据生成脚本用全零 payload + E8M0 scale=1，golden 可字节级精确比对。
