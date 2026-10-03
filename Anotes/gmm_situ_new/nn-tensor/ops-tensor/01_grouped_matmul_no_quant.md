# grouped_matmul_no_quant（非量化分组矩阵乘）

> GMM 的非量化基线：对齐 `aclnnGroupedMatmulV5`（Ascend 950）非量化场景，x/weight/bias/y 同 dtype。

- 源码路径：`ops-tensor/examples/grouped_matmul/grouped_matmul_no_quant/`
- Kernel 入口：`GmmNoQuantKernel<AType_, LayoutA_, LayoutB_>`（`grouped_matmul_no_quant.cpp:391`，头文件 `blaze/gemm/kernel/kernel_grouped_matmul.h`）
- Blaze 组装：`MatmulMultiBlockBasic<0,0,KernelGroupedMmadNoQuant,0,OVERWRITE>` + `BlockMmad` + `BlockEpilogueEmpty` + `BlockSchedulerGmmNoQuant` + `GemmUniversal`（cpp:403-409）

## 1. 计算流程

```
x / weight(+bias) / groupList
  → 按 groupList 逐组解析 splitValue
  → BlockSchedulerGmmNoQuant 推进组偏移并做组内 baseM×baseN SWAT 波前分块
  → BlockMmad 逐 tile matmul
  → y（OVERWRITE 写出）
```

### 分组语义（groupType）

| groupType | 含义 | 说明 |
| --- | --- | --- |
| -1 | 不分组 m-m-m | 各组独立 `x_i @ w_i → y_i`，不读 groupList |
| 0 | M 轴分组 | s-s-s（x 单/weight 单 `[G,K,N]`/y 单）、s-m-s（weight 为 2D tensor list）、m-m-s（多 x，tiling 归一化为不分组 dense 寻址，kernel 不读 groupList） |
| 2 | K 轴分组 | x 必须转置为 `[K, M]`（TRANS_A）；不支持 bias/NZ weight/sparse groupList；空 K 组由 AIV 补零输出 |

### groupListType

- 0 = cumsum 累积和；1 = count 各组大小；2 = sparse `[E,2]` 对（仅 M 轴；第一列为实际组索引用于定位 weight/bias，非零组前置）。

## 2. 输入输出（shape 与 dtype）

| tensor | 方向 | shape | dtype | 布局 |
| --- | --- | --- | --- | --- |
| x | 输入 | M 轴单：`[M, K]`；M 轴多：G 项 `[m_i, K]`（Σm_i = M）；K 轴：转置 `[K, M]` | fp16 / bf16 / fp32 | ND（K 轴为 DN 转置） |
| weight | 输入 | M 轴单 ND：`[G, K, N]`；M 轴单 NZ：`[G, ceil(N/c0)/c0, ceil(K/16)/16, 16, c0]` 5D 帧（c0 = 32/elemSize）；M 轴多：G 项 `[K, N]`（ND）或 NZ 帧；K 轴单：`[K, N]` 共享（各组读 K 行段）；K 轴多：G 项 `[k_g, N]` | 同 x | ND / FRACTAL_NZ |
| bias | 输入（可选） | 单：`[G, N]`；多：G 项 `[N]` | 同 x | ND |
| y | 输出 | M 轴：`[totalM, N]`（totalM = 单 x 的 M 或 Σm_i）；K 轴单：`[G, M, N]`；K 轴多：G 项 `[M, N]` | 同 x | ND |
| groupList | 输入 | int64 `[G]`（type 0/1）或 `[G,2]` → 2G 元素 | int64 | ND |

## 3. 关键 tiling 参数（GmmNoQuantTilingData）

| 参数 | 说明 |
| --- | --- |
| groupNum / groupType / groupListType / singleX / singleWeight / singleY / hasBias / weightNoL2Cache | 分组与存储描述 |
| mTailCnt / nTailCnt | 末组尾部 tile 拆分 |
| m / n / k | M 轴：m = 单 x 的 M 或 Σm_i；K 轴：m = M |
| baseM / baseN / baseK | L0 tile |
| stepKa / stepKb | kL1 = baseK * min(stepKa, stepKb) |
| dbL0C | L0C 双缓冲 |

## 4. 数据类型组合与约束

- dtype：float16 / bfloat16 / float32，x/weight/bias/y 四 tensor 同 dtype。
- NZ weight 约束：`k % 16 == 0` 且 `n % (32/dtypeSize) == 0`；K 轴分组不支持 NZ weight。
- K 轴分组不支持 bias；不分组（m-m-m）不传 groupList。
- M 轴分组 groupList 各组尺寸之和须等于 x 第一维；K 轴须等于 K。
- 典型规模：m=16~48，n=64，k=64~128，G=2~4（csv 15 例）。
