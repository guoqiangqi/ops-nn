# StreamK 技术介绍与 QBMM MX 适配

内容覆盖 StreamK 的提出背景、收益模型、计算流程，以及 QBMM MX StreamK 适配所需的 host tiling 与 device kernel 模块。

## 0. 一页结论

StreamK 解决的是 matmul 在某些 shape 下的核利用率问题。传统 ASWT 模板主要沿 `M/N` 维度切 tile，一个 AIC core 处理一个 `MN tile` 的完整 `K`。当 `MN tile` 数量太少，或者最后一轮只剩很少的 `tail MN tile` 时，会出现大量 core 空转。

StreamK 这个概念来自论文 [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](https://arxiv.org/abs/2301.03598)。原作者把它描述为一种 work-centric 的 GEMM 并行分解：不再只按输出 `MN tile` 给处理单元分活，而是把 GEMM 的整体 MAC-loop iteration 尽量均匀地分给物理处理单元。在 QBMM MX StreamK 适配中，可以理解为在 `M/N` 并行度不够时，把 `K` 维也纳入调度维度。一个 `MN tile` 可以拆成多个 `K tile` 分给多个 core 计算 partial result，再由 AIV epilogue 把 partial result 汇总写回 `C`。

对 QBMM MX 来说，StreamK 还要额外处理 MX scale。host tiling 需要给出 `singleCoreK`、`kL1`、`usedCoreNum` 等 StreamK 参数；device kernel 需要在 `BlockMmad` 中完成 `A/B data` 和 `scaleA/scaleB` 的 L1/L0 搬运，并在 SK 场景把 L0C partial 写到 workspace，由 epilogue 归约。

## 1. 背景和基本概念

### 1.1 ASWT 基线

ASWT 可以理解为当前 matmul 的常规高性能模板之一：host 侧根据 shape 和硬件资源选出 `baseM/baseN/baseK`，device 侧把输出矩阵按 `M/N` 划分成多个 `MN tile`，每个 core 负责一个 tile 的完整 `K` 方向计算。

ASWT 的优势是流程简单，主路径没有 split-K workspace 归约开销。只要 `MN tile` 数量足够多，每一轮都能把 AIC core 填满，利用率就很好。

ASWT 的短板出现在三类 shape：

1. 小 `M/N` 大 `K`：`MN tile` 总数少，很多 core 没活干，但每个 tile 的 `K` 又很长，单个 core 计算时间很长。
2. tail 轮低利用率：`MN tile` 总数大于 core 数，但最后一轮只剩很少 tile，例如 48 个 AIC 只剩 5 个 tile，最后一轮只有 5 个 core 忙。
3. 为了填满 core 被迫切小 `baseM/baseN`：ASWT 只能从 `M/N` 维度制造并行度，当原始 `MN tile` 不够时，会倾向于把 `baseM/baseN` 切得更小。这样虽然 core 数够了，但同一片 A 或 B 会被更多 `MN tile` 重复从 GM 搬到 L1，MTE2 搬运量明显增加。

### 1.2 原论文视角

Stream-K 的原始论文由 Muhammad Osama、Duane Merrill、Cris Cecka、Michael Garland 和 John D. Owens 提出，其中 Duane Merrill、Cris Cecka、Michael Garland 来自 NVIDIA。论文发表于 PPoPP 2023，预印版发布于 2023 年 1 月，作者页面也把它关联到 NVIDIA CUTLASS library。

原作者对问题的定义是 `quantization inefficiency`：传统 data-parallel GEMM 以输出 tile 为调度单位，如果输出 tile 数不能被 SM/core 数整除，最后一波就会有处理单元空闲。论文举了一个 4 个 SM、9 个输出 tile 的例子，传统 data-parallel 的理论利用率上限只有 75%。把 tile 切小可以把 tile 数变成 18，使理论利用率提升到 90%，但更小 tile 会降低 cache/scratchpad 效率，也会提高 memory operation 相对 MAC instruction 的比例。

Stream-K 的关键变化是把调度单位从“一个完整输出 tile”下沉到“MAC-loop iteration”。论文中的 `MacLoop` 可以理解为一个 CTA/threadblock 对某个输出 tile 的一段 `K` 方向累加工作，工作体积是 `BLK_M * BLK_N * BLK_K`。Stream-K 会把所有输出 tile 的 `MAC-loop iterations` 线性化，然后把这个总工作量近似均匀地切给固定数量的 CTA/处理单元。

```text
data-parallel:
  output tile -> CTA
  each CTA computes all K iterations for that tile

Stream-K:
  all output tiles' K-loop iterations -> linear work stream
  each CTA gets a contiguous interval of that stream
  interval may start/end inside an output tile
```

如果某个 CTA 的起点或终点落在一个 output tile 中间，它就只能产生 partial sum。论文中的 basic Stream-K 会把 partial sum 放到 temporary global storage，并用 flag 做同步；负责完成该 output tile 的 CTA 在写回 C 之前，会读取其他 CTA 的 partial sum 并累加。

```mermaid
flowchart LR
    A["GEMM volume<br/>M tiles x N tiles x K iterations"] --> L["linear MAC-loop iteration stream"]
    L --> C0["CTA/core 0<br/>contiguous iter range"]
    L --> C1["CTA/core 1<br/>contiguous iter range"]
    L --> C2["CTA/core 2<br/>contiguous iter range"]
    C0 --> P["partial sums<br/>temporary workspace"]
    C1 --> P
    C2 --> R["owner / ending CTA<br/>accumulate peer partials"]
    P --> R
    R --> O["final output tile C"]
```

原作者强调的优势有四个：

1. 近似均匀地分配 MAC-loop iterations，因此 workload imbalance 很小；单个 MAC-loop iteration 比完整 output tile 小得多，粒度更细。
2. 可以保留理想 blocking factor，不必为了让 tile 数凑齐 core 数而频繁切小 `M/N` tile。
3. partial sum 的通信、同步和临时存储开销主要随 CTA/core 数增长，而不是随输出 tile 总数增长。
4. 可以用每种精度一个主要 tile configuration 获得更稳定的性能响应，减少依赖大量 kernel ensemble 和复杂 kernel-selection heuristic。

论文结果显示，Stream-K 在 NVIDIA A100 上对大量 GEMM shape 有更稳定的性能响应；摘要中报告相对 CUTLASS 与 cuBLAS 的峰值加速分别可到 14x 和 6.7x，并在 32,824 个 GEMM 几何形状上取得更高、更一致的平均表现。论文也说明 Stream-K 已在 CUTLASS 2.11 中开源。

边界条件同样重要。原作者并不认为“能 split 就一定收益”。Appendix 的模型把收益看成 strong scaling 问题：增加并行度可以减少每个 CTA 的 MAC-loop 工作量，但会引入 partial sum 写读、同步和累加开销。对于 memory-bound 小 shape，Stream-K 可能因为增加额外 memory workload 而不占优。因此实际实现一般需要准入条件或 cost model。

论文还提出了 hybrid Stream-K。basic Stream-K 可能让不同 CTA 从不同 K offset 开始，影响 cache reuse；hybrid 策略会把大部分完整 output tile 仍按 data-parallel 跑，只把最后不满波或少量区域交给 Stream-K。论文里讨论了 `data-parallel + one-tile Stream-K` 和 `two-tile Stream-K + data-parallel` 两类混合调度。QBMM MX StreamK 的 tail/DPSK 路径更接近这种 hybrid 思路：主波仍按 DP，尾部低利用率区域沿 K 拆分并通过 workspace/epilogue 汇总。

### 1.3 StreamK 的核心思想

StreamK 把 `K` 维切成多个 `singleCoreK` 片段，让多个 core 一起计算同一个 `MN tile` 的不同 `K` 区间。

```text
ASWT:
  core_i computes C[m_tile, n_tile] = sum over whole K

StreamK:
  core_i computes partial C[m_tile, n_tile, k_tile]
  workspace stores partial results
  epilogue reduces partials over K and writes final C
```

这样做的代价是多了一次 workspace 写入、一次 workspace 读取和一次 partial reduction；收益是提升低并行 shape 下的 AIC 占用率、缩短尾波或小 MN 场景的长尾时间，并允许 host 选择更大的 `baseM/baseN`，减少 ASWT 小块切分带来的 MTE2 重复搬运。

### 1.4 数据计算流图

先从数据流看 ASWT 和 StreamK 的区别。ASWT 中，一个 core 拿到一个 `MN tile` 后，会把这个 tile 对应的完整 `K` 方向都算完，然后直接写回 `C`。

```mermaid
flowchart LR
    A["GM A<br/>M tile x K"] --> MTE2A["MTE2<br/>A GM -> L1"]
    B["GM B<br/>K x N tile"] --> MTE2B["MTE2<br/>B GM -> L1"]
    MTE2A --> L1A["L1 A buffer"]
    MTE2B --> L1B["L1 B buffer"]
    L1A --> L0A["L0A"]
    L1B --> L0B["L0B"]
    L0A --> MMAD["MMAD<br/>sum over whole K"]
    L0B --> MMAD
    MMAD --> L0C["L0C full result"]
    L0C --> C["FixPipe<br/>write C"]
```

StreamK 中，`MN tile` 不一定由一个 core 算完整 `K`。当 tile 进入 SK 区时，不同 core 只负责不同 `K tile`，先把 partial result 写到 workspace，再由 AIV epilogue 做 K 方向归约。

```mermaid
flowchart TD
    T["Host tiling<br/>baseM/baseN/baseK<br/>singleCoreK/kL1/usedCoreNum"] --> S["BlockSchedulerStreamK<br/>tileIdx -> m/n/k coord"]

    S --> D{"tile type"}
    D -- "DP tile<br/>whole K" --> DP["AIC BlockMmad<br/>compute full K"]
    DP --> C1["FixPipe<br/>write C directly"]

    D -- "SK tile<br/>split K" --> SK0["AIC core 0<br/>K tile 0 partial"]
    D -- "SK tile<br/>split K" --> SK1["AIC core 1<br/>K tile 1 partial"]
    D -- "SK tile<br/>split K" --> SKN["AIC core n<br/>K tile n partial"]

    SK0 --> W["workspace<br/>partial C[m,n,k0..kn]"]
    SK1 --> W
    SKN --> W
    W --> E["AIV epilogue<br/>reduce over K tiles"]
    E --> C2["write final C"]
```

对 QBMM MX 来说，StreamK 的数据流还要把 scale 带上。A/B data 和 ScaleA/ScaleB 都从 GM 经过 MTE2 搬到 L1，再进入 L0/L0Scale 参与 MX MMAD。

```mermaid
flowchart LR
    GA["GM A data"] --> A1["MTE2<br/>A -> L1"]
    GB["GM B data"] --> B1["MTE2<br/>B -> L1"]
    GSA["GM ScaleA<br/>per-token/group"] --> SA1["MTE2<br/>ScaleA -> L1"]
    GSB["GM ScaleB<br/>per-group"] --> SB1["MTE2<br/>ScaleB -> L1"]

    A1 --> LA["L1 A buffer"]
    B1 --> LB["L1 B buffer"]
    SA1 --> LSA["L1 ScaleA buffer"]
    SB1 --> LSB["L1 ScaleB buffer"]

    LA --> L0A["L0A"]
    LB --> L0B["L0B"]
    LSA --> L0SA["L0ScaleA"]
    LSB --> L0SB["L0ScaleB"]

    L0A --> MX["MX MMAD<br/>data * scale accumulate"]
    L0B --> MX
    L0SA --> MX
    L0SB --> MX
    MX --> L0C2["L0C partial/full"]
    L0C2 --> OUT{"SK scene?"}
    OUT -- "No" --> OC["C GM"]
    OUT -- "Yes" --> OW["workspace GM"]
    OW --> RED["AIV StreamK epilogue"]
    RED --> OC
```

三张图分别展示 ASWT 的基线数据流、StreamK 引入 workspace/epilogue 的原因，以及 QBMM MX 相比非量化场景额外引入的 scale 搬运和 K 对齐约束。

## 2. 收益点和 ASWT 对比公式

下面的公式属于调度层面的估算模型，不是 cycle-accurate 性能模型。真实收益还会受 L1 搬运、FixPipe、workspace 带宽、AIV reduction、MX scale 搬运影响。

### 2.1 符号定义

```text
C  = AIC core 数，也就是 usedCoreNum
B  = batchC
BM = baseM
BN = baseN
BK = baseK
T  = B * ceil(M / BM) * ceil(N / BN)    # MN tile 总数
R  = T % C                              # ASWT 最后一轮 tail tile 数
S  = ceil(K / singleCoreK)              # 一个 MN tile 沿 K 拆出的份数
Cost(K) = 单个 MN tile 完整 K 方向计算成本
Reduce(S) = S 个 partial result 的 epilogue 归约成本

BytesA(BM, K) = 一个 A tile 的 GM->L1 搬运字节数
BytesB(BN, K) = 一个 B tile 的 GM->L1 搬运字节数
```

ASWT 的调度粒度只有 `MN tile`，所以总调度任务数是 `T`：

```text
W_aswt = ceil(T / C)
U_aswt = T / (C * W_aswt)

I_tail_aswt =
    0,     if R == 0
    C - R, if R != 0
```

其中 `W_aswt` 是 ASWT wave 数，`U_aswt` 是 core-slot 利用率，`I_tail_aswt` 是最后一轮空闲 core 数。

### 2.2 tail/DPSK 场景收益

tail/DPSK 场景中，StreamK 不改变前面的完整 DP wave，只把最后一轮 `R` 个 tail MN tile 沿 K 拆成 `S` 份。

```text
T_streamk_tail = (T - R) + R * S
W_streamk_tail = floor(T / C) + ceil(R * S / C)
U_streamk_tail = T_streamk_tail / (C * W_streamk_tail)

I_tail_streamk = C * ceil(R * S / C) - R * S
```

tail 部分的理想时间对比可以写成：

```text
Time_tail_aswt ~= Cost(K)

Time_tail_streamk ~= ceil(R * S / C) * Cost(K / S) + Reduce(S)
                  ~= ceil(R * S / C) / S * Cost(K) + Reduce(S)
```

因此 tail/DPSK 有收益的核心条件是：

```text
ceil(R * S / C) / S + Reduce(S) / Cost(K) < 1
```

直观解释：

1. `R` 越小，ASWT 最后一轮越浪费，StreamK 越有机会收益。
2. `K` 越大，`Cost(K)` 越大，workspace 和 reduction 开销占比越低。
3. `S` 不需要无限大，通常希望 `R * S` 接近或略超过 `C`，让最后的 SK 任务填满 core。

例子：`C = 48`，`T = 53`，所以 `R = 5`。ASWT 最后一轮只有 `5/48 = 10.4%` core-slot 利用率。如果取 `S = 10`，tail SK 任务数为 `50`，需要 2 个 wave，tail 利用率变为 `50/(48*2)=52.1%`。理想 tail 计算时间约为 `2/10 = 20%` 的完整 K 时间，再扣除 reduction 开销后仍可能有明显收益。

### 2.3 小 MN 大 K 场景收益

小 MN 大 K 场景中，`T <= C/2`，ASWT 从第一轮开始就填不满 core：

```text
U_aswt_small = T / C
Time_aswt_small ~= Cost(K)
```

StreamK 会把每个 MN tile 都沿 K 拆开：

```text
T_streamk_small = T * S
W_streamk_small = ceil(T * S / C)
U_streamk_small = T * S / (C * W_streamk_small)

Time_streamk_small ~= ceil(T * S / C) * Cost(K / S) + Reduce(S)
                   ~= ceil(T * S / C) / S * Cost(K) + Reduce(S)
```

理想收益条件是：

```text
ceil(T * S / C) / S + Reduce(S) / Cost(K) < 1
```

如果 `S ~= ceil(C / T)` 且 `K` 足够大，`T * S` 可以接近 `C`，小 MN 场景的 core 利用率可以从 `T/C` 提升到接近 1。

### 2.4 大 MN base 块带来的 MTE2 搬运收益

还有一类收益不直接来自 tail 或小 MN 的 core-slot 利用率，而是来自 `baseM/baseN` 选择。

ASWT 为了让 `MN tile` 数量接近或超过 `C`，可能会把 `baseM/baseN` 切小。假设：

```text
BM_aswt, BN_aswt = ASWT 为填核选择的小 base 块
BM_sk,   BN_sk   = StreamK 使用 K 维补并行后可选择的较大 base 块

mCnt_aswt = ceil(M / BM_aswt)
nCnt_aswt = ceil(N / BN_aswt)
T_aswt = B * mCnt_aswt * nCnt_aswt

mCnt_sk = ceil(M / BM_sk)
nCnt_sk = ceil(N / BN_sk)
T_sk = B * mCnt_sk * nCnt_sk
S = ceil(K / singleCoreK)
```

ASWT 的粗略 MTE2 搬运量可以估算为：

```text
MTE2_aswt ~= B * (
    mCnt_aswt * nCnt_aswt * BytesA(BM_aswt, K)
  + mCnt_aswt * nCnt_aswt * BytesB(BN_aswt, K)
)
```

这个式子故意写成 `mCnt * nCnt` 级别，是为了强调 ASWT 的重复搬运：同一个 `M tile` 的 A 数据会随着不同 `N tile` 重复搬运，同一个 `N tile` 的 B 数据也会随着不同 `M tile` 重复搬运。实际 kernel 可能通过 L1/L2/cache 和滑窗降低一部分重复，但切得越碎，重复搬运趋势越明显。

StreamK 可以把部分并行度放到 K 维，因此 `BM_sk/BN_sk` 可以更大，`MN tile` 数更少：

```text
MTE2_streamk ~= B * (
    mCnt_sk * nCnt_sk * S * BytesA(BM_sk, K / S)
  + mCnt_sk * nCnt_sk * S * BytesB(BN_sk, K / S)
)
```

因为 `S * BytesA(BM_sk, K / S) ~= BytesA(BM_sk, K)`，`S * BytesB(BN_sk, K / S) ~= BytesB(BN_sk, K)`，所以可以近似看成：

```text
MTE2_streamk ~= B * (
    mCnt_sk * nCnt_sk * BytesA(BM_sk, K)
  + mCnt_sk * nCnt_sk * BytesB(BN_sk, K)
)
```

当 `BM_sk > BM_aswt` 或 `BN_sk > BN_aswt` 时，通常有：

```text
mCnt_sk * nCnt_sk < mCnt_aswt * nCnt_aswt
MTE2_streamk < MTE2_aswt
```

这类收益可以理解为：ASWT 用更小的 `MN tile` 换 core 数，代价是 MTE2 重复搬运；StreamK 用 `K tile` 补 core 数，让 `MN tile` 保持更大，从而减少 A/B data 以及 QBMM MX scale 的重复搬运。

粗略收益条件可以写成：

```text
MTE2_aswt - MTE2_streamk > WorkspaceWrite + WorkspaceRead + Reduce(S)
```

对 QBMM MX 来说，这个收益更值得关注，因为除了 A/B data，`ScaleA/ScaleB` 也会随 `MN/K` tile 搬运。更大的 `baseM/baseN` 可以减少 scale 的重复搬运次数，但必须同时满足 L1 容量和 MX scale K 对齐。

### 2.5 QBMM MX 的额外收益门槛

QBMM MX 比非量化 matmul 多了 scale 数据搬运和 layout 约束，因此准入条件更保守：

1. `K` 必须足够大，用计算量摊薄 workspace 与 reduction 开销。
2. `A/B/C` 必须是 `FORMAT_ND`，便于当前 Tensor API kernel 统一切片。
3. 仅支持 MX per-group，scale 按 group 组织，host 和 kernel 都要保持 K 方向对齐。
4. 需要 `aivNum == aicNum * 2`，保证 AIC partial 计算和 AIV epilogue 协同关系成立。

## 3. StreamK 准入条件

### 3.1 非量化 StreamK 的准入逻辑

非量化 `MatMulV3BasicStreamKTiling` 在 DAV_3510 上有两条准入路径。

SK 小 MN 大 K：

```text
ceil_align(K, 256) >= max(8192, C * 256) / dtypeSize
mCnt = ceil(M / alignValue)
nCnt = ceil(N / alignValue)
mCnt * nCnt <= C / 2
```

其中 `fp32 && !hf32` 时 `alignValue = 32`，其他常见场景用 `256`。

tail/DPSK：

```text
M % 256 == 0
N % 256 == 0
K >= max(8192, C * 128) / dtypeSize
T = ceil(M / 256) * ceil(N / 256)
T >= C
T % C != 0
T % C <= C / 2
```

这和前面的收益公式一致：只有 tail 足够小、K 足够大时，才值得用 split-K 处理最后一轮。

### 3.2 QBMM MX StreamK 的准入逻辑

QBMM MX 的 StreamK 准入继承非量化思路，但加入 MX 约束：

```text
isMxPerGroup == true
A/B dtype in {mxfp8, mxfp4}
A/B/C format == FORMAT_ND
aivNum == aicNum * 2
arch == DAV_3510
```

SK 小 MN 大 K：

```text
dtypeSize = sizeof(A dtype)
fp4 dtypeSize 按 1 处理
kThreshold = max(8192, C * 256) / dtypeSize

mCnt = ceil(M / 256)
nCnt = ceil(N / 256)
T = batchC * mCnt * nCnt

ceil_align(K, 256) >= kThreshold
T <= C / 2
```

tail/DPSK：

```text
dtypeSize = sizeof(A dtype)
fp4 dtypeSize 按 1 处理
kThreshold = max(8192, C * 128) / dtypeSize

mCnt = ceil(M / 256)
nCnt = ceil(N / 256)
T = batchC * mCnt * nCnt
R = T % C

M % 256 == 0
N % 256 == 0
K >= kThreshold
T >= C
R != 0
R <= C / 2
```

## 4. Host Tiling 计算流程

host tiling 的职责是判断是否走 StreamK，并产出 device kernel 需要的参数。QBMM MX StreamK 使用独立 tiling 类，与原 ASW tiling 流程解耦。

```mermaid
flowchart TD
    A["Tiling registry<br/>strategy::MX_STREAMK"] --> B["QBMMV3StreamKTiling"]
    B --> C["GetPlatformInfo"]
    C --> D["GetShapeAttrsInfo"]
    D --> E["CheckDtype / CheckShape"]
    E --> F["IsCapable"]
    F --> G{"SK or tail/DPSK capable?"}
    G -- "No" --> H["fallback to ASW / lower priority tiling"]
    G -- "Yes" --> I["CalcBaseBlock<br/>BaseBlockMode::STREAMK"]
    I --> J["CalcL1Tiling<br/>L1TilingMode::STREAMK"]
    J --> K["SetTilingData"]
    K --> L["GetTilingKey"]
    L --> M["GetWorkspaceSize"]
    M --> N["PostTiling"]
```

### 4.1 base block 生产逻辑

base block 的目标是同时满足四件事：

1. `baseM/baseN` 让 `MN tile` 数能反映真实并行度。
2. `singleCoreK` 决定 StreamK 沿 K 拆多少份。
3. `baseK` 满足 L0 容量和 MX K 对齐要求。
4. 在 K 维可以补并行度时，尽量避免为了填核把 `baseM/baseN` 切得过小，从而减少 MTE2 重复搬运。

初始选择：

```text
baseM = ceil_align(min(M, 256), baseMAlign)
baseN = ceil_align(min(N, 256), baseNAlign)
mCnt = ceil(M / baseM)
nCnt = ceil(N / baseN)
T = batchC * mCnt * nCnt
```

小 MN 大 K 路径：

```text
if T <= C / 2:
    if C/3 < mCnt < C/2:
        mCnt = C/2
    if C/3 < nCnt < C/2:
        nCnt = C/2

    baseM = ceil_align(ceil(M / mCnt), baseMAlign)
    baseN = ceil_align(ceil(N / nCnt), baseNAlign)
    T = batchC * mCnt * nCnt

    streamKCnt = max(C / T, 1)
    singleCoreK = ceil(K / streamKCnt)
```

这条路径的另一个价值是让 `baseM/baseN` 不必像 ASWT 那样继续缩小来制造更多 `MN tile`。当 `streamKCnt` 能提供足够 K 维并行度时，较大的 `baseM/baseN` 可以降低 `mCnt * nCnt`，减少 A/B data 和 MX scale 的重复 GM->L1 搬运。

tail/DPSK 路径：

```text
if T > C / 2:
    R = T % C
    streamKCnt = max(C / R, 1)
    skSingleCoreK = ceil(K / streamKCnt)
    streamKCnt = ceil(K / skSingleCoreK)
    singleCoreK = skSingleCoreK
```

最后统一做 K 方向对齐和 L0 约束：

```text
singleCoreK = ceil_align(singleCoreK, baseKAlign)
kValueMax = floor_align(L0A_capacity / max(baseM, baseN), baseKAlign)
baseK = min(singleCoreK, kValueMax, ceil_align(K, baseKAlign))
```

QBMM MX per-group 中，`baseKAlign` 按 64 处理。原因是 MX scale 以 32 group 为基础，kernel 侧常用 `ceil(K / 64) * 2` 表示两个 32-group scale，host 和 device 要在 64 粒度上对齐。

### 4.2 L1 tiling 生产逻辑

StreamK 的 L1 计算围绕 `singleCoreK` 展开，而不是完整 `K`：

```text
targetK = singleCoreK
stepKMax = max(ceil(targetK / baseK), 1)
if MX per-group:
    stepKMax = min(stepKMax, 4)
```

然后从大到小尝试 `stepK`：

```text
for stepK in [stepKMax ... 1]:
    kL1 = min(stepK * baseK, targetK)

    usedL1 = size(A[baseM, kL1]) * 2
           + size(B[kL1, baseN]) * 2
           + size(scaleA[baseM, ceil(kL1 / 32)]) * 2
           + size(scaleB[ceil(kL1 / 32), baseN]) * 2

    if usedL1 <= leftL1:
        stepKa = stepKb = stepK
        depthA1 = depthB1 = stepK * 2
        scaleFactorA = scaleFactorB = 1
        break
```

这里的关键点是 MX scale 也要进入 L1 预算。`stepKMax` 对 MX 限制到 4，是为了避免单次 L1 装入过大，挤压 A/B data、scale 和 bias 空间。

### 4.3 tiling data 输出

除了原有 `baseM/baseN/baseK/stepKa/stepKb/depthA1/depthB1`，StreamK 还必须输出：

```text
singleCoreK  # 每个 SK partial 负责的 K 长度
kL1          # 每次 L1 搬入的 K 长度
usedCoreNum  # kernel scheduler 使用的 AIC core 数
```

workspace 大小一般按每个 AIC core 一个 `256 * 256 * fp32` partial buffer 估算，再加 RPC 工作区：

```text
workspace ~= C * 256 * 256 * sizeof(float) + RPC_WORKSIZE * MB
```

## 5. Device Kernel 计算流程

### 5.1 scheduler 的 tile 总数

StreamK scheduler 会把 tile 划成 DP 区和 SK 区。

```text
mTileNum = ceil(M / baseM)
nTileNum = ceil(N / baseN)
skKTileNum = ceil(K / singleCoreK)

tailMNTileNum = (mTileNum * nTileNum) % usedCoreNum

tileNum = (mTileNum * nTileNum - tailMNTileNum)
        + tailMNTileNum * skKTileNum
```

`mTileNum * nTileNum - tailMNTileNum` 是 DP 区，仍然每个 `MN tile` 计算完整 K。`tailMNTileNum * skKTileNum` 是 SK 区，每个 tail `MN tile` 被拆成多个 `K tile`。

判断当前 tile 是否为 SK：

```text
CheckIsSkScene(tileIdx):
    return ceil((tileIdx + 1) / usedCoreNum) == ceil(tileNum / usedCoreNum)
```

也就是说，最后一轮或最后几轮属于 SK 区。QBMM scheduler 继承非量化 StreamK scheduler，复用这套 tile 映射，只补充 QBMM batch 维度参数。

### 5.2 AIC 侧计算流程

```mermaid
flowchart TD
    A["AIC blockIdx"] --> B["for tileIdx = blockIdx; tileIdx < tileNum; tileIdx += usedCoreNum"]
    B --> C["scheduler maps tileIdx<br/>to mTileIdx/nTileIdx/kTileIdx"]
    C --> D["slice GM A/B/C/Bias/ScaleA/ScaleB"]
    D --> E["BlockMmad MX StreamK"]
    E --> F["copy A/B data to L1"]
    E --> G["copy ScaleA/ScaleB to L1"]
    F --> H["load L1 to L0A/L0B/L0Scale"]
    G --> H
    H --> I["MMAD accumulates into L0C"]
    I --> J{"SK scene?"}
    J -- "No" --> K["FixPipe L0C to C"]
    J -- "Yes" --> L["FixPipe L0C partial to workspace"]
    K --> M["last tile sets AIC->AIV flag"]
    L --> M
```

在 DP tile 中，`BlockMmad` 直接把 L0C 写回 `C`。在 SK tile 中，`BlockMmad` 把 partial result 写到 workspace，等待 AIV epilogue 做 K 方向累加。

### 5.3 AIV 侧 epilogue 流程

```mermaid
flowchart TD
    A["AIV blockIdx"] --> B{"participates in last SK region?"}
    B -- "No" --> C["wait AIC flag and return"]
    B -- "Yes" --> D["wait AIC flag"]
    D --> E["BlockEpilogueMatmulStreamK / QBMM epilogue"]
    E --> F["read partials from workspace"]
    F --> G["reduce over skKTileNum"]
    G --> H["write final C"]
```

AIV 只处理最后 SK 区域对应的 partial result。非 SK 的 DP tile 已经由 AIC 直接写回 `C`，不需要 AIV 归约。

## 6. Tiling 模块结构

### 6.1 host tiling 文件

QBMM MX StreamK host 侧保持独立文件和独立类：

```text
matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/
  qbmm_streamk_tiling.h
  qbmm_streamk_tiling.cpp
```

核心类：

```cpp
class QBMMV3StreamKTiling : public QuantBatchMatmulV3TilingBase {
public:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;

private:
    bool CheckStreamKSKTiling() const;
    bool CheckStreamKDPSKTiling() const;
    bool CalcBaseBlock();
    bool CalcL1Tiling();
    void SetTilingData();
};
```

策略注册：

```cpp
REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantBatchMatmulV3, QBMMV3StreamKTiling, supportedNpuArch, strategy::MX_STREAMK);
```

策略优先级需要把 `MX_STREAMK` 放在 QBMM MX ASW 前面，让 StreamK 先尝试，失败后自然 fallback 到原有 ASW 模板。

### 6.2 Tiling 侧代码类图

Host tiling 侧以 `QBMMV3StreamKTiling` 为流程编排入口。`QuantBatchMatmulV3TilingBase` 提供公共 shape、dtype、compile info 解析能力；StreamK 专属的 base block 和 L1 计算分别下沉到 calculator；最终结果写入 Basic API tiling data。

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
classDiagram
direction LR

class QuantBatchMatmulV3TilingBase {
  <<base tiling>>
  #context_
  #inputParams_
  #compileInfo_
  +GetPlatformInfo()
  +GetShapeAttrsInfo()
  +DoOpTiling()
  +DoLibApiTiling()
  +GetTilingKey()
  +GetWorkspaceSize()
  +PostTiling()
  #IsCapable()
  #CheckDtype()
  #CheckShape()
}

class QBMMV3StreamKTiling {
  <<StreamK tiling>>
  -tilingDataSelf_
  -tilingData_
  -basicTiling_
  -mCnt_
  -nCnt_
  -mnCnt_
  -streamKCnt_
  -kL1_
  +DoOpTiling()
  +DoLibApiTiling()
  +GetTilingKey()
  +GetWorkspaceSize()
  #IsCapable()
  -IsMxInput()
  -CheckStreamKSKTiling()
  -CheckStreamKDPSKTiling()
  -CalcBaseBlock()
  -CalcL1Tiling()
  -SetTilingData()
}

class QuantBatchMatMulV3TilingUtil {
  <<common util>>
  +CheckDtype()
  +CheckShape()
  +SetCommonTilingData()
  +SetBasicLibApiTiling()
  +GetTilingKey()
}

class BaseBlockCalculator {
  <<calculator>>
  +Compute(BaseBlockMode)
  +GetOutput()
  -ComputeBaseBlockStreamK()
}

class L1TilingDataCalculator {
  <<calculator>>
  +Compute(L1TilingMode)
  +GetOutput()
  -ComputeL1TilingStreamK()
}

class QuantBatchMatmulV3BasicAPITilingData {
  <<tiling data>>
  +params
  +matmulTiling
  +adaptiveSlidingWin
}

class BasicRunInfoTiling {
  <<intermediate result>>
  +baseM/baseN/baseK
  +singleCoreK
  +kL1
  +usedCoreNum
}

QuantBatchMatmulV3TilingBase <|-- QBMMV3StreamKTiling
QBMMV3StreamKTiling --> QuantBatchMatMulV3TilingUtil : common checks/data fill
QBMMV3StreamKTiling --> BaseBlockCalculator : BaseBlockMode::STREAMK
QBMMV3StreamKTiling --> L1TilingDataCalculator : L1TilingMode::STREAMK
QBMMV3StreamKTiling --> BasicRunInfoTiling : fill base/L1 result
QBMMV3StreamKTiling --> QuantBatchMatmulV3BasicAPITilingData : write final tiling
```

Base block 与 L1 calculator 的枚举注册关系如下：

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
classDiagram
direction TB

class BaseBlockMode {
  <<enum>>
  DEFAULT
  PERBLOCK
  MMAD_S8S4
  STREAMK
}

class BaseBlockRes {
  +baseM
  +baseN
  +baseK
  +mCnt
  +nCnt
  +mnCnt
  +streamKCnt
  +singleCoreK
}

class L1TilingMode {
  <<enum>>
  DEFAULT
  A_L1_FULL_LOAD
  STREAMK
}

class L1TilingData {
  +depthKa
  +depthKb
  +stepKa
  +stepKb
  +scaleFactorA
  +scaleFactorB
}

class BaseBlockCalculator {
  +Compute(BaseBlockMode)
  -ComputeBaseBlockStreamK()
}

class L1TilingDataCalculator {
  +Compute(L1TilingMode)
  -ComputeL1TilingStreamK()
}

BaseBlockCalculator --> BaseBlockMode : select STREAMK
BaseBlockCalculator --> BaseBlockRes : output
L1TilingDataCalculator --> L1TilingMode : select STREAMK
L1TilingDataCalculator --> L1TilingData : output
```

### 6.3 calculator 注册点

base block 和 L1 计算注册到对应 calculator，`QBMMV3StreamKTiling` 只负责流程编排：

```text
base_block_calculator.h/.cpp
  enum class BaseBlockMode {
      DEFAULT,
      PERBLOCK,
      MMAD_S8S4,
      STREAMK
  };

  ComputeBaseBlockStreamK()

l1_tiling_data_calculator.h/.cpp
  enum class L1TilingMode {
      DEFAULT,
      A_L1_FULL_LOAD,
      STREAMK
  };

  ComputeL1TilingStreamK()
```

这种组织方式可以降低 StreamK tiling 类的复杂度，也便于后续复用 base block 与 L1 计算规则。

### 6.4 tiling data 与日志

`BasicAPICubeTiling` 需要新增字段：

```text
singleCoreK
kL1
usedCoreNum
```

运行时日志覆盖准入、base block、L1、tiling data 和 workspace，便于定位 StreamK 路径和 tiling 结果：

```text
QBMM StreamK capability result
QBMM StreamK SK capable
QBMM StreamK tail check
QBMM StreamK CalcBaseBlock
QBMM StreamK SK base path
QBMM StreamK tail base path
QBMM StreamK base result
QBMM StreamK CalcL1Tiling
QBMM StreamK SetTilingData
QBMM StreamK workspace size
```

## 7. Kernel 模块结构

### 7.1 过渡实现代码类图

过渡实现中，ops-nn 侧 wrapper 解析 tiling data 后构造 `KernelQBmmStreamK::Params`，device 侧由独立的 `KernelQBmmStreamK` 模板串起 scheduler、MX block MMAD 和 epilogue。

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
classDiagram
direction TB

class QbmmMxBasicApiKernel {
  <<ops-nn wrapper>>
  +parse QuantBatchMatmulV3BasicAPITilingData
  +build QBMMStreamKParams
  +build KernelQBmmStreamK::Params
  +call MatmulKernel(params)
}

class KernelQBmmStreamK {
  <<standalone kernel template>>
  +operator()(Params)
  -Init(Params)
  -AIC main loop
  -AIV epilogue path
}

class BlockSchedulerMatmulStreamK {
  <<non-quant StreamK scheduler>>
  +Params usedCore/base/singleCoreK/kL1
  +GetTotalTileNum()
  +GetTileL1Shape()
  +GetTileL0Shape()
  +GetMNKTileNum()
  +GetCurKSingleCore(tileIdx)
  +GetSingleCoreShape(tileIdx)
  +GetSingleCoreCoord(tileIdx)
  +CheckIsSkScene(tileIdx)
}

class BlockSchedulerQBmmStreamK {
  <<QBMM scheduler>>
  +Params : BlockSchedulerMatmulStreamK::Params
  +batchA1..batchC4
  +GetBatchCOffset(batchIdx)
}

QbmmMxBasicApiKernel --> KernelQBmmStreamK : MatmulKernel
KernelQBmmStreamK --> BlockSchedulerQBmmStreamK : tile mapping
BlockSchedulerMatmulStreamK <|-- BlockSchedulerQBmmStreamK : inherit StreamK mapping
```

AIC 计算侧由 MX StreamK block MMAD 完成 data/scale 搬运和 MMAD；SK partial 写入 workspace 后由 AIV epilogue 汇总。

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
classDiagram
direction TB

class KernelQBmmStreamK {
  <<standalone kernel template>>
  +operator()(Params)
  -AIC main loop
  -AIV epilogue path
}

class BlockMmadMxStreamK {
  <<BlockMmad specialization>>
  +Init(problemShape, tileL0, l1Params, isBias, dbL0C)
  +operator()(A,B,scaleA,scaleB,bias,C,workspace,...)
  -CopyScalesInL1()
  -CopyScalesL12L0()
  -Iterate()
  -Mmad(MmadTraitMX)
}

class BlockEpilogueQBmmStreamK {
  <<epilogue template>>
  +Init(params, problemShape, tileL1, mnkTileNum, usedCoreNum, isSK)
  +operator()()
  -reduce workspace partials
  -write C
}

class WorkspacePartial {
  <<GM workspace contract>>
  +AIC writes splitK partial
  +AIV reduces partials
}

class L0ScaleCopy {
  <<MX scale path>>
  +CopyL12L0ScaleA()
  +CopyL12L0ScaleB()
  +Location::L0ScaleA
  +Location::L0ScaleB
}

KernelQBmmStreamK --> BlockMmadMxStreamK : AIC compute
KernelQBmmStreamK --> BlockEpilogueQBmmStreamK : AIV reduce
BlockMmadMxStreamK --> L0ScaleCopy : MX scale tiles
BlockMmadMxStreamK --> WorkspacePartial : SK partial output
WorkspacePartial --> BlockEpilogueQBmmStreamK : reduce contract
```

过渡实现中的模板分派关系如下。`BlockMmadMxStreamK` 绑定到 StreamK dispatch policy，可支撑功能验证；标准化结构会进一步引入 QBMM MX StreamK 专用 dispatch policy，避免与非量化 StreamK block 语义混用。

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}}}%%
classDiagram
direction LR

class MatmulMultiBlockWithStreamK {
  <<dispatch policy>>
  +ScheduleType
  +fixpOpti_
}

class KernelMultiBlockStreamK {
  <<schedule tag>>
}

class BlockMmad {
  <<primary template>>
  +DispatchPolicy
  +TypesAndLayouts
}

class BlockMmadMatmulStreamK {
  <<non-quant specialization>>
  +NonQuantStreamKMMAD
}

class BlockMmadMxStreamK {
  <<QBMM MX specialization>>
  +MxScaleL1L0Copy
  +MmadTraitMX
}

MatmulMultiBlockWithStreamK --> KernelMultiBlockStreamK : ScheduleType
BlockMmad <|.. BlockMmadMatmulStreamK : partial specialization
BlockMmad <|.. BlockMmadMxStreamK : partial specialization
MatmulMultiBlockWithStreamK --> BlockMmadMatmulStreamK : non-quant path
MatmulMultiBlockWithStreamK --> BlockMmadMxStreamK : transition path
```

### 7.2 标准化目标结构

kernel 侧的标准化结构如下：

1. 注册一个 QBMM MX StreamK 专用 dispatch policy。
2. kernel 统一基于 `GemmUniversal` 偏特化。
3. scheduler 继承非量化 StreamK scheduler。
4. QBMM MX 的 `BlockMmad` 基于 `block_mmad` 基类做专用 policy 特化。
5. epilogue 模板复用非量化 StreamK epilogue。

```mermaid
classDiagram
    direction LR

    class "MatmulMultiBlockWithScaleMxStreamK" {
        <<dispatch policy>>
        +FixpOpti
        +FUSED_OP_TYPE
    }

    class "KernelMmadWithScaleMxStreamK" {
        <<schedule tag>>
    }

    class "GemmUniversal" {
        <<kernel base template>>
        +operator()()
    }

    class "GemmUniversal<..., KernelMmadWithScaleMxStreamK>" {
        <<partial specialization>>
        +AIC main loop
        +AIV epilogue
    }

    class "BlockSchedulerMatmulStreamK" {
        +GetTotalTileNum()
        +CheckIsSkScene()
        +GetSingleCoreShape()
        +GetSingleCoreCoord()
    }

    class "BlockSchedulerQBmmStreamK" {
        +QBMM batch params
        +GetBatchCOffset()
    }

    class "BlockMmad" {
        <<base template>>
    }

    class "BlockMmad<MatmulMultiBlockWithScaleMxStreamK>" {
        +copy A/B to L1
        +copy ScaleA/ScaleB to L1
        +MMAD with MX scale
        +write C or workspace
    }

    class "BlockEpilogueMatmulStreamK" {
        +read workspace partials
        +reduce over K tiles
        +write C
    }

    "MatmulMultiBlockWithScaleMxStreamK" --> "BlockMmad<MatmulMultiBlockWithScaleMxStreamK>" : selects
    "KernelMmadWithScaleMxStreamK" --> "GemmUniversal<..., KernelMmadWithScaleMxStreamK>" : selects
    "GemmUniversal" <|-- "GemmUniversal<..., KernelMmadWithScaleMxStreamK>"
    "BlockSchedulerMatmulStreamK" <|-- "BlockSchedulerQBmmStreamK"
    "BlockMmad" <|-- "BlockMmad<MatmulMultiBlockWithScaleMxStreamK>"
    "GemmUniversal<..., KernelMmadWithScaleMxStreamK>" --> "BlockSchedulerQBmmStreamK"
    "GemmUniversal<..., KernelMmadWithScaleMxStreamK>" --> "BlockMmad<MatmulMultiBlockWithScaleMxStreamK>"
    "GemmUniversal<..., KernelMmadWithScaleMxStreamK>" --> "BlockEpilogueMatmulStreamK"
```

### 7.3 kernel 侧文件组织

kernel 侧文件组织：

```text
third_party/ops-tensor/include/blaze/gemm/policy/dispatch_policy.h
  MatmulMultiBlockWithScaleMxStreamK

third_party/ops-tensor/include/blaze/gemm/kernel/gemm_universal.h
  GemmUniversal<..., KernelMmadWithScaleMxStreamK> partial specialization

third_party/ops-tensor/include/blaze/gemm/block/block_scheduler_qbmm_streamk.h
  BlockSchedulerQBmmStreamK : BlockSchedulerMatmulStreamK

third_party/ops-tensor/include/blaze/gemm/block/block_mmad_mx_streamk.h
  BlockMmad<MatmulMultiBlockWithScaleMxStreamK, ...>

third_party/ops-tensor/include/blaze/epilogue/block_epilogue_streamk.h
  reuse BlockEpilogueMatmulStreamK
```

过渡实现中可能存在独立的 `KernelQBmmStreamK` 或 `BlockEpilogueQBmmStreamK`。标准化结构收敛到 `GemmUniversal` 偏特化，并复用非量化 StreamK epilogue。

### 7.4 dispatch policy 的作用

dispatch policy 是模板选择的类型标签。它把“同样叫 `BlockMmad` 或 `GemmUniversal` 的模板”分派到不同实现：

```text
MatmulMultiBlockWithStreamK
  -> non-quant StreamK BlockMmad

MatmulMultiBlockWithScaleMxStreamK
  -> QBMM MX StreamK BlockMmad
```

QBMM MX 使用独立 dispatch policy，而不是直接复用非量化 StreamK dispatch policy。两者的 block MMAD 输入和行为不同：

1. QBMM MX 多了 `scaleA/scaleB` GM 地址和 L1/L0Scale 搬运。
2. MX scale 的 K 粒度和 padding 规则不同。
3. `BlockMmad` 的 operator 参数不同，需要同时拿到 data tensor 和 scale tensor。
4. 如果共用同一个 policy，模板偏特化选择容易冲突，编译器可能选择到非量化实现，或者出现 partial specialization 歧义。

## 8. QBMM MX 量化适配点

### 8.1 scale K 对齐

MX per-group 的 scale group 是 32，kernel 侧常用：

```text
scaleKLen = ceil(K / 64) * 2
```

也就是把两个 32-group 合成一个 64 粒度的 host/device 对齐规则。因此 host 侧 `baseKAlign` 需要按 64 处理，`singleCoreK/baseK/kL1` 都要保持一致。

### 8.2 L1 buffer 布局

QBMM MX StreamK 的 L1 里不仅有 A/B data，还要有 A/B scale：

```text
normal StreamK:
  A L1 buffer
  B L1 buffer

QBMM MX StreamK:
  A L1 buffer
  B L1 buffer
  ScaleA L1 buffer
  ScaleB L1 buffer
  optional Bias L1 buffer
```

`CopyScalesInL1` 需要和 `CopyAInL1/CopyBInL1` 的 K 迭代保持一致。每次 `iter0` 对应一个 `kL1` 片段，同时计算 scale 片段的 GM offset 和 L1 offset。

### 8.3 SK partial 的写回位置

`BlockMmad` 在最后 FixPipe 时根据是否 SK 决定写回地址：

```text
if SK scene:
    L0C -> workspace
else:
    L0C -> C
```

这要求 kernel wrapper 传入 workspace GM 地址，也要求 host tiling 正确申请 workspace。

## 9. 技术主线

StreamK 的技术主线可以概括为：

1. ASWT 基线按 `MN tile` 分核，每个 core 负责完整 K。
2. 小 MN 大 K、tail 轮低利用率、ASWT 为填核切小 base 块导致 MTE2 重复搬运，是 StreamK 的主要收益场景。
3. StreamK 把 K 也纳入调度维，SK tile 的 partial result 写入 workspace，再由 epilogue 汇总。
4. 收益估算围绕 `U_aswt`、`U_streamk_tail`、`Time_tail_streamk` 和 MTE2 重复搬运减少量展开。
5. host tiling 负责准入、base block、L1、tiling data 和 workspace。
6. device kernel 负责 scheduler 映射、AIC partial 计算、workspace 写入和 AIV epilogue。
7. QBMM MX 的额外复杂度来自 scale 搬运、64 粒度 K 对齐和专用 dispatch policy。
8. 代码结构上，tiling 与 kernel 都保持 StreamK 独立路径，并通过 calculator、dispatch policy 和模板偏特化接入公共框架。

## 10. 实现检查点

QBMM MX StreamK 的关键检查点：

| 项目 | 检查点 |
| --- | --- |
| 准入 | 是否只命中 MX per-group、ND、DAV_3510、`aivNum == aicNum * 2` |
| 收益 | SK 是否满足小 MN 大 K，tail/DPSK 是否满足 `R <= C/2` 且 K 足够大，是否存在 ASWT 小 base 块导致的 MTE2 重复搬运 |
| base block | `baseM/baseN` 是否和 MN tile 计数一致，`singleCoreK` 是否按 `streamKCnt` 计算 |
| K 对齐 | MX 是否按 64 对齐，`baseK/singleCoreK/kL1` 是否一致 |
| L1 | A/B data、ScaleA/ScaleB、bias 是否都计入 L1 |
| tiling data | 是否写入 `singleCoreK/kL1/usedCoreNum` |
| workspace | host 是否申请，wrapper 是否传入，SK partial 是否写 workspace |
| scheduler | DP 区和 SK 区 tileNum 是否正确，tail 是否只在最后区域拆 K |
| epilogue | AIV 是否只处理 SK partial，是否正确 reduce 后写回 C |
| 模板结构 | dispatch policy、GemmUniversal 偏特化、scheduler 继承、BlockMmad 特化是否各自清晰 |

## 11. 参考资料

1. [Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](https://arxiv.org/abs/2301.03598)，Muhammad Osama、Duane Merrill、Cris Cecka、Michael Garland、John D. Owens，arXiv 2023。
2. [PPoPP 2023 Stream-K 页面](https://ppopp23.sigplan.org/details/PPoPP-2023-papers/36/POSTER-Stream-K-Work-centric-Parallel-Decomposition-for-Dense-Matrix-Matrix-Multipl)，包含作者、会议和摘要信息。
3. [Michael Garland 的 Stream-K 论文页面](https://mgarland.org/papers/2023/streamk/)，列出论文、arXiv 和 NVIDIA CUTLASS library 链接。
4. [NVIDIA Technical Blog: CUTLASS 3.x GEMM Kernel Design](https://developer.nvidia.com/blog/cutlass-3-x-orthogonal-reusable-and-composable-abstractions-for-gemm-kernel-design/)，介绍 CUTLASS 的 `GemmUniversal`、dispatch policy、tile scheduler 和 Stream-K scheduler 在 CUTLASS 3.x 中的位置。
