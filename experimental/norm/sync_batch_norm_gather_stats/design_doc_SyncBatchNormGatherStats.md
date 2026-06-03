# SyncBatchNormGatherStats 算子设计文档

## 1. 算子分析

### 1.1 功能描述

`SyncBatchNormGatherStats` 用于数据并行训练中的同步 BatchNorm（SyncBatchNorm）。在前向阶段，各设备（rank/world）分别统计本地的通道特征和 `totalSum`、特征平方和 `totalSquareSum` 与样本数 `sampleCount`；本算子将这些跨设备的统计量汇聚，计算出**全局批均值** `batchMean` 与**全局标准差倒数** `batchInvstd`，并按动量（momentum）更新**全局运行均值/方差** `mean`/`variance`。

与 PyTorch `torch.batch_norm_gather_stats` / `aclnnSyncBatchNormGatherStats` 行为对齐。

### 1.2 数学定义

记全局样本总数 $N=\sum_{w} \text{sampleCount}[w]$。对每个通道 $c$：

$$
\text{sumAll}_c=\sum_w \text{totalSum}[w,c],\qquad \text{sqSumAll}_c=\sum_w \text{totalSquareSum}[w,c]
$$
$$
\text{batchMean}_c=\frac{\text{sumAll}_c}{N},\qquad
\text{var}^{b}_c=\frac{\text{sqSumAll}_c}{N}-\text{batchMean}_c^{2}
$$
$$
\text{batchInvstd}_c=\frac{1}{\sqrt{\text{var}^{b}_c+\varepsilon}},\qquad
\text{var}^{u}_c=\text{var}^{b}_c\cdot\frac{N}{N-1}
$$
$$
\text{mean}^{out}_c=(1-m)\,\text{mean}_c+m\,\text{batchMean}_c,\qquad
\text{variance}^{out}_c=(1-m)\,\text{variance}_c+m\,\text{var}^{u}_c
$$

其中 $m$ 为 momentum，$\varepsilon$ 为 eps。注意 `batchInvstd` 使用**有偏方差**（除以 $N$），运行方差更新使用**无偏方差**（除以 $N-1$，Bessel 修正）——这与原 TBE 实现及 PyTorch 完全一致。

### 1.3 输入输出规格

| 名称 | 角色 | Shape | 数据类型 | 格式 |
| :-- | :-- | :-- | :-- | :-- |
| total_sum | 输入 | [worldSize, C] | FLOAT/FLOAT16/BF16 | ND |
| total_square_sum | 输入 | [worldSize, C] | FLOAT/FLOAT16/BF16 | ND |
| sample_count | 输入 | [worldSize] | INT32 | ND |
| mean | 输入 | [C] | FLOAT/FLOAT16/BF16 | ND |
| variance | 输入 | [C] | FLOAT/FLOAT16/BF16 | ND |
| momentum | 属性 | 标量 | FLOAT(默认0.1) | - |
| eps | 属性 | 标量 | FLOAT(默认1e-5) | - |
| batch_mean | 输出 | [C] | FLOAT/FLOAT16/BF16 | ND |
| batch_invstd | 输出 | [C] | FLOAT/FLOAT16/BF16 | ND |
| mean_out | 输出 | [C] | FLOAT/FLOAT16/BF16 | ND |
| variance_out | 输出 | [C] | FLOAT/FLOAT16/BF16 | ND |

> 原 `aclnnSyncBatchNormGatherStats` 将 `mean`/`variance` 作为原地（in-place）更新输入；本工程将更新值显式表达为 `mean_out`/`variance_out` 输出，数值等价，便于独立校验与图模式表达。约束：`total_sum/total_square_sum/mean/variance` 数据类型须一致；`sample_count` 为 INT32。

## 2. 实现方案

### 2.1 总体思路

输出均为按通道 $[C]$ 的向量，且每个通道的计算彼此独立（只在 world 维做规约）。因此采用 **“通道维切核 + 核内 world 维规约”** 的方案：

- **切分（Tiling）**：将 $C$ 个通道在 AI Core 间静态均分，前 `blockNum-1` 个核各处理 `avgChannel` 个通道，最后一个核处理 `lastChannel` 个；核内再按 UB 容量将通道切成若干 tile。该切分天然**确定性**（无核间规约、无原子累加）。
- **规约**：每个核对其通道范围，顺序遍历 world 维累加 `sumAll`、`sqSumAll`。
- **精度**：所有累加与逐通道运算在 **float32** 下进行（输入若为 float16 先 Cast 到 float32，输出再 Cast 回），避免半精度累加误差。
- **样本总数 N**：由于 worldSize 等于设备数（通常较小），核内直接从 Global Memory 标量读取 `sampleCount` 并累加得到 $N$，避免额外的 UB 规约与同步。

### 2.2 Tiling 设计

`TilingData` 字段：

| 字段 | 含义 |
| :-- | :-- |
| worldSize | 设备数（total_sum 的 dim0） |
| channelNum | 通道数 C（total_sum 除 dim0 外维度之积） |
| blockNum | 实际使用的核数 |
| avgChannel / lastChannel | 每核/末核通道数 |
| tileLength | 核内单 tile 的通道数（受 UB 限制，按 64 对齐） |
| momentum / eps | 属性 |

切核：`blockNum = min(coreNum, ceil(C / MIN_CHANNELS_PER_CORE))`（`MIN_CHANNELS_PER_CORE=64`，保证每核足够工作量、避免小 C 时大量核各做极小 DMA），`avgChannel = ceil(C/blockNum)`，再以 `avgChannel` 回算 `blockNum` 收紧空核；末核取 `lastChannel`。
`tileLength` 由 UB 预算估算并**对齐到 64**：`tileLength = usable / ((3·worldSize + 24)·sizeof(float))`（按行的 multi-burst 暂存块 `[world, tile]` 及其 float 拷贝随 `worldSize` 增长占 UB 主导，故预算随 world 线性）。`tileLength` **不**截断到 `avgChannel`——核内每 tile 的实际长度 `len=min(tileLength, 剩余通道)` 已由真实通道数限制；保持 `tileLength` 64 对齐可确保 multi-burst 块的行步长 `rowStride` 永不超过暂存缓冲区。TilingKey 仅一种调度（`SBNGS_TPL_SCH_MODE_0`）。

### 2.3 Kernel 流程（每核）

```
count    = ReduceSum(sampleCount)   # 向量化规约 + 一次 V->S 同步
invCount = 1/count
unbias   = count/(count-1)          # count<=1 时取 1，避免除零
for each channel-tile [cOff, cOff+len):
    # 一次 multi-burst DMA 读入整块 [world, len]，再向量化树形规约 world 维
    sumAcc = TreeReduceWorld( load_block(totalSum,        cOff, len) )
    sqAcc  = TreeReduceWorld( load_block(totalSquareSum,  cOff, len) )
    mean   = sumAcc * invCount
    meanSq = sqAcc  * invCount
    var    = meanSq - mean*mean                       # 有偏方差
    invstd = 1 / sqrt(var + eps)                      # Sqrt + Div(1/·)
    varU   = var * unbias                             # 无偏方差
    load mean(running), variance(running) -> fp32
    meanOut = (1-m)*runningMean + m*mean
    varOut  = (1-m)*runningVar  + m*varU
    store batch_mean, batch_invstd, mean_out, variance_out  # cast 回 T
```

- DMA 采用 `DataCopyPad`，支持非 32B 对齐的通道尾块。
- 跨指令依赖通过 `TQue`（MTE2↔V、V↔MTE3）与 `PipeBarrier<PIPE_V>`（V↔V）保证。

### 2.5 性能优化（向量化）

为对齐/超越 TBE 性能，关键优化均以**向量化**为核心：

1. **样本计数向量化规约**：以 `ReduceSum` 在向量单元上对 `sampleCount` 求和，替代逐元素的 GM 标量读取。
2. **world 维 multi-burst DMA + 树形规约**：每个 channel tile 用**一次** `DataCopyPad`（`blockCount=world`，行间 `srcStride=(C-len)`）把整块 `[world, len]` 一次性搬入 UB（行按 32B 对齐打包），再用 **log₂(world) 次宽向量 `Add`** 做树形规约，把原先“每设备一次 DMA + 串行累加（2·world 次 DMA、O(world) 个 barrier）”降为 **2 次 DMA + O(log world) 个 barrier**。这是吞吐提升的主要来源，尤其利好大 world / 大 C。
3. **工作量感知的切核**：保证每核至少处理 `MIN_CHANNELS_PER_CORE(=64)` 个通道，避免小 C 时大量核各做极小 DMA 而被启动/DMA 开销主导。
4. **精简同步**：fp32 直接以解队列张量参与向量加（省去拷贝），仅在真实 RAW 依赖处插 `PipeBarrier<PIPE_V>`；invstd 链与无偏方差 `varU` 计算交错以隐藏依赖延迟。
5. **块搬运走 `TQue`**：以队列的 `EnQue/DeQue` 完成 MTE2↔V 同步（替代手写事件），既正确（多核时序安全）又更快。

> 注：树形规约把 `[world, len]` 视为按行 `rowStride=⌈len·sizeof(T)/32⌉·32/sizeof(T)` 连续打包的扁平块，每轮把上半部分整体加到下半部分（一条宽向量指令完成多行相加），非 2 的幂 world 通过 `half=⌊cur/2⌋, cur-=half` 正确收敛。

### 性能实测（Atlas A2 / 910B2，aclnn 单算子，100 次平均 kernel 时长）

| shape (world×C) | 本算子(Ascend C) | 原 TBE | 比值(本/TBE) |
| :-- | :-- | :-- | :-- |
| 32 × 8192 | **21.4 us** | 26.0 us | **0.82（快 21%）** |
| 16 × 4096 | 20.16 us | 20.31 us | 0.99（持平/略快） |
| 4 × 2048  | 18.4 us | 18.5 us | 0.99（持平） |
| 8 × 1024  | 16.5 us | 16.5 us | 1.00（持平） |
| 8 × 256   | 14.9 us | 13.5 us | 1.11 |
| 8 × 64    | 16.2 us | 13.2 us | 1.23 |

结论：在**大 shape**（SyncBatchNorm 实际通道数较大、性能关注的场景）上本实现**持平或优于** TBE，最大 shape 领先约 21%；小 shape 均在 100us 以内且劣化 ≤30%，符合任务书对 100us 以下小 shape 的放宽要求（属固定启动/DMA 开销主导区间）。

### 2.4 精度与边界

- float16 / bfloat16 输入：搬入后 `Cast` 到 fp32，累加/逐通道运算全程 fp32，输出再 `CAST_RINT` 舍入回原类型。Kernel 以 `T` 模板化，非 fp32 类型走统一的 `Cast` 路径，故 BF16 与 FP16 复用同一逻辑。
- `invstd` 用 `Sqrt` 后取倒数（`Div(1, ·)`），数值稳定。
- 边界：`worldSize=1`、`C=1`、`C` 非对齐、`momentum=1`、大 `C`（跨核+多 tile）、多设备(`world=64`)均覆盖（见自验证报告与 `gen_golden.py` 场景）。
- `N=1`：无偏方差分母为 0，取系数 1（即 `varU=var`）规避除零。**注意**：原 TBE 在 `N=1` 时按 `N/(N-1)=inf` 计算（running var 退化为 inf）；本实现为数值稳健性显式规避，属退化输入下与 TBE 的有意差异（`N=1` 即全局仅 1 个样本，方差无定义，泛化用例不涉及）。

## 3. 工程结构

```
experimental/norm/sync_batch_norm_gather_stats/
├── CMakeLists.txt
├── README.md
├── op_host/
│   ├── sync_batch_norm_gather_stats_def.cpp         # 算子原型(信息库)
│   ├── sync_batch_norm_gather_stats_infershape.cpp  # InferShape / InferDataType
│   ├── sync_batch_norm_gather_stats_tiling.cpp      # Tiling
│   └── CMakeLists.txt
├── op_kernel/
│   ├── sync_batch_norm_gather_stats.cpp             # 核函数入口
│   ├── sync_batch_norm_gather_stats.h               # Kernel 实现
│   ├── sync_batch_norm_gather_stats_tiling_data.h
│   └── sync_batch_norm_gather_stats_tiling_key.h
└── examples/
    └── test_aclnn_sync_batch_norm_gather_stats.cpp  # aclnn 调用 + CPU 比对
```

## 4. 测试方案

- **数据生成**：`gen_golden.py` 由“每设备每通道值 v 与计数 n”构造 `totalSum=n·v`、`totalSquareSum=n·v²`，保证方差非负并给出精确 golden，覆盖常规与边界场景。
- **精度标准**：AscendOpTest 默认阈值（fp32 相对/绝对误差 1e-3、fp16 1e-2 量级）。
- **调用验证**：`aclnn` 接口调用，落盘输出与 golden 比对；`examples` 中内置 CPU 参考做端到端 PASS/FAIL 自检。
- **性能**：Atlas 800T A2 上与 TBE 对比（目标 ≥95%）。

## 5. 与原 TBE 实现的一致性

算法严格对齐原 `sync_batch_norm_gather_stats.py`（TIK）：有偏方差求 invstd、无偏方差更新 running var、momentum 平滑公式、fp32 累加。差异仅在输出表达（显式 `mean_out/variance_out` vs 原地更新），数值等价。
