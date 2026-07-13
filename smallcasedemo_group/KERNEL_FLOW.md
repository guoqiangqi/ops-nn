# Conv2D Kernel 执行流程

## 整体管线

```
Host (conv2d_small.asc main)
  ├─ 解析参数，初始化 ACL runtime
  ├─ 从磁盘读取 x.bin / filter.bin / bias.bin / scale.bin
  ├─ 数据从 Host 拷贝到 Device，将 caseIdx 写入 workspace[0]
  └─ 启动 Kernel<<<blockDim, stream>>>
```

```
blockDim = batchDim × groupDim × nDim × hoDim
```

多核拆分为四级：**Batch → Group → Cout(N) → 空间(M)**。

```
                     blockDim = batchDim × groupDim × nDim × hoDim
                              ┌──────────────────────────┐
   blockIdx ─────────────────→│ 4-level decomposition    │
                              └──────────────────────────┘
                                         │
     ┌───────────────────────────────────┼───────────────────────────────────┐
     │                                   │                                   │
     ▼                                   ▼                                   ▼
  普通卷积 (3 级)                     分组卷积 (4 级)                     级数
  ═══════════════                     ═══════════════                     ════
  totalBlocks = B × N × M            totalBlocks = B × G × N × M
                                                                          
  batchIdx = blkIdx / (N×M)          batchIdx = blkIdx / (G×N×M)         ← 1
  nIdx     = rem / M                 groupIdx  = r1 / (N×M)              ← 2 (新增)
  mIdx     = rem % M                 nIdx      = r2 / M                  ← 3
                                     mIdx      = r2 % M                  ← 4
```

```cpp
// conv2d_kernel.h:189-204
gxmBlocks = groupDim × nDim × hoDim;
batchIdx_ = blockIdx / gxmBlocks;
groupIdx_ = (blockIdx % gxmBlocks) / (nDim × hoDim);
nIdx_     = r2 / hoDim;
mIdx_     = r2 % hoDim;
```

---

## Fullload 流程（L1 容纳完整 fmap + weight）

### Init 阶段

```
Init()
  ├─ Block 分解（batchIdx / groupIdx / nIdx / mIdx）
  ├─ 计算每个 group 的有效通道数、cinAligned / coutAligned
  ├─ L1 布局: [fmap (NZ) | weight (FZ) | bias | scale]
  ├─ H 方向 padding: padTopL1_ / padBottomL1_
  └─ hoL0_: M 方向切分，满足 Fixpipe ≤16384 约束
```

### Process 阶段

```
Process()
  ├─ LoadFmapL1()              完整 fmap → L1（Dn2Nz，NCHW→NZ 布局转换）
  ├─ LoadWeightL1()            完整 weight → L1
  ├─ LoadBiasScaleL1()         bias/scale → L1（DataCopyPad）
  ├─ SyncBarrier(MTE2_DONE)    等所有 MTE2 搬运完成
  │
  └─ for mOff ∈ [0, actualM_) step hoL0_:    ← L0 M-chunk 循环
       ├─ SetupLoad3D()                       每轮 M-chunk 重新配置 Load3D 参数
       │
       └─ for kl0 ∈ [0, kL0Iters):            ← L0 K 循环（乒乓缓冲）
            ├─ WaitFlag(M_MTE1[buf])          等上一轮 MTE1 完成
            ├─ DoLoadAL0()  Load3D: L1→AL0    （搬运 fmap tile）
            ├─ DoLoadBL0()  Load2D: L1→BL0    （搬运 weight tile）
            ├─ SetFlag(MTE1_M[buf])           通知 MTE1 完成
            ├─ WaitFlag(MTE1_M[buf])          等 MTE1 完成
            └─ Mmad()       Cube 矩阵乘 + 累加 → CO1
                 ├─ 首轮 iter: 可选 bias→BT，cmatrixInitVal 控制累加器清零
                 └─ 后续 iter: 仅累加
       │
       └─ DoCopyOut0()         Fixpipe: CO1 → GM
            INT8: VDEQF16  (int32 累加器 × 逐通道 fp32 量化为 fp16)
            FP16: F322F16  (float32 截断为 fp16，deqScalar=1.0)
```

**L0 乒乓缓冲**: AL0/BL0 各拆为两半（各 32KB）；`buf = kl0 % 2` 交替使用。

### L1 内存布局（fullload）

```
┌──────────┬──────────┬──────────┬──────────┐
│  fmap    │  weight  │   bias   │  scale   │  （scale 仅 INT8 有）
│  (NZ)    │  (FZ)    │  int32   │  uint64   │
└──────────┴──────────┴──────────┴──────────┘
     ↑         ↑          ↑          ↑
 al1Elem    bl1Off    biasL1Off  scaleL1Off
```

- NZ 布局：`[H, W, C16]` 格式，C16 对齐到 16（fp16）或 32（int8）
- FZ 布局：`[K1, N1, N0, K0]` FractalZ 格式，K0=16(fp16)/32(int8)，N0=16

### Fixpipe 输出

```
INT8 (hasScale=true):
  quantPre = VDEQF16    向量反量化: int32 累加器 × 逐通道 fp32 scale → fp16
  Fixpipe(outputGm, cl0, scaleL1, fp)

FP16 (hasScale=false):
  quantPre = F322F16    float32 → fp16 截断
  deqScalar = 1.0f      无缩放（乘以 1.0）
  Fixpipe(outputGm, cl0, fp)
```

Fixpipe 标量量化约束：`chunk M × N ≤ 16384`。由 `ComputeHoL0()` 自动将 M 拆分为 CUBE_M0 对齐的 chunk。

---

## Group 卷积流程

**Case 12: B=1, Cin=64, Cout=64, groups=64, groupDim=2**

核心思想：将 `groups` 维度作为并行轴，通过 `groupDim` 拆分到多核。

```
groupsPerCore = groups / groupDim   // 64 / 2 = 32
groupCin      = cin / groups        // 1
groupCout     = cout / groups       // 1
```

每个核处理 `groupsPerCore` 个连续 group。等效于每核执行 `[32, 1, 3, 3] → [32, 1, 1]` 的普通卷积。

### GM 地址偏移

分组卷积的 GM 数据布局：每个 group-block 占据一段连续的 GM 空间，kernel 通过 `groupIdx_` 定位。

```
  GM ─────────────────────────────────────────────────────────────────────→
  
  Fmap (NCHW, batch0, 以 groupDim=2, groupsPerCore=32 为例):
  ┌───────────────────────┬───────────────────────┬─────────────────────┐
  │  group-block 0        │  group-block 1        │  zero-pad           │
  │  cinAligned_ × H × W  │  cinAligned_ × H × W  │  (alignment tail)   │
  │  8192 elements         │  8192 elements         │                     │
  └───────────────────────┴───────────────────────┴─────────────────────┘
  ↑                       ↑
  group0 data              group1 data
  (32 groups, 1ch each)    (32 groups, 1ch each)
  ↑                                              ↑
  groupFmapCinOff=0                              groupFmapCinOff=32
  batchOff + 0                                   batchOff + 32×HW
  paddedCin = 48×1 + AlignUp(32×1,32) = 48+0 = 48  (no padding needed)
                                          但 cinAligned_=32

  Weight (FractalZ, 每个 group-block 一个 K1×N1×N0×K0 块):
  ┌──────────────────────────┬──────────────────────────┐
  │  group-block 0           │  group-block 1           │
  │  K1×N1_total×N0×K0       │  K1×N1_total×N0×K0       │
  └──────────────────────────┴──────────────────────────┘
  ↑                          ↑
  groupWtOff = 0             groupWtOff = K1×N1_total×N0×K0

  Bias/Scale (NCHW 通道顺序):
  ┌───────────────┬───────────────┬───────────────┬───────────────┐
  │ group-block 0 │ group-block 0 │ group-block 1 │ group-block 1 │
  │ nIdx=0 (sCo)  │ nIdx=1 (sCo)  │ nIdx=0 (sCo)  │ nIdx=1 (sCo)  │
  └───────────────┴───────────────┴───────────────┴───────────────┘
  ↑
  offset = groupIdx × gpc × groupCout + nIdx × sCo
         = groupCoutOff              + nOff

  Output (NCHW):
  ┌────────────────────────────┬────────────────────────────┐
  │ group-block 0              │ group-block 1              │
  │ sCo × Hout × Wout          │ sCo × Hout × Wout          │
  └────────────────────────────┴────────────────────────────┘
  ↑                            ↑
  groupCoutOff × HW            groupCoutOff × HW
  + batchOff + nOutOff         + batchOff + nOutOff
```

代码实现：

```
groupFmapCinOff = groupIdx * groupsPerCore * groupCin

fmap（输入特征图）:
  base = batchOff + groupFmapCinOff * HW
       = batchOff + groupIdx * 32 * 1 * (Hin * Win)

weight（权重，FractalZ 格式下 group 是最外层维度）:
  base = groupIdx * K1_total * N1_total * N0 * K0

bias/scale:
  base = groupIdx * groupsPerCore * groupCout
       = groupIdx * 32 * 1

output（输出特征图）:
  base = batchOff + nOff + (groupIdx * groupsPerCore * groupCout) * (Hout * Wout)
```

### FractalZ Enlarge 优化

将多个 group 的 weight 合并为一个 FractalZ 块，提升 Cube 利用率：

```
enlarge = 32: 32 个 group 打包为一个 FZ 块
  K1_enlarge = ceil_div(32 * 1, K0) * 1 * 3*3 = 9     (K0=32, cin_per_group=1)
  N1_enlarge = ceil_div(32 * 1, N0)                     (N0=16)
  total_blocks = ceil_div(groups, enlarge) = 2
```

Host 端在 `conv2d_small.asc:301-319` 计算 compact FractalZ 大小：

```cpp
// 自动推算最佳 enlarge 值
uint32_t A = lcm(gCinPerGroup, CUBE_K0_INT8) / gCinPerGroup;
uint32_t B = lcm(gCoutPerGroup, CUBE_N0) / gCoutPerGroup;
uint32_t Cv = lcm(A, B);
uint32_t E = (Cv < ri.groups) ? Cv : ri.groups;       // 实际 enlarge 值
uint32_t CinOpt  = CeilDiv(E * gCinPerGroup, CUBE_K0_INT8) * CUBE_K0_INT8;
uint32_t CoutOpt = CeilDiv(E * gCoutPerGroup, CUBE_N0) * CUBE_N0;
uint32_t G = CeilDiv(ri.groups, E);
uint32_t fzK1 = G * (CinOpt / CUBE_K0_INT8) * ri.kh * ri.kw;
uint32_t fzN1 = CoutOpt / CUBE_N0;
nzElems = fzK1 * fzN1 * CUBE_N0 * CUBE_K0_INT8;
```

---

## L1 Cin-Split 流程（Parallelism 模式）

当 cin 较大、fullload fmap 超出 L1 容量（~512KB）时，自动检测并启用 cin 维度切分。

### 触发条件

`conv2d_small_kernel_parallelism.h:86-102`：

| 卷积类型 | 触发条件 | 切分策略 |
|---|---|---|
| 1×1 | `cinAligned ≥ 4 × 2 × GK0` | `cin / 4` |
| 1×1 | `cinAligned ≥ 2 × 2 × GK0` | `cin / 2` |
| 非1×1 | `cinAligned ≥ 4 × GK0` | `cin / 4` |
| 非1×1 | `cinAligned ≥ 2 × GK0` | `cin / 2` |

若 `cinL1Blocks > 1` 则启用 split；否则回退到 fullload `Base::Process()`。

### Split 模式下的 L1 布局

```
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│ fm_buf0  │ fm_buf1  │  weight  │   bias   │  scale   │
└──────────┴──────────┴──────────┴──────────┴──────────┘
   ↑ fmap 乒乓缓冲，每块只存一个 cin chunk
```

- fmap：双缓冲，每个 buffer 大小 = `maxHi × orgWin_ × cinL1_`
- weight：完整 weight（每核只在 mOff==0 时加载一次）
- bias/scale：与 fullload 相同

### 三级循环结构

```
Process()（L1 split）
  ├─ LoadBiasScaleL1()                              仅一次
  ├─ LoadBiasToBT()                                 仅一次（如有 bias）
  │
  └─ for mOff ∈ [0, actualM_) step hoL0_:           ← L0 M-chunk 循环
       ├─ CalcChunkFmap(mOff)  计算当前 M-chunk 对应的 H 范围及 padding
       │
       └─ for cinChunk ∈ [0, cinL1Blocks):           ← L1 cin 切分（外层循环）
            ├─ WaitFlag(FMAP_BUF[cinChunk%2])        等待 fmap buffer 可用
            ├─ LoadFmapL1Chunk(buf, curHi, cinOff)   搬运一个 cin 分片的 fmap
            ├─ if mOff==0: LoadWeightL1Block()       仅在首个 M-chunk 加载 weight
            ├─ SetFlag(FMAP_BUF[cinChunk%2])         通知 fmap 就绪
            ├─ SetupLoad3DForChunk(curHi, cinL1_)    用 cinL1_ 而非 cinAligned_
            │
            └─ for kl0 ∈ [kOff/GK0, (kOff+curK)/GK0): ← L0 K 循环（内层，乒乓）
                 ├─ WaitFlag(M_MTE1[buf])
                 ├─ DoLoadAL0(al1_chunk, al0_buf)     Load3D: L1→AL0
                 ├─ DoLoadBL0(bl0_buf, bl1_full)      Load2D: 从完整 weight 搬运
                 ├─ SetFlag(MTE1_M[buf])
                 ├─ WaitFlag(MTE1_M[buf])
                 └─ Mmad(cl0, al0_buf, bl0_buf)
                      unitFlag = 最后一段 ? ENABLE_WITH_FLIP : ENABLE_ONLY

       └─ DoCopyOut0(cl0, ENABLE_WITH_FLIP)          所有 cin 切分完成后一次性 Fixpipe
```

### unitFlag 语义

| 值 | 含义 | 使用场景 |
|---|---|---|
| `DISABLE (0)` | 累加器不变，不输出 CO1→CO2 | Fullload（每 M-chunk 一次 Fixpipe，无需中间输出） |
| `ENABLE_ONLY (1)` | 输出 CO1→CO2，不 flip | 中间 cin 切分段（部分和，需继续累加） |
| `ENABLE_WITH_FLIP (3)` | 输出 CO1→CO2 + 翻转 CO1/CO2 | 最后一段 cin（准备 Fixpipe 读取） |

### Fullload vs Cin-Split 对比

| | Fullload | Cin-Split |
|---|---|---|
| fmap 加载 | 一次性完整加载 | 按 cin chunk 分多次加载，乒乓缓冲 |
| weight 加载 | 一次性完整加载 | 仅 mOff==0 时加载一次，后续复用 |
| Mmad unitFlag | 全部 DISABLE | 中间 ENABLE_ONLY，最后 ENABLE_WITH_FLIP |
| Fixpipe 时机 | 每个 M-chunk 后立即执行 | 所有 cin chunk 完成后一次性执行 |
| L1 fmap 布局 | 单 buffer | 双 buffer |
| bias→BT 时机 | 每 M-chunk 首轮 K-iter | 所有循环开始前仅一次 |
| Load3D cin 参数 | `cinAligned_` | `cinL1_` |

### Group Conv + L1 Split 执行全景

分组卷积走 L1 split 时，Init 和 Process 两层叠加。以下是完整数据流：

```
  InitCommon (分组版 4 级分解)
  │
  ├─ Block: B→G→N→M 分解
  ├─ cinAligned_ = AlignUp(gpc×gCin, GK0)
  ├─ N-tail: coutEndTotal = (groupIdx_+1)×gpc×groupCout (组内限界)
  │
  └─ GM 寻址 (groups>1 时改写):
       fmapGm_  = x + batchOff×paddedCin + groupFmapOff       ──┐
       filterGm_= filter + groupWtOff                          ──┤ group 偏移
       biasGm_  = bias + groupCoutOff + nOff                   ──┘
       outputGm_= y + groupCoutOff×HW + nOff×HW

  Parallelism Init
  │
  ├─ cinL1_ 分片检测: cinL1Blocks_ > 1 ?
  ├─ L1 布局: [fm_buf0 | fm_buf1 | weight | bias | scale]
  └─ fmap 乒乓缓冲: al1BufBytes_ = 2 × maxHi × orgWin_ × cinL1_

  Process (三级循环)
  │
  ├─ LoadBiasScaleL1 + LoadBiasToBT (一次性)
  │
  └─ for mOff:
       ├─ CalcChunkFmap(mOff)  → curHi, padTop, padBottom
       │
       └─ for cinChunk ∈ [0, cinL1Blocks_):
            ├─ WaitFlag(FMAP_BUF) → LoadFmapL1Chunk (Dn2Nz, cinOff 偏移)
            ├─ if mOff==0: LoadWeightL1Block (fmapGm_ 已有 group 偏移)
            ├─ SetupLoad3DForChunk (cinL1_ 替代 cinAligned_)
            │
            └─ for kl0: LoadAL0 → LoadBL0 → Mmad
                 unitFlag = 末段? ENABLE_WITH_FLIP : ENABLE_ONLY
       
       └─ DoCopyOut0 (所有 cin 完成后一次性 Fixpipe)
            outputGm_ 已带 groupCoutOff 偏移
```

**Group Conv 当前走 L1 split 的用例**（已全部 PASS）：

| Case | cinAligned | L1 总量 | groups | gdim | cinSplit 触发 |
|------|------------|---------|--------|------|--------------|
| 15 | 64 | 56KB | 2 | 1 | `64 ≥ 2×GK0` |
| 16 | 64 | 141KB | 2 | 1 | `64 ≥ 2×GK0` |
| 17 | 128 | 170KB | 2 | 1 | `128 ≥ 4×GK0` |
| 18 | 64 | 104KB | 2 | 2 | `64 ≥ 2×GK0` |
| 19 | 128 | 160KB | 2 | 2 | `128 ≥ 4×GK0` |
| 32 | 96 | 187KB | 18 | 3 | `96 ≥ 2×GK0` |
| 33 | 128 | 202KB | 42 | 6 | `128 ≥ 4×GK0` |
| 35 | 256 | 314KB | 2 | 2 | `256 ≥ 4×GK0` |

### GM 寻址对比（groups=1 vs groups>1）

```
  普通卷积 (groups=1)                  分组卷积 (groups>1)
  ═══════════════════                   ═══════════════════
  
  LoadFmapL1:                           LoadFmapL1:
    stride   = tiling_->cin               stride   = paddedCin (pad 到 K0 对齐)
    gmOff    = 0                          gmOff    = groupFmapCinOff × HW
    bufSize  = cin × HW                   bufSize  = cinAligned_ × HW
    dnValue  = cin                        dnValue  = cinAligned_
  
  LoadWeightL1:                         LoadWeightL1:
    gmOff    = 0                          gmOff    = groupIdx × K1×N1_total×N0×K0
    n1Total  = AlignB(cout,N0)/N0         n1Total  = AlignB(gpc×gCout,N0)/N0
  
  LoadBiasScaleL1:                      LoadBiasScaleL1:
    gmOff    = nIdx × sCo                gmOff    = groupCoutOff + nIdx × sCo
  
  DoCopyOut0:                           DoCopyOut0:
    gmOff    = nIdx × sCo × HW           gmOff    = groupCoutOff × HW + nIdx × sCo × HW
```

---

## 相对基线的代码改动（`smallcasedemo` → `smallcasedemo_group`）

### 一、分组卷积改动

#### 1.1 `Conv2DParams` 新增字段 (`conv2d_tiling.h:53-54`)

```cpp
// 基线
uint32_t nDim, hoDim, kL0;

// 分组版：新增
uint32_t groups;     // 分组数（groups=1 退化为普通卷积）
uint32_t groupDim;   // group 维度的多核拆分份数
```

#### 1.2 Tiling 计算：引入 effective channels (`conv2d_tiling.h:90-98`)

```cpp
// 基线 — 直接用全局 cin/cout 对齐
uint32_t cinAligned  = AlignUp(p.cin, K0);
uint32_t coutAligned = AlignUp(p.cout, CUBE_N0);

// 分组版 — 先按 groupDim 折算每核算力范围内的通道
uint32_t groupCin  = p.cin / p.groups;
uint32_t groupCout = p.cout / p.groups;
uint32_t groupsPerCore = p.groups / p.groupDim;
uint32_t effectiveCin  = groupsPerCore * groupCin;
uint32_t effectiveCout = groupsPerCore * groupCout;
uint32_t cinAligned  = AlignUp(effectiveCin, K0);
uint32_t coutAligned = AlignUp(effectiveCout, CUBE_N0);
```

普通卷积 `groups=1, groupDim=1` 时 `effectiveCin = cin`，数学上等价；group conv 时每核只处理自己那一段 group，通道数缩小。

#### 1.3 Block 分解：三级 → 四级 (`conv2d_kernel.h:189-204`)

```cpp
// 基线 — 3 维: batch → N → M
totalBlocks = batchDim * nDim * hoDim;
batchIdx = blockIdx / (nDim * hoDim);
nIdx     = rem / hoDim;
mIdx     = rem % hoDim;

// 分组版 — 4 维: batch → group → N → M
totalBlocks = batchDim * groupDim * nDim * hoDim;
batchIdx    = blockIdx / (groupDim * nDim * hoDim);
groupIdx    = (r1 % gxmBlocks) / (nDim * hoDim);   // ← 新增一级
nIdx        = r2 / hoDim;
mIdx        = r2 % hoDim;
```

#### 1.4 N-tail 范围收窄 (`conv2d_kernel.h:217-226`)

```cpp
// 基线 — 全局 cout 上限
uint32_t coutStart = nIdx_ * singleCoreCo_;
if (coutStart >= ri.cout) actualCo_ = 0;

// 分组版 — group-block 内 cout 上限
uint32_t groupsPerCore = tiling_->groups / tiling_->groupDim;
uint32_t coutStart = groupIdx_ * groupsPerCore * groupCout + nIdx_ * singleCoreCo_;
uint32_t coutEndTotal = (groupIdx_ + 1) * groupsPerCore * groupCout;
if (coutStart >= coutEndTotal) actualCo_ = 0;
```

#### 1.5 GM 地址增加 groupIdx 偏移 (`conv2d_kernel.h:284-311`)

```cpp
// 基线 — 仅 batch + N 偏移
fmap:   x + batchOff
weight: filter                                       // 无偏移
bias:   bias + nIdx * singleCoreCo_
output: y + batchOutOff + nOutOff

// 分组版 — batch + group + N 偏移
groupFmapCinOff = groupIdx * groupsPerCore * groupCin;   // ← 新增
fmap:   x + batchOff + groupFmapCinOff * HW

groupWtOff = groupIdx * K1_total * N1_total * N0 * K0;   // ← 新增
weight: filter + groupWtOff

groupCoutOff = groupIdx * groupsPerCore * groupCout;      // ← 新增
bias:   bias + groupCoutOff + nOff
output: y + batchOutOff + groupCoutOff * HW + nOutOff
```

#### 1.6 模板化支持 INT8 + FP16 (`conv2d_kernel.h:70-97`)

```cpp
// 基线 — 硬编码 int8_t / int32_t，非模板
class Conv2dSmallKernel {
    fmapGm_   (GlobalTensor<int8_t>)
    biasGm_   (GlobalTensor<int32_t>)
    // ...
};

// 分组版 — 模板参数 Conv2dMode
template <Conv2dMode Mode>
class Conv2dSmallKernel { /* 使用 Traits::InputT / BiasT / AccumT ... */ };

template <> struct Conv2dTraits<INT8_TO_FP16> {
    using InputT = int8_t;  using BiasT = int32_t;  GK0 = 32;  hasScale = true;
};
template <> struct Conv2dTraits<FP16_TO_FP16> {
    using InputT = half;    using BiasT = half;     GK0 = 16;  hasScale = false;
};
```

#### 1.7 Host 端 Enlarge 算法 (`conv2d_small.asc:301-319`)

```cpp
// 基线 — 简单公式（无 group 场景）
nzElems = K1 * N1 * CUBE_N0 * CUBE_K0_INT8;

// 分组版 — enlarge 推算出紧凑 FractalZ 大小
if (ri.groups > 1) {
    uint32_t A = lcm(gCinPerGroup, CUBE_K0_INT8) / gCinPerGroup;
    uint32_t B = lcm(gCoutPerGroup, CUBE_N0) / gCoutPerGroup;
    uint32_t Cv = lcm(A, B);
    uint32_t E = (Cv < ri.groups) ? Cv : ri.groups;
    uint32_t CinOpt  = CeilDiv(E * gCinPerGroup, CUBE_K0_INT8) * CUBE_K0_INT8;
    uint32_t CoutOpt = CeilDiv(E * gCoutPerGroup, CUBE_N0) * CUBE_N0;
    uint32_t G = CeilDiv(ri.groups, E);
    nzElems = G * (CinOpt / CUBE_K0_INT8) * ri.kh * ri.kw * CoutOpt / CUBE_N0 * CUBE_N0 * CUBE_K0_INT8;
}
```

`A`、`B` 分别表示 `cin_per_group` 与 K0、`cout_per_group` 与 N0 的对齐倍数，`Cv = lcm(A, B)` 是同时满足两者的最小 group 打包数。

---

### 二、L1 Cin-Split 改动

文件：`op_kernel/conv2d_small_kernel_parallelism.h`

#### 2.1 新增派生类

```cpp
template <Conv2dMode Mode>
class Conv2dSmallKernelParallelism : public Conv2dSmallKernel<Mode> {
    // 继承 fullload base 的全部 Init 分解逻辑和 GM 寻址
    // 覆写 Init 和 Process
};
```

#### 2.2 Init：自动检测 split 条件 (`parallelism.h:86-102`)

```cpp
if (kernelHxW == 1) {
    if (cinAligned >= 4 * 2 * GK0) cinL1_ = cinAligned / 4;      // 1×1 阈值翻倍
    else if (cinAligned >= 2 * 2 * GK0) cinL1_ = cinAligned / 2;
} else {
    if (cinAligned >= 4 * GK0) cinL1_ = cinAligned / 4;
    else if (cinAligned >= 2 * GK0) cinL1_ = cinAligned / 2;
}
useL1Split_ = (GCeilDiv(cinAligned_, cinL1_) > 1);
```

Split 启用时 L1 布局从 `[fmap | weight | bias | scale]` 变为 `[fm_buf0 | fm_buf1 | weight | bias | scale]`。

#### 2.3 Process：两级循环 → 三级循环 (`parallelism.h:255-384`)

```cpp
// Fullload
for (mOff) {
    // LoadFmapL1 + LoadWeightL1 done before loop
    for (kl0) { LoadAL0 + LoadBL0 → Mmad(unitFlag=DISABLE) }
    Fixpipe
}

// L1 Split
LoadBiasToBT();                              // ← 提前到循环外
for (mOff) {
    CalcChunkFmap(mOff);                     // ← 动态计算 H-range
    for (cinChunk) {                         // ← 新增一层
        等待 fmap_buf → 加载 fmap chunk + weight(mOff==0)
        for (kl0) { LoadAL0 + LoadBL0 → Mmad(unitFlag=ENABLE_ONLY/WITH_FLIP) }
    }
    Fixpipe                                  // ← 仅一次，在所有 cin 完成后
}
```

#### 2.4 unitFlag 变化

| | Fullload | Cin-Split |
|---|---|---|
| Mmad unitFlag | `DISABLE (0)` | 中间段 `ENABLE_ONLY (1)`，末段 `ENABLE_WITH_FLIP (3)` |
| 原因 | 每 M-chunk 一次 Fixpipe，Cube 无需输出中间值 | 多 cin chunk 累加需 Cube 输出 CO1→CO2，末段 flip 给 Fixpipe |

#### 2.5 回退逻辑 (`parallelism.h:260-264`)

```cpp
if (!useL1Split_) {
    Base::Process();   // cinL1Blocks == 1 时回退到 fullload，无性能损失
    return;
}
```

---

## 三、尾部（Tail）处理

分组卷积有两类尾部场景，处理方式相对于普通卷积有一层额外的 group-block 边界约束。

### N-tail（输出通道尾部）

**产生条件**: `coutAligned % nDim != 0`，即最后一个 nIdx 的 `singleCoreCo_` 超出 group-block 内剩余 channel。

**处理流程** (`conv2d_kernel.h:216-227`)：

```
  普通卷积 N-tail                       分组卷积 N-tail
  ════════════════                       ════════════════
  上限: tiling_->cout (全局)             上限: (groupIdx_+1)×gpc×groupCout (组内)
  
  Cout 轴:                              Cout 轴:
  ┌──────┬──────┬────┐                  ┌──────────┬──────────┬──────────┐
  │nIdx=0│nIdx=1│tail│                  │ group 0  │ group 1  │ group 2  │
  │ sCo  │ sCo  │    │                  │ ┌──┬──┐  │ ┌──┬──┐  │ ┌──┬──┐  │
  └──────┴──────┴────┘                  │ │n0│n1│  │ │n0│n1│  │ │n0│n1│  │
                                        │ └──┴──┘  │ └──┴──┘  │ └──┴──┘  │
  N-tail 起点:                          │  sCo×HW  │  sCo×HW  │  sCo×HW  │
    coutStart = nIdx × sCo              └──────────┴──────────┴──────────┘

  N-tail 起点 (分组):                    每个 group-block 内独立 N-tail:
    coutStart = groupIdx×gpc×gCout       groupIdx=1: coutStart = 1×32×1 + 0×sCo = 32
               + nIdx × sCo              groupIdx=1: coutEndTotal = (1+1)×32×1 = 64
```

```
coutStart = groupIdx_ × groupsPerCore × groupCout  +  nIdx_ × singleCoreCo_
coutEndTotal = (groupIdx_ + 1) × groupsPerCore × groupCout   ← 组内真实 cout 上限

if   coutStart >= tiling_->cout           → actualCo_ = 0       (超出全局)
elif coutStart + singleCoreCo_ > coutEndTotal → actualCo_ = coutEndTotal - coutStart
else                                       → actualCo_ = singleCoreCo_
```

**对比普通卷积**：

| | 普通卷积 | 分组卷积 |
|---|---|---|
| N-tail 上限 | `tiling_->cout`（全局） | `(groupIdx_+1) × gpc × groupCout`（组内） |
| N-tail 起点 | `nIdx_ × sCo` | `groupIdx_ × gpc × groupCout + nIdx_ × sCo` |

**Fixpipe 输出** (`conv2d_kernel.h:459-482`)：

```cpp
FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
fp.nSize = actualCo_;           // 只写有效通道
fp.mSize = curM;                // 只写有效行（见 M-tail）
fp.srcStride = curMAlign;       // Mmad 在 pad 的 M 上计算，Fixpipe 跳过 pad
```

Weight、Bias、Scale 的 GM 偏移都叠加了 `groupCoutOff = groupIdx_ × gpc × groupCout`，保证每个 group-block 从正确的 offset 开始读取。

### M-tail（空间尾部）

**产生条件**: 最后一个 mIdx 的 `singleCoreM` 超出 `totalM`。

**Init 阶段** (`conv2d_kernel.h:229-237`)：

```
mIdxStart_ = mIdx_ × singleCoreM;
if (mIdxStart_ >= totalM_) → coreActive_ = false  (该 core 不工作)
actualM_ = min(singleCoreM, totalM_ - mIdxStart_)
ml0_     = AlignUp(actualM_, GM0)                  // Mmad pad 到 16
hoL0_    = clamp to ≤16384/sCo (Fixpipe 约束)
```

**示例**：

```
totalM = 3520, hoDim = 4, singleCoreM = 880
  mIdx=3: mIdxStart=2640, actualM=3520-2640=880 ✓

totalM = 880, hoDim = 2, singleCoreM = 448
  mIdx=0: mIdxStart=0,   actualM=448
  mIdx=1: mIdxStart=448, actualM=880-448=432  ← M-tail
```

**Process 阶段** (`conv2d_kernel.h:484-580`)：

```
for mOff = 0; mOff < actualM_; mOff += hoL0_:
    curM      = min(hoL0_, actualM_ - mOff)       // 最后 chunk 可能小于 hoL0_
    curMAlign = AlignUp(curM, GM0)                // Mmad 用 pad 值
    
    for kl0:
        DoLoadAL0 → Mmad(curMAlign, ...)          // Cube 在 pad M 上计算
    
    DoCopyOut0(mOff, curM, curMAlign, actualCo_)
    // Fixpipe: mSize=curM(真实), srcStride=curMAlign(跳过 Mmad pad 行)
```

**M-tail 不受 group 影响**：M 维度是空间维度，与 channel 分组无关，处理逻辑同普通卷积。

### 分组卷积特有的尾部差异汇总

| 维度 | 普通卷积 | 分组卷积 |
|------|----------|----------|
| N-tail 上限 | `tiling_->cout`（全局） | `(groupIdx_+1) × gpc × groupCout`（组内） |
| N-tail 起点 | `nIdx × sCo` | `groupIdx × gpc × groupCout + nIdx × sCo` |
| M-tail | `min(singleCoreM, totalM - mIdxStart)` | 同左（不受 group 影响） |
| bias GM 偏移 | `nIdx × sCo` | `groupCoutOff + nIdx × sCo` |
| scale GM 偏移 | `nIdx × sCo` | `groupCoutOff + nIdx × sCo` |
| output GM 偏移 | `nIdx × sCo × HW` | `groupCoutOff × HW + nIdx × sCo × HW` |
| weight GM 偏移 | 无 | `groupIdx × k1Total_ × n1Total_ × N0 × K0` |
| fmap GM 偏移 | `batchIdx × cin × HW` | `batchIdx × paddedCin × HW + groupFmapCinOff × HW` |

### 关键修复：groups=1 回归问题 (2026-07-11)

#### 问题背景

为支持 group conv，`LoadFmapL1` 的 NCHW 分支引入了 `paddedCin`（每 batch 的 fmap stride）和 `cinAligned_`（Dn2Nz 读取的通道数），**但未区分 groups=1 和 groups>1**。

#### 根因分析

```
groups=1 时的错误计算:
  groupsPerCore = 1, groupCin = cin, groupDim = 1
  paddedCin = (1-1)*1*cin + AlignUp(cin, K0) = AlignUp(cin, K0)

  例: cin=8, K0_FP16=16 → paddedCin=16, cinAligned_=16
```

```
                  GM Layout (host 分配)
  ┌────────────────────────────────────────────────┐
  │ batch0 fmap (cin=8 × H × W)                    │  框架只分配 8ch
  │ │ 8ch │                                         │
  └────────────────────────────────────────────────┘
  ↑                                                  ↑
  0                                             8×H×W - 1

  Kernel 读取（错误）:
  ┌──────────────────────────┬─────────────────────┐
  │ fmapGm buffer = 16 × HW  │  越界!              │
  │ batchFmapOff = 16 × HW   │  batch1 读到        │
  │ p.dValue = 16            │  batch0 外          │
  └──────────────────────────┴─────────────────────┘
```

#### 数据流图

```
  Host（OP 框架）                 Kernel（aicore）
  ────────────────                ──────────────
  xSize = cin × H × W   ────GM──→ fmapGm_.SetGlobalBuffer(x + batchOff, elemCnt)

  groups=1:
    batchOff  = batchIdx × cin × HW        ← 匹配
    elemCnt   = cin × HW                   ← 匹配
    Dn2Nz.d   = cin                        ← 匹配

  groups>1（group conv）:
    paddedCin = (gDim-1)×gpc×gCin + AlignUp(gpc×gCin,K0)
    batchOff  = batchIdx × paddedCin × HW  ← 需要 padding
    groupOff  = groupIdx × gpc × gCin × HW ← 需要 group 偏移
    elemCnt   = cinAligned_ × HW           ← 需要对齐
    Dn2Nz.d   = cinAligned_                ← 需要对齐
```

#### 修复对比

```
  修复前（错误）                        修复后
  ────────────                         ──────
  if (isNHWCin) {                      if (isNHWCin) {
      ...                                  ...
  } else {                             } else {
      // 无条件使用 group 参数              if (groups > 1) {
      batchOff = batchIdx * paddedCin       batchOff = batchIdx * paddedCin
      bufSize  = cinAligned_ * HW           bufSize  = cinAligned_ * HW
      gmOff    = groupFmapCinOff * HW       gmOff    = groupFmapCinOff * HW
      p.dValue = cinAligned_                p.dValue = cinAligned_
                                        } else {
                                            batchOff = batchIdx * cin
                                            bufSize  = cin * HW
                                            gmOff    = 0
                                            p.dValue = cin
                                        }
  }                                     }
```

#### 影响范围

| 场景 | 影响 |
|------|------|
| groups=1, cin ≥ K0（如 cin=32, K0=16） | 无影响（`paddedCin = cin`，巧合一致） |
| groups=1, cin < K0（如 cin=8, K0=16） | **崩溃**（越界读） |
| groups=1, cin % K0 ≠ 0（如 cin=24, K0=16） | **崩溃**（越界读） |
| groups>1 | 正常工作（需要 padded 布局） |

#### 涉及文件

| 仓库 | 文件 | 修改内容 |
|------|------|----------|
| demo | `op_kernel/conv2d_kernel.h` | `LoadFmapL1`: `if (groups>1)` 分支 |
| ops-nn | `conv2d_small_kernel.h` | `LoadFmapL1`: 同上 |
| ops-nn | `conv2d_small_kernel_parallelism.h` | `Process`: 同上 |

---


| 改动点 | 基线 | 分组+Split 版 | 文件 |
|---|---|---|---|
| `Conv2DParams` | 无 groups/groupDim | 新增两字段 | `conv2d_tiling.h` |
| Tiling 对齐 | `AlignUp(cin, K0)` | `AlignUp(effectiveCin, K0)` | `conv2d_tiling.h` |
| Block 分解 | 3 级(batch,N,M) | 4 级(batch,group,N,M) | `conv2d_kernel.h:Init` |
| N-tail 范围 | 全局 cout | group-block 内 cout | `conv2d_kernel.h:Init` |
| GM 偏移 | batch/N | batch/group/N | `conv2d_kernel.h:Init` |
| 数据类型 | 硬编码 int8 | 模板 INT8+FP16 | `conv2d_kernel.h` |
| FZ 大小 | 简单公式 | Enlarge 算法 | `conv2d_small.asc:main` |
| Kernel 数量 | 1(fullload) | 2(fullload+split) | `conv2d_small.asc` |
| L1 布局 | 单 fmap buffer | 双 fmap buffer(split) | `parallelism.h:Init` |
| 循环结构 | M→K 两级 | M→cin→K 三级 | `parallelism.h:Process` |
| unitFlag | DISABLE | ENABLE_ONLY / WITH_FLIP | 两个 kernel |
| H-range | Init 一次性 | CalcChunkFmap 动态 | 两个 kernel |
| weight 加载 | 每 M-chunk | mOff==0 一次 | 两个 kernel |
| bias→BT | 首轮 Mmad 中 | 循环前加载 | 两个 kernel |
| Load3D cin | `cinAligned_` | `cinL1_` | 两个 kernel |
