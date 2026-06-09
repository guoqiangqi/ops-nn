# tilingKey=501 场景分析

## 一、tilingKey=501 参数解码

tilingKey=501 采用 12 参数 DECL 位域编码，各字段值为：

| 参数 | 位偏移 | 值 | 含义 |
|------|--------|---|------|
| FmapTiling | bits 0-1 | 1 | ONLY_M_FULLLOAD_AL1_AL0：M方向在L1和L0全加载，K方向不全加载 |
| WeightTiling | bits 2-3 | 1 | ONLY_N_FULLLOAD_BL1_BL0：N方向在BL1和BL0全加载，K方向不全加载 |
| L1PingPong | bits 4-5 | 3 | ALL_OPEN：AL1和BL1乒乓全开启 |
| L0PingPong | bits 6-7 | 3 | ALL_OPEN：L0层全乒乓开启 |
| OutputOrder | bit 8 | 1 | M_MODE：按M(ho×Wo合并)方向输出排列 |
| IterOrder | bit 9 | 0 | MITER_FIRST：M迭代优先 |
| GroupType | bits 10-11 | 0 | NORMAL_CONV：普通卷积(groups=1) |
| EnableSmallChannel | bit 12 | 0 | CLOSE：C04小通道关闭 |
| WeightUbTrans | bit 13 | 0 | CLOSE：UB搬运关闭 |
| FmapCopyMode | bits 14-15 | 0 | LOAD3D：load3d拷贝模式 |
| InnerBatch | bits 16-17 | 0 | SINGLE：单batch |
| DisContinuous | bits 18-19 | 0 | CLOSE：连续输入 |

编码验证：1×1 + 1×4 + 3×16 + 3×64 + 1×256 = 1 + 4 + 48 + 192 + 256 = 501 ✓

对应 SEL 类别：`CONV2D_ONLY_MN_FULLLOAD_SEL()`，定义为 "仅MN维度fullload" 的普通卷积 mSplit 路径。

---

## 二、编译期 flag 推导

来源文件：`conv/conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h` (行 46-155)

基于模板参数值，推导以下关键编译期 flag：

### 2.1 迭代器 flag

```
hasNL0IterFlag = !(l0PP==0 || wt==1) || !(grp==0)
               = !(3==0 || 1==1) || !(0==0)
               = !(true) || !(true)
               = false || false
               = false                 ← N在L0层不切分（N全载）

hasNL1IterFlag = !(l0PP==0 || wt==1 || wt==0) || !(grp==0)
               = !(3==0 || 1==1 || 0==0) || !(0==0)
               = !(true) || !(true)
               = false || false
               = false                 ← N在L1层不切分（N全载）

hasML0IterFlag = !(l0PP==0 || ft==1) || !(grp==0)
               = !(3==0 || 1==1) || !(0==0)
               = !(true) || !(true)
               = false || false
               = false                 ← M在L0层不切分（M全载）

hasML1IterFlag = !(l0PP==0 || ft==0 || ft==1) || !(grp==0)
               = !(3==0 || 0==0 || 1==1) || !(0==0)
               = !(true) || !(true)
               = false || false
               = false                 ← M在L1层也不独立切分
```

> 注意：`hasML1IterFlag=false` 只表示 M 在 L1 层没有独立的"切分迭代器"分支，并不意味着 `mAL1Iter` 不循环——mSplit 的核心是 `mAL1Iter` 仍在 L1 层循环推进。但在 ONLY_M_FULLLOAD 场景下，`ddr2l1LoopM = CeilDiv(singleCoreM, mAL1)` 通常等于 1（M 全载到 L1），此时 mAL1Iter 只跑一次。

### 2.2 K 方向 flag

```
kPreLoadFlag = kPreLoadAFlag || kPreLoadBFlag || kPreLoadABFlag
             = (AL1_OPEN && wt==0) || (BL1_OPEN && ft==0) || (ALL_OPEN && grp==0)
             = (true && false) || (false && false) || (true && true)
             = false || false || true
             = true                  ← K方向预加载乒乓开启！
```

这是 501 场景最关键的 flag：AL1 和 BL1 乒乓全开，K 方向可以通过乒乓预加载实现搬运与计算重叠。

### 2.3 其他 flag

```
kl0FullLoadFlag = (l0PP==1 || l0PP==2) && grp!=ORI_GROUP_CONV
               = (3==1 || 3==2) && true
               = (false || false) && true
               = false               ← K不在L0全载

bL1DBFlag = l1PP==BL1_OPEN || l1PP==ALL_OPEN
          = (3==2) || (3==3)
          = false || true
          = true                ← BL1双缓冲开启

iterateMFirstFlag = iterOrder==0 = true     ← M优先迭代
iterateNFirstFlag = iterOrder==1 = false    ← N不优先

isKL1NL0FullLoad = smallWeight==1 || smallWeight==2
                 = 0==1 || 0==2
                 = false               ← (arch 5102的SmallWeight参数)
isMPreLoad = false (依赖isKL1NL0FullLoad)
```

### 2.4 flag 对 kernel 路径选择的影响

基于以上 flag，kernel 运行时选择以下执行路径：

| 决策点 | 代码位置 | 选择的路径 | 原因 |
|--------|----------|-----------|------|
| IterateImplMMode | `conv_iterate_impl.h:1025` | `IterateMFirstMMode()` | iterateMFirstFlag=true |
| IterateK | `conv_iterate_impl.h:920` | `ReduceKPreload()` | kPreLoadFlag=true, 非 kl0FullLoad, 非 isMPreLoad |
| IterateL0MFirstMMode | `conv_iterate_m_mode_impl.h:146` | mL0Iter 只跑 1 次 | hasML0IterFlag=false, l12l0LoopM=1 |
| IterateMFirstMMode | `conv_iterate_m_mode_impl.h:232` | nBL1Iter 不迭代 | hasNL1IterFlag=false |
| IterateL0MFirstMMode N分支 | `conv_iterate_m_mode_impl.h:168` | nL0Iter 不迭代 | hasNL0IterFlag=false |

---

## 三、循环嵌套结构

### 3.1 整体框架

```
IterateAll (最外层 while 循环)
  代码: conv_common_func.h:320

  while (Iterate::call()) {
    → IterateImplMMode()   [conv_iterate_impl.h:1021]
      → IterateMFirstMMode() [conv_iterate_m_mode_impl.h:182]
        ① IterateL0MFirstMMode()
           ├─ mL0Iter++ → 若 < l12l0LoopM: return true (继续内层)
           └─ mL0Iter == l12l0LoopM → mL0Iter=0, return false
             (L0层遍历完，进入L1层)
           └─ hasNL0IterFlag=false → N不迭代

        ② mAL1Iter++ → 若 < ddr2l1LoopM: return true
           (继续下一次L0层)
           └─ mAL1Iter == ddr2l1LoopM → mAL1Iter=0

        ③ batchIter++ → 若 < ddr2l1LoopBatch: return true
           └─ batchIter == ddr2l1LoopBatch → batchIter=0

        ④ hasNL1IterFlag=false → return false
           (所有外层遍历完, IterateAll终止)

    → IterateK() [conv_iterate_impl.h:889]
      → kPreLoadFlag=true → ReduceKPreload()
        内层K循环: AL1/BL1乒乓预加载 + MMAD

    → GetTensorC()  (拷出 (mL0, nL0) 输出块到GM)
  }
```

### 3.2 伪代码表示

```cpp
for (batchIter = 0; batchIter < ddr2l1LoopBatch; batchIter++) {    // ③ Batch层
  for (mAL1Iter = 0; mAL1Iter < ddr2l1LoopM; mAL1Iter++) {        // ② L1层 mSplit
    for (mL0Iter = 0; mL0Iter < l12l0LoopM; mL0Iter++) {          // ① L0层 M
      // nL0Iter = 1 (不迭代，N全载)
      // nBL1Iter = 1 (不迭代，N全载)

      ReduceKPreload():                                          // ④ K方向累加
        for (kIter = 0; kIter < ddr2l0LoopK; kIter++) {
          // AL1乒乓预加载下一块K
          // BL1乒乓预加载下一块K
          // L0搬运: AL1→L0A, BL1→L0B
          // MMAD(cl0, al0, bl0) ← 累加
        }

      CopyOut(mL0行 × nL0列 输出块 → GM)                       // ⑤ 输出拷出
    }
  }
}
```

### 3.3 循环轴变量汇总

| 变量名 | 循环范围 | 语义 | 501场景典型值 |
|--------|----------|------|-------------|
| batchIter | [0, ddr2l1LoopBatch-1] | batch维度迭代 | =1 (单batch) |
| mAL1Iter | [0, ddr2l1LoopM-1] | M方向DDR→AL1迭代 (mSplit轴) | =1 (M全载到L1) |
| mL0Iter | [0, l12l0LoopM-1] | M方向L1→L0A迭代 | =1 (M全载到L0) |
| nL0Iter | [0, l12l0LoopN-1] | N方向L1→L0B迭代 | **不迭代** (=1) |
| nBL1Iter | [0, ddr2l1LoopN-1] | N方向DDR→BL1迭代 | **不迭代** (=1) |
| kIter | [0, ddr2l0LoopK-1] | K方向L0层累加迭代 | >1 (唯一真正循环的轴) |

初始化公式：
- `l12l0LoopM = CeilDiv(mAL1, mL0)` — 当 ONLY_M_FULLLOAD 时 mL0 ≥ mAL1，故 =1
- `ddr2l1LoopM = CeilDiv(singleCoreM, mAL1)` — 当 M 全载时 =1
- `ddr2l0LoopK = CeilDiv(totalKAlignK0, kL0)` — K方向切分次数
- `ddr2l1LoopBatch = singleCoreBatch`

---

## 四、ReduceKPreload 乒乓机制详解

来源文件：`conv/common/op_kernel/arch35/conv_iterate_impl.h`

### 4.1 ReduceKPreload vs ReduceK 的区别

501 场景使用 `ReduceKPreload()` 而非 `ReduceK()`，核心差异在于：

**ReduceK()（466等非乒乓场景）**：
- AL1/BL1 串行加载——当前K块算完后，才开始加载下一个K块
- 存在"搬运空窗"——MMAD 等待 AL1/BL1 加载完成
- BL1 可能驻留（kBL1fullload=true 时只加载一次）

**ReduceKPreload()（501乒乓场景）**：
- AL1 和 BL1 **同时乒乓预加载**——当前K块在 MMAD 时，后台已开始加载下一个K块
- **消除搬运空窗**——MMAD 与 L1 加载完全重叠
- AL1 和 BL1 都按 K 方向分块迭代加载（kAL1fullload=false, kBL1fullload=false）

### 4.2 ReduceKPreload 内部逻辑

```cpp
// ReduceKPreload 核心流程 (简化版):
kIter = 0;

// 初始加载: AL1 Buf[0], BL1 Buf[0]
LoadAL1(kIter=0) → AL1乒乓 Buf[0]
LoadBL1(kIter=0) → BL1乒乓 Buf[0]
LoadAL0 ← AL1 Buf[0]
LoadBL0 ← BL1 Buf[0]
MMAD(cl0, al0, bl0)           // 累加第1块K

while (kIter < ddr2l0LoopK - 1) {
    kIter++;

    // 乒乓预加载: 当切换到Buf[1]时，同时预加载Buf[0]的下一段
    if (kIter == loadAkIter) {  // AL1切换点
        FreeAL1(al1_old)
        LoadAL1(kIter) → AL1乒乓 Buf[next]
        loadAkIter += multiKAL1
        loadAL0Flag = true
    }
    if (kIter == loadBkIter) {  // BL1切换点
        FreeBL1(bl1_old)
        LoadBL1(kIter) → BL1乒乓 Buf[next]
        loadBkIter += multiKBL1
        loadBL0Flag = true
    }

    // 在两次L1加载之间，连续做L0加载+MMAD
    segmentEnd = min(loadAkIter, loadBkIter, maxKInterLoop)
    while (kIter < segmentEnd) {
        LoadL0Module(kIter)     // L1→L0A/L0B + MMAD
        kIter++
    }
}

// 最后一块K的tail处理
LoadL0Module(kIter=ddr2l0LoopK-1)  // 使用kL0Tail
MMAD(cl0, al0_tail, bl0_tail)
```

### 4.3 乒乓时序图

```
时间轴 ──────────────────────────────────────────────────

          ┌─ AL1 Buf0 ──┐┌─ AL1 Buf1 ──┐┌─ AL1 Buf0 ──┐
AL1乒乓:  │  K块0..7     ││  K块8..15    ││  K块16..23   │
          └──────────────┘└──────────────┘└──────────────┘

          ┌─ BL1 Buf0 ──┐┌─ BL1 Buf1 ──┐┌─ BL1 Buf0 ──┐
BL1乒乓:  │  K块0..7     ││  K块8..15    ││  K块16..23   │
          └──────────────┘└──────────────┘└──────────────┘

MMAD:     □□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□□  (持续运算，无搬运空窗)
          ↑用Buf0数据    ↑切换Buf1      ↑切换Buf0

CopyOut:                                         ↓一次性拷出全结果
```

---

## 五、具体执行例子

### 5.1 场景设定

一个能产生 tilingKey=501 的 BF16 3×3 卷积场景：

```
输入:    N=1, Ci=256, Hi=16, Wi=16    (小空间，大通道)
权重:    Co=64, KH=KW=3
参数:    pad={1,1,1,1}, stride={1,1}, dilation={1,1}, groups=1
dtype:   BF16
AiCore:  8核
```

### 5.2 计算推导

```
Ho = (16 + 1+1 - 3) / 1 + 1 = 16
Wo = (16 + 1+1 - 3) / 1 + 1 = 16
M  = Ho × Wo = 256              ← 总输出空间点数
K  = ceil(256/16) × 3 × 3 × 16 = 16 × 9 × 16 = 2304  ← K较大
N  = 64                          ← N较小
```

### 5.3 tiling 切分结果

| 参数 | 值 | 解释 |
|------|---|------|
| hoDim | 4 | 4核分M方向 |
| nDim | 1 | 1核分N方向 |
| singleCoreM | 64 (= 256/4) | 单核输出空间点数 |
| mAL1 | 64 | M全载到L1 |
| mL0 | 64 | M全载到L0 |
| nL0 | 64 | N全载到BL0 |
| kAL1 | 144 (= 9×16) | K每段装1个ci1块 |
| kBL1 | 144 | K每段装1个ci1块 |
| kL0 | 16 | K方向L0每步大小 |
| ddr2l1LoopM | 1 | M在L1层1次全载完 |
| l12l0LoopM | 1 | M在L0层1次全载完 |
| ddr2l1LoopN | 1 | N在L1层1次全载完 |
| l12l0LoopN | 1 | N在L0层1次全载完 |
| ddr2l1LoopBatch | 1 | 单batch |
| ddr2l0LoopK | 16 (= 2304/144) | K方向需16次L1迭代 |
| multiKAL1 | 1 (= 144/16=9步) | 每段AL1包含9个L0步 |

### 5.4 单核完整执行流程

```
单核处理: 64个输出空间点 × 64个输出通道

┌─ batchIter=0 ──────────────────────────────────────────────┐
│  ┌─ mAL1Iter=0 ──────────────────────────────────────────┐ │
│  │  ┌─ mL0Iter=0 ──────────────────────────────────────┐ │ │
│  │  │                                                    │ │ │
│  │  │  ┌─ ReduceKPreload: K方向累加 ───────────────────┐ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  初始:                                         │ │ │ │
│  │  │  │    LoadAL1(0) → AL1乒乓 Buf[0], K段0           │ │ │ │
│  │  │  │    LoadBL1(0) → BL1乒乓 Buf[0], K段0           │ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  kIter=0:                                      │ │ │ │
│  │  │  │    LoadAL0 ← AL1 Buf[0] (第0个kL0)            │ │ │ │
│  │  │  │    LoadBL0 ← BL1 Buf[0] (第0个kL0)            │ │ │ │
│  │  │  │    MMAD(cl0, al0, bl0) ← 累加第1块K           │ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  kIter=1..8: (Buf[0]中连续L0步)               │ │ │ │
│  │  │  │    预加载 AL1 Buf[1] ← K段1 (乒乓!)           │ │ │ │
│  │  │  │    预加载 BL1 Buf[1] ← K段1 (乒乓!)           │ │ │ │
│  │  │  │    LoadAL0 ← AL1 Buf[0]                       │ │ │ │
│  │  │  │    LoadBL0 ← BL1 Buf[0]                       │ │ │ │
│  │  │  │    MMAD ← 累加                                 │ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  kIter=9: (切换到 Buf[1])                      │ │ │ │
│  │  │  │    FreeAL1 Buf[0], AL1切换到 Buf[1]            │ │ │ │
│  │  │  │    FreeBL1 Buf[0], BL1切换到 Buf[1]            │ │ │ │
│  │  │  │    预加载 AL1 Buf[0] ← K段2 (乒乓!)           │ │ │ │
│  │  │  │    预加载 BL1 Buf[0] ← K段2 (乒乓!)           │ │ │ │
│  │  │  │    LoadAL0 ← AL1 Buf[1]                       │ │ │ │
│  │  │  │    LoadBL0 ← BL1 Buf[1]                       │ │ │ │
│  │  │  │    MMAD ← 累加                                 │ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  kIter=10..16: (Buf[1]中连续L0步)              │ │ │ │
│  │  │  │    继续乒乓交替...                              │ │ │ │
│  │  │  │                                                │ │ │ │
│  │  │  │  最后一块K的tail处理                           │ │ │ │
│  │  │  └────────────────────────────────────────────────┘ │ │ │
│  │  │                                                    │ │ │
│  │  │  CopyOut: 拷出 64行×64列 的输出块到 GM             │ │ │
│  │  └────────────────────────────────────────────────────┘ │ │
│  └──────────────────────────────────────────────────────────┘ │
└────────────────────────────────────────────────────────────────┘
```

---

## 六、501 场景的适用条件

tilingKey=501 的产生需要以下条件**同时成立**：

### 6.1 形状条件

1. **单核 M 较小**（M = Ho×Wo / hoDim）：能全载到 L1 和 L0
   - `mAL1 ≥ singleCoreM` → `ddr2l1LoopM = 1`
   - `mL0 ≥ mAL1` → `l12l0LoopM = 1`

2. **单核 N 较小**（N = Co / nDim）：能全载到 BL1 和 BL0
   - `nBL1 ≥ singleCoreNSize` → `ddr2l1LoopN = 1`
   - `nL0 ≥ singleCoreNSize` → `l12l0LoopN = 1`

3. **K 方向较大**（K = Ci×KH×KW）：无法全载到 L1，需要分块
   - `kAL1 < totalK` → 需要多次 AL1 加载
   - `kBL1 < totalK` → 需要多次 BL1 加载

### 6.2 ReSetTilingKeyPara 互斥约束

来源文件：`conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling_tilingkey.cpp:191-223`

`ReSetTilingKeyPara()` 规定：

> **ONLY_N_FULLLOAD(1) 与 ONLY_M_FULLLOAD(1) 必须同时出现且 outputOrder=M_MODE(1)，否则各自降级为 OTHER(2)**

这意味着：
- `weightTiling=1` 且 NOT(`fmpTiling=1` AND `outputOrder=1`) → weightTiling 降级为 OTHER(2)
- `fmpTiling=1` 且 NOT(`weightTiling=1` AND `outputOrder=1`) → fmpTiling 降级为 OTHER(2)

501 的三个条件（fmpTiling=1, weightTiling=1, outputOrder=1）**缺一不可**——少任何一个，至少一个参数会被降级为 OTHER(2)，tilingKey 就不再是 501。

### 6.3 典型场景特征

- 大通道数（Ci 大）+ 小输出空间（Ho×Wo 小）→ K大、M小
- 或者：多核切分使得单核 M 和 N 都足够小
- groups=1 的标准卷积
- 非 C04、非 Weight UB Trans、非 DMA、非 inner batch、连续输入

---

## 七、关键代码文件索引

| 文件 | 作用 | 关键行号 |
|------|------|---------|
| `conv2d_v2_intf.h` | 编译期flag推导 | 46-155 |
| `conv2d_v2_tilingkey.h` | SEL模板枚举 | 101-104 (CONV2D_ONLY_MN_FULLLOAD_SEL) |
| `conv_tilingkey.h` (common) | ONLY_MN_FULLLOAD SEL宏定义 | 75-89 |
| `conv_common_func.h` (common) | IterateAll主循环 | 298-350 |
| `conv_iterate_impl.h` (common) | IterateImplMMode入口, IterateK, ReduceKPreload | 1021-1041 (MMode), 889-934 (IterateK), 920 (ReduceKPreload) |
| `conv_iterate_m_mode_impl.h` (common) | IterateMFirstMMode, IterateL0MFirstMMode | 182-259 (MFirst), 146-179 (L0MFirst) |

---

## 八、Scalar 瓶颈分析与优化方案

### 8.1 瓶颈定位

501 场景的核心执行路径为：

```
IterateAll (while 循环)
  → IterateImplMMode → IterateMFirstMMode → 返回 false（仅跑1次）
  → IterateK → ReduceKPreload（内层 K 循环，跑 ddr2l0LoopK 次）
```

由于 M/N 全载（ddr2l1LoopM=1, l12l0LoopM=1, ddr2l1LoopN=1, l12l0LoopN=1），外层 while 循环仅跑1次。**scalar 瓶颈完全集中在 ReduceKPreload 的内层 K 循环**。

内层 K 循环每 iteration 的 scalar 操作全景：

```
ReduceKPreloadFmapIter (每 kIter):
  ● 运行时条件: loadAL1Flag || !kAL1fullload  → 501恒true
  ● 取模: kIter % multiKAL1  → 2次(行273+行291)
  ● 比较: kIter < lastLoopKAL1StartPos
  ● 比较: kIter == lastLoopKAL1StartPos / lastLoopKAL1StartPosTail
  ● 指针链: self->ctx.lastLoopKAL1StartPos (2级解引用)

ReduceKPreloadWeightIter (每 kIter):
  ● 运行时条件: loadBL1Flag || !kBL1fullload  → 501恒true
  ● 取模: kIter % multiKBL1  → 2次(行330+行348)
  ● 比较: kIter < lastLoopKBL1StartPos
  ● 比较: kIter == lastLoopKBL1StartPos / lastLoopKBL1StartPosTail
  ● 指针链: self->ctx.lastLoopKBL1StartPos (2级解引用)

主循环体内 (每 kIter):
  ● 取模+乘: posK = (kIter % multiKAL1) * currentKL0
  ● 取模+乘: KStartPosition = (kIter % multiKBL1) * kStep

LoadL0Module → ReduceKOpenL0AL0BPingPong (每 kIter):
  ● 位操作: al0PingPongFlag = kIter & 1  (廉价)
  ● 乘+除: al0偏移 = al0PingPongFlag * L0A_HALF_SIZE / sizeOfFmap
  ● 乘+除: bl0偏移 = al0PingPongFlag * L0B_HALF_SIZE / sizeOfWeight
  ● 硬件同步: WaitFlag / SetFlag / Mad / SetFlag (必须保留)
```

**每 K iteration 的取模操作统计：**
- `kIter % multiKAL1`: 3次 (FmapIter×2 + posK×1)
- `kIter % multiKBL1`: 3次 (WeightIter×2 + KStartPosition×1)
- **合计: 6次取模/iteration**（取模≈20-40 cycles on scalar processor）

**每 K iteration 的运行时冗余条件：**
- 2次恒true条件 (`loadAL1Flag || !kAL1fullload`, `loadBL1Flag || !kBL1fullload`)
- 1次恒true条件 (`kIter != 0` in FreeTensor)

---

### 8.2 优化点详细方案

#### 优化点 P0-1：内层 K 循环 segment 化（参考 ReduceK 设计）

**来源对比：**

ReduceK（`conv_iterate_impl.h:689-724`）采用 **segment 化设计**：
```cpp
uint64_t loadAkIter = kAL1fullload ? ddr2l0LoopK : multiKAL1;
uint64_t loadBkIter = kBL1fullload ? ddr2l0LoopK : multiKBL1;

while (kIter < maxKInterLoop) {
    if (kIter == loadAkIter) { FreeAL1/LoadAL1/DeQue; loadAkIter += multiKAL1; }
    if (kIter == loadBkIter) { FreeBL1/LoadBL1/DeQue; loadBkIter += multiKBL1; }
    uint64_t segmentEnd = min(loadAkIter, loadBkIter, maxKInterLoop);
    while (kIter < segmentEnd) {
        LoadL0Module(...);  // segment内无任何取模/条件检查
        posK += currentKL0; KStartPosition += kStep; kIter++;
    }
    if (kIter == loadAkIter) { posK = 0; }  // segment边界重置
    if (kIter == loadBkIter) { KStartPosition = 0; }
}
```

ReduceKPreload（`conv_iterate_impl.h:441-448`）当前设计：
```cpp
while (kIter < maxKInterLoop) {
    ReduceKPreloadFmapIter(...);   // 每iteration做取模检查
    ReduceKPreloadWeightIter(...); // 每iteration做取模检查
    posK = (kIter % multiKAL1) * currentKL0;   // 取模
    KStartPosition = (kIter % multiKBL1) * kStep; // 取模
    LoadL0Module(...); kIter++;
}
```

**优化方案：** 在 ReduceKPreload 中引入 segment 化机制：

```cpp
// 预计算segment边界追踪器
uint64_t nextAL1Reload = multiKAL1;  // 下一个AL1重载点
uint64_t nextBL1Reload = multiKBL1;  // 下一个BL1重载点
uint64_t lastAL1ReloadPos = lastLoopKAL1StartPos;     // 最后一次AL1满块加载起点
uint64_t lastAL1ReloadPosTail = lastLoopKAL1StartPosTail;
uint64_t lastBL1ReloadPos = lastLoopKBL1StartPos;
uint64_t lastBL1ReloadPosTail = lastLoopKBL1StartPosTail;
bool ddr2l0LoopKExactDivideMultiKAL1_local = ddr2l0LoopKExactDivideMultiKAL1;
bool ddr2l0LoopKExactDivideMultiKBL1_local = ddr2l0LoopKExactDivideMultiKBL1;

while (kIter < maxKInterLoop) {
    // 仅在segment边界处理L1乒乓
    bool atAL1Reload = (kIter == nextAL1Reload);
    bool atLastAL1Reload = (ddr2l0LoopKExactDivideMultiKAL1_local && kIter == lastAL1ReloadPos) ||
                           (!ddr2l0LoopKExactDivideMultiKAL1_local && kIter == lastAL1ReloadPosTail);
    if (atAL1Reload || atLastAL1Reload) {
        queueAL1.FreeTensor(al1);
        // ... LoadAL1乒乓逻辑 ...
        al1 = queueAL1.DeQue();
        loadAL0Flag = true;
        if (atAL1Reload) { nextAL1Reload += multiKAL1; }
    }

    bool atBL1Reload = (kIter == nextBL1Reload);
    bool atLastBL1Reload = (ddr2l0LoopKExactDivideMultiKBL1_local && kIter == lastBL1ReloadPos) ||
                           (!ddr2l0LoopKExactDivideMultiKBL1_local && kIter == lastBL1ReloadPosTail);
    if (atBL1Reload || atLastBL1Reload) {
        queueBL1.FreeTensor(bl1);
        // ... LoadBL1乒乓逻辑 ...
        bl1 = queueBL1.DeQue();
        loadBL0Flag = true;
        if (atBL1Reload) { nextBL1Reload += multiKBL1; }
    }

    // 计算下一个segment边界
    uint64_t segmentEnd = nextAL1Reload < nextBL1Reload ?
        min(nextAL1Reload, maxKInterLoop) : min(nextBL1Reload, maxKInterLoop);

    // segment内连续执行LoadL0+MMAD，无取模、无函数调用
    while (kIter < segmentEnd) {
        LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition, kStep, mmadParams);
        posK += currentKL0;
        KStartPosition += kStep;
        kIter++;
    }

    // segment边界重置增量计数器
    if (kIter == nextAL1Reload) { posK = 0; }
    if (kIter == nextBL1Reload) { KStartPosition = 0; }
}
```

**核心收益：** segment 内的连续 K iteration 中 **完全消除了**：
- 6次取模运算/iteration → 0
- 2次函数调用(FmapIter+WeightIter)/iteration → 0
- 2次恒true运行时条件/iteration → 0
- 指针链解引用 → 全部用局部变量

segment 长度 = min(multiKAL1, multiKBL1) - 1。例如 multiKAL1=9 时，一个 segment 覆盖 8 个连续 iteration，这 8 个 iteration 仅做增量加法 + LoadL0Module。

**预估收益：**
- 假设 ddr2l0LoopK=16, multiKAL1=9, multiKBL1=9
- 原来: 16 iteration × (6取模×30cycles + 2函数调用×20cycles + 2条件×5cycles) ≈ 16×200 = **3200 cycles**
- 优化后: 2个segment × 8 iteration × (2增量加法×3cycles + 1LoadL0Module×基础) + 2×边界处理×50 ≈ **260 cycles** (除硬件操作外)
- **预估节省 ~2940 cycles/tile**

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreload 函数体 (行441-448) 重写为 segment 化循环 |

---

#### 优化点 P0-2：缓存取模结果 + 增量更新 posK/KStartPosition（若不做 segment 化的替代方案）

若 segment 化改动范围过大，此方案作为降级替代：

**方案A - 缓存取模结果：**
```cpp
// ReduceKPreload 主循环体内，每 iteration 开头缓存
const uint64_t kIterModKAL1 = kIter % multiKAL1;
const uint64_t kIterModKBL1 = kIter % multiKBL1;

// 传入 ReduceKPreloadFmapIter/WeightIter
ReduceKPreloadFmapIter(self, tempIters, updateIterByFmapTag, ddr2l0LoopKExactDivideMultiKAL1, kIter, kIterModKAL1, multiKAL1);
ReduceKPreloadWeightIter(self, tempIters, updateIterByFmapTag, ddr2l0LoopKExactDivideMultiKBL1, kIter, kIterModKBL1, multiKBL1);

// FmapIter/WeightIter 内用 kIterModKAL1 替代 kIter % multiKAL1
posK = kIterModKAL1 * currentKL0;
KStartPosition = kIterModKBL1 * kStep;
```

**方案B - 增量更新替代取模：**
```cpp
// 循环前初始化
uint64_t posK = 0;
uint64_t KStartPosition = 0;
uint64_t posKCounter = 0;  // 0..multiKAL1-1 循环计数器
uint64_t ksCounter = 0;    // 0..multiKBL1-1 循环计数器

// 循环体内
posK = posKCounter * currentKL0;
KStartPosition = ksCounter * kStep;
posKCounter++;
ksCounter++;
if (posKCounter >= multiKAL1) { posKCounter = 0; }
if (ksCounter >= multiKBL1) { ksCounter = 0; }
```

**预估收益（仅方案A+B组合）：** 取模(20-40 cycles) → 比较(3-5 cycles)，每 iteration 省 6×30=180 cycles。16次迭代省 **2880 cycles**。

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreload 主循环体 + ReduceKPreloadFmapIter/WeightIter 签名变更 |

---

#### 优化点 P1-1：编译期消除恒真运行时条件分支

**现状：**
`kAL1fullload` 和 `kBL1fullload` 是 `uint8_t` 运行时变量（`conv_config.h:400-401`），501 场景中恒为 false。但 ReduceKPreloadFmapIter/WeightIter 的入口条件每 iteration 检查：
```cpp
if (self->ctx.loadAL1Flag || !self->ctx.kAL1fullload) { ... }  // 501恒true
if (self->ctx.loadBL1Flag || !self->ctx.kBL1fullload) { ... }  // 501恒true
```

**优化方案：** 在 `Conv2DV1Param`（`conv2d_v2.h:28-52`）中添加编译期 flag：

```cpp
// conv2d_v2.h Conv2DV1Param 内添加:
constexpr static bool kAL1fullloadCompileTime =
    (fmapTiling != CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0);  // 1→false for 501
constexpr static bool kBL1fullloadCompileTime =
    (weightTiling != CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0);  // 1→false for 501
```

然后在 ReduceKPreloadFmapIter/WeightIter 中：
```cpp
if constexpr (!Intf::kAL1fullloadCompileTime) {
    // 501场景：无条件进入，消除运行时判断
    // 原来if块内的逻辑
}
```

同理用于 FreeL1Tensor（`conv_iterate_base_impl.h:511-542`）：
```cpp
if constexpr (!Intf::kAL1fullloadCompileTime) {
    self->ctx.queueAL1.FreeTensor(self->ctx.al1);
}
if constexpr (!Intf::kBL1fullloadCompileTime) {
    self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
}
```

**预估收益：** 每 K iteration 省 2次条件分支（~10 cycles），16次迭代省 **160 cycles**。更重要的是消除分支预测失败的风险（惩罚~20-40 cycles/miss）。

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv2d_v2/op_kernel/arch35/conv2d_v2.h` | Conv2DV1Param 添加 constexpr flag |
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreloadFmapIter/WeightIter 改为 if constexpr |
| `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | FreeL1Tensor 改为 if constexpr |

---

#### 优化点 P1-2：缓存 tiling 数据指针链

**现状：**
ReduceKPreloadFmapIter/WeightIter 中频繁通过 `self->ctx.lastLoopKAL1StartPos`（2级指针链）访问 tiling 常量。主函数已缓存了 `currentKL0`、`kStep`、`multiKAL1`、`multiKBL1`（行411-416），但子函数内的 `lastLoopKAL1StartPos` 等字段未缓存。

**优化方案：**
在 ReduceKPreload 函数开头补充缓存：
```cpp
const uint64_t lastLoopKAL1StartPos = self->ctx.lastLoopKAL1StartPos;
const uint64_t lastLoopKAL1StartPosTail = self->ctx.lastLoopKAL1StartPosTail;
const uint64_t lastLoopKBL1StartPos = self->ctx.lastLoopKBL1StartPos;
const uint64_t lastLoopKBL1StartPosTail = self->ctx.lastLoopKBL1StartPosTail;
```

将缓存值通过参数传入 ReduceKPreloadFmapIter/WeightIter（若采用 segment 化方案则自然在局部变量中使用）。

**预估收益：** 每 K iteration 省 4次指针链解引用（~15-20 cycles × 4 = 60-80 cycles），16次迭代省 **960-1280 cycles**。

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreload 局部变量缓存 + FmapIter/WeightIter 参数传入 |

---

#### 优化点 P2-1：预计算 L0 乒乓偏移量

**现状：**
ReduceKOpenL0AL0BPingPong（`conv_iterate_base_impl.h:412-445`）每 K iteration：
```cpp
const LocalTensor<FmapT> &al0 = wholeAl0Tensor[(al0PingPongFlag) * L0A_HALF_SIZE / Intf::sizeOfFmap];
LocalTensor<WeightT> bl0 = wholeBl0Tensor[(al0PingPongFlag) * L0B_HALF_SIZE / Intf::sizeOfWeight];
```

`al0PingPongFlag = kIter & 1` 只有 0/1 两种值，乘法和除法每 iteration 执行。

**优化方案：**
```cpp
// 循环前预计算两个常量偏移（constexpr数组会被优化为立即数）
constexpr uint32_t l0aPingPongOffset[2] = {0, L0A_HALF_SIZE / Intf::sizeOfFmap};
constexpr uint32_t l0bPingPongOffset[2] = {0, L0B_HALF_SIZE / Intf::sizeOfWeight};

// 循环内用索引替代乘除
const uint16_t ppFlag = kIter & 1;
const LocalTensor<FmapT> &al0 = wholeAl0Tensor[l0aPingPongOffset[ppFlag]];
LocalTensor<WeightT> bl0 = wholeBl0Tensor[l0bPingPongOffset[ppFlag]];
```

由于 `L0A_HALF_SIZE` 和 `Intf::sizeOfFmap` 是编译期常量，`constexpr` 数组值会被编译为立即数。原来 2次乘法+2次除法 → 2次数组索引（1次加法+1次位移）。

**预估收益：** 每 iteration 省 2次乘+2次除（~50 cycles），16次迭代省 **800 cycles**。

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | ReduceKOpenL0AL0BPingPong 函数 |

---

#### 优化点 P2-2：消除外层迭代器空转

**现状：**
IterateMFirstMMode（`conv_iterate_m_mode_impl.h:182-259`）对 501：
- IterateL0MFirstMMode: mL0Iter++ → check → reset → return false（空转）
- mAL1Iter++ → check → reset → CalcMDirectionVar（空转+冗余计算）
- batchIter++ → check → reset（空转）
- 返回 false

**优化方案：**
利用已有的编译期 flag 消除空转。`hasML0IterFlag=false`, `hasNL0IterFlag=false`, `hasNL1IterFlag=false` 对 501 全为编译期常量。

```cpp
// IterateMFirstMMode 中:
if constexpr (!Intf::hasML0IterFlag && !Intf::hasNL0IterFlag &&
              !Intf::hasNL1IterFlag && Intf::outputOrder == M_MODE) {
    // 501场景：MN全载，所有外层维度仅跑1次
    // 仅需处理FreeL1和返回false
    if (!self->ctx.kAL1fullload) { queueAL1.FreeTensor(al1); }
    if (!self->ctx.kBL1fullload) { queueBL1.FreeTensor(bl1); }
    return false;
}
```

**预估收益：** 省约 30-50 cycles 一次性开销。对 501 场景影响有限（仅跑1次），但对代码清晰度和维护性有显著提升。

**影响文件：**
| 文件 | 修改范围 |
|------|----------|
| `conv/common/op_kernel/arch35/conv_iterate_m_mode_impl.h` | IterateMFirstMMode 添加编译期短路 |

---

#### 优化点 P2-3：FreeL1Tensor 编译期消除运行时条件

**现状：**
FreeL1Tensor（`conv_iterate_base_impl.h:511-542`）中：
```cpp
if (!self->ctx.kAL1fullload) { queueAL1.FreeTensor(al1); }
if (!self->ctx.kBL1fullload) { queueBL1.FreeTensor(bl1); }
```

501 场景下两个条件恒 true，但为运行时检查。

**优化方案：** 同 P1-1，使用 `if constexpr` + 编译期 flag。

**预估收益：** 省一次条件判断（每 tile 1次）。

---

#### 优化点 P3-1：ReduceKPreloadFmapIter 内 kIter!=0 判断消除

**现状：**
```cpp
if (kIter != 0) {
    self->ctx.queueAL1.FreeTensor(self->ctx.al1);
}
```

ReduceKPreload 主循环从 kIter=1 开始（kIter=0 已单独处理），循环体内 kIter 恒 >0。

**优化方案：** 将 FreeTensor 操作合并到 L1 重载边界检查中，仅在边界触发时执行（此时 kIter 必然 >0），消除独立的 kIter!=0 判断：
```cpp
if (kIterModKAL1 == 0 && kIter < lastLoopKAL1StartPos) {
    // kIter%multiKAL1==0 且 kIter>0 → 此处 FreeTensor 无需 kIter!=0 保护
    self->ctx.queueAL1.FreeTensor(self->ctx.al1);
    ...
}
```

**预估收益：** 省每 iteration 一次条件判断（仅在非重载边界iteration生效，多数iteration不进入此分支，整体收益有限）。

---

#### 优化点 P3-2：SetMNBeforeIterateK 预计算（一次性开销优化）

**现状：**
CalcCurrentML0MMode 和 CalcCurrentNL0 在 501 场景下计算结果恒定（isML0Tail=true, isNL0Tail=true），但每次 tile 都重复计算。

**优化方案：** 对于 MN 全载场景，在 Init 阶段预计算并缓存：
```cpp
self->ctx.currentML0Align = AlignB(self->ctx.mAL0Tail, BLOCK_L0_M);
self->ctx.currentNL0Align = AlignB(self->ctx.nL0Tail, BLOCK_L0_N);
self->ctx.currentML0 = self->ctx.mAL0Tail;
self->ctx.currentNL0 = self->ctx.nL0Tail;
```

SetMNBeforeIterateK 中直接使用缓存值，省去 CalcCurrentML0MMode/CalcCurrentNL0 的条件判断 + AlignB 计算。

**预估收益：** 省一次性 ~30 cycles（501 仅跑1次 tile），收益有限。

---

#### 优化点 P3-3：mmadParams 循环不变量预计算

**现状：**
mmadParams 的 m、n 在 501 场景下为常量（MN全载），仅 k 在首末 iteration 有变化。但每 iteration 都重新设置 mmadParams。

**优化方案：** 预计算 `mmadParamsBody`（m/n/cmatrixInitVal=false/cmatrixSource=false/unitFlag=ENABLE_ONLY），循环内直接使用，仅在首 iteration（cmatrixInitVal/source不同）和末 iteration（k不同、unitFlag=FLIP）使用特殊参数。

**预估收益：** 每 iteration 省几条赋值指令（~5-10 cycles），16次迭代省 **80-160 cycles**。

---

### 8.3 优化收益汇总

以下汇总假设典型 501 case 的参数：ddr2l0LoopK=16, multiKAL1=9, multiKBL1=9。

| 优先级 | 优化点 | 预估省 cycles/tile | 实现难度 | 修改文件数 |
|--------|--------|-------------------|----------|-----------|
| **P0** | P0-1: 内层K循环segment化 | **~2940** | 高 | 1 |
| **P0** | P0-2: 缓存取模+增量更新(降级方案) | **~2880** | 中 | 1 |
| **P1** | P1-1: 编译期消除恒真条件 | **~160** | 低 | 3 |
| **P1** | P1-2: 缓存tiling指针链 | **~960-1280** | 低 | 1 |
| **P2** | P2-1: 预计算L0乒乓偏移 | **~800** | 低 | 1 |
| **P2** | P2-2: 消除外层迭代器空转 | **~30-50** | 低 | 1 |
| **P2** | P2-3: FreeL1Tensor编译期消除 | **~5-10** | 低 | 1 |
| **P3** | P3-1: kIter!=0判断消除 | **~80** | 低 | 1 |
| **P3** | P3-2: SetMNBeforeIterateK预计算 | **~30-50** | 低 | 1 |
| **P3** | P3-3: mmadParams预计算 | **~80-160** | 低 | 1 |

**推荐实施路径：**

1. **第一阶段（最高收益）**：实施 P0-1（segment 化）。它从根本上消除了内层 K 循环的取模和冗余条件，同时自然包含了 P0-2、P1-2、P3-1 的优化。预估总收益 **~2940 cycles/tile**。

2. **第二阶段（独立补充）**：实施 P1-1（编译期 flag）和 P2-1（L0乒乓偏移预计算），这两个优化与 segment 化互补，不被 segment 化覆盖。

3. **第三阶段（低优先级清理）**：P2-2、P2-3、P3-2、P3-3 作为代码清洁度优化，收益有限但改善代码一致性。

---

### 8.4 9 个典型 case 的 tiling 参数预估

| case | fmap | weight | strides | dilations | pads | groups | 预估 ddr2l0LoopK | 预估 multiKAL1 | 预估 multiKBL1 |
|------|------|--------|---------|-----------|------|---------|-----------------|---------------|---------------|
| 1 | (1,256,257,257) | (256,256,3,3) | (1,1,2,2) | (1,1,1,1) | (0,0,0,0) | 1 | 大(K=256×9=2304) | kAL1/kL0 | kBL1/kL0 |
| 2 | (1,512,129,129) | (512,512,3,3) | (1,1,2,2) | (1,1,1,1) | (0,0,0,0) | 1 | 大(K=512×9=4608) | kAL1/kL0 | kBL1/kL0 |
| 3 | (1,640,32,32) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=640×9=5760) | kAL1/kL0 | kBL1/kL0 |
| 4 | (1,1280,16,16) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=1280×9) | kAL1/kL0 | kBL1/kL0 |
| 5 | (1,2560,16,16) | (1280,2560,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=2560×9) | kAL1/kL0 | kBL1/kL0 |
| 6 | (1,1280,32,32) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=1280×9) | kAL1/kL0 | kBL1/kL0 |
| 7 | (1,640,64,64) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=640×9) | kAL1/kL0 | kBL1/kL0 |
| 8 | (1,960,64,64) | (320,960,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=960×9) | kAL1/kL0 | kBL1/kL0 |
| 9 | (1,640,64,64) | (320,640,3,3) | (1,1,1,1) | (1,1,1,1) | (1,1,1,1) | 1 | 大(K=640×9) | kAL1/kL0 | kBL1/kL0 |

> 注：实际 ddr2l0LoopK、multiKAL1、multiKBL1 的精确值需要通过 UT 跑 tiling 获取，此处为定性估算（均属于 K 大、ddr2l0LoopK 大的场景，优化收益显著）。

---

### 8.5 风险评估

1. **segment 化方案的 correctness 风险**：segment 边界处理需要精确匹配 ReduceKPreloadFmapIter/WeightIter 的原有逻辑（FreeTensor/LoadAL1/DeQue 的触发时机），需要仔细验证边界条件，特别是：
   - AL1/BL1 乒乓切换点与 multiKAL1/multiKBL1 的对齐
   - 末尾 K 块（lastLoopKAL1StartPos / lastLoopKAL1StartPosTail）的特殊处理
   - `ddr2l0LoopKExactDivideMultiKAL1` 条件对 FreeTensor 时机的影响

2. **编译期 flag 的影响范围**：`kAL1fullloadCompileTime`/`kBL1fullloadCompileTime` 的引入需要确保不影响其他 tiling key 场景的运行时行为。由于这些 flag 仅用于 `if constexpr` 分支消除，不会改变运行时逻辑，风险可控。

3. **共享 common 代码的影响**：所有修改均在 `conv/common/` 目录下的共享代码中，影响所有 conv 家族算子。修改需确保不破坏其他 tiling key 场景的 correctness。建议：
   - segment 化仅在 `kPreLoadFlag=true` 且 `hasML0IterFlag=false && hasNL0IterFlag=false && hasNL1IterFlag=false` 的特定组合下生效
   - `if constexpr` 修改天然隔离不同编译路径，不影响其他 tiling key 的编译产物
| `conv2d_v2_base_tiling_tilingkey.cpp` | tiling key计算与ReSetTilingKeyPara | 234-290 (SetTilingKey), 191-223 (ReSet) |