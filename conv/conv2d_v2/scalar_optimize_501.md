# conv2d_v2 tilingKey=501 Scalar 优化设计方案

## 一、场景现状与特点分析

### 1.1 场景定义

tilingKey=501 是 conv2d_v2 在 Ascend 950 (arch35) 上的一组重要场景，覆盖了大通道数、小空间分辨率的卷积。9 个典型 case：

| case | fmap (N,C,H,W) | weight (Co,Ci,KH,KW) | strides | pads | 特点 |
|------|----------------|----------------------|---------|------|------|
| 1 | (1,256,257,257) | (256,256,3,3) | (1,1,2,2) | (0,0,0,0) | stride=2, 大空间 |
| 2 | (1,512,129,129) | (512,512,3,3) | (1,1,2,2) | (0,0,0,0) | stride=2, 中等空间 |
| 3 | (1,640,32,32) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | 均衡型 |
| 4 | (1,1280,16,16) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | 大通道, 小空间 |
| 5 | (1,2560,16,16) | (1280,2560,3,3) | (1,1,1,1) | (1,1,1,1) | Ci≠Co, 最大K |
| 6 | (1,1280,32,32) | (1280,1280,3,3) | (1,1,1,1) | (1,1,1,1) | 均衡型 |
| 7 | (1,640,64,64) | (640,640,3,3) | (1,1,1,1) | (1,1,1,1) | 中等通道, 大空间 |
| 8 | (1,960,64,64) | (320,960,3,3) | (1,1,1,1) | (1,1,1,1) | Ci≠Co |
| 9 | (1,640,64,64) | (320,640,3,3) | (1,1,1,1) | (1,1,1,1) | Ci≠Co |

共同特征：groups=1, dilations=(1,1,1,1), NCHW, bf16。

### 1.2 Tiling 决策特征

这些 case 的 tiling 决策产生统一的 tilingKey=501，编码为：

| 参数 | 值 | 含义 |
|------|---|------|
| FmapTiling | 1 | ONLY_M_FULLLOAD_AL1_AL0: M方向L1/L0全载 |
| WeightTiling | 1 | ONLY_N_FULLLOAD_BL1_BL0: N方向L1/L0全载 |
| L1PingPong | 3 | ALL_OPEN: AL1+BL1双缓冲全开 |
| L0PingPong | 3 | ALL_OPEN: AL0+BL0双缓冲全开 |
| OutputOrder | 1 | M_MODE: M方向优先输出 |
| IterOrder | 0 | MITER_FIRST: M优先迭代 |
| GroupType | 0 | NORMAL_CONV |

关键推论：
- **M、N 维度在 L1/L0 全载** → 外层迭代器均只跑 1 次
- **K 维度在 L1/L0 切分** → 内层 K 循环是唯一的真正循环轴
- **L1/L0 双缓冲全开** → 乒乓预加载有效，搬运与计算可重叠
- **非 C04、非 WeightUBTrans、非 DMA、非 InnerBatch** → 走标准卷积路径

### 1.3 Kernel 执行路径

基于编译期 flag 推导（`conv2d_v2_intf.h:46-155`）：

```
hasML0IterFlag = false     // M在L0全载，不迭代
hasML1IterFlag = false     // M在L1全载，不独立迭代
hasNL0IterFlag = false     // N在L0全载，不迭代
hasNL1IterFlag = false     // N在L1全载，不迭代
kPreLoadFlag = true        // K方向预加载乒乓
kl0FullLoadFlag = false    // K不在L0全载
bL1DBFlag = true           // BL1双缓冲
iterateMFirstFlag = true   // M优先迭代
```

Kernel 运行时路径选择：

| 决策点 | 选择 | 原因 |
|--------|------|------|
| IterateAll | while(Iterate) → IterateImplMMode | outputOrder=M_MODE |
| IterateImplMMode | IterateMFirstMMode → return false (1次) | iterateMFirstFlag=true |
| IterateK | ReduceKPreload | kPreLoadFlag=true, 非kl0FullLoad, 非isMPreLoad |
| LoadL0Module | ReduceKOpenL0AL0BPingPong | l0PingPong=ALL_OPEN |
| CopyOut | GetTensorC (一次性拷出) | MN全载 |

**核心结论：scalar 瓶颈 100% 集中在 `ReduceKPreload` 的内层 K 循环。**

---

## 二、Kernel 循环结构示意

### 2.1 完整循环嵌套

```
IterateAll (conv_common_func.h:320)
│
├── while (Iterate::call())           // 外层：501仅跑1次
│   │
│   ├── IterateImplMMode()            // conv_iterate_impl.h:1021
│   │   └── IterateMFirstMMode()      // conv_iterate_m_mode_impl.h:182
│   │       ├── IterateL0MFirstMMode() // mL0Iter: 1次 (M全载)
│   │       ├── mAL1Iter++ → check    // 空转 (ddr2l1LoopM=1)
│   │       ├── batchIter++ → check   // 空转 (ddr2l1LoopBatch=1)
│   │       └── return false          // 全部外层维度完成
│   │
│   ├── IterateK()                    // conv_iterate_impl.h:889
│   │   ├── SetMNBeforeIterateK()     // 设置M/N维度参数
│   │   ├── SetFirstBeforeIterateK()  // 设置首次标志
│   │   ├── ReduceKPreload()   ← ← ←  scalar 瓶颈所在
│   │   │   ├── [初始] LoadAL1(kBlock0) + LoadBL1(kBlock0)
│   │   │   ├── [kIter=0] FmapIter + WeightIter + LoadL0Module
│   │   │   │
│   │   │   └── while kIter < maxKInterLoop:   ← 热循环
│   │   │       ├── ReduceKPreloadFmapIter()    ← 每iteration调用
│   │   │       ├── ReduceKPreloadWeightIter()  ← 每iteration调用
│   │   │       ├── posK = (kIter % multiKAL1) * currentKL0
│   │   │       ├── KStartPosition = (kIter % multiKBL1) * kStep
│   │   │       ├── LoadL0Module() → ReduceKOpenL0AL0BPingPong()
│   │   │       └── kIter++
│   │   │
│   │   ├── FreeL1Tensor()
│   │   └── cl0PingPongFlag++
│   │
│   └── GetTensorC()                  // 拷出到 GM
```

### 2.2 循环轴变量

| 变量 | 范围 | 501 典型值 | 说明 |
|------|------|-----------|------|
| batchIter | [0, ddr2l1LoopBatch) | 1 | 单batch |
| mAL1Iter | [0, ddr2l1LoopM) | 1 | M在L1全载 |
| mL0Iter | [0, l12l0LoopM) | 1 | M在L0全载 |
| nBL1Iter | [0, ddr2l1LoopN) | 1 | N在L1全载 |
| nL0Iter | [0, l12l0LoopN) | 1 | N在L0全载 |
| **kIter** | **[0, ddr2l0LoopK)** | **>10** | **唯一真正循环的轴** |

### 2.3 ReduceKPreload 乒乓预加载时序

```
kIter:  0   1   2   ...  8   9   10  ...  17  18  ...
           │                   │               │
AL1:   ┌──Buf0────────────┐┌──Buf1─────────┐┌──Buf0──────
       │ K块0 预加载K块1   ││ K块2           ││ ...
       └──────────────────┘└────────────────┘└───────────
       
BL1:   ┌──Buf0────────────┐┌──Buf1─────────┐┌──Buf0──────
       │ K块0 预加载K块1   ││ K块2           ││ ...
       └──────────────────┘└────────────────┘└───────────

MMAD:  ████████████████████████████████████████████████  (持续计算，无搬运空窗)

预加载语义：
  kIter=0:  加载K块1到AL1/BL1乒乓Buf空闲槽，DeQue K块0 → MMAD用K块0
  kIter=9:  Free K块0，加载K块2到乒乓Buf，DeQue K块1 → MMAD用K块1
  kIter=18: Free K块1，加载K块3到乒乓Buf，DeQue K块2 → MMAD用K块2
```

关键观察：
- **预加载在段首触发**（kIter=0,9,18...），加载"下一个"K块
- **段内 kIter 无 L1 交互**（kIter=1..8,10..17），仅做 L0 加载 + MMAD
- 但当前代码每 iteration 都调用 FmapIter/WeightIter 检查是否需要切换

---

## 三、Scalar Bound 存在的原因

### 3.1 Scalar Bound 定义

501 场景中，M/N 全载到 L1/L0，计算密度（MAC/byte）由 Cube 单元决定。但由于 K 方向切分导致内层 K 循环迭代次数多（ddr2l0LoopK 典型值 10-50），**scalar processor（标量处理器）上的循环控制开销成为瓶颈**。

具体表现为：
- Cube 单元的 MMAD 指令吞吐受限于 scalar 侧的循环推进速度
- Scalar 侧的取模、条件判断、函数调用、指针解引用等操作占用了 MMAD 发射间隔
- 当 K 迭代次数大时，累积的 scalar 开销显著

### 3.2 内层 K 循环 Scalar 操作全景

以 `ReduceKPreload` 主循环（`conv_iterate_impl.h:441-448`）每 iteration 为单位，拆解所有 scalar 操作：

#### 3.2.1 ReduceKPreloadFmapIter (每 iteration 调用)

源码位置：`conv_iterate_impl.h:267-296`

```
操作分解（501场景，kAL1fullload=false, loadAL1Flag=false）：

1. 条件: if (loadAL1Flag || !kAL1fullload)        → 恒true，1次分支
   ├── 取模: kIter % multiKAL1                      → 20-40 cycles
   ├── 比较: == 0                                    → 1 cycle
   ├── 比较: kIter < self->ctx.lastLoopKAL1StartPos  → 2次解引用 + 比较 (5-8 cycles)
   │   ├── 条件: kIter != 0                          → 1 cycle
   │   │   └── FreeTensor (仅在kIter%multiKAL1==0时) → 仅在边界
   │   └── UpdateItersByFmap()                       → 仅在边界
   │       ├── kAL1Iter = kIter/multiKAL1 + 1        → 除法 20-40 cycles (仅在边界)
   │       ├── 比较 kAL1Iter <= maxKAL1Iter           → 1 cycle
   │       └── LoadAL1BaseModule()                   → 仅在边界，含 AllocTensor+LoadAL1+EnQue
   ├── 条件: (ddr2l0LoopK % multiKAL1 == 0 && ...)   → 2次条件组合 (3-5 cycles)
   │   └── FreeTensor (仅在最后一块)                  → 仅在边界
   └── 取模: kIter % multiKAL1                        → 20-40 cycles (第二次!)
       ├── 比较: == 0                                 → 1 cycle
       └── DeQue (仅在kIter%multiKAL1==0时)           → 仅在边界

每iteration开销（非边界）: ~50-95 cycles (1次取模 + 条件组合)
每iteration开销（边界）:   ~200-400 cycles (2次取模 + 除法 + FreeTensor + LoadAL1 + EnQue + DeQue)
```

#### 3.2.2 ReduceKPreloadWeightIter (每 iteration 调用)

源码位置：`conv_iterate_impl.h:324-353`

与 FmapIter 结构对称，同样包含：
- 1次 `kIter % multiKBL1` (20-40 cycles)
- 1次 `kIter % multiKBL1` 第二次 (20-40 cycles)
- 条件组合检查 lastLoopKBL1StartPos (3-5 cycles)

每iteration开销（非边界）: ~50-95 cycles

#### 3.2.3 主循环体 (每 iteration)

```cpp
posK = (kIter % multiKAL1) * currentKL0;        // 取模 20-40 cycles + 乘法 3-5 cycles
KStartPosition = (kIter % multiKBL1) * kStep;    // 取模 20-40 cycles + 乘法 3-5 cycles
LoadL0Module<Intf>(self, kIter, ...);            // 函数调用 + 内部pingpong逻辑
kIter++;                                          // 1 cycle
```

LoadL0Module 内部（501走 `ReduceKOpenL0AL0BPingPong`）：

```
1. al0PingPongFlag = kIter & 1                                     → 1 cycle
2. al0偏移 = al0PingPongFlag * L0A_HALF_SIZE / sizeOfFmap         → 乘+除 10-15 cycles
3. bl0偏移 = al0PingPongFlag * L0B_HALF_SIZE / sizeOfWeight       → 乘+除 10-15 cycles
4. WaitFlag(eventID)                                                → 硬件同步 (必须)
5. LoadAL0(currentKL0, posK, kIter, al0)                           → 硬件DMA (必须)
6. LoadBL0(KStartPosition, kStep, bl0)                             → 硬件DMA (必须)
7. SetFlag + WaitFlag + Mad + SetFlag                               → 硬件同步+计算 (必须)
```

#### 3.2.4 总 Scalar 开销汇总 (per iteration)

| 操作类型 | 次数/iter | 单次开销 | 合计 |
|---------|-----------|---------|------|
| 取模 (kIter % multiK) | **6次** | 20-40 | **120-240** |
| 乘除 (posK/KStartPos/al0偏移) | **5次** | 3-15 | **15-75** |
| 条件分支 (恒true + lastLoop检查) | **4次** | 1-5 | **4-20** |
| 函数调用 (FmapIter+WeightIter+LoadL0Module) | **3次** | 5-10 | **15-30** |
| 指针链解引用 (self->ctx.xxx) | **8次** | 3-5 | **24-40** |
| **合计 (非边界iteration)** | | | **~178-405 cycles** |
| **合计 (边界iteration)** | | | **~300-600 cycles** |

假设典型场景 ddr2l0LoopK=16, multiKAL1=9, multiKBL1=9：
- 非边界 iteration：14次 × ~290 cycles = 4060 cycles
- 边界 iteration：2次 × ~450 cycles = 900 cycles
- **内层 K 循环总 scalar 开销：~4960 cycles**
- 其中**取模占 ~1920-3840 cycles (39-77%)**

对比 Cube MMAD 延迟（~数十到数百 cycles），scalar 侧的 ~300 cycles/iter 是显著的瓶颈。

### 3.3 与 ReduceK（非乒乓）的对比

ReduceK 函数（`conv_iterate_impl.h:636-774`）已采用 **segment 化设计**：

```cpp
uint64_t loadAkIter = multiKAL1;
uint64_t loadBkIter = multiKBL1;
while (kIter < maxKInterLoop) {
    if (kIter == loadAkIter) { /* Free/Load/DeQue AL1 */ loadAkIter += multiKAL1; }
    if (kIter == loadBkIter) { /* Free/Load/DeQue BL1 */ loadBkIter += multiKBL1; }
    uint64_t segmentEnd = min(loadAkIter, loadBkIter, maxKInterLoop);
    while (kIter < segmentEnd) {
        LoadL0Module(...);           // segment内无取模、无条件、无函数调用
        posK += currentKL0;          // 增量加法 1 cycle
        KStartPosition += kStep;     // 增量加法 1 cycle
        kIter++;
    }
}
```

ReduceK segment 内每 iteration 的 scalar 开销：**~5-10 cycles**（仅增量加法 + LoadL0Module 调用）。

ReduceKPreload 同样的 segment 内却是：**~290 cycles/iter**（58x 差距）。

**根本原因：ReduceKPreload 没有做 segment 化，每 iteration 都重复执行取模检查和条件分支。**

---

## 四、Scalar 优化详细手段和方案

### 4.1 优化总览

| 优先级 | 优化项 | 预估收益 (cycles/tile) | 难度 | 修改文件 |
|--------|--------|----------------------|------|---------|
| **P0** | K循环segment化 (核心) | **~3500-5000** | 高 | 1-2 |
| **P1** | 编译期消除恒真条件 | **~150-300** | 低 | 3 |
| **P1** | L0乒乓偏移constexpr预计算 | **~500-900** | 低 | 1 |
| **P2** | 外层迭代器编译期短路 | **~50-100** | 低 | 1 |
| **P2** | 增量posK/KStartPos替代取模 | 含于P0 | 低 | 1 |
| **P2** | mmadParams循环不变量预计算 | **~50-100** | 低 | 1 |
| **P3** | tiling数据指针缓存 | 含于P0 | 低 | 1 |
| **P3** | 消除kIter!=0冗余判断 | 含于P0 | 低 | 1 |
| **P3** | SetMNBeforeIterateK预计算 | **~30-50** | 低 | 1 |

**总预估收益：~4280-6050 cycles/tile（内层K循环scalar开销降低85-95%）**

---

### 4.2 P0: K循环Segment化（核心优化）

#### 4.2.1 设计思路

将 ReduceK 已验证的 segment 化设计移植到 ReduceKPreload，核心挑战是正确处理预加载语义：

- **ReduceK**：在段首加载当前段数据 → 简单
- **ReduceKPreload**：在段首加载**下一段**数据 → 需要调整 segment 边界逻辑

#### 4.2.2 预加载语义的形式化描述

设 segment 边界为 `S_i = i × multiKAL1`（i=0,1,2,...），则：

- **段 i**：kIter ∈ [S_i, S_{i+1})，MMAD 使用 AL1 缓冲区的数据块 i
- 数据块 i 在 **段 i-1 的开始**（kIter=S_{i-1}）被预加载到乒乓缓冲区
- 数据块 i 在 **段 i+1 的开始**（kIter=S_{i+1}）被释放
- 数据块 i 的 DeQue 发生在段 i 的开始（kIter=S_i）

转换为 segment 化代码的关键：
1. 段首（kIter = S_i）：Free 旧块、触发预加载下一块、DeQue 当前块
2. 段内（S_i < kIter < S_{i+1}）：无 L1 交互，仅 L0 搬运 + MMAD
3. 末段特殊处理：最后一块仅 Free，不预加载

#### 4.2.3 实现代码

修改文件：`conv/common/op_kernel/arch35/conv_iterate_impl.h`，`ReduceKPreload` 函数（行 379-467）。

```cpp
template <class Intf, uint32_t ImplType>
__aicore__ void Iterate<Intf, ImplType>::ReduceKPreload(Intf *self, MmadParams &mmadParams)
{
    // ===== 初始化（同现有代码） =====
    bool updateIterByFmapTag = self->ctx.convTilingData->kAL1 > self->ctx.convTilingData->kBL1;
    if (self->ctx.kAL1fullload && !self->ctx.kBL1fullload) {
        updateIterByFmapTag = false;
    } else if (!self->ctx.kAL1fullload && self->ctx.kBL1fullload) {
        updateIterByFmapTag = true;
    }

    if (self->ctx.loadAL1Flag || !self->ctx.kAL1fullload) {
        self->ctx.kAL1Iter = 0;
        LoadAL1BaseModule<Intf>(self);
    }
    if (self->ctx.loadBL1Flag || !self->ctx.kBL1fullload) {
        self->ctx.kBL1Iter = 0;
        LoadBL1BaseModule<Intf>(self);
    }

    TempIters tempIters;

    const uint64_t currentKL0 = self->ctx.convTilingData->kL0;
    uint64_t posK = 0;
    uint64_t KStartPosition = 0;
    const uint64_t kStep = self->ctx.convTilingData->kStep;
    const uint64_t multiKAL1 = self->ctx.multiKAL1;
    const uint64_t multiKBL1 = self->ctx.multiKBL1;

    uint64_t kIter = 0;
    const uint64_t ddr2l0LoopK = self->ctx.ddr2l0LoopK;
    const uint64_t maxKInterLoop = ddr2l0LoopK - 1;

    SetInitialMmadParams(self, mmadParams, currentKL0);
    if constexpr (!Intf::isInnerBatchFlag && !Intf::isDeQuantFlag) {
        mmadParams.unitFlag = UNIT_FLAG_ENABLE_ONLY;
    }

    // ===== 预计算循环不变量（一次性） =====
    const bool ddr2l0LoopKExactDivideMultiKAL1 = (ddr2l0LoopK % multiKAL1 == 0);
    const bool ddr2l0LoopKExactDivideMultiKBL1 = (ddr2l0LoopK % multiKBL1 == 0);

    // 缓存 lastLoop 指针链为局部变量
    const uint64_t lastLoopKAL1StartPos = self->ctx.lastLoopKAL1StartPos;
    const uint64_t lastLoopKAL1StartPosTail = self->ctx.lastLoopKAL1StartPosTail;
    const uint64_t lastLoopKBL1StartPos = self->ctx.lastLoopKBL1StartPos;
    const uint64_t lastLoopKBL1StartPosTail = self->ctx.lastLoopKBL1StartPosTail;

    // ===== 第一iteration（kIter=0）：预加载K块1，开始使用K块0 =====
    // FmapIter at kIter=0: kIter%multiKAL1==0, kIter==0 → 不Free，预加载K块1，DeQue K块0
    ReduceKPreloadFmapIter(self, tempIters, updateIterByFmapTag,
                           ddr2l0LoopKExactDivideMultiKAL1, kIter, multiKAL1);
    ReduceKPreloadWeightIter(self, tempIters, updateIterByFmapTag,
                             ddr2l0LoopKExactDivideMultiKBL1, kIter, multiKBL1);
    LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition, kStep, mmadParams);
    kIter++;
    mmadParams.cmatrixInitVal = false;
    mmadParams.cmatrixSource  = false;

    // ===== Segment化主循环 =====
    // 下一个AL1重载点：kIter==multiKAL1时需要Free旧块+预加载新块+DeQue
    uint64_t nextAL1Reload = multiKAL1;
    uint64_t nextBL1Reload = multiKBL1;

    // 最后一段AL1加载起点（用于判断是否仅Free不预加载）
    // ddr2l0LoopK % multiKAL1 == 0 时使用 lastLoopKAL1StartPos
    // ddr2l0LoopK % multiKAL1 != 0 时使用 lastLoopKAL1StartPosTail

    while (kIter < maxKInterLoop) {
        // ---- 处理 AL1 段边界 ----
        bool atAL1Reload = (kIter == nextAL1Reload);
        bool atAL1Last = ddr2l0LoopKExactDivideMultiKAL1 ?
            (kIter == lastLoopKAL1StartPos) : (kIter == lastLoopKAL1StartPosTail);

        if (atAL1Reload || atAL1Last) {
            self->ctx.queueAL1.FreeTensor(self->ctx.al1);
            if (!atAL1Last) {
                // 非最后一段：预加载下一段
                if (!UpdateItersByFmap(self, tempIters, updateIterByFmapTag,
                                       kIter, multiKAL1)) {
                    LoadAL1BaseModule<Intf>(self, tempIters);
                }
            }
            self->ctx.al1 = self->ctx.queueAL1.template DeQue<typename Intf::FmapT>();
            self->ctx.loadAL0Flag = true;
            if (atAL1Reload) { nextAL1Reload += multiKAL1; posK = 0; }
        }

        // ---- 处理 BL1 段边界 ----
        bool atBL1Reload = (kIter == nextBL1Reload);
        bool atBL1Last = ddr2l0LoopKExactDivideMultiKBL1 ?
            (kIter == lastLoopKBL1StartPos) : (kIter == lastLoopKBL1StartPosTail);

        if (atBL1Reload || atBL1Last) {
            self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
            if (!atBL1Last) {
                if (!UpdateItersByWeight(self, tempIters, updateIterByFmapTag,
                                         kIter, multiKBL1)) {
                    LoadBL1BaseModule<Intf>(self, tempIters);
                }
            }
            self->ctx.bl1 = self->ctx.queueBL1.template DeQue<typename Intf::WeightT>();
            self->ctx.loadBL0Flag = true;
            if (atBL1Reload) { nextBL1Reload += multiKBL1; KStartPosition = 0; }
        }

        // ---- 计算当前 segment 终点 ----
        uint64_t segmentEnd = nextAL1Reload < nextBL1Reload ?
            (nextAL1Reload < maxKInterLoop ? nextAL1Reload : maxKInterLoop) :
            (nextBL1Reload < maxKInterLoop ? nextBL1Reload : maxKInterLoop);

        // ---- Segment内连续执行：零取模、零条件、零函数调用 ----
        while (kIter < segmentEnd) {
            LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition,
                               kStep, mmadParams);
            posK += currentKL0;       // 增量，替代 kIter%multiKAL1*currentKL0
            KStartPosition += kStep;  // 增量，替代 kIter%multiKBL1*kStep
            kIter++;
        }
    }

    // ===== 最后一iteration的Tail处理 =====
    posK = (kIter % multiKAL1) * currentKL0;
    uint64_t tailKL0;
    if constexpr (Intf::c04Flag) {
        tailKL0 = self->ctx.loadAL0Ins.GetC04KStepTail();
    } else if constexpr (Intf::k0 == Intf::k0FmapTail) {
        tailKL0 = self->ctx.kL0Tail;
    } else {
        tailKL0 = self->ctx.kAL0Tail;
    }

    SetFinalMmadParams(self, mmadParams, tailKL0);

    KStartPosition = (kIter % multiKBL1) * kStep;
    uint64_t tailKStep = self->ctx.kL0Tail / Intf::k0;

    // 最后一块可能也需要处理L1边界
    bool atAL1ReloadTail = (kIter == nextAL1Reload);
    bool atAL1LastTail = ddr2l0LoopKExactDivideMultiKAL1 ?
        (kIter == lastLoopKAL1StartPos) : (kIter == lastLoopKAL1StartPosTail);
    if (atAL1ReloadTail || atAL1LastTail) {
        self->ctx.queueAL1.FreeTensor(self->ctx.al1);
        if (!atAL1LastTail) {
            if (!UpdateItersByFmap(self, tempIters, updateIterByFmapTag,
                                   kIter, multiKAL1)) {
                LoadAL1BaseModule<Intf>(self, tempIters);
            }
        }
        self->ctx.al1 = self->ctx.queueAL1.template DeQue<typename Intf::FmapT>();
        self->ctx.loadAL0Flag = true;
    }

    bool atBL1ReloadTail = (kIter == nextBL1Reload);
    bool atBL1LastTail = ddr2l0LoopKExactDivideMultiKBL1 ?
        (kIter == lastLoopKBL1StartPos) : (kIter == lastLoopKBL1StartPosTail);
    if (atBL1ReloadTail || atBL1LastTail) {
        self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
        if (!atBL1LastTail) {
            if (!UpdateItersByWeight(self, tempIters, updateIterByFmapTag,
                                     kIter, multiKBL1)) {
                LoadBL1BaseModule<Intf>(self, tempIters);
            }
        }
        self->ctx.bl1 = self->ctx.queueBL1.template DeQue<typename Intf::WeightT>();
        self->ctx.loadBL0Flag = true;
    }

    LoadL0Module<Intf>(self, kIter, tailKL0, posK, KStartPosition, tailKStep, mmadParams);
}
```

#### 4.2.4 核心收益分析

Segment 内的 while 循环 **完全消除** 了以下操作：

| 消除的操作 | 原开销/iter | Segment内开销/iter |
|-----------|------------|-------------------|
| `kIter % multiKAL1` (3次) | 60-120 cycles | **0** |
| `kIter % multiKBL1` (3次) | 60-120 cycles | **0** |
| `kIter < lastLoopKAL1StartPos` | 5-8 cycles | **0** |
| `kIter < lastLoopKBL1StartPos` | 5-8 cycles | **0** |
| `ddr2l0LoopK % multiKAL1` 条件 | 3-5 cycles | **0** |
| `ddr2l0LoopK % multiKBL1` 条件 | 3-5 cycles | **0** |
| FmapIter 函数调用 | 5-10 cycles | **0** |
| WeightIter 函数调用 | 5-10 cycles | **0** |
| `posK = (kIter % multiKAL1) * currentKL0` | 20-45 cycles | 增量posK+=currentKL0: **≤3 cycles** |
| `KStartPosition = (kIter % multiKBL1) * kStep` | 20-45 cycles | 增量KStartPosition+=kStep: **≤3 cycles** |
| 指针链解引用 (self->ctx.xxx) | 24-40 cycles | **0** (用局部变量) |

Segment 内每iteration从 **~290 cycles → ~10-15 cycles**（仅增量加法+LoadL0Module）。

假设 ddr2l0LoopK=16, multiKAL1=9, multiKBL1=9:
- 14个非边界 iteration × (290-10) = **~3920 cycles 节省**
- 加上边界iteration也会受益于局部变量缓存
- **总节省：~3500-5000 cycles/tile**

#### 4.2.5 正确性验证关键点

1. **预加载时序不变**：段首仍然触发 `FreeTensor + LoadAL1BaseModule + DeQue`，加载"下一段"数据
2. **最后一段处理**：通过 `atAL1Last`/`atBL1Last` 判断是否仅 Free 不 Load
3. **multiKAL1 ≠ multiKBL1 场景**：取 min segment 边界，正确处理不对齐情况
4. **Tail K 块**：最后一块 kL0 可能不同，在 segment 循环外单独处理
5. **UpdateItersByFmap 返回值**：原有逻辑中该函数可能在最后一段返回 false（不加载），segment 化保留此行为

---

### 4.3 P1-1: 编译期消除恒真运行时条件

#### 4.3.1 问题

以下代码路径在 tilingKey=501 的编译期已确定为恒真/恒假，但代码中使用运行时变量：

```cpp
// ReduceKPreloadFmapIter 入口 (conv_iterate_impl.h:272)
if (self->ctx.loadAL1Flag || !self->ctx.kAL1fullload) {  // 501: loadAL1Flag初始=true, 之后恒false; kAL1fullload恒false

// FreeL1Tensor (conv_iterate_base_impl.h:523-532)
if (!self->ctx.kAL1fullload) { ... }  // 501: 恒true
if (!self->ctx.kBL1fullload) { ... }  // 501: 恒true
```

#### 4.3.2 方案

在 `Conv2DV1Param` 中添加编译期常量：

修改 `conv2d_v2/op_kernel/arch35/conv2d_v2.h`:

```cpp
template<...>
struct Conv2DV1Param : public Conv2dParam {
    // ... 现有字段 ...
    
    // 编译期K方向全载标志 (仅用于if constexpr分支消除)
    constexpr static bool kAL1fullloadCompileTime =
        (fmapTiling == CONV_FMAP_TILING_FULLLOAD_AL1) ||                     // 0: FULLLOAD
        (fmapTiling == CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0 &&           // 1: ONLY_M
         groupType != static_cast<int8_t>(ConvGroupType::NORMAL_CONV));      // 非普通卷积时kAL1全载
    constexpr static bool kBL1fullloadCompileTime =
        (weightTiling == CONV_WEIGHT_TILING_FULLLOAD_BL1) ||                 // 0: FULLLOAD
        (weightTiling == CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0 &&       // 1: ONLY_N
         groupType != static_cast<int8_t>(ConvGroupType::NORMAL_CONV));      // 非普通卷积时kBL1全载
};
```

这些标志需要通过模板参数暴露到 `Conv2dIntf`：

修改 `conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h`:

```cpp
constexpr static bool kAL1fullloadAtCompileTime = ConvParam::kAL1fullloadCompileTime;
constexpr static bool kBL1fullloadAtCompileTime = ConvParam::kBL1fullloadCompileTime;
```

#### 4.3.3 使用

在 `ReduceKPreloadFmapIter` 中：

```cpp
if constexpr (!Intf::kAL1fullloadAtCompileTime) {
    // 501: 无条件进入此分支，无需运行时判断
    if (kIter % multiKAL1 == 0 && kIter < lastLoopKAL1StartPos) { ... }
    ...
} else if (self->ctx.loadAL1Flag) {
    // 仅在kAL1可能fullload的场景下保留运行时逻辑
    ...
}
```

同理修改 `ReduceKPreloadWeightIter` 和 `FreeL1Tensor`。

#### 4.3.4 收益

- 每 K iteration 省 **2-3 次运行时条件分支** (~10-15 cycles)
- 消除分支预测失败风险（惩罚 ~20-40 cycles/miss）
- **~150-300 cycles/tile**
- 零运行时开销，不影响其他 tilingKey

---

### 4.4 P1-2: L0 乒乓偏移 constexpr 预计算

#### 4.4.1 问题

`ReduceKOpenL0AL0BPingPong` (`conv_iterate_base_impl.h:412-445`) 每 iteration：

```cpp
const LocalTensor<FmapT> &al0 = wholeAl0Tensor[(al0PingPongFlag) * L0A_HALF_SIZE / Intf::sizeOfFmap];
LocalTensor<WeightT> bl0 = wholeBl0Tensor[(al0PingPongFlag) * L0B_HALF_SIZE / Intf::sizeOfWeight];
```

`L0A_HALF_SIZE`、`Intf::sizeOfFmap`、`L0B_HALF_SIZE`、`Intf::sizeOfWeight` 都是编译期常量，但每 iteration 做乘法+除法。

#### 4.4.2 方案

```cpp
// 编译期常量数组，编译器优化为立即数
constexpr uint32_t l0aOffsets[2] = {0, L0A_HALF_SIZE / Intf::sizeOfFmap};
constexpr uint32_t l0bOffsets[2] = {0, L0B_HALF_SIZE / Intf::sizeOfWeight};

// 循环内（al0PingPongFlag 由 kIter & 1 得到）
const uint16_t ppFlag = kIter & 1;
const LocalTensor<FmapT> &al0 = wholeAl0Tensor[l0aOffsets[ppFlag]];
LocalTensor<WeightT> bl0 = wholeBl0Tensor[l0bOffsets[ppFlag]];
```

注意：`L0A_HALF_SIZE` 和 `L0B_HALF_SIZE` 在 AscendC 中是 `L0A_SIZE / 2` 和 `L0B_SIZE / 2`，均为编译期常量。`sizeof(FmapT)` 和 `sizeof(WeightT)` 也是编译期常量。

对于 bf16：`L0A_HALF_SIZE / sizeof(bf16_t)` = 32KB / 2 = 16384 → constexpr 值。

#### 4.4.3 收益

- 每 iteration 省 2次乘法 + 2次除法 → 2次数组查表 (~3 cycles)
- **~500-900 cycles/tile**（取决于 ddr2l0LoopK）
- 修改仅影响 `ReduceKOpenL0AL0BPingPong` 一个函数

同样可应用到 `ReduceKOpenL0APingPong` 和 `ReduceKOpenL0BPingPong`。

---

### 4.5 P2-1: 外层迭代器编译期短路

#### 4.5.1 问题

`IterateMFirstMMode` (`conv_iterate_m_mode_impl.h:182-259`) 在 501 场景中：
- mL0Iter → 1次（空转）
- mAL1Iter → 1次（空转+冗余CalcMDirectionVar）
- batchIter → 1次（空转）

虽然仅跑1次，但包含不必要的迭代器递增、检查、重置和计算。

#### 4.5.2 方案

在 `IterateMFirstMMode` 中添加编译期快速路径：

```cpp
template <class Intf>
__aicore__ inline bool IterateMFirstMMode(Intf *self)
{
    // 501快速路径: MN全载 + M优先 + M模式 → 所有外层维度仅1次
    if constexpr (!Intf::hasML0IterFlag && !Intf::hasNL0IterFlag &&
                  !Intf::hasNL1IterFlag &&
                  Intf::outputOrder == static_cast<int8_t>(ConvOutputOrder::M_MODE) &&
                  Intf::iterateMFirstFlag) {
        // MN全载场景：外层直接返回false，跳过所有迭代器操作
        if ASCEND_IS_AIC_CONV {
            if constexpr (!Intf::isMPreLoad && !Intf::groupOptPreloadFlag) {
                if (self->ctx.kAL1fullload) {
                    self->ctx.queueAL1.FreeTensor(self->ctx.al1);
                }
            }
            if constexpr (!Intf::groupOptPreloadFlag && !Intf::isMPreLoad) {
                if (self->ctx.kBL1fullload) {
                    self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
                }
            }
        }
        return false;
    }
    
    // 原有逻辑（非MN全载场景）
    if (IterateL0MFirstMMode<Intf>(self)) {
        return true;
    }
    // ...
}
```

#### 4.5.3 收益

- 省 ~30-50 cycles （一次性）
- 提升代码可读性

---

### 4.6 P2-2: mmadParams 循环不变量预计算

#### 4.6.1 问题

501 场景中 mmadParams 的 m 和 n 在每次 tile 中是常量（MN 全载），仅 k 在首/末 iteration 有变化，unitFlag 在末 iteration 设为 FLIP。但每 iteration 都重新赋值。

#### 4.6.2 方案

在 segment 化之后的 segment 内循环中，mmadParams 除 k/unitFlag 外的字段不变。segment 化已自然解决了此问题——segment 内不做额外赋值。在 segment 边界的处理中：

```cpp
// 预计算 body params（segment内不变部分）
MmadParams mmadBody = mmadParams; // m, n, cmatrixInitVal, cmatrixSource, unitFlag 固定

// segment内直接使用
while (kIter < segmentEnd) {
    LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition, kStep, mmadBody);
    posK += currentKL0;
    KStartPosition += kStep;
    kIter++;
}
```

#### 4.6.3 收益

- 每 segment 省若干寄存器赋值 (~5-10 cycles/iter)
- Segment 化后自动实现

---

### 4.7 P2-3: 增量 posK/KStartPos 替代取模

在 segment 化方案中已自然实现。segment 内使用 `posK += currentKL0` 和 `KStartPosition += kStep`，仅在 segment 边界重置为 0。

原来：`posK = (kIter % multiKAL1) * currentKL0` → 取模 + 乘法
优化后：`posK += currentKL0` → 1次加法

**收益含于 P0。**

---

### 4.8 P3: 低优先级清理

#### 4.8.1 P3-1: 消除 kIter!=0 判断

segment 化后自然消除——在段首（kIter=S_i, i>0）才执行 FreeTensor，此时 kIter 恒>0，无需判断。

#### 4.8.2 P3-2: tiling 数据指针缓存

在 segment 化方案的局部变量缓存中已解决：
```cpp
const uint64_t lastLoopKAL1StartPos = self->ctx.lastLoopKAL1StartPos;
// ... etc.
```

#### 4.8.3 P3-3: SetMNBeforeIterateK 预计算

501 场景 MN 全载时，CalcCurrentML0MMode 和 CalcCurrentNL0 的计算结果恒定（isML0Tail=true, isNL0Tail=true）。

可在 Init 阶段缓存：
```cpp
self->ctx.currentML0Align = AlignB(self->ctx.mAL0Tail, BLOCK_L0_M);
self->ctx.currentNL0Align = AlignB(self->ctx.nL0Tail, BLOCK_L0_N);
```

SetMNBeforeIterateK 中直接使用缓存值，省 ~30 cycles（仅1次/tile）。

---

## 五、推荐实施路径

### 第一阶段（最高收益，核心改动）

**实施 P0: K循环 segment 化**

- 修改文件：`conv/common/op_kernel/arch35/conv_iterate_impl.h`
- 修改范围：`ReduceKPreload` 函数（~90行重写）
- 验证：使用 9 个 case 跑 tiling UT，确保 tilingKey 仍为 501
- 注意：修改在 `conv/common/` 下，影响所有 conv 算子；需确认不破坏其他算子的 other tilingKey 场景

**实施 P0 时自动获得 P2-2, P2-3, P3-1, P3-2 的收益。**

### 第二阶段（独立补充，高收益）

1. **P1-1: 编译期消除恒真条件**
   - `conv2d_v2/op_kernel/arch35/conv2d_v2.h`：Conv2DV1Param 添加 constexpr flag
   - `conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h`：暴露 flag
   - `conv/common/op_kernel/arch35/conv_iterate_impl.h`：FmapIter/WeightIter 改为 `if constexpr`
   - `conv/common/op_kernel/arch35/conv_iterate_base_impl.h`：FreeL1Tensor 改为 `if constexpr`

2. **P1-2: L0乒乓偏移预计算**
   - `conv/common/op_kernel/arch35/conv_iterate_base_impl.h`：ReduceKOpenL0AL0BPingPong

### 第三阶段（代码清洁，低收益）

- P2-1: 外层迭代器短路
- P3-3: SetMNBeforeIterateK 预计算

---

## 六、9 个 Case 的优化收益预估

| case | 特征 | 预估 ddr2l0LoopK | P0收益 (cycles) | P1收益 (cycles) | 总收益 |
|------|------|-----------------|----------------|----------------|--------|
| 1 | stride=2, 大空间, Ci=256 | ~12-20 | ~3500-5000 | ~700-1200 | ~4200-6200 |
| 2 | stride=2, Ci=512 | ~15-25 | ~4000-5500 | ~800-1300 | ~4800-6800 |
| 3 | Ci=640, 32x32 | ~15-30 | ~4000-6000 | ~800-1500 | ~4800-7500 |
| 4 | Ci=1280, 16x16 | ~20-40 | ~5000-7000 | ~1000-1800 | ~6000-8800 |
| 5 | Ci=2560, 16x16 (最大K) | ~30-60 | ~6000-9000 | ~1200-2500 | ~7200-11500 |
| 6 | Ci=1280, 32x32 | ~20-30 | ~5000-6500 | ~1000-1500 | ~6000-8000 |
| 7 | Ci=640, 64x64 | ~15-25 | ~4000-5500 | ~800-1300 | ~4800-6800 |
| 8 | Ci=960(tail=320), 64x64 | ~20-35 | ~5000-7000 | ~1000-1700 | ~6000-8700 |
| 9 | Ci=640(tail=320), 64x64 | ~15-25 | ~4000-5500 | ~800-1300 | ~4800-6800 |

> 注：精确 ddr2l0LoopK 需要通过 tiling UT 获取。以上为基于 tiling 算法的定性估算。

---

## 七、风险评估

### 7.1 Segment 化正确性

最高风险项。需要仔细验证：
1. **预加载时序**：段首的 FreeTensor → LoadAL1BaseModule → DeQue 顺序必须与原逻辑一致
2. **最后一段**：`lastLoopKAL1StartPos`/`lastLoopKAL1StartPosTail` 的判断逻辑不变
3. **multiKAL1 ≠ multiKBL1**：取 min 边界时，需确保不对齐场景下 segment 划分正确
4. **Tail kL0**：最后一块的 kL0 值可能不同，在循环外单独处理

### 7.2 共享代码影响范围

修改在 `conv/common/op_kernel/arch35/conv_iterate_impl.h`，影响所有使用 ReduceKPreload 的 conv 算子（conv2d_v2, conv3d_v2, convolution_forward 等）。

缓解措施：
- Segment 化优化对任何 ddr2l0LoopK > 1 的场景都有正向收益
- 通过 `if constexpr` 确保不同 tilingKey 的编译路径独立
- 建议先在 conv2d_v2 上充分验证，再推广到其他算子

### 7.3 编译期 Flag 影响

`kAL1fullloadCompileTime`/`kBL1fullloadCompileTime` 的值需要与运行时变量 `kAL1fullload`/`kBL1fullload` 保持一致。这要求对 tiling 算法有完整理解，确保所有路径下编译期 flag 与运行时行为一致。

---

## 八、附录：关键代码文件索引

| 文件 | 作用 | 修改 |
|------|------|------|
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreload, ReduceKPreloadFmapIter, ReduceKPreloadWeightIter | **P0**: ReduceKPreload 重写; **P1-1**: if constexpr |
| `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | ReduceKOpenL0AL0BPingPong, FreeL1Tensor | **P1-2**: constexpr偏移; **P1-1**: FreeL1Tensor if constexpr |
| `conv/common/op_kernel/arch35/conv_iterate_m_mode_impl.h` | IterateMFirstMMode | **P2-1**: 编译期短路 |
| `conv2d_v2/op_kernel/arch35/conv2d_v2.h` | Conv2DV1Param | **P1-1**: constexpr flag |
| `conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h` | Conv2dIntf flag暴露 | **P1-1**: flag透传 |
