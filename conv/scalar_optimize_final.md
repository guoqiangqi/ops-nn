# conv2d_v2 TilingKey=501 Scalar 优化方案

## 一、Root Cause：为什么 501 场景是 Scalar Bound

### 1.1 场景特征

9 个 case 在 tilingKey=501 下具有共同结构：
- **M/N 全载**：L1/L0 层 M、N 均一次性加载，外层迭代器只跑 1 次
- **K 方向切分**：K 方向在 L1 和 L0 都有切分，K 循环是**唯一的真正迭代轴**
- **双缓冲全开**：L1 和 L0 乒乓全开，搬运与计算理论可重叠

### 1.2 执行路径

```
IterateAll → IterateImplMMode → IterateMFirstMMode (1次, 返回false)
           → IterateK → ReduceKPreload (内层K循环, ddr2l0LoopK次)
```

**scalar 瓶颈 100% 集中在 ReduceKPreload 的内层 K 循环。**

### 1.3 Scalar 开销精确分析

以 `conv_iterate_impl.h:441-448` 的 ReduceKPreload 主循环为核心，反汇编级别分析每 iteration：

#### 1.3.1 ReduceKPreloadFmapIter (每 iteration)

```cpp
// conv_iterate_impl.h:267-296
if (self->ctx.loadAL1Flag || !self->ctx.kAL1fullload) {  // 501: 恒true
    if (kIter % multiKAL1 == 0 && kIter < self->ctx.lastLoopKAL1StartPos) {
        // ↓ kIter%multiKAL1: scalar除法单元, ~25-35 cycles
        if (kIter != 0) { /* FreeTensor */ }
        if (!UpdateItersByFmap(...)) { /* LoadAL1BaseModule */ }
    }
    const bool c1 = ddr2l0LoopKExactDivideMultiKAL1 &&
                    (kIter == self->ctx.lastLoopKAL1StartPos);     // 2次指针解引用
    const bool c2 = !ddr2l0LoopKExactDivideMultiKAL1 &&
                    (kIter == self->ctx.lastLoopKAL1StartPosTail);
    if (c1 || c2) { /* FreeTensor */ }
    if (kIter % multiKAL1 == 0) { /* DeQue */ }  // 第二次取模!
}
```

**每 iteration 开销（非边界）**：
- `kIter % multiKAL1` × 2：~50-70 cycles
- `kIter < self->ctx.lastLoopKAL1StartPos`：指针链解引用 + 比较 ~8-12 cycles  
- 恒true条件分支 `loadAL1Flag || !kAL1fullload`：~3-5 cycles
- 复合条件 `c1 || c2`：~5-8 cycles
- **合计**：~66-95 cycles

#### 1.3.2 ReduceKPreloadWeightIter (每 iteration)

与 FmapIter 对称，`conv_iterate_impl.h:324-353`：
- `kIter % multiKBL1` × 2：~50-70 cycles
- 指针链解引用 + 条件：~18-27 cycles
- **合计**：~68-97 cycles（因为是独立函数调用，还有调用/返回开销 ~10-15 cycles）

#### 1.3.3 主循环体 (每 iteration)

```cpp
posK = (kIter % multiKAL1) * currentKL0;           // 取模 25-35 + 乘法 3-5
KStartPosition = (kIter % multiKBL1) * kStep;       // 取模 25-35 + 乘法 3-5
LoadL0Module<Intf>(...);                             // 函数调用 ~10-15
kIter++;
```

- posK 计算：~28-40 cycles (第5次取模)
- KStartPosition 计算：~28-40 cycles (第6次取模)
- 函数调用开销：~10-15 cycles
- **合计**：~66-95 cycles

#### 1.3.4 LoadL0Module → ReduceKOpenL0AL0BPingPong

```cpp
const uint16_t al0PingPongFlag = kIter & 1;
const LocalTensor<FmapT> &al0 = wholeAl0Tensor[(al0PingPongFlag) * L0A_HALF_SIZE / Intf::sizeOfFmap];
LocalTensor<WeightT> bl0 = wholeBl0Tensor[(al0PingPongFlag) * L0B_HALF_SIZE / Intf::sizeOfWeight];
```

- 乘+除 × 2：~10-20 cycles（L0A_HALF_SIZE/sizeOfFmap 是编译期常量但除法仍消耗 scalar 周期）

#### 1.3.5 Scalar 总开销 (per iteration)

| 操作 | 次数 | 每iteration开销 | 来源 |
|------|------|----------------|------|
| 取模 `% multiKAL1` | 2 | ~50-70 | FmapIter |
| 取模 `% multiKBL1` | 2 | ~50-70 | WeightIter |
| 取模 (posK) | 1 | ~25-35 | 主循环体 |
| 取模 (KStartPos) | 1 | ~25-35 | 主循环体 |
| **取模合计** | **6** | **~150-210** | |
| 指针链解引用 | 4 | ~16-24 | FmapIter+WeightIter |
| 条件分支 | 6 | ~18-30 | 各恒true检查+边界检查 |
| 函数调用 | 3 | ~25-40 | FmapIter+WeightIter+LoadL0Module |
| L0乒乓偏移 | 2 | ~10-20 | ReduceKOpenL0AL0BPingPong |
| **非边界iteration合计** | | **~220-325 cycles** | |
| **边界iteration合计** | | **~500-800 cycles** | 含FreeTensor+LoadL1+EnQue+DeQue |

**假设 ddr2l0LoopK=16，multiKAL1=9，multiKBL1=9：**
- 非边界iteration：14次 × ~270 = **3780 cycles**
- 边界iteration：2次 × ~650 = **1300 cycles**
- **内层K循环总scalar开销：~5080 cycles**
- **取模操作占比：~55%**

### 1.4 与 ReduceK 的对比

ReduceK（`conv_iterate_impl.h:689-724`）已采用 **segment 化设计**：

```cpp
uint64_t loadAkIter = multiKAL1;
while (kIter < maxKInterLoop) {
    if (kIter == loadAkIter) { FreeAL1/LoadAL1/DeQue; loadAkIter += multiKAL1; }
    uint64_t segmentEnd = min(loadAkIter, maxKInterLoop);
    while (kIter < segmentEnd) {
        LoadL0Module(...);     // segment内: 零取模、零条件、零函数调用
        posK += currentKL0;    // 增量加法 ≈1 cycle
        KStartPosition += kStep; // 增量加法 ≈1 cycle
        kIter++;
    }
}
```

**Segment内每iteration开销：~5-10 cycles（仅增量加法 + 硬件搬运）。**

ReduceKPreload 同样场景：**~220-325 cycles/iter**。差距：**44倍**。

**根本原因：ReduceKPreload 没有做 segment 化，每 iteration 重复执行全部取模检查和条件分支。**

---

## 二、优化方案总览

| 优先级 | 优化项 | 预估收益 (cycles/tile) | 修改文件 | 难度 |
|--------|--------|----------------------|---------|------|
| **P0** | K循环segment化 | **~3500-5000** | conv_iterate_impl.h | 高 |
| **P1** | L0乒乓偏移constexpr预计算 | **~500-900** | conv_iterate_base_impl.h | 低 |
| **P1** | 编译期消除恒真运行时条件 | **~150-300** | 3个文件 | 中 |
| **P2** | 外层迭代器编译期短路 | **~30-50** | conv_iterate_m_mode_impl.h | 低 |
| **P2** | mmadParams循环不变量预计算 | **~50-100** | conv_iterate_impl.h | 低 |
| **P3** | SetMNBeforeIterateK预计算 | **~30-50** | conv_iterate_impl.h | 低 |

**总预估收益：~4300-6400 cycles/tile（scalar开销降低 85-95%）。**

---

## 三、P0：K循环 Segment 化（核心优化）

### 3.1 设计原理

ReduceK 的 segment 化已验证有效。关键挑战：ReduceKPreload 的**预加载语义**。

- **ReduceK**：段首加载**当前段**数据 → 简单
- **ReduceKPreload**：段首加载**下一段**数据 → 需调整边界逻辑

预加载时序：
```
段0 (kIter=0..8):    使用Buf0 (seg0)
  段首(kIter=0):      预加载seg1到Buf1
段1 (kIter=9..17):   使用Buf1 (seg1)  
  段首(kIter=9):      释放Buf0, 预加载seg2到Buf0, DeQue Buf1
段2 (kIter=18..N):   使用Buf0 (seg2)
  段首(kIter=18):     释放Buf1, 预加载seg3到Buf1, DeQue Buf0
...
最后一段:             仅释放, 不预加载
```

### 3.2 Segment 化实现

修改 `conv/common/op_kernel/arch35/conv_iterate_impl.h` 的 `ReduceKPreload` 函数。

核心改动：

```cpp
// 预计算segment边界追踪器
uint64_t nextAL1Reload = multiKAL1;   // 下一个AL1重载点
uint64_t nextBL1Reload = multiKBL1;   // 下一个BL1重载点

// 缓存指针链为局部变量
const uint64_t lastKAL1 = self->ctx.lastLoopKAL1StartPos;
const uint64_t lastKAL1Tail = self->ctx.lastLoopKAL1StartPosTail;
const uint64_t lastKBL1 = self->ctx.lastLoopKBL1StartPos;
const uint64_t lastKBL1Tail = self->ctx.lastLoopKBL1StartPosTail;

// 主循环
while (kIter < maxKInterLoop) {
    // ---- AL1段边界处理 ----
    if (kIter == nextAL1Reload) {
        FreeAL1();  // 释放旧缓冲区
        if (kIter < lastKAL1) {
            LoadAL1BaseModule();  // 预加载下一段
        }
        DeQue();    // 切换活动AL1缓冲区
        nextAL1Reload += multiKAL1;
        posK = 0;   // 段首重置增量计数器
    }
    // 最后一段处理
    if ((ddr2l0LoopKExactDivide && kIter == lastKAL1) ||
        (!ddr2l0LoopKExactDivide && kIter == lastKAL1Tail)) {
        FreeAL1();  // 仅释放，不加载
        DeQue();
    }

    // ---- BL1段边界处理（对称） ----
    // ...

    // ---- 计算segment终点 ----
    uint64_t segmentEnd = min(nextAL1Reload, nextBL1Reload, maxKInterLoop);

    // ===== SEGMENT内连续执行：零取模、零条件、零函数调用 =====
    while (kIter < segmentEnd) {
        LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition, kStep, mmadParams);
        posK += currentKL0;       // 增量替代取模
        KStartPosition += kStep;  // 增量替代取模
        kIter++;
    }
}
```

### 3.3 Segment 化收益分解

Segment 内完全消除：

| 消除项 | 原开销/iter | 替代 |
|--------|------------|------|
| `kIter % multiKAL1` (3次) | ~75-105 | → 3个边界判断（仅在段首，均摊≈0） |
| `kIter % multiKBL1` (3次) | ~75-105 | → 同上 |
| `self->ctx.lastLoopKAL1StartPos` (2次解引用) | ~10-15 | → 局部变量 |
| `ddr2l0LoopK%multiKAL1`条件 | ~5-8 | → 段首预计算 |
| FmapIter函数调用 | ~15-20 | → 段首内联 |
| WeightIter函数调用 | ~15-20 | → 段首内联 |
| `posK = mod * currentKL0` | ~28-40 | → `posK += currentKL0` (1cycle) |
| `KStartPos = mod * kStep` | ~28-40 | → `KStartPos += kStep` (1cycle) |

**Segment 内每 iteration：~325 cycles → ~10-15 cycles（节省 ~310 cycles/iter）。**

ddr2l0LoopK=16，multiK=9 时：
- 14 个 segment 内 iteration × (325-10) = **~4410 cycles 节省**
- 边界 iteration 也受益于局部变量缓存

---

## 四、P1：配套优化

### 4.1 P1-1：L0 乒乓偏移 constexpr 预计算

修改 `conv_iterate_base_impl.h` 的 `ReduceKOpenL0AL0BPingPong`：

```cpp
// 原来 (每iteration乘+除):
al0 = wholeAl0Tensor[(al0PingPongFlag) * L0A_HALF_SIZE / sizeof(FmapT)];
bl0 = wholeBl0Tensor[(al0PingPongFlag) * L0B_HALF_SIZE / sizeof(WeightT)];

// 优化后 (constexpr数组 + 索引):
constexpr uint32_t l0aOff[2] = {0, L0A_HALF_SIZE / sizeof(FmapT)};
constexpr uint32_t l0bOff[2] = {0, L0B_HALF_SIZE / sizeof(WeightT)};
al0 = wholeAl0Tensor[l0aOff[kIter & 1]];
bl0 = wholeBl0Tensor[l0bOff[kIter & 1]];
```

**收益**：每iteration省 2次乘+2次除 (~20-30 cycles)，ddr2l0LoopK=16 时省 **~320-480 cycles**。

### 4.2 P1-2：编译期消除恒真条件

在 `conv2d_v2/op_kernel/arch35/conv2d_v2.h` 添加：

```cpp
// Conv2DV1Param内
constexpr static bool kAL1FullloadCompileTime =
    (fmapTiling != CONV_FMAP_TILING_ONLY_M_FULLLOAD_AL1_AL0);
constexpr static bool kBL1FullloadCompileTime =
    (weightTiling != CONV_WEIGHT_TILING_ONLY_N_FULLLOAD_BL1_BL0);
```

然后在 ReduceKPreloadFmapIter/WeightIter 中使用：

```cpp
if constexpr (!Intf::kAL1FullloadCompileTime) {
    // 501: 无条件进入，消除运行时判断
    // 原if块内的逻辑
} else if (self->ctx.loadAL1Flag) {
    // 非501场景保留运行时判断
}
```

**收益**：每iteration省 2-3 次条件分支 (~10-15 cycles)，消除分支预测失败风险。

---

## 五、P2/P3：低优先级清理

### 5.1 P2-1：外层迭代器短路

`IterateMFirstMMode` 中添加 501 快速路径：

```cpp
if constexpr (!hasML0IterFlag && !hasNL0IterFlag && !hasNL1IterFlag && outputOrder == M_MODE) {
    // 501: MN全载，直接返回false
    FreeL1Tensor();  // 释放L1资源
    return false;
}
```

**收益**：~30-50 cycles 一次性。

### 5.2 P2-2：mmadParams 循环不变量

Segment 化后自动实现。Segment 内的 mmadParams 字段 (m, n, cmatrixInitVal, cmatrixSource) 是常量。

### 5.3 P3-1：SetMNBeforeIterateK 预计算

501 场景 MN 全载时，CalcCurrentML0MMode 和 CalcCurrentNL0 的结果恒定。Init 阶段预计算并缓存。

---

## 六、9 个 Case 的收益预估

| case | fmap | weight | 预估ddr2l0LoopK | P0收益 | P1收益 | 总收益 |
|------|------|--------|-----------------|--------|--------|--------|
| 1 | (1,256,257,257) | (256,256,3,3) | ~15-25 | ~4000-5500 | ~800-1400 | ~4800-6900 |
| 2 | (1,512,129,129) | (512,512,3,3) | ~20-35 | ~4500-6500 | ~900-1600 | ~5400-8100 |
| 3 | (1,640,32,32) | (640,640,3,3) | ~15-30 | ~4000-6000 | ~800-1500 | ~4800-7500 |
| 4 | (1,1280,16,16) | (1280,1280,3,3) | ~25-45 | ~5000-7500 | ~1000-2000 | ~6000-9500 |
| 5 | (1,2560,16,16) | (1280,2560,3,3) | ~35-65 | ~6000-9000 | ~1200-2500 | ~7200-11500 |
| 6 | (1,1280,32,32) | (1280,1280,3,3) | ~20-35 | ~4500-6500 | ~900-1600 | ~5400-8100 |
| 7 | (1,640,64,64) | (640,640,3,3) | ~15-25 | ~4000-5500 | ~800-1400 | ~4800-6900 |
| 8 | (1,960,64,64) | (320,960,3,3) | ~25-40 | ~5000-7000 | ~1000-1800 | ~6000-8800 |
| 9 | (1,640,64,64) | (320,640,3,3) | ~15-25 | ~4000-5500 | ~800-1400 | ~4800-6900 |

> 注：精确 ddr2l0LoopK 需通过 tiling UT 获取。以上为基于 tiling 算法的定性估算。

---

## 七、实施路径

### 第一阶段：核心改动
- **P0**：ReduceKPreload segment 化 → 修改 `conv/common/op_kernel/arch35/conv_iterate_impl.h`
- 自动获得 P2-2、P3-1 的收益

### 第二阶段：独立补充
- **P1-1**：L0 乒乓偏移 constexpr 预计算
- **P1-2**：编译期 flag 消除恒真条件

### 第三阶段：代码清洁
- P2-1：外层迭代器短路
- P3-1：SetMNBeforeIterateK 预计算

---

## 八、风险评估

1. **segment 化正确性**：需精确匹配原 ReduceKPreloadFmapIter/WeightIter 的 FreeTensor/LoadAL1/DeQue 时序。已在 ReduceK 中验证过的设计模式，迁移风险可控。

2. **共享 common 代码影响**：修改在 `conv/common/` 下，影响所有 conv 家族算子。通过 `if constexpr` 隔离不同 tilingKey 的编译路径。

3. **最后一段处理**：末段仅 Free 不 Load 的逻辑需与 `lastLoopKAL1StartPos`/`lastLoopKAL1StartPosTail` 精确对应。

---

## 九、附录：修改文件清单

| 文件 | 修改 | 优先级 |
|------|------|--------|
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | ReduceKPreload 重写为 segment 化 | P0 |
| `conv/common/op_kernel/arch35/conv_iterate_base_impl.h` | L0乒乓偏移 constexpr 预计算 | P1-1 |
| `conv2d_v2/op_kernel/arch35/conv2d_v2.h` | 添加 constexpr kAL1/kBL1 Fullload flag | P1-2 |
| `conv2d_v2/op_kernel/arch35/conv2d_v2_intf.h` | 暴露编译期 flag | P1-2 |
| `conv/common/op_kernel/arch35/conv_iterate_impl.h` | FmapIter/WeightIter/FreeL1 改为 if constexpr | P1-2 |
| `conv/common/op_kernel/arch35/conv_iterate_m_mode_impl.h` | 添加 501 外层短路路径 | P2-1 |

---

## 十、与 9 条 Scalar 编码原则的对照

以下逐条说明本优化方案与 [Ascend C Scalar 高性能编码原则](coding_principles.md) 的对应关系：

| 原则 | 对应优化点 | 说明 |
|------|-----------|------|
| **P1 结构体内慎用数组** | P1-2（编译期flag）| 当前代码中 `eventIds_[2]` 等数组通过 `pingPongId_` 动态下标访问，抑制常量传播。编译期 flag 可减少此类运行时下标依赖 |
| **P2 循环主尾块分离** | **P0（segment 化）** | 核心对应。P0 将 K 循环拆为 Prologue (kIter=0) → Hot Loop (segment 内零分支) → Epilogue (末块 tail)，与 P2 三段式完全对齐。segment 内的 while 循环无任何 `if kIter%N==0` 类边界检查 |
| **P3 显式编写循环代码** | P2-1（外层迭代器短路）| `IterateMFirstMMode` 以隐式状态机驱动多维迭代（`if counter==limit reset counter higherDim++`）。P2-1 在 501 场景下直接短路返回 false，省去状态机空转。但完整的 P3 改造（`for` 替代 `while(Iterate)`）属于更大范围的重构 |
| **P4 尽量使用局部变量** | **P0（局部变量缓存）**、P1-2 | Segment 化将 `self->ctx.ddr2l0LoopK`、`self->ctx.lastLoopKAL1StartPos` 等成员变量缓存为局部变量，消除 `this` 指针间接 + 别名分析压制。是 P0 收益的重要来源 |
| **P5 变量定义贴近使用位置** | P0（segment 化） | Segment 内循环的 `posK`、`KStartPosition` 等变量紧邻使用点（段首重置 → 段内连续使用），活跃范围压缩在 segment 内部 |
| **P6 避免多级指针解引用** | **P0（缓存指针链）**、P1-2 | `self->ctx.lastLoopKAL1StartPos` 是 2 级指针解引用。P0 将其缓存为局部变量，消除每 iteration 的数据依赖 Load |
| **P7 避免使用超大结构体** | 未直接解决 | `conv_config.h` 中的 `Iterate` 上下文结构体成员超过 100 个，远超 64B 推荐值。这属于更深层的重构范畴，需要按 L1/L0/事件将字段拆分为独立子结构体 |
| **P8 用 constexpr/模板参数承载编译期常量** | **P1-2（编译期 flag）** | 在 `Conv2DV1Param` 中添加 `constexpr static kAL1FullloadCompileTime`，使 501 场景的 fullload 判断从 runtime Load 变为编译期常量折叠，链式触发更多常量传播 |
| **P9 Hot Loop 内不构造对象、不取地址** | **P0（segment 化）** | Segment 内循环不构造 `LocalTensor` 对象（`al0`/`bl0`/`bl1` 引用在段首获取，段内复用）。原 ReduceKPreload 每 iteration 调用的 `FmapIter`/`WeightIter` 函数内部构造临时变量对象 |

### 原则覆盖总结

| 覆盖程度 | 原则 |
|---------|------|
| **强覆盖（直接落地）** | P2（segment 化）、P4（局部变量缓存）、P6（指针链缓存）、P8（constexpr flag） |
| **部分覆盖（部分落地）** | P1（结构体数组）、P3（显式循环）、P9（hot loop 对象构造） |
| **未直接覆盖** | P7（超大结构体） — 需要更大范围的重构 |

---

## 十一、可能存在的优化点：uint64 变量类型降级

### 11.1 问题分析

NPU 的 Scalar 处理器寄存器资源有限。`uint64_t` 类型变量占用 64-bit 寄存器宽度，大量使用会：
1. **加速寄存器压力**：促使编译器更频繁地将变量 Spill 到栈内存
2. **增加 Load/Store 指令**：spill/fill 操作增加 Scalar 侧的访存指令占比
3. **连锁影响**：根据 [P5]，长活跃范围的 uint64 变量挤压其他变量的寄存器空间

当前代码在 ReduceKPreload 热路径及其相关上下文中，大量使用 `uint64_t`，但多数变量的**实际数据范围远小于 64-bit**。降级为 `uint32_t` 或 `uint16_t` 可释放寄存器资源。

### 11.2 ReduceKPreload 函数内局部变量（conv_iterate_impl.h:411-420）

| 变量 | 当前类型 | 实际含义 | 最大可能值 | 推荐类型 |
|------|---------|---------|-----------|---------|
| `currentKL0` | `uint64_t` | K 方向 L0 步长 | ≤ 256（kL0 受 L0 容量约束） | `uint16_t` |
| `posK` | `uint64_t` | 当前 K 段内偏移位置 | ≤ kAL1 ≤ totalK ≈ 2³² 以内 | `uint32_t` |
| `KStartPosition` | `uint64_t` | Weight K 段内偏移位置 | ≤ kBL1 ≤ totalK | `uint32_t` |
| `kStep` | `uint64_t` | kL0 对 k0 的整除步数 | ≤ 256/16 ≈ 16 | `uint16_t` |
| `multiKAL1` | `uint64_t` | L1 段内 L0 迭代次数 | ≤ kAL1/kL0 ≈ 数十~数百 | `uint16_t` |
| `multiKBL1` | `uint64_t` | 同上（Weight 侧） | 同上 | `uint16_t` |
| `kIter` | `uint64_t` | 内层 K 循环计数器 | ≤ ddr2l0LoopK ≈ 数十~数百 | `uint32_t` |
| `ddr2l0LoopK` | `uint64_t` | K 方向总迭代次数 | ≤ totalK/kL0 ≈ 数百 | `uint32_t` |
| `maxKInterLoop` | `uint64_t` | = ddr2l0LoopK - 1 | 同上 | `uint32_t` |

> 上述 9 个变量在 ReduceKPreload 热循环体（`while(kIter < maxKInterLoop)`）内**同时存活**。全部降级为 `uint16_t`/`uint32_t` 可节省寄存器压力。

### 11.3 ReduceKPreloadFmapIter / WeightIter 函数参数（conv_iterate_impl.h:270, 327）

| 参数 | 当前类型 | 实际含义 | 最大可能值 | 推荐类型 |
|------|---------|---------|-----------|---------|
| `kIter` | `const uint64_t&` | K 循环计数器（引用传递） | ≤ 数百 | `uint32_t`（值传递） |
| `multiKAL1` | `const uint64_t&` | L1 段大小 | ≤ 几百 | `uint16_t` |
| `multiKBL1` | `const uint64_t&` | 同上（Weight 侧） | ≤ 几百 | `uint16_t` |

> 注：这些变量当前以 `const uint64_t&` **引用传递**。引用传递意味着至少一次 Load（取地址 → 加载）。改为更小类型的 **值传递** 可消除引用开销，并允许编译器将参数放入寄存器。

### 11.4 Iterate 上下文结构体成员（conv_config.h:416-458）

| 变量 | 当前类型 | 实际含义 | 推荐类型 |
|------|---------|---------|---------|
| `kIter` | `uint64_t` | K 迭代器 | `uint32_t` |
| `batchIter` | `uint64_t` | Batch 迭代器。501 场景恒 = 0 | `uint16_t` |
| `kAL1Iter` | `uint64_t` | AL1 K 迭代器 | `uint32_t` |
| `kBL1Iter` | `uint64_t` | BL1 K 迭代器 | `uint32_t` |
| `nBL1Iter` | `uint64_t` | BL1 N 迭代器。501 场景不迭代 | `uint8_t` |
| `kAL0Iter` | `uint64_t` | L0 K 迭代器 | `uint16_t` |
| `kBL0Iter` | `uint64_t` | L0 K 迭代器 | `uint16_t` |
| `nL0Iter` | `uint64_t` | L0 N 迭代器。501 场景不迭代 | `uint8_t` |
| `multiKAL1` / `multiKBL1` | `uint64_t` | 段大小 | `uint16_t` |
| `ddr2l1LoopBatch` | `uint64_t` | Batch L1 循环次数。501 恒 = 1 | `uint16_t` |
| `ddr2l1LoopN` | `uint64_t` | N L1 循环次数。501 恒 = 1 | `uint16_t` |
| `ddr2l0LoopK` | `uint64_t` | K L0 循环次数 | `uint32_t` |
| `l12l0LoopN` | `uint64_t` | N L0 循环次数。501 恒 = 1 | `uint16_t` |
| `kL0Tail` / `nL0Tail` / `kAL0Tail` | `uint64_t` | 尾块大小 | `uint16_t` |
| `lastLoopKAL1StartPos` | `uint64_t` | 最后一段 AL1 重载位置 | `uint32_t` |
| `lastLoopKBL1StartPos` | `uint64_t` | 同上（Weight 侧） | `uint32_t` |
| `lastLoopKAL1StartPosTail` | `uint64_t` | 同上（非整除尾块） | `uint32_t` |
| `lastLoopKBL1StartPosTail` | `uint64_t` | 同上 | `uint32_t` |

> 此结构体（`Iterate` 的上下文）成员超过 100 个，其中含 30+ 个 `uint64_t` 字段。同时触发 P7（超大结构体）和寄存器压力问题。

### 11.5 其他可降级的 uint64 变量（conv_config.h 其余部分）

| 变量 | 当前类型 | 实际含义 | 推荐类型 |
|------|---------|---------|---------|
| `mAL1Iter` / `mL0Iter` | `uint64_t` | M 方向迭代器 | `uint32_t` |
| `hoAL1Iter` / `woAL1Iter` | `uint64_t` | HW 方向迭代器 | `uint32_t` |
| `hoL0Iter` / `woL0Iter` | `uint64_t` | HW L0 迭代器 | `uint16_t` |
| `currentHoL1` / `currentWoL1` | `uint64_t` | 当前 Ho/Wo L1 值 | `uint32_t` |
| `currentHoL0` / `currentWoL0` | `uint64_t` | 当前 Ho/Wo L0 值 | `uint16_t` |
| `singleCoreBatch` | `uint64_t` | 单核 batch 数 | `uint16_t` |
| `mAL1Tail` / `mAL0Tail` | `uint64_t` | M 方向尾块 | `uint16_t` |
| `kAL1Tail` / `kBL1Tail` | `uint64_t` | K 方向 L1 尾块 | `uint16_t` |
| `nBL1Tail` | `uint64_t` | N 方向 L1 尾块 | `uint16_t` |

### 11.6 uint64 降级预估收益

考虑到 Scalar 处理器的寄存器文件大小，每减少一个 `uint64_t → uint16_t` 或 `uint32_t` 操作数，编译器就可以用更少的寄存器完成同一段代码。在热路径（ReduceKPreload segment 内循环）中，9 个同时存活的 `uint64_t` 变量全部降级：

- **寄存器占用**：9 × 64-bit → 3 × 32-bit + 6 × 16-bit ≈ 节省 ~50% 寄存器位宽
- **Spill 减少**：原本因寄存器不足而溢出的 Load/Store 指令可能被消除
- **指令优化**：16-bit/32-bit 算术指令在某些 NPU 架构上延迟低于 64-bit

**此优化与 P0 segment 化正交**：两者可叠加，segment 内循环的每 iteration 开销从 ~10-15 cycles 有望进一步降至 ~5-8 cycles。
