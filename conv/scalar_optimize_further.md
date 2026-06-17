# Conv2d_V2 TilingKey=501 进一步性能优化探索

## 一、当前优化状态总结

### 已落地的优化（standalone kernel + common code）

| 优化项 | 实现位置 | 状态 |
|---|---|---|
| uint16_t/uint32_t 循环变量 | `conv2d_v2_scalar_opt_kernel.h` | ✅ |
| uint8_t bitwise AND ping-pong | `conv2d_v2_scalar_opt_kernel.h` | ✅ |
| 增量 posK (+= kL0) | `conv2d_v2_scalar_opt_kernel.h` | ✅ |
| 局部变量缓存 | `conv2d_v2_scalar_opt_kernel.h` | ✅ |
| constexpr L0 缓冲区大小 | `conv2d_v2_scalar_opt_kernel.h` | ✅ |
| 编译期分支选择 | `conv2d_v2.cpp` | ✅ |
| 预计算取模条件 | `conv_iterate_impl.h` | ✅ |
| 新重载函数（预计算bool参数）| `conv_iterate_impl.h` | ✅ |

### 尚未落地的优化（设计文档中提出但未实施）

以下优化方案来自 `scalar_optimize_501.md` 和 `scalar_optimize_final.md` 的设计，以及本文新增的分析。

---

## 二、Common Code 优化方案

### 2.1 P0: ReduceKPreload Segment 化

**问题**: `conv_iterate_impl.h` 的 `ReduceKPreload` 函数（行 441-448）的内层 K 循环中，每 iteration 都执行取模操作：

```cpp
// 当前代码 (conv_iterate_impl.h:441-448)
while (kIter < maxKInterLoop) {
    ReduceKPreloadFmapIter(self, tempIters, updateIterByFmapTag, ...);
    ReduceKPreloadWeightIter(self, tempIters, updateIterByFmapTag, ...);
    posK = (kIter % multiKAL1) * currentKL0;        // 取模 ~25-35 cycles
    KStartPosition = (kIter % multiKBL1) * kStep;   // 取模 ~25-35 cycles
    LoadL0Module<Intf>(self, kIter, ...);
    kIter++;
}
```

**方案**: 参考已验证的 `ReduceK` segment 化设计（行 689-724），将 ReduceKPreload 改造为 segment 结构。核心挑战是处理预加载语义——在段首触发"下一段"的 FreeTensor/LoadAL1BaseModule/DeQue 操作，段内则无任何 L1 交互。

```cpp
// 优化后的 segment 化代码
uint64_t nextAL1Reload = multiKAL1;
uint64_t nextBL1Reload = multiKBL1;
const uint64_t lastKAL1 = self->ctx.lastLoopKAL1StartPos;
const uint64_t lastKBL1 = self->ctx.lastLoopKBL1StartPos;

while (kIter < maxKInterLoop) {
    // 段边界处理（仅段首执行）
    if (kIter == nextAL1Reload) {
        FreeTensor(al1); LoadAL1BaseModule(); DeQue();
        nextAL1Reload += multiKAL1;
        posK = 0;
    }
    // ... BL1 对称处理 ...
    
    uint64_t segmentEnd = min(nextAL1Reload, nextBL1Reload, maxKInterLoop);
    
    // Segment 内循环：零取模、零条件、零函数调用
    while (kIter < segmentEnd) {
        LoadL0Module<Intf>(self, kIter, currentKL0, posK, KStartPosition, kStep, mmadParams);
        posK += currentKL0;        // 增量加法 ≤3 cycles
        KStartPosition += kStep;  // 增量加法 ≤3 cycles
        kIter++;
    }
}
```

**影响范围**: 此修改影响所有使用 `ReduceKPreload` 的 tilingKey 场景（非 501 场景），不仅限于 standalone kernel 覆盖的 case。对 ddr2l0LoopK > 1 的场景均有正向收益。

**预估收益**: 非边界 iteration 从 ~290 cycles → ~10-15 cycles。假设 ddr2l0LoopK=16, multiK=9：14 次非边界 × 280 cycles = **~3920 cycles/tile 节省**。

**风险**: 高。需精确匹配原 `ReduceKPreloadFmapIter`/`WeightIter` 的 FreeTensor/LoadAL1/DeQue 时序。预加载语义中"段首加载下一段"的边界条件需仔细处理。

### 2.2 P1: L0 乒乓偏移 constexpr 预计算

**问题**: `conv_iterate_base_impl.h` 的 `ReduceKOpenL0AL0BPingPong` 函数（行 415, 428）每 iteration 计算偏移：

```cpp
// 当前代码
const LocalTensor<typename Intf::FmapT> &al0 =
    self->ctx.wholeAl0Tensor[(al0PingPongFlag) * L0A_HALF_SIZE / Intf::sizeOfFmap];
bl0 = self->ctx.wholeBl0Tensor[(al0PingPongFlag) * L0B_HALF_SIZE / Intf::sizeOfWeight];
```

`L0A_HALF_SIZE`、`Intf::sizeOfFmap` 等均为编译期常量，但每 iteration 仍执行乘法+除法。

**方案**:

```cpp
// 编译期常量数组
constexpr uint32_t l0aOff[2] = {0, L0A_HALF_SIZE / Intf::sizeOfFmap};
constexpr uint32_t l0bOff[2] = {0, L0B_HALF_SIZE / Intf::sizeOfWeight};

// 循环内
const LocalTensor<typename Intf::FmapT> &al0 = self->ctx.wholeAl0Tensor[l0aOff[al0PingPongFlag]];
bl0 = self->ctx.wholeBl0Tensor[l0bOff[al0PingPongFlag]];
```

**影响范围**: `ReduceKOpenL0AL0BPingPong`、`ReduceKOpenL0APingPong`、`ReduceKOpenL0BPingPong` 三个函数。所有使用 L0 ping-pong 的 tilingKey 场景。

**预估收益**: 每 iteration 省 2次乘+2次除 (~10-20 cycles)。ddr2l0LoopK=16 时省 **~160-320 cycles/tile**。

**风险**: 低。`constexpr` 数组在编译期求值，运行时仅做数组索引。

### 2.3 P1: 编译期消除恒真运行时条件

**问题**: `ReduceKPreloadFmapIter` 和 `ReduceKPreloadWeightIter` 中，入口条件 `loadAL1Flag || !kAL1fullload` 在特定 tilingKey 下恒真/恒假，但使用运行时变量判断。

**方案**: 在 `Conv2DV1Param` 中添加编译期 flag：

```cpp
// conv2d_v2.h 的 Conv2DV1Param 中添加
constexpr static bool kAL1FullloadCompileTime =
    (fmapTiling == CONV_FMAP_TILING_FULLLOAD_AL1);
constexpr static bool kBL1FullloadCompileTime =
    (weightTiling == CONV_WEIGHT_TILING_FULLLOAD_BL1);
```

在 FmapIter/WeightIter 中使用 `if constexpr`：

```cpp
if constexpr (!Intf::kAL1FullloadCompileTime) {
    // 无条件进入，消除运行时判断
} else if (self->ctx.loadAL1Flag) {
    // 仅在可能 fullload 的场景保留运行时逻辑
}
```

**影响范围**: FmapIter、WeightIter、FreeL1Tensor 三个函数。

**预估收益**: 每 iteration 省 2-3 次条件分支 (~10-15 cycles)，消除分支预测失败风险。

**风险**: 中。`constexpr` flag 必须与运行时 flag 在所有 tilingKey 下保持一致。需要对 tiling 算法有完整理解。

### 2.4 uint64 变量类型降级

**问题**: `TempIters` 结构体（`conv_iterate_base_impl.h:27-37`）和 `ReduceKPreload` 局部变量（行 411-420）全部使用 `uint64_t`，但实际值域远小于 64-bit。

**方案**: 将热路径变量降级：

| 变量 | 当前类型 | 推荐类型 | 原因 |
|---|---|---|---|
| `kIter` | `uint64_t` | `uint32_t` | 最大数百 |
| `posK` | `uint64_t` | `uint32_t` | 最大数千 |
| `KStartPosition` | `uint64_t` | `uint32_t` | 最大数千 |
| `kStep` | `uint64_t` | `uint16_t` | 最大 ~16 |
| `multiKAL1` | `uint64_t` | `uint16_t` | 最大数百 |
| `multiKBL1` | `uint64_t` | `uint16_t` | 最大数百 |
| `currentKL0` | `uint64_t` | `uint16_t` | 最大 ~256 |

**影响范围**: ReduceKPreload、ReduceK 函数及其所有调用者。

**预估收益**: 减少 ~50% 寄存器位宽占用，降低 spill 风险。根据 demo 实测（perf_comparision.md 第八节），uint16 降级可带来端到端 **~8% 加速**。

**风险**: 中。需确保所有调用链的参数类型兼容。函数签名中的 `const uint64_t &` 引用参数需改为值传递。

### 2.5 P2: 外层迭代器编译期短路

**问题**: `IterateMFirstMMode`（`conv_iterate_m_mode_impl.h:182`）在 M/N 全载场景中所有外层维度只跑 1 次，但包含不必要的迭代器递增、检查、重置。

**方案**: 添加编译期快速路径：

```cpp
if constexpr (!Intf::hasML0IterFlag && !Intf::hasNL0IterFlag &&
              !Intf::hasNL1IterFlag &&
              Intf::outputOrder == M_MODE && Intf::iterateMFirstFlag) {
    // M/N 全载场景：外层直接返回 false
    FreeL1Tensor(self);
    return false;
}
```

**预估收益**: 省 ~30-50 cycles（一次性/tile）。

### 2.6 P3: SetMNBeforeIterateK 预计算

**问题**: M/N 全载场景中 `CalcCurrentML0MMode` 和 `CalcCurrentNL0` 的结果恒定（isML0Tail=true, isNL0Tail=true），但每次进入 IterateK 都重新计算。

**方案**: Init 阶段缓存结果值，SetMNBeforeIterateK 中直接使用。

**预估收益**: 省 ~30 cycles（1 次/tile）。

---

## 三、Standalone Kernel 进一步优化

### 3.1 循环尾块分离（Loop Prologue/Epilogue）

**现状**: 当前 K 循环中，每 iteration 都检查 `kl0 == kL0Iters - 1` 来设置 `unitFlag`，以及首次 iteration 检查 `firstMmad` 来设置 `cmatrixInitVal`/`cmatrixSource`。

**方案**: 采用三段式循环：

```cpp
// Prologue: 首次 iteration (kl0=0)
{
    mp.cmatrixInitVal = !hasBias;
    mp.cmatrixSource = hasBias;
    mp.unitFlag = (kL0Iters == 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
    // ... 执行 LoadAL0 + LoadBL0 + Mmad ...
    posK += kL0;
}

// Hot loop: 中间 iterations (kl0=1 到 kL0Iters-2)
for (uint16_t kl0 = 1; kl0 < kL0Iters - 1; kl0++) {
    uint8_t buf = kl0 & 1;
    // ... 无 firstMmad 检查，无 unitFlag 条件 ...
    mp.unitFlag = UNIT_FLAG_ENABLE_ONLY;
    // ... 执行 LoadAL0 + LoadBL0 + Mmad ...
    posK += kL0;
}

// Epilogue: 最后 iteration (kl0=kL0Iters-1)
if (kL0Iters > 1) {
    uint8_t buf = (kL0Iters - 1) & 1;
    mp.unitFlag = UNIT_FLAG_ENABLE_WITH_FLIP;
    // ... 执行 LoadAL0 + LoadBL0 + Mmad ...
}
```

**收益**: 消除 hot loop 中每 iteration 的 `firstMmad` 检查（~2 cycles）和 `kl0 == kL0Iters - 1` 比较（~2 cycles）。对于 kL0Iters=16 的场景，节省 ~56 cycles/tile。

### 3.2 MTE2_FIX 同步屏障消除

**现状**: 行 176-177：
```cpp
SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
```

这个 Set+Wait 对用于确保 MTE2 到 FIX 的同步。但在当前上下文中，前面已有 `WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE)` 等待所有 MTE2 操作完成。如果硬件保证 MTE2_MTE1 等待隐含 MTE2_FIX 同步，则此屏障可消除。

**需验证**: 是否 MTE2_MTE1 的等待已隐含 MTE2_FIX 的完成保证。如果是，可安全删除这 2 行。

**收益**: ~5-10 cycles（一次性/tile）。

### 3.3 DoLoadBL0 中 kOff/GK0 除法优化

**现状**: 行 372：
```cpp
param.SetKStartPosition(kOff / GK0);
```

`GK0 = C0_SIZE / sizeof(WeightT) = 32 / 2 = 16`（bf16 场景）。除以 16 等价于右移 4 位，但编译器可能不总是优化为移位。

**方案**: 显式使用移位：
```cpp
constexpr uint8_t GK0_SHIFT = 4;  // log2(16)
param.SetKStartPosition(kOff >> GK0_SHIFT);
```

**收益**: 每 iteration 省 ~5-10 cycles（除法→移位）。kL0Iters=16 时省 ~80-160 cycles/tile。

### 3.4 DoLoadAL0 中位域构造优化

**现状**: 行 355-356：
```cpp
uint64_t xm = static_cast<uint64_t>(curK) |
              (static_cast<uint64_t>(kOff) << POSK_OFFSET) | load3dXmTmp_;
```

三次 OR 操作 + 两次 static_cast。`load3dXmTmp_` 已在 SetupLoad3DBase 中预计算。`curK` 和 `kOff` 在循环中变化。

**方案**: 由于 `curK = kL0`（循环不变），可将其 OR 到预计算值中：
```cpp
// SetupLoad3DBase 中预计算
load3dXmWithK_ = load3dXmTmp_ | static_cast<uint64_t>(kL0);

// 循环内
uint64_t xm = static_cast<uint64_t>(kOff) << POSK_OFFSET | load3dXmWithK_;
```

**收益**: 每 iteration 省 1 次 OR + 1 次 cast (~2 cycles)。kL0Iters=16 时省 ~32 cycles/tile。

---

## 四、优化收益汇总

### 4.1 Standalone Kernel 优化（仅影响 tilingKey=501）

| 优化项 | 收益 (cycles/tile) | 难度 |
|---|---|---|
| 3.1 循环尾块分离 | ~56 | 低 |
| 3.2 MTE2_FIX 屏障消除 | ~5-10 | 低（需验证） |
| 3.3 kOff/GK0 移位替代除法 | ~80-160 | 低 |
| 3.4 DoLoadAL0 位域预计算 | ~32 | 低 |
| **小计** | **~173-258** | |

### 4.2 Common Code 优化（影响多个 tilingKey）

| 优化项 | 收益 (cycles/tile) | 难度 | 风险 |
|---|---|---|---|
| 2.1 ReduceKPreload segment 化 | ~3500-5000 | 高 | 高 |
| 2.2 L0 乒乓偏移 constexpr | ~160-320 | 低 | 低 |
| 2.3 编译期消除恒真条件 | ~150-300 | 中 | 中 |
| 2.4 uint64 变量类型降级 | ~8% 端到端加速 | 中 | 中 |
| 2.5 外层迭代器短路 | ~30-50 | 低 | 低 |
| 2.6 SetMNBeforeIterateK 预计算 | ~30 | 低 | 低 |
| **小计** | **~3900-5730** | | |

### 4.3 推荐实施路径

**第一阶段（低风险，快速见效）**:
1. Standalone kernel 优化 3.1 + 3.3 + 3.4
2. Common code 优化 2.2（L0 偏移 constexpr）

**第二阶段（中等风险）**:
3. Common code 优化 2.3（编译期 flag）
4. Common code 优化 2.5 + 2.6（迭代器优化）
5. Standalone kernel 优化 3.2（需硬件验证）

**第三阶段（高风险高收益）**:
6. Common code 优化 2.1（ReduceKPreload segment 化）— 核心改动，需充分测试
7. Common code 优化 2.4（uint64 降级）— 影响面广，需全量回归

---

## 五、与 9 条 Scalar 编码原则的覆盖差距

| 原则 | 当前覆盖 | 进一步优化 |
|---|---|---|
| P1 结构体内慎用数组 | 部分 | constexpr flag 可减少运行时数组下标依赖 |
| P2 循环主尾块分离 | ✅ (standalone) | 2.1 segment 化覆盖 common code |
| P3 显式编写循环代码 | 部分 | 3.1 尾块分离进一步显式化 |
| P4 尽量使用局部变量 | ✅ | 2.4 类型降级进一步减少寄存器压力 |
| P5 变量定义贴近使用位置 | ✅ | 无需进一步优化 |
| P6 避免多级指针解引用 | ✅ | 无需进一步优化 |
| P7 避免使用超大结构体 | ❌ | `ConvConfig::ContextData` 超过 100 字段，需大规模重构 |
| P8 用 constexpr 承载编译期常量 | 部分 | 2.2 + 2.3 可进一步增强 |
| P9 Hot Loop 内不构造对象 | ✅ (standalone) | 2.1 segment 化覆盖 common code |

**P7（超大结构体）** 是最大的未解决项。`Iterate` 的上下文结构体（`ConvConfig::ContextData`）包含 100+ 字段，远超 64B 推荐值。彻底解决需要按功能（L1 管理/L0 管理/K 方向/M 方向/N 方向）拆分为独立子结构体，属于架构级重构。
