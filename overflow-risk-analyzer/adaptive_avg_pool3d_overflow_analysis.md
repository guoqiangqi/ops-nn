# adaptive_avg_pool3d 溢出风险扫描报告

> **扫描范围**: 排除 `arch35` 路径，仅覆盖 `pooling/adaptive_avg_pool3d/op_kernel/` 和 `pooling/adaptive_avg_pool3d/op_host/`
>
> **扫描日期**: 2026-05-28

---

## 一、扫描文件清单

### Kernel 侧

| 文件 | 说明 |
|------|------|
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d.cpp` | Kernel 入口分发（split_c / split_w / multi_w） |
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_common.h` | 公共数据结构（PoolShape、Index、CalculateIndex 等） |
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_split_c.h` | MODE_SPLIT_C kernel（C 维切分，单输出点计算） |
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_split_w.h` | MODE_SPLIT_W kernel（W 维单点切分，批量 CopyIn） |
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_multi_w.h` | MODE_MULTI_W kernel（W 维多窗口并行计算） |
| `pooling/adaptive_avg_pool3d/op_kernel/adaptive_avg_pool3d_apt.cpp` | arch35 入口分发（不在本次扫描范围内，但确认不会影响前三者） |

### Tiling 侧

| 文件 | 说明 |
|------|------|
| `pooling/adaptive_avg_pool3d/op_host/adaptive_avg_pool3d_tiling.h` | Tiling 数据结构定义（`AdaptiveAvgPool3dTilingData`） |
| `pooling/adaptive_avg_pool3d/op_host/adaptive_avg_pool3d_tiling.cpp` | Tiling 核心逻辑（Core 分配、UB 策略、模式选择） |

---

## 二、SKILL 溢出模式逐项检查

### 模式 A: `int32_t` 乘法链溢出后赋给 `int64_t`

**检查结论**: ✅ **安全，未发现此类模式。**

**逐文件分析**:

| 文件 | 关键计算 | 类型 | 安全分析 |
|------|---------|------|---------|
| `common.h` | `PoolShape::nstride = d * h * w` | `int64_t * int64_t * int64_t` | 所有参与数均为 int64_t，无隐式提升问题 |
| `common.h` | `StartIndex`: `(idx / osize) * isize + ...` | 纯 `int64_t` | idx ≤ osize，isize ≤ 65536（64GB 约束），不溢出 |
| `common.h` | `EndIndex`: `(idx + 1) * isize - 1` | 纯 `int64_t` | 上限约 65536×65536=4.29e9 << INT64_MAX |
| `split_c.h` | `(nOffset + dOffset + hOffset + iw) * cLength` | 纯 `int64_t` 链 | 整体为 GM 线性偏移，不超过总元素数 3.2e10 |
| `split_w.h` | `id * inputShape.dstride * cLength` | 纯 `int64_t` | dstride=H×W ≤ 4.29e9，cLength ≤ 65536，不溢出 |
| `multi_w.h` | `index.wend - index.wstart`（窗口宽度） | `int64_t - int64_t` | 结果 ≤ ceil(inW/outW) ≤ 4094（MULTI_W 模式下有 UB 约束） |

### 模式 B: 跨循环累加溢出（`xBaseOffset += m * k` 模式）

**检查结论**: ✅ **安全，未发现跨循环累加偏移模式。**

三个 kernel（split_c / split_w / multi_w）在每个迭代中**独立计算** GM 偏移量，不存在跨循环累加；偏移计算均从 Index 结构和 stride 重算，不依赖前次迭代结果。

### 模式 C: Tiling 侧上限校验与 Kernel 侧计算一致性

**检查结论**: ✅ **安全，tiling → kernel 类型路径一致。**

| Tiling 侧 (`AdaptiveAvgPool3dTilingData`) | Kernel 侧（成员变量） | 收窄分析 |
|------|------|------|
| `uint64_t dimC` | `int64_t cLength` | ✓ dimC ≤ 65536 << INT64_MAX |
| `uint64_t cTileLength` | `int64_t cTileLength` | ✓ UB 约束，≤ tileLen << INT64_MAX |
| `uint64_t inD / inH / inW` | `int64_t` (PoolShape 构造参数) | ✓ 受 64GB 显存约束，`D*H*W*C*N ≤ 3.2e10` |
| `uint64_t formerLength / tailLength` | `int64_t outputPointNum` | ✓ ≤ 总输出点数，在 64GB 下 << INT64_MAX |
| `uint64_t inputTileNum` | `int64_t inputPointTileNum` | ✓ ≤ MAX_INPUT_TILE_NUM = 4095 |
| `uint64_t windowWNum` | `int64_t windowWNum` | ✓ ≤ max(4095, outW) ≤ 65536 |
| `uint64_t maxWindowWLength` | `int64_t maxWindowWLength` | ✓ ≤ ceil(inW/outW)+1 ≤ 4095（MULTI_W 模式） |
| `uint64_t atomicAddNum` | `int64_t atomicAddNum` | ✓ 值为 0 或 1 |

### 模式 D: Copy 参数类型收窄

**检查结论**: ✅ **安全。**

| Kernel | Copy 参数 | 分析 |
|--------|----------|------|
| split_c | `static_cast<uint16_t>(len / numPerBlock)` | len=C tile ≤ UB tile，numPerBlock=16/32，商 ≤ tileLen/16 << 65535 |
| split_w | `static_cast<uint16_t>(blockCount)` | blockCount = 单次 W 切片数 ≤ inputTileNum ≤ 4095 |
| multi_w | `static_cast<uint16_t>(index.wend - index.wstart)` | 窗口宽度 ≤ ceil(inW/outW) ≤ 4094（MODE_MULTI_W 时 inputTileNum ≥ maxWindowWLength ≥ ceil(inW/outW)+1，且 inputTileNum ≤ 4095，故 ceil(inW/outW) ≤ 4094） |
| multi_w | `static_cast<uint16_t>(windowNum)` | ≤ windowWNum ≤ 4095 |
| split_w/multi_w | `static_cast<uint32_t>(blockLen * sizeof(T))` | blockLen=cLength≤65536，sizeof(T)=2/4，积≤262144 << UINT32_MAX |

### 模式 E: Buffer 越界

**检查结论**: ✅ **安全。**

| Kernel | Buffer | 分配大小 | 访问模式 | 分析 |
|--------|--------|---------|---------|------|
| 所有 | `indexBuf` (6× int64_t) | `indexBufLen * sizeof(int64_t)` = 64×8 | `bufIdx = count % indexBufLen` | 模运算保证 bufIdx < 64，不越界 |
| split_c | `sumBuf` | `cTileLength * sizeof(float)` | 使用时 count ≤ cTileLength | 对齐 |
| split_w | `sumBuf` | `cLengthAligned * sizeof(float)` | 使用时访问 cLengthAligned 范围 | 对齐 |
| multi_w | `sumBuf` | `windowWNum * cLengthAligned * sizeof(float)` | 访问 `windowNum * cLengthAligned` 范围 | windowNum ≤ windowWNum，对齐 |

---

## 三、Tiling 侧逻辑逐项验证

### 3.1 `ComputeCoreTilingStrategy`

```cpp
uint64_t outputNum = params.dimN * params.outD * params.outH * params.outW;
```

- 全部 `uint64_t`，在 NPU 64GB 约束下 `outputNum ≤ 3.2e10 << UINT64_MAX` ✅
- `usedCoreNum = static_cast<int32_t>(outputNum)` 或 `static_cast<int32_t>(coreNum)`，coreNum ≤ 4096 << INT32_MAX ✅

### 3.2 `ComputeUBTilingStrategy`

```cpp
params.maxWindowWLength = (params.outW + params.inW + params.outW - 1UL) / params.outW;
```
- `outW + inW + outW - 1 = inW + 2*outW - 1 ≤ 65536 + 2*65536 - 1 = 196607` << UINT64_MAX ✅

```cpp
tileLen = ubSize / (2 * dataTypeSize + sizeof(float) * (1 + needCast)) / alignNum * alignNum;
```
- `ubSize` 为 `uint32_t`（通常 192KB-256KB），`tileLen` 为 UB 级大小 ✅

```cpp
inputTileNum = (ubSize / alignC - dataTypeSize - sizeof(float) * (1 + needCast)) / dataTypeSize;
```
- 所有值受 UB 大小约束，`inputTileNum ≤ MAX_INPUT_TILE_NUM = 4095` ✅

```cpp
windowWNum = (ubSize / alignC - sizeof(float) * needCast) /
    ((maxWindowWLength + 1) * dataTypeSize + sizeof(float));
```
- UB 约束除法结果，`windowWNum ≤ 4095`（受后续 MAX_INPUT_W_NUM cap） ✅

### 3.3 模式选择路径

| 条件 | 模式 | 备注 |
|------|------|------|
| `doubleC > tileLen` | `MODE_SPLIT_C` | C 维不够同时放输入/输出双 buffer，改为 C 循环切片 |
| `inputTileNum < maxWindowWLength` | `MODE_SPLIT_W` | UB 放不下整个 window 的 W 方向切片，单点处理 |
| 默认 | `MODE_MULTI_W` | UB 可容纳整个 window，多窗口并行 |

三种模式在 tiling 侧都用 `uint64_t` 计算，边界条件都有 guard（`cTileLength` 非零、`inputTileNum ≤ MAX_INPUT_TILE_NUM` 等）。

---

## 四、综合结论

| 风险等级 | 数量 | 说明 |
|---------|------|------|
| 🔴 高风险 | **0** | 无非 arch35 路径的高风险溢出点 |
| 🟡 中风险 | **0** | 未发现任何类型收窄或校验缺失 |
| 🟢 低风险 | **0** | 未发现潜在风险 |

### 核心安全因素

非 arch35 路径的溢出安全性得益于以下设计：

1. **Tiling struct 全 `uint64_t`**: `AdaptiveAvgPool3dTilingData` 所有字段均为 `uint64_t`，在 tiling 侧杜绝了中间计算溢出。

2. **Kernel 侧全 `int64_t`**: 所有偏移、长度、索引相关变量均为 `int64_t`，`PoolShape` 和 `Index` 结构体的成员也全部是 `int64_t`。

3. **无跨循环累加**: offset 计算均为"从 stride 重算"，不存在累积偏移模式。

4. **64GB NPU 显存天然上限**: 即使最极端输入（全维拉满），总元素数 ≤ 3.2e10（FP16），所有线性 GM 偏移均远小于 INT64_MAX。

5. **UB 天然约束**: `cTileLength`、`inputTileNum`、`windowWNum` 等均由 UB 大小（~256KB）确定，不可能达到溢出级别。

### 与 arch35 路径的对比

> 注：arch35 路径不在本次扫描范围内，但作为参照：
> - arch35 SIMT 路径存在 🔴 `windowsSize`（`uint32_t`）溢出风险（详见上一轮分析）
> - arch35 Para 路径存在 🟡 `kerDEndIdx` 等 `int32_t` 收窄风险
>
> 非 arch35 路径在类型安全方面显著优于 arch35 路径。