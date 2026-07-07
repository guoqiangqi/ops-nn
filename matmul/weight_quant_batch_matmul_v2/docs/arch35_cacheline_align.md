# arch35 Cache Line 对齐详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上对 **Cache Line（缓存行）对齐** 的处理机制。
>
> Cache Line 是 L2 Cache 的最小寻址单元。数据是否按 cache line 对齐直接决定了 MTE2（GM→L1/UB 搬运）的有效带宽：对齐时一次搬运的每个 cache line 都 100% 有效利用；非对齐时首尾 cache line 可能只含部分有效数据却仍需整 line 搬运，且每个 K 步重复浪费，严重拖累性能。本算子的 Host 侧 Tiling 通过「判定 → 选取 → 枚举 → 剪枝 → 排序」五道关卡，把 cache line 对齐深度嵌入到基本块求解全过程。
>
> 相关源码位置：
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h`：`CACHELINE_SIZE`、`UB_ALIGN_SIZE`、`BASE_K_LIST`、`PlatformParam`（含 `cacheLine`/`minCacheLine`）、比较器链（`CompareMTE2BoundResult*`）、`PreferFullloadKInPergroupNKLessCacheline`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp`：`GetCachelineAlignFlag`（对齐判定）、`GetBaseK`（baseK 对齐选取）、`DoL1Tiling`（cache line 步长枚举）、`GetInvalidFlagA16W4/A16W8`（对齐剪枝）、`DownwardFactor`
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`CACHE_LINE_V100`、`MIN_CACHE_LINE_V100` 常量定义与 `PlatformParam` 填充
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`：`weightL2Cacheable` 的 cache line 判定、`aPreloadSize` 的 128B 对齐

---

## 1. 概述

### 1.1 Cache Line 在 arch35 中的角色

arch35（V100）的内存搬运路径为：

```
GM (HBM) ──MTE2──▶ L2 Cache ──MTE2──▶ L1 / UB
```

L2 Cache 以 **cache line** 为最小寻址单元进行数据搬运与缓存。一次 MTE2 搬运若跨 cache line 边界，硬件仍需按整 line 读取，导致有效带宽下降。在 `WeightQuantBatchMatmulV2` 这类 MTE2 密集型算子中（weight 反量化后从低比特膨胀为 FP16/BF16，带宽压力大），cache line 对齐是保障 MTE2 效率的关键。

### 1.2 两级 Cache Line 粒度

arch35 上定义了两级 cache line 粒度，分别用于不同场景：

| 粒度 | 常量 | 值 | 定义位置 | 用途 |
|---|---|---|---|---|
| **主 cache line** | `CACHE_LINE_V100` / `CACHELINE_SIZE` | 256B | `reg_base_tiling.cpp:39`、`basic_block_tiling.h:35` | MTE2-bound 解的严格对齐粒度、A 矩阵 K 步长对齐粒度 |
| **最小 cache line** | `MIN_CACHE_LINE_V100` | 128B | `reg_base_tiling.cpp:38` | Cube-bound 解的宽松对齐粒度、`weightL2Cacheable` 判定、A 预加载对齐 |

> **为何区分两级**：MTE2 是瓶颈时（mte2-bound 解），每一点 cache line 浪费都直接拖累性能，故用严格的 256B；立方体不是瓶颈时（cube-bound 解），放宽到 128B 可多枚举些候选，反而可能找到 L0 切分更优的解。

### 1.3 Cache Line 对齐的「五道关卡」

本算子把 cache line 对齐贯穿到基本块求解的五个阶段，形成层层保障：

| 关卡 | 阶段 | 函数 | 作用 |
|---|---|---|---|
| ① 判定 | 对齐条件判定 | `GetCachelineAlignFlag` | 判断给定 dtype/cacheline 下 K 轴是否具备对齐条件 |
| ② 选取 | baseK 选取 | `GetBaseK` | 从源头保证基本块 K 粒度是 cache line 友好的 |
| ③ 枚举 | L1 切分步长 | `DoL1Tiling` | 以 cache line 为最小步长枚举 `(stepKa, stepKb)` |
| ④ 剪枝 | 候选剪枝 | `GetInvalidFlag` → `GetInvalidFlagA16W4/A16W8` | 剪掉非对齐且非全载的候选；cube-bound 另剪 kBL1 过小候选 |
| ⑤ 排序 | 解集排序 | `CompareMTE2BoundResult*` | 在合法解中优先选 cache line 对齐的 |

下文逐一展开。

---

## 2. arch35 Cache Line 硬件参数

### 2.1 常量定义

arch35 上与 cache line 相关的常量分散于 Host 侧 Tiling 代码中，汇总如下：

| 常量 | 值 | 单位 | 定义位置 | 说明 |
|---|---|---|---|---|
| `CACHE_LINE_V100` | 256 | Byte | `reg_base_tiling.cpp:39` | L2 主 cache line 大小 |
| `MIN_CACHE_LINE_V100` | 128 | Byte | `reg_base_tiling.cpp:38` | 最小 cache line（宽松对齐粒度） |
| `CACHELINE_SIZE` | 256 | Byte | `basic_block_tiling.h:35` | 比较器中使用的 cache line 常量（与 `CACHE_LINE_V100` 同值） |
| `UB_ALIGN_SIZE` | 32 | Byte | `basic_block_tiling.h:31` | UB 搬运最小对齐粒度（256B cache line 的 1/8） |
| `BASE_K_LIST` | {256,128,64,32,16} | 元素 | `basic_block_tiling.h:40` | 非 group 场景 baseK 候选值（256 的因子链） |
| `BITS_8` | 8 | bit/字节 | `basic_block_table.h:24` | 字节→比特换算常量；cache line 对齐计算中统一写 `cacheline * BITS_8` 将字节数转为比特数，与 `dtypeBits` 同量纲比较 |
| `BITS_4` | 4 | bit/元素 | `basic_block_table.h:25` | 4-bit weight 标识，用于 A16W4/A16W8 分派（`bDtypeBits == BITS_4`） |
| `BLOCK_CUBE` | 16 | 元素 | `basic_block_table.h:33` | Cube 基本块最小对齐粒度（NZ 格式 16 对齐）；`GetBaseK` 中 `CeilAlign(kSize, BLOCK_CUBE)` 保证 baseK 与 Cube 块对齐 |
| `BASE_MK_LIMIT` | 16384 (256×64) | 元素² | `basic_block_table.h:29` | baseM·baseK 上限；`GetBaseK` 据此反算 `baseK = BASE_MK_LIMIT / max(baseM, baseN)` |

> **`BITS_8` 的桥梁作用**：cache line 常量以「字节」为单位（如 `CACHELINE_SIZE = 256` 表示 256 字节），而 dtype 以「比特/元素」为单位（如 FP16 = 16 bit/元素）。两者量纲不同，无法直接比较。代码中统一用 `cacheline * BITS_8` 将 cache line 字节数换算为比特数，再与 `innerSize * dtypeBits`（内轴元素数 × 每元素比特数）取模比较。因此 `BITS_8` 贯穿判定（§3）、剪枝（§6）、排序（§7）三道关卡的所有对齐条件表达式。

### 2.2 平台参数结构（`PlatformParam`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:42-56` 定义了基本块求解器的平台参数，其中包含两个 cache line 字段：

```cpp
struct PlatformParam {
    int64_t blockNum;
    int64_t aicNum;
    int64_t ubSize;
    int64_t l1Size;
    int64_t l0aSize;
    int64_t l0bSize;
    int64_t l0cSize;
    int64_t cacheLine;       // L2 主 cache line（256B）
    int64_t minCacheLine;    // 最小 cache line（128B）
    double frequency;
    double hbmBW;
    double l2BW;
};
```

RegBase 路径在 `DoOpTiling` 中填充（`reg_base_tiling.cpp:98-101`）：

```cpp
PlatformParam platformParam = {
    compileInfoPtr_->aicNum, compileInfoPtr_->aicNum, UB_SIZE_V100,
    static_cast<int64_t>(compileInfoPtr_->l1Size),
    L0A_SIZE_V100, L0A_SIZE_V100, L0C_SIZE_V100, CACHE_LINE_V100,     // cacheLine = 256
    MIN_CACHE_LINE_V100,     FREQUENCY_v100,          HBM_BW_V100,   L2_BW_V100};  // minCacheLine = 128
tilingSolver_.SetPlatformParam(platformParam);
```

这两个字段随后驱动对齐判定、步长枚举与剪枝（见 §3、§4、§5、§6）。

### 2.3 Cache Line 与数据类型的关系

Cache line 对齐以「比特」为统一度量。给定 dtype 的比特数 `dtypeBits` 与 cache line 字节数 `cacheline`，一个 cache line 能容纳的元素数为：

```
cachelineCapacity = cacheline * 8 / dtypeBits   （元素数）
```

| dtype | dtypeBits | 256B cache line 容纳 | 128B minCacheLine 容纳 |
|---|---|---|---|
| FP16 / BF16 | 16 | 128 元素 | 64 元素 |
| INT8 / FP8 | 8 | 256 元素 | 128 元素 |
| INT4 / FP4 | 4 | 512 元素 | 256 元素 |

> 这正是 `adaptive_split_tiling.cpp:254-257` 中 `minCacheLine` 取值的依据：8-bit weight 时 `minCacheLine = 128`（128 元素），4-bit weight 时 `minCacheLine = 256`（仍是 128B = 256 个 4-bit 元素）。两者对应的物理 cache line 都是 128B，只是元素计数不同。

---

## 3. Cache Line 对齐判定（`GetCachelineAlignFlag`）

### 3.1 函数实现

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:262-273`：

```cpp
bool WeightQuantBatchMatmulV2BasicBlockTiling::GetCachelineAlignFlag(int64_t dtypeBits, int64_t cacheline) const
{
    // 具备cachline对齐的条件：
    // 1）singleK大于cachline；
    // 2）非group场景；
    // 3）group场景，由于要满足kBL1与groupSize的对齐关系，因此需满足groupSize是cacheline的倍数或因子；
    bool cachelineAlignFlag = (basicBlockParam_.singleK * dtypeBits > cacheline * BITS_8) &&
                              (basicBlockParam_.groupSize == 0 ||
                               (basicBlockParam_.groupSize * dtypeBits % (cacheline * BITS_8) == 0 ||
                                cacheline * BITS_8 % (basicBlockParam_.groupSize * dtypeBits) == 0));
    return cachelineAlignFlag;
}
```

### 3.2 三个判定前提

**语义**：判断给定 dtype 与 cacheline 下，K 轴数据是否**具备** cache line 对齐的条件。注意这是「是否值得做对齐」的前置判定，而非「当前候选是否已对齐」——后者由剪枝阶段（§6）完成。

| 前提 | 条件 | 含义 |
|---|---|---|
| ① K 足够大 | `singleK * dtypeBits > cacheline * 8` | 单核 K 的数据量大于一个 cache line。否则 K 本身就比 cache line 小，对齐无意义（全载一次即可）。 |
| ② 非 group | `groupSize == 0` | 非 per-group 场景，K 切分无 groupSize 约束，直接认为可对齐。 |
| ③ group 兼容 | `groupSize * dtypeBits` 是 `cacheline * 8` 的倍数**或因子** | per-group 场景下，kBL1 需同时满足 groupSize 对齐与 cache line 对齐，故 groupSize 必须与 cache line 兼容（倍数或因子关系）。 |

> **为什么是「倍数或因子」**：若 `groupSize * dtypeBits` 是 cache line 的倍数，则每个 group 恰好占整数个 cache line，自然对齐；若 groupSize 是 cache line 的因子，则整数个 group 拼起来恰好凑满一个 cache line，也对齐。仅当两者既非倍数也非因子时（如 groupSize=48、cache line=128 元素），group 边界与 cache line 边界永远错开，无法同时满足两种对齐。

### 3.3 调用点

`GetCachelineAlignFlag` 在三个阶段被调用，分别用 `cacheLine`（256B）或 `minCacheLine`（128B）：

| 调用点 | 传入 cacheline | 用途 |
|---|---|---|
| `DoL1Tiling` 的 `stepKaMin`（`:565-570`） | `cacheLine`（256B） | A 矩阵 K 步长是否以 256B 为粒度 |
| `DoL1Tiling` 的 `stepKbMin`/`stepKbMinPruneLimit`（`:571-581`） | `cacheLine`（256B）/ `minCacheLine`（128B） | B 矩阵 K 步长是否以 cache line 为粒度（cube-bound 用 128B，mte2-bound 用 256B） |
| `GetInvalidFlagA16W4` 的 transB 分支（`:404`） | `minCacheLine`（128B） | kBL1 是否需 128B 对齐剪枝 |
| `GetInvalidFlagA16W4` 的 non-transB 分支（隐式） | `minCacheLine`（128B） | nBL1 是否需 128B 对齐剪枝 |
| `GetInvalidFlagA16W8` 的 transB 分支（`:443`） | `minCacheLine`（128B） | 同 W4 |

> **256B 与 128B 的分工**：步长枚举（§5）用严格的 256B 保证每个候选都主对齐；剪枝（§6）用宽松的 128B 进一步剔除次优候选。两者配合：枚举阶段保下限，剪枝阶段提上限。

---

## 4. baseK 的 Cache Line 对齐选取（`GetBaseK`）

### 4.1 设计意图

基本块的 `baseK`（L0 层 K 粒度）是 L1 切分 `kBL1 = baseK * stepKb` 的基础。若 `baseK` 本身就是 cache line 友好的，则任意 `stepKb` 倍数的 `kBL1` 都天然对齐。`GetBaseK` 从源头保证这一点。

### 4.2 实现

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:606-646`：

```cpp
int64_t WeightQuantBatchMatmulV2BasicBlockTiling::GetBaseK(int64_t baseM, int64_t baseN) const
{
    // baseK选取能开启L0 DB的最大值(由于baseM/baseN最大取值512，因此baseK最小取值32)
    // baseK满足32对齐，方便MTE2 cache line对齐
    int64_t baseK = std::max(FloorAlign(BASE_MK_LIMIT / std::max(baseM, baseN), UB_ALIGN_SIZE), UB_ALIGN_SIZE);
    // 对于per-group场景，要求baseK为groupSize的倍数或因子
    if (basicBlockParam_.groupSize > 0) {
        if (basicBlockParam_.groupSize > baseK) {
            // baseK满足groupSize的因子，且为32的倍数，便于cacheline对齐
            while (baseK > UB_ALIGN_SIZE && basicBlockParam_.groupSize % baseK > 0) {
                baseK -= UB_ALIGN_SIZE;
            }
        } else {
            // baseK不仅满足groupSize的倍数，同时考虑bubLoadSize需满足4-buffer最大载入量
            baseK = baseK / basicBlockParam_.groupSize * basicBlockParam_.groupSize;
            int64_t alignSize = basicBlockParam_.bDtypeBits == BITS_4 && basicBlockParam_.weightNzFlag ?
                                    A16W4_MAX_BUB_ELEM_SIZE_NZ : A16W4_MAX_BUB_ELEM_SIZE_ND;
            while (alignSize % basicBlockParam_.groupSize == 0 && baseK > basicBlockParam_.groupSize &&
                   alignSize % baseK > 0) {
                baseK -= basicBlockParam_.groupSize;
            }
        }
        baseK = std::min(FloorAlign(CeilAlign(basicBlockParam_.kSize, BLOCK_CUBE), basicBlockParam_.groupSize), baseK);
        return baseK;
    }

    // 对于非per-group场景，要求baseK为256的因子，便于kL1 cacheline对齐
    if (baseK >= BASE_K_LIST[0]) {
        baseK = FloorAlign(baseK, BASE_K_LIST[0]);
    } else if (baseK > 0 && BASE_K_LIST[0] % baseK > 0) {
        for (const auto& tmpBaseK : BASE_K_LIST) {
            if (baseK >= tmpBaseK) {
                baseK = tmpBaseK;
                break;
            }
        }
    }
    baseK = std::min(CeilAlign(basicBlockParam_.kSize, BLOCK_CUBE), baseK);
    return baseK;
}
```

### 4.3 两种场景的对齐策略

| 场景 | 对齐要求 | 机制 |
|---|---|---|
| **非 per-group** | `baseK` 为 256（cache line）的**因子** | `BASE_K_LIST = {256,128,64,32,16}`：优先对齐到 256，否则取列表中不大于默认值的最大项。这些值都是 256 的因子，保证 `kBL1 = baseK·stepKb` 易于凑成 256B 倍数。 |
| **per-group** | `baseK` 为 `groupSize` 的**倍数或因子** | groupSize > baseK 时，baseK 取 groupSize 的因子（且 32 倍数）；groupSize ≤ baseK 时，baseK 取 groupSize 的倍数。groupSize 与 cache line 的兼容性由 `GetCachelineAlignFlag`（§3）兜底。 |

### 4.4 `UB_ALIGN_SIZE = 32` 的兜底作用

`UB_ALIGN_SIZE = 32`（`basic_block_tiling.h:31`）是 UB 搬运的最小对齐粒度。`GetBaseK` 的注释明确指出「32 对齐，方便 MTE2 cache line 对齐」——32B 是 256B cache line 的 1/8、128B minCacheLine 的 1/4。即使 baseK 取到最小值 16（元素），在 FP16（2B/元素）下为 32B，也至少满足 UB 对齐，且是 cache line 的因子，可由 stepKb 凑齐。

> **因子链的妙处**：`BASE_K_LIST = {256,128,64,32,16}` 是一条「逐级减半」的因子链（每项是前项的因子）。这意味着无论 `stepKb` 取何值，`kBL1 = baseK·stepKb` 都能整除 256（cache line），从而保证 cache line 对齐。这是非 group 场景下「baseK 即对齐」的根本保障。

---

## 5. L1 切分的 Cache Line 步长枚举（`DoL1Tiling`）

### 5.1 整体逻辑

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:557-604` 的 `DoL1Tiling` 遍历 `(stepKa, stepKb)` 组合，为每个合法组合计算 L1 参数、剪枝、估算 MTE2 搬运量后入解集。cache line 对齐体现在**步长的最小值与递增粒度**上：

```cpp
void WeightQuantBatchMatmulV2BasicBlockTiling::DoL1Tiling(bool isCubeBoundSolution)
{
    int64_t stepKMax = CeilDiv(basicBlockParam_.singleK, basicBlockParam_.basicBlock.baseK);
    // A非转置且非group场景，kAL1以cachline为粒度遍历
    int64_t stepKaMin = !basicBlockParam_.transA &&
                                GetCachelineAlignFlag(basicBlockParam_.aDtypeBits, platformParam_.cacheLine) ?
                            std::min(CeilDiv(platformParam_.cacheLine,
                                             static_cast<int64_t>(basicBlockParam_.basicBlock.baseK * aByteSize_)),
                                     stepKaMax) :
                            1;
    int64_t stepKbMinPruneLimit = std::min(
        CeilDiv(isCubeBoundSolution ? platformParam_.minCacheLine : platformParam_.cacheLine,
                static_cast<int64_t>(basicBlockParam_.basicBlock.baseK * bByteSize_)),
        stepKMax);
    stepKbMinPruneLimit = basicBlockParam_.groupSize > 0 && basicBlockParam_.transB ?
                              DownwardFactor(stepKbMinPruneLimit, stepKMax) :
                              stepKbMinPruneLimit;
    const int64_t stepKbMin = basicBlockParam_.transB && !basicBlockParam_.weightNzFlag &&
                                      GetCachelineAlignFlag(basicBlockParam_.bDtypeBits, platformParam_.cacheLine) ?
                                  stepKbMinPruneLimit :
                                  1;
    // ...
    for (int64_t stepKaTmp = stepKaMin; stepKaTmp <= stepKaMax; stepKaTmp += stepKaMin) {
        // ...
        for (int64_t stepKbTmp = stepKbMin; stepKbTmp <= stepKbMax; stepKbTmp += stepKbMin) {
            // 枚举 (stepKa, stepKb) 候选，每个候选至少 cache line 对齐
        }
    }
}
```

### 5.2 stepKa：A 矩阵的 K 步长

| 条件 | `stepKaMin` | 含义 |
|---|---|---|
| A 非转置 **且** `GetCachelineAlignFlag(aDtypeBits, 256B)` 为真 | `CeilDiv(256B, baseK·aByteSize)`（封顶 stepKaMax） | 以 256B cache line 为粒度枚举，保证 `kAL1 = baseK·stepKa` 是 256B 的整数倍 |
| 其他（A 转置，或不具备对齐条件） | 1 | 不强制对齐，逐个枚举 |

> A 矩阵始终用 256B（不做 cube/mte2 区分），因为 A 通常比 B 大（A16），其 MTE2 带宽更充裕，严格对齐即可。

### 5.3 stepKb：B 矩阵的 K 步长（cube-bound 与 mte2-bound 的分水岭）

`stepKbMinPruneLimit` 根据 `isCubeBoundSolution` 区分粒度：

```cpp
int64_t stepKbMinPruneLimit = std::min(
    CeilDiv(isCubeBoundSolution ? platformParam_.minCacheLine : platformParam_.cacheLine,
            static_cast<int64_t>(basicBlockParam_.basicBlock.baseK * bByteSize_)),
    stepKMax);
```

| 解类型 | 对齐粒度 | 原因 |
|---|---|---|
| **cube-bound** | `minCacheLine`（128B，宽松） | 立方体不是瓶颈，MTE2 有余量，放宽到 128B 多枚举候选，可能找到 L0 切分更优的解 |
| **mte2-bound** | `cacheLine`（256B，严格） | MTE2 是瓶颈，每一点带宽浪费都直接拖累性能，必须严格 256B 对齐 |

随后 per-group transB 场景用 `DownwardFactor` 进一步向下取 `stepKMax` 的最大因子：

```cpp
stepKbMinPruneLimit = basicBlockParam_.groupSize > 0 && basicBlockParam_.transB ?
                          DownwardFactor(stepKbMinPruneLimit, stepKMax) :
                          stepKbMinPruneLimit;
```

`DownwardFactor`（`basic_block_tiling.cpp:19-31`）从 `stepKbMinPruneLimit` 递减找到能整除 `stepKMax` 的最大值，保证 `kBL1` 能整除 K（无 K 尾块）或为 groupSize 的因子，避免 group 跨 vector 切分。

最终的 `stepKbMin` 仅在 B 转置 ND 且具备对齐条件时启用上述粒度，否则为 1（逐个枚举）。

### 5.4 stepKb 上限的 per-group transB 小 K 截断

```cpp
int64_t stepKbMaxPruneLimit = basicBlockParam_.groupSize > 0 && basicBlockParam_.transB && stepKMax <= 6L ?
                                  std::min(stepKMax, 6L) :
                                  CeilDiv(stepKMax, BUFF_NUM_2);
```

per-group transB 场景下 K 较小（`stepKMax <= 6`）时，cache line 利用率低、OSTD 使用量高，MTE2 效率极差。此处将 stepKb 上限截断到 6（受 issue queue 深度限制），强制提供 kBL1 全载或近全载解，避免小 K 下频繁的 MTE2 小 load 劣化带宽。

### 5.5 步长枚举总结

| 步长 | 对齐粒度 | cube/mte2 区分 | 条件 |
|---|---|---|---|
| **stepKa** | `cacheLine`（256B） | **无区分**——始终 256B | A 非转置且 `GetCachelineAlignFlag(aDtypeBits, 256B)` |
| **stepKb**（cube-bound） | `minCacheLine`（128B，宽松） | 是 | B 转置 ND 且 `GetCachelineAlignFlag(bDtypeBits, 256B)` |
| **stepKb**（mte2-bound） | `cacheLine`（256B，严格） | 是 | 同上 |

> 这两个 `min` 保证了枚举出的每个 `(stepKa, stepKb)` 候选都至少是 cache line 对齐的，避免在不可对齐的候选上浪费枚举空间与剪枝开销。

---

## 6. Cache Line 对齐剪枝（`GetInvalidFlag*`）

### 6.1 剪枝原则

即便步长枚举保证了主对齐，仍需进一步剪枝：当具备 cache line 对齐条件时，若某个候选的 `kBL1`（或 `nBL1`）**既非对齐又非全载**，则剪掉。因为：

- **非对齐**：MTE2 搬运时 cache line 跨界，引入额外 HBM 读取。
- **全载**（`kBL1 >= singleK`）：只搬一次，不对齐的影响可忽略。
- **非全载且非对齐**：每个 K 步都产生 cache line 浪费，严重拖累性能。

### 6.2 A16W4 的剪枝（`GetInvalidFlagA16W4`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:372-434`，ND per-group 场景：

**transB 分支（K 为内轴，剪 kBL1）**（`:400-410`）：

```cpp
if (basicBlockParam_.transB) {
    // 当singleK大于minCacheline且groupSize为minCacheline的倍数或因子时，kBL1具备minCacheline对齐的条件，
    // 此时剪枝掉非全载并且非对齐情况
    invalidFlag = invalidFlag ||
                  (GetCachelineAlignFlag(basicBlockParam_.bDtypeBits, platformParam_.minCacheLine) &&
                   (basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK *
                    basicBlockParam_.bDtypeBits) %
                           (platformParam_.minCacheLine * BITS_8) >
                       0 &&
                   basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK <
                       basicBlockParam_.singleK);
    // ... 后续 groupSize 非 64 对齐的 groupPairSize 约束 ...
}
```

**非 transB 分支（N 为内轴，剪 nBL1）**（`:422-431`）：

```cpp
} else {
    invalidFlag = invalidFlag || ((basicBlockParam_.singleN * basicBlockParam_.bDtypeBits >
                                   platformParam_.minCacheLine * BITS_8) &&
                                  (basicBlockParam_.l1Param.stepN * basicBlockParam_.basicBlock.baseN *
                                   basicBlockParam_.bDtypeBits) %
                                          (platformParam_.minCacheLine * BITS_8) >
                                      0 &&
                                  basicBlockParam_.l1Param.stepN * basicBlockParam_.basicBlock.baseN <
                                      basicBlockParam_.singleN);
}
```

两分支结构一致，区别仅在剪枝对象：transB 剪 `kBL1 = stepKb·baseK`，非 transB 剪 `nBL1 = stepN·baseN`。剪枝条件均为三段式的「具备对齐条件 && 非对齐 && 非全载」。

### 6.3 A16W8 的剪枝（`GetInvalidFlagA16W8`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp:436-483`，ND per-group 场景与 W4 同构：

```cpp
if (basicBlockParam_.transB) {
    invalidFlag = invalidFlag ||
                  (GetCachelineAlignFlag(basicBlockParam_.bDtypeBits, platformParam_.minCacheLine) &&
                   (basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK *
                    basicBlockParam_.bDtypeBits) %
                           (platformParam_.minCacheLine * BITS_8) >
                       0 &&
                   basicBlockParam_.l1Param.stepKb * basicBlockParam_.basicBlock.baseK <
                       basicBlockParam_.singleK);
} else {
    invalidFlag = invalidFlag || ((basicBlockParam_.singleN * basicBlockParam_.bDtypeBits >
                                   platformParam_.minCacheLine * BITS_8) &&
                                  (basicBlockParam_.l1Param.stepN * basicBlockParam_.basicBlock.baseN *
                                   basicBlockParam_.bDtypeBits) %
                                          (platformParam_.minCacheLine * BITS_8) >
                                      0 &&
                                  basicBlockParam_.l1Param.stepN * basicBlockParam_.basicBlock.baseN <
                                      basicBlockParam_.singleN);
}
```

A16W8 非 group 非 transB 场景另有 32B UB 对齐约束（`UB_ALIGN_SIZE`），此处不展开。

### 6.4 剪枝流程图

```
候选 (stepKa, stepKb)
   │
   ▼
GetCachelineAlignFlag(bDtypeBits, minCacheLine)?  ──否──▶ 不剪（无对齐条件，全保留）
   │是
   ▼
kBL1 % minCacheLine == 0?  ──是──▶ 不剪（已对齐）
   │否
   ▼
kBL1 >= singleK?  ──是──▶ 不剪（全载，只搬一次）
   │否
   ▼
剪枝（非对齐且非全载，每步浪费带宽）
```

### 6.5 cube-bound 解的 kBL1 最小载入量剪枝

除上述 minCacheLine 对齐剪枝外，综合剪枝入口 `GetInvalidFlag`（`:485-514`）对 **cube-bound 解**额外施加一道与 cache line 利用率相关的 kBL1 下限约束（`:505-510`）：

```cpp
// NK-per-group且groupSize非64对齐场景，cube-bound选解阶段去除kBL1过小（小于512）的解以保证MTE2效率
invalidFlag = invalidFlag ||
              (isCubeBoundSolution && !basicBlockParam_.weightNzFlag && basicBlockParam_.transB &&
               basicBlockParam_.groupSize > GROUP_SIZE_64 && basicBlockParam_.groupSize % GROUP_SIZE_64 > 0 &&
               basicBlockParam_.basicBlock.baseK * basicBlockParam_.l1Param.stepKb <
                   std::min(512L, basicBlockParam_.kSize));
```

**触发条件**：cube-bound 解 + weight ND（非 NZ）+ transB（NK 布局）+ per-group + groupSize > 64 且非 64 对齐。

**语义**：groupSize 非 64 对齐时，VF 中跨 group 计算需额外 96 元素重叠区（见 `GetUbLoadSize` 的 `groupSize + 96` 处理），kBL1 过小会导致 cache line 利用率极低且 OSTD 占用过高。此约束强制 cube-bound 解的 `kBL1 ≥ min(512, kSize)`——512 元素在 FP16 下为 1024B = 4 个 256B cache line，保证每次 MTE2 至少搬运若干完整 cache line。

> 这与 §5.3 中 cube-bound 放宽 stepKb 到 128B 的策略并不矛盾：128B 是「枚举粒度」放宽（多枚举候选），而此处的 512 元素下限是「剪枝门槛」收窄（剔除过小候选）。前者扩大搜索空间，后者保证搜索空间内的解都有足够的 MTE2 突发量。

---

## 7. MTE2-bound 解排序中的 Cache Line 偏好

经过判定、选取、枚举、剪枝后，合法候选进入解集。`CompareMTE2BoundResult*` 系列比较器在合法解中进一步**优先选 cache line 对齐的**。比较器以 `CACHELINE_SIZE = 256`（`basic_block_tiling.h:35`）为对齐判定基准。

### 7.1 A16W4 B 优先 ND（`CompareMTE2BoundResultA16W4PriorBND`）

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h:219-275`，优先级：

| 级 | 准则 | 代码 | 优化目标 |
|---|---|---|---|
| 1 | **B 内轴 cache line（256B）对齐** | `innerSizeB1 * bDtypeBits % (CACHELINE_SIZE*8) == 0` | 避免 B 的 MTE2 cache line 跨界浪费 |
| 2 | per-group NK 且 scale 内轴 < cache line 时优先 K 全载 | `PreferFullloadKInPergroupNKLessCacheline` | 避免小 K 下 scale/offset 的 MTE2 性能劣化 |
| 3 | 更大 `bL1LoadSize` | — | B 的 MTE2 突发效率 |
| 4 | **A 内轴 cache line 对齐** | `innerSizeA1 * aDtypeBits % (CACHELINE_SIZE*8) == 0` | A 的 MTE2 带宽 |
| 5 | 更高 `mte2BWRatio` | — | 接近 cube-bound，L0 切分好 |
| 6 | 更大 `al1LoadSize` | — | A 的 MTE2 效率 |

第 1 级的核心代码（`:226-235`）：

```cpp
// 1）优先保证B矩阵内轴不全载场景下cacheline对齐
if (innerSizeB1 * param1.bDtypeBits % (CACHELINE_SIZE * BITS_8) == 0 &&
    (innerSizeB2 * param2.bDtypeBits % (CACHELINE_SIZE * BITS_8) > 0 &&
     innerSizeB2 != GetBFullInnerSize(param2))) {
    return true;
}
```

> 注意第 1 级有个「不全载」限定（`innerSizeB2 != GetBFullInnerSize`）：全载的解即便不对齐也只搬一次，影响可忽略，不因对齐性而劣化排序。这与 §6 的剪枝逻辑一脉相承。

### 7.2 A16W4 A 优先（`CompareMTE2BoundResultA16W4PriorA`）

`basic_block_tiling.h:323-382`，优先级：

| 级 | 准则 | 优化目标 |
|---|---|---|
| 1 | **A 内轴 cache line 对齐** | A 的 MTE2 带宽 |
| 2 | per-group NK 且 scale 内轴 < cache line 时优先 K 全载 | scale/offset MTE2 性能 |
| 3 | `al1LoadSize` 达 `MIN_A1_MTE2_LOAD_SIZE*8`（32KB）阈值 | A 的 MTE2 最小载入量 |
| 4 | **B 内轴 cache line 对齐（仅 ND）** | B 的 MTE2 带宽 |
| 5 | 更高 `mte2BWRatio` | L0 切分质量 |
| 6 | 更大 `bL1LoadSize` | B 的 MTE2 效率 |

> PriorA 把 A 的对齐提到第 1 级，PriorB（ND）把 B 的对齐提到第 1 级。分派依据是 `bSize vs aSize`：B 大走 PriorB（优先保 B），A 大走 PriorA（优先保 A）——谁的数据量大，谁的 MTE2 带宽就更关键，就优先保谁的对齐。

### 7.3 `PreferFullloadKInPergroupNKLessCacheline`

`basic_block_tiling.h:189-217`，这是一个与 cache line 直接相关的特殊偏好：

```cpp
static bool PreferFullloadKInPergroupNKLessCacheline(const BasicBlockParam& param1, const BasicBlockParam& param2,
                                                     bool& result)
{
    // Early return not weightND pergroup nk
    if (param1.weightNzFlag || param1.groupSize <= 0 || !param1.transB) { return false; }

    // Calculate groupNum
    const int64_t groupNum = CeilDiv(param1.kSize, param1.groupSize);
    if (groupNum * param1.aDtypeBits >= (CACHELINE_SIZE * BITS_8)) { return false; }
    // ...
}
```

**触发条件**：weight ND per-group transB（NK 布局）且 scale/offset 的内轴（`groupNum = CeilDiv(kSize, groupSize)` 个 group）数据量 **小于一个 cache line**（256B）。

**语义**：当 scale/offset 内轴小于 cache line 时，每个 K 步的 scale/offset MTE2 都无法占满一个 cache line，带宽极差。此时优先选 **K 全载**（`innerSizeScale == groupNum`）的解——全载时 scale/offset 只搬一次，规避了非对齐的反复浪费。

### 7.4 NZ 场景不比较 cache line

A16W4 PriorB 的 NZ 分支（`CompareMTE2BoundResultA16W4PriorBNZ`，`:277-312`）**不比较 cache line 对齐**，而是直接以 `bubLoadSize` 为第一优先级。因为 NZ（FRACTAL_NZ）格式本身已按 16（`BLOCK_CUBE`）对齐，cache line 对齐性由格式保证，无需额外比较。

### 7.5 A16W8 解排序不直接比较 cache line

与 A16W4 形成鲜明对比，`CompareMTE2BoundResultA16W8`（`basic_block_tiling.h:401-435`）**不直接比较 cache line 对齐**，其优先级为：

| 级 | 准则 | 优化目标 |
|---|---|---|
| 1 | 更大 `mDim * nDim`（分核数） | 并行度 |
| 2 | 更高 `mte2BWRatio` | MTE2 综合带宽效率 |
| 3 | 更大尾块 `bl1TailSize` / `al1TailSize`（按 bSize vs aSize 分派） | 减少尾块 MTE2 浪费 |

**原因**：A16W8 的 weight 为 8-bit，256B cache line 可容纳 256 个元素，cache line 对齐条件天然更易满足（baseK 取 32 的倍数时，`32 × 1B = 32B` 已是 cache line 因子）。因此 A16W8 的瓶颈不在 cache line 对齐本身，而在尾块大小与 mte2BWRatio。其中第 3 级比较尾块大小，本质上是间接优化 cache line 利用率——尾块越大，末尾 cache line 的有效填充率越高。

> **A16W4 vs A16W8 对齐策略差异**：A16W4（4-bit）cache line 容纳 512 元素，对齐条件苛刻，需在排序中显式比较；A16W8（8-bit）容纳 256 元素，对齐条件宽松，改用尾块大小间接保证。两者都通过 §6 的剪枝阶段保证 minCacheLine 对齐的下限，区别仅在排序阶段的显式/隐式处理。

---

## 8. `weightL2Cacheable` 与 Cache Line 的关系

### 8.1 判定逻辑

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:248-259` 中的 `ComputeCubeSplit` 在高性能场景下设置 `weightL2Cacheable`：

```cpp
void WeightQuantBatchMatmulV2TilingAS::ComputeCubeSplit(bool highPerfFlag)
{
    tilingData_->aPreloadSize = 0;
    if (highPerfFlag) {
        ComputeHighPerfSceneCubeSplit();
        // m方向有切分场景或非cacheline对齐，启用缓存
        int32_t minCacheLine = 128; // 缓存大小128B，对应4bit为128个元素
        if (weightMxFp4Flag_ || weightInt4Flag_) {
            minCacheLine = 256;     // 缓存大小128B，对应4bit为256个元素
        }
        tilingData_->weightL2Cacheable = tilingData_->cubeNumBlocksM > 1 || tilingData_->kSize % minCacheLine != 0;
        return;
    }
    tilingData_->weightL2Cacheable = 1; // 默认开启l2缓存功能
}
```

### 8.2 两个开启条件

| 条件 | 含义 | Cache Line 角色 |
|---|---|---|
| `cubeNumBlocksM > 1` | M 方向有核间切分，多核复用同一列 weight | L2 复用收益（与对齐无关） |
| `kSize % minCacheLine != 0` | **K 不按 cache line 对齐** | 非对齐导致 cache line 碎片，开 L2 缓存有效部分规避浪费 |

**第二个条件是纯 cache line 驱动的**：当 K 不是 minCacheLine（128B 物理粒度）的整数倍时，MTE2 搬运 weight 的末尾 cache line 只含部分有效数据。开启 L2 Cache 后，这部分有效数据被缓存，后续核重复读时可命中 L2，避免反复穿透到 HBM 读半个 cache line。

### 8.3 minCacheLine 的 dtype 适配

```cpp
int32_t minCacheLine = 128;             // 8-bit: 128 元素 = 128B
if (weightMxFp4Flag_ || weightInt4Flag_) {
    minCacheLine = 256;                 // 4-bit: 256 元素 = 128B
}
```

两者对应的物理 cache line 都是 128B（`MIN_CACHE_LINE_V100`），只是按元素计数不同：8-bit 下 128 元素 = 128B，4-bit 下 256 元素 = 128B。`kSize % minCacheLine` 判定的是「K 元素数是否是 128B 的整数倍」。

### 8.4 与基本块求解器对齐机制的关系

| 机制 | 作用层 | 粒度 | 目标 |
|---|---|---|---|
| `weightL2Cacheable` | Adaptive Split 路径（N-first/CMCT） | minCacheLine（128B） | K 非对齐时开 L2 缓存规避碎片 |
| `GetCachelineAlignFlag` + 剪枝 | BasicBlock 求解器（RegBase 共用） | cacheLine（256B）/ minCacheLine（128B） | 选 K 对齐的 L1 切分，从源头避免碎片 |

两者互补：Adaptive Split 路径用 L2 缓存「兜底」非对齐场景；BasicBlock 求解器则「治本」地优先选对齐解。当走 BasicBlock 路径时，对齐性已由求解器保证，`weightL2Cacheable` 主要由 `cubeNumBlocksM > 1`（复用收益）驱动。

---

## 9. A 预加载的 Cache Line 对齐

### 9.1 aPreloadSize 的对齐粒度

`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp:779-795`：

```cpp
void WeightQuantBatchMatmulV2TilingAS::SetPreLoad()
{
    // ... 准入条件：mSize < 512 且 aSize < 各核 AL1 总容量 ...
    if (matmulInfoPtr_->mSize < 512 && aSize < tilingData_->cubeNumBlocksM * tilingData_->cubeNumBlocksN * aL1MaxSize) {
        tilingData_->aPreloadSize = ops::CeilAlign(
            ops::CeilDiv(static_cast<uint64_t>(matmulInfoPtr_->mSize * matmulInfoPtr_->kSize),
                         static_cast<uint64_t>(tilingData_->cubeNumBlocksN * tilingData_->cubeNumBlocksBlocksM)),
            static_cast<uint64_t>(64)); // 64 表示128B的cacheline对齐
    }
}
```

### 9.2 对齐含义

- `aPreloadSize`：每核预载的 A 元素数。
- `CeilAlign(..., 64)`：向上对齐到 64 个元素。因 aDtype 为 FP16/BF16（2 字节/元素），64 元素 = 128 字节 = `MIN_CACHE_LINE_V100`（128B）。
- 注释「64 表示128B的cacheline对齐」即此意：预加载的 A 块按最小 cache line（128B）对齐。

### 9.3 为何用 128B 而非 256B

预加载是 AIC 侧 `DataCopyPad` 单次搬运，且 A 常驻 L1 后不再经 L2。128B（minCacheLine）对齐已足以保证 MTE2 不跨界，且比 256B 更宽松，减少对齐填充的元素浪费。这与基本块求解器中 A 用 256B 严格对齐不冲突——预加载是 Adaptive Split 路径的独立机制，走 BasicBlock 路径时由求解器的 stepKa 256B 粒度保证。

---

## 10. 端到端视角：Cache Line 对齐的全流程

下图展示一次基本块求解中 cache line 对齐如何贯穿五道关卡：

```
输入：singleM, singleN, singleK, groupSize, dtypeBits, transA, transB
  │
  ▼
① GetCachelineAlignFlag(dtypeBits, cacheLine/minCacheLine)
  │   判定 K 轴是否「值得」做对齐（K 够大 + group 兼容）
  │
  ▼
② GetBaseK(baseM, baseN)
  │   选取 baseK 为 256 的因子（非 group）或 groupSize 的倍数/因子（group）
  │   从源头保证 kBL1 = baseK·stepKb 易于 cache line 对齐
  │
  ▼
③ DoL1Tiling：以 cache line 为步长枚举 (stepKa, stepKb)
  │   stepKaMin = 256B 粒度（A 非转置且可对齐）
  │   stepKbMin = 128B(cube)/256B(mte2) 粒度（B 转置 ND 且可对齐）
  │   每个候选至少主对齐
  │
  ▼
④ GetInvalidFlag → GetInvalidFlagA16W4/A16W8：剪枝非对齐且非全载
  │   具备 minCacheLine 对齐条件时，剪掉 kBL1/nBL1 非对齐且 < singleK 的候选
  │   cube-bound NK-per-group 非 64 对齐时，另剪 kBL1 < min(512, kSize) 的候选
  │
  ▼
⑤ CompareMTE2BoundResult*：合法解中优先选对齐的
  │   A16W4 PriorB(ND): ① B 内轴 256B 对齐 → ... → ④ A 内轴对齐
  │   A16W4 PriorA:     ① A 内轴 256B 对齐 → ... → ④ B 内轴对齐(ND)
  │   A16W8:            不直接比对齐，改比 mte2BWRatio + 尾块大小（间接保 cache line 利用率）
  │   PreferFullloadKInPergroupNKLessCacheline: scale 内轴 < cache line 时优先 K 全载
  │
  ▼
输出：cache line 对齐友好的 (baseM, baseN, baseK, stepKa, stepKb)
```

### 10.1 各关卡的对齐粒度对照

| 关卡 | A 矩阵 | B 矩阵 | 备注 |
|---|---|---|---|
| ① 判定 | cacheLine(256B) | cacheLine(256B) / minCacheLine(128B) | 判定是否值得对齐 |
| ② baseK 选取 | 256 的因子（非 group） | 同 baseK（共享） | baseK 对 A/B 一致 |
| ③ 步长枚举 | cacheLine(256B) | minCacheLine(128B, cube) / cacheLine(256B, mte2) | A 始终 256B |
| ④ 剪枝 | — | minCacheLine(128B) | 剪 kBL1(transB) 或 nBL1(非transB) |
| ⑤ 排序 | cacheLine(256B) | cacheLine(256B) | 比较器用 `CACHELINE_SIZE` |

### 10.2 与 L2 Cache 的协作

Cache line 是 L2 Cache 的最小寻址单元。Host 侧 Tiling 的对齐机制与 L2 Cache 策略形成双重保障：

- **对齐的解**：MTE2 搬运 N 个 cache line，每个 100% 有效，L2 命中时带宽达 5.4 TB/s（`L2_BW_V100`）。
- **非对齐的解**：首尾 cache line 浪费，但 `weightL2Cacheable` 开启时 L2 缓存有效部分，后续复用以 L2 带宽进行，缓解浪费。
- **最坏情况**：非对齐且 L2 未命中，穿透到 HBM（1.6 TB/s），带宽最差。

> 详见 [arch35 L2 Cache 详细介绍](arch35_l2_cache.md) §7「Cache Line 对齐剪枝」、§4「Host 侧 L2 缓存判定逻辑」。

---

## 11. 关键代码索引

### 11.1 常量与平台参数

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 38 | `MIN_CACHE_LINE_V100 = 128` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 39 | `CACHE_LINE_V100 = 256` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 98-101 | `PlatformParam` 填充（`cacheLine`/`minCacheLine`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 31 | `UB_ALIGN_SIZE = 32` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 35 | `CACHELINE_SIZE = 256` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 40 | `BASE_K_LIST = {256,128,64,32,16}` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 42-56 | `PlatformParam` 结构（含 `cacheLine`、`minCacheLine`） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 24 | `BITS_8 = 8`（字节→比特换算，贯穿所有对齐条件表达式） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 25 | `BITS_4 = 4`（4-bit weight 标识，A16W4/A16W8 分派） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 29 | `BASE_MK_LIMIT = 256×64`（baseM·baseK 上限，`GetBaseK` 反算依据） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 33 | `BLOCK_CUBE = 16`（Cube 基本块最小对齐粒度） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 38 | `GROUP_SIZE_64 = 64`（groupSize 64 对齐判定阈值） |

### 11.2 对齐判定与选取

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 19-31 | `DownwardFactor`（per-group transB 因子取整） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 262-273 | `GetCachelineAlignFlag`（cache line 对齐判定） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 606-646 | `GetBaseK`（baseK 的 cache line 对齐选取） |

### 11.3 步长枚举与剪枝

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 557-604 | `DoL1Tiling`（cache line 步长枚举） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 565-570 | `stepKaMin`（A 的 256B 粒度） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 571-581 | `stepKbMin`/`stepKbMinPruneLimit`（B 的 128B/256B 区分） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 584-586 | `stepKbMaxPruneLimit`（per-group transB 小 K 截断到 6） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 372-434 | `GetInvalidFlagA16W4`（A16W4 cache line 剪枝） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 436-483 | `GetInvalidFlagA16W8`（A16W8 cache line 剪枝） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 485-514 | `GetInvalidFlag`（综合剪枝入口） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 505-510 | cube-bound kBL1 ≥ min(512, kSize) 下限约束（NK-per-group 非 64 对齐场景） |

### 11.4 解排序中的 cache line 偏好

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 189-217 | `PreferFullloadKInPergroupNKLessCacheline`（scale 内轴 < cache line 时优先 K 全载） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 219-275 | `CompareMTE2BoundResultA16W4PriorBND`（B 优先 ND，① B 对齐 → ④ A 对齐） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 277-312 | `CompareMTE2BoundResultA16W4PriorBNZ`（B 优先 NZ，不比对齐） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 323-382 | `CompareMTE2BoundResultA16W4PriorA`（A 优先，① A 对齐 → ④ B 对齐） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 442-449 | `CompareMTE2BoundResult`（按 dtype 分派比较器） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 401-435 | `CompareMTE2BoundResultA16W8`（A16W8 排序，不直接比对齐，改比尾块大小） |

### 11.5 weightL2Cacheable 与 A 预加载

| 文件 | 行号 | 内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 253-258 | `weightL2Cacheable` 的 cache line 判定 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | 779-795 | `aPreloadSize` 的 128B（64 元素）对齐 |

---

## 12. 设计要点总结

1. **两级粒度**：主 cache line（256B）用于严格场景（mte2-bound、A 矩阵、比较器），最小 cache line（128B）用于宽松场景（cube-bound 剪枝、weightL2Cacheable 判定、A 预加载）。
2. **五道关卡层层保障**：判定（值得对齐）→ 选取（baseK 因子链）→ 枚举（步长粒度）→ 剪枝（剔非对齐非全载）→ 排序（优先对齐解），从源头到选解全程嵌入 cache line 对齐。
3. **「倍数或因子」兼容性**：per-group 场景下，groupSize 与 cache line 需满足倍数或因子关系，否则 group 边界与 cache line 边界永远错开，无法同时满足两种对齐。
4. **「非对齐且非全载」剪枝原则**：非对齐的 kBL1 每步浪费带宽，但全载时只搬一次可忽略，故仅剪「非对齐且非全载」的候选。
5. **cube-bound 宽松、mte2-bound 严格**：cube-bound 的 stepKb 放宽到 128B 多枚举候选，mte2-bound 的 stepKb 严格 256B 保带宽。
6. **A/B 对齐优先级随数据量分派**：`bSize > aSize` 走 PriorB（先保 B 对齐），反之走 PriorA（先保 A 对齐）——谁数据量大谁带宽关键。
7. **小 K 场景的 K 全载偏好**：scale/offset 内轴 < cache line 时，每步 MTE2 都无法占满 cache line，优先选 K 全载解规避反复浪费。
8. **与 L2 Cache 互补**：对齐机制「治本」选对齐解，`weightL2Cacheable`「兜底」缓存非对齐碎片，双重保障 MTE2 带宽。
9. **`BITS_8` 统一量纲**：cache line 以字节为单位、dtype 以比特/元素为单位，所有对齐条件表达式统一写 `cacheline * BITS_8` 将字节换算为比特，与 `innerSize * dtypeBits` 同量纲取模比较。
10. **A16W4 显式比、A16W8 隐式保**：A16W4（4-bit）cache line 容纳 512 元素，对齐条件苛刻，排序中显式比较 cache line 对齐；A16W8（8-bit）容纳 256 元素，对齐条件宽松，排序改比尾块大小间接保证 cache line 利用率。两者均经 §6 剪枝保证 minCacheLine 对齐下限。
11. **cube-bound kBL1 下限约束**：cube-bound 解的 stepKb 虽放宽到 128B 枚举，但对 NK-per-group 非 64 对齐场景施加 `kBL1 ≥ min(512, kSize)` 下限，剔除 MTE2 突发量过小的候选——枚举放宽与剪枝收窄配合，兼顾搜索空间与解质量。

---

## 13. 相关文档

- [arch35 平台总览](arch35_overview.md)：算子公式、反量化原理、硬件层级、Tiling 路径整体认知。
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)：L2 cache 硬件参数、`weightL2Cacheable` 开关、L2 带宽建模、§7「Cache Line 对齐剪枝」。
- [arch35 MTE2 Bound 详细介绍](arch35_mte2_bound.md)：MTE2 带宽建模、cube-bound 与 mte2-bound 区分、§6「L1 切分中的 cache line 步长」。
- [arch35 基本块表详细介绍](arch35_basic_block_table.md)：基本块表生成、`GetBaseK` 的 cache line 对齐、mte2-bound 排序中的对齐偏好。
- [arch35 A 预加载详细介绍](arch35_a_preload.md)：`aPreloadSize` 的 128B cache line 对齐。
- [arch35 N-first 策略详细介绍](arch35_n_first_strategy.md)：`weightL2Cacheable` 与 cache line 的关系、iterateOrder 与 L2 复用。
- [arch35 L1 详细介绍](arch35_l1.md)：L1 缓冲布局、`GetCachelineAlignFlag` 在 L1 tiling 中的应用。
