# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（BasicBlock 基础块表）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上 **Host 侧 Tiling 求解器所使用的「基础块表（BasicBlock Table）」** 的专题分析。
>
> 基础块表是一份**编译期 `constexpr` 生成**的候选基础块形状表，每一项形如 `{baseM, baseN, baseK, mte2BW, mte2MinBW, mte2BWRatio}`，并附带一套基于 HBM/L2 带宽与 Cube 吞吐的**带宽建模常量**。它在运行期被 `WeightQuantBatchMatmulV2BasicBlockTiling` 求解器消费，用于在给定 `(M, N, K)` 与分核方式下，从候选集中挑选一组「既能整除单核 shape、又能让 MTE2 带宽供养 Cube 计算（cube-bound）」的最佳 `(baseM, baseN, baseK)`。
>
> 本文从「命名辨析 → 数据结构 → 编译期表生成 → 带宽建模 → 表内容与组织 → 运行期消费流程 → baseK 重算 → 兜底再生 → 与其他模块的关系」逐层展开，旨在让读者建立对基础块表「是什么、怎么生成、怎么用」的完整认知。
>
> 相关源码位置：
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h`：基础块表定义 + 带宽建模常量 + 编译期生成模板（**本文主角**）
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h/.cpp`：基础块 Tiling 求解器，消费基础块表
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.h/.cpp`：RegBase Tiling 模板，持求解器成员并把结果写入 `matmulTiling`
> - `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_registry.cpp`：Tiling 模板注册与优先级

---

## 1. 定位与命名辨析

### 1.1 基础块表是什么

「基础块表」是 Host 侧 Tiling 阶段使用的**候选形状查找表**：它枚举了一大批合法的 `(baseM, baseN)` 组合（及其对应的 `baseK` 与带宽指标），供求解器在切分 `(M, N, K)` 问题时查表选块，避免运行期盲目搜索。其核心价值有二：

1. **编译期预计算**：表的全部内容由 `constexpr` 模板元编程在编译期生成，落盘为静态数组，运行期零开销查表。
2. **带宽建模筛选**：表生成时即用 V100 平台带宽模型计算每项的 `mte2BWRatio`，只保留 `ratio > 1.0`（即 MTE2 带宽足以供养 Cube 吞吐、可达 cube-bound）的项，提前剪掉低效形状。

### 1.2 命名辨析：基础块表 ≠ N-first BasicBlock 内核路径

arch35 代码中「BasicBlock」一词出现在两个**相互独立**的语境，务必区分：

| 概念 | 位置 | 角色 | Tiling 路径 |
|---|---|---|---|
| **基础块表（本文主角）** | `op_host/.../weight_quant_batch_matmul_v2_basic_block_table.h` | Host 侧候选形状查找表 + 带宽模型 | 被 **RegBase** 路径（`SUB_ALGO = ANTI_REG_SCSC = 5`）的求解器消费 |
| **N-first BasicBlock 内核路径** | `op_kernel/arch35/n_first/..._basic_block.h` 等 | 内核侧 AIV 反量化 + AIC MMAD 的双核流水实现 | 由 **AS（Adaptive Split）** 路径（`SUB_ALGO = N_FIRST_BASIC_BLOCK = 3`）下发，**不使用**基础块表 |

> 即：基础块表是 **RegBase Tiling 求解器**（`WeightQuantBatchMatmulV2BasicBlockTiling`）的内部数据，而 RegBase 是 `WQBMMV2_SUB_ALGO_ANTI_REG_SCSC`（5）路径。命名为「basic_block」是因为表中的每一项代表一个「基础计算块」形状，与内核侧的 BasicBlock 流水路径只是同名、无直接调用关系。基础块表的求解结果最终经 `WeightQuantBatchMatmulV2RegBase::SetMatmulTiling()`（`reg_base_tiling.cpp:198-244`）写入 `tilingData_->matmulTiling.{baseM, baseN, baseK, stepKa, stepKb, ...}`，供内核侧 RegBase 路径（`op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base*.h`）消费。

### 1.3 在 Tiling 分发中的位置

arch35 上 Tiling 模板按优先级注册（`weight_quant_batch_matmul_v2_tiling_registry.cpp:33-44`）：

| 优先级 | 模板 | 备注 |
|---|---|---|
| 7 | `WeightQuantBatchMatmulV2TilingAS`（AS） | N-first BasicBlock / TailResplit / VCV 内核路径 |
| **8** | **`WeightQuantBatchMatmulV2RegBase`（ANTI_REG）** | **使用基础块表的 RegBase 路径** |
| 9 | `WeightQuantBatchMatmulV2IterbatchTiling` | IterBatch |
| 10 | `WeightQuantBatchMatmulV2TilingASW` | ASW |

> RegBase（优先级 8）在 AS（优先级 7）之后。框架按优先级依次 `IsCapable()` 判定，首个 capable 的模板执行 `DoOpTiling()`。RegBase 的准入条件（`reg_base_tiling.cpp:50-87`）要求 weight 为 INT4/FP4/INT8、非 INT8 输出、scale 非 UINT64 等——即 PerGroup 矢量核反量化的寄存器级实现路径。一旦命中，即调用 `tilingSolver_.GetBasicBlockTiling()`（`reg_base_tiling.cpp:114`）走基础块表求解。

---

## 2. 数据结构

基础块表的全部数据结构定义在 `weight_quant_batch_matmul_v2_basic_block_table.h`。

### 2.1 `BasicBlock`：表项

```cpp
struct BasicBlock {
    int64_t baseM;
    int64_t baseN;
    int64_t baseK;
    double mte2BW;          // 该形状下建模的综合 MTE2 带宽（TB/s）
    double mte2MinBW;       // 达到 cube-bound 所需的最低 MTE2 带宽（TB/s）
    double mte2BWRatio;     // = mte2BW / mte2MinBW；> 1.0 表示可达 cube-bound
    double mte2TailBWRatio; // 尾块带宽比；表中恒为 0，运行期由求解器填充
};
```

- `baseM / baseN / baseK`：L1 基础块的 M/N/K 三维尺寸。表中 `baseK` 是「默认值」（`FloorAlign(BASE_MK_LIMIT / max(baseM,baseN), 16)`），运行期会被 `GetBaseK()` 按groupSize/kSize 重算（见 §7）。
- `mte2BW / mte2MinBW / mte2BWRatio`：带宽建模三件套，编译期由 `CalcMte2Bw / CalcMinMte2Bw` 计算（见 §4）。**表中只保留 `mte2BWRatio > 1.0` 的项**。
- `mte2TailBWRatio`：表生成时恒填 `0.0`（`CreateTable` 末参 `0.0`，`basic_block_table.h:152`）。运行期 `SingleShapeTiling` 会按尾块形状重算并回填，作为 cube-bound 解的排序指标（见 §6.3）。

### 2.2 `RowView`：按分核方式切分的行视图

```cpp
struct RowView {
    const BasicBlock* ptr;
    std::size_t len;
    const BasicBlock* begin() const { return ptr; }
    const BasicBlock* end() const { return ptr + len; }
    const BasicBlock& operator[](std::size_t i) const { return ptr[i]; }
    std::size_t size() const { return len; }
};
```

表被组织为 **6 行**，每行对应一种分核方式 `(mDim, nDim)`（见 §5.2）。`RowView` 是指向底层扁平数组某段的非拥有视图，`[ptr, ptr+len)` 即该行的全部表项。

### 2.3 顶层类 `WeightQuantBatchMatmulV2BasicBlockTable`

```cpp
class WeightQuantBatchMatmulV2BasicBlockTable {
public:
    static const std::array<RowView, 6>& GetBasicBlockTable(int64_t aDtypeBits, int64_t bDtypeBits);
private:
    static constexpr auto A16W8_ROW_OFFSET = ...;          // 行偏移表（7 元素）
    static constexpr auto A16W8_TABLE_SIZE = A16W8_ROW_OFFSET.back();
    static constexpr auto A16W8_BASIC_BLOCK_TABLE_V100 = ...; // 扁平表项数组
    static constexpr auto A16W8_ROW_VIEWS = ...;           // 6 个 RowView
    // A16W4 同理
};
```

对外只暴露 `GetBasicBlockTable(aDtypeBits, bDtypeBits)`：按 weight 位宽返回 `A16W4_ROW_VIEWS`（bDtypeBits==4）或 `A16W8_ROW_VIEWS`（否则，含 INT8/FP8 等）的引用。A 矩阵固定 16 位（FP16/BF16）。

---

## 3. 编译期表生成机制

整张表由 `constexpr` 模板元编程在编译期生成，运行期只读。核心是 `WeightQuantBatchMatmulV2Detail` 命名空间下的四个模板函数。

### 3.1 生成流水线

```
CreateOffsetTable<>()  →  std::array<size_t, 7>      // 先数每行有多少项，得到行偏移
        │
        ▼
CreateTable<>()        →  std::array<BasicBlock, N>  // 再实际填充表项
        │
        ▼
CreateRowViews<>()     →  std::array<RowView, 6>     // 用偏移把扁平数组切成 6 个视图
```

之所以分两趟（先 `CreateOffsetTable` 数数、再 `CreateTable` 填充），是因为 `std::array` 的大小必须是编译期常量——必须先用一趟 `constexpr` 遍历统计出总项数 `N`，才能用 `N` 实例化第二趟的 `std::array<BasicBlock, N>`。源码注释（`basic_block_table.h:57`）亦说明「定义在类内无法通过编译（used before its definition）」，故拆为命名空间内的自由模板函数。

### 3.2 `CreateOffsetTable`：统计行偏移

```cpp
template <int64_t BlockNum, int64_t BitsA, int64_t BitsB, int64_t StartM>
static constexpr std::array<std::size_t, BitsAndOne(BlockNum)> CreateOffsetTable()
{
    std::array<std::size_t, BitsAndOne(BlockNum)> out{};  // BitsAndOne(32)=7
    std::size_t cnt = 0;
    std::size_t idx = 1;
    out[0] = 0;
    for (int64_t mDim = 1; mDim <= BlockNum; mDim *= FACTOR_2) {  // 1,2,4,8,16,32
        int64_t nDim = BlockNum / mDim;                            // 32,16,8,4,2,1
        for (int64_t baseM = StartM; baseM <= BASE_BLOCK_MAX; baseM += BLOCK_CUBE) {
            int64_t startN = std::min<int64_t>(BASE_BLOCK_MAX, FloorAlign(BASE_MN_LIMIT / baseM, BLOCK_CUBE));
            for (int64_t baseN = startN; baseN >= BLOCK_CUBE; baseN -= BLOCK_CUBE) {
                double mte2Bw    = CalcMte2Bw<BitsA, BitsB>(baseM, baseN, mDim, nDim);
                double minMte2Bw = CalcMinMte2Bw<BitsA, BitsB>(baseM, baseN, mDim, nDim);
                if (minMte2Bw == 0) { continue; }
                double bwRatio = mte2Bw / minMte2Bw;
                if (bwRatio > 1.0) { ++cnt; }   // 只计 cube-bound 可达项
            }
        }
        out[idx++] = cnt;   // out[i] = 前 i 行累计项数
    }
    return out;
}
```

- 外层 `mDim` 以 2 的幂遍历 `1..BlockNum(=32)`，共 6 档，对应 6 行。
- 中层 `baseM` 从 `StartM` 到 `BASE_BLOCK_MAX(=512)`，步长 `BLOCK_CUBE(=16)`。
- 内层 `baseN` 从 `min(512, FloorAlign(65536/baseM, 16))` 递减到 16，步长 16。**`baseM*baseN ≤ BASE_MN_LIMIT(=65536)`** 是 L0C 容量约束的体现（`baseM*baseN*sizeof(float)` 不得超过 L0C）。
- `bwRatio > 1.0` 是入表的硬性筛选条件（见 §4.3）。
- `BitsAndOne(BlockNum) = Bits(32)+1 = 6+1 = 7`：偏移数组 7 元素（`out[0..6]`），前 6 行的累计项数，`out.back()` 即总项数 `N`。

### 3.3 `CreateTable`：填充表项

```cpp
template <std::size_t N, int64_t BlockNum, int64_t BitsA, int64_t BitsB, int64_t StartM>
static constexpr std::array<BasicBlock, N> CreateTable()
{
    std::array<BasicBlock, N> out{};
    std::size_t idx = 0;
    for (int64_t mDim = 1; mDim <= BlockNum; mDim *= FACTOR_2) {
        int64_t nDim = BlockNum / mDim;
        for (int64_t baseM = StartM; baseM <= BASE_BLOCK_MAX; baseM += BLOCK_CUBE) {
            int64_t startN = std::min<int64_t>(BASE_BLOCK_MAX, FloorAlign(BASE_MN_LIMIT / baseM, BLOCK_CUBE));
            for (int64_t baseN = startN; baseN >= BLOCK_CUBE; baseN -= BLOCK_CUBE) {
                double mte2Bw    = CalcMte2Bw<BitsA, BitsB>(baseM, baseN, mDim, nDim);
                double minMte2Bw = CalcMinMte2Bw<BitsA, BitsB>(baseM, baseN, mDim, nDim);
                if (minMte2Bw == 0) { continue; }
                double bwRatio = mte2Bw / minMte2Bw;
                if (bwRatio > 1.0) {
                    int64_t baseK = FloorAlign(BASE_MK_LIMIT / std::max<int64_t>(baseM, baseN), BLOCK_CUBE);
                    out[idx++] = BasicBlock{baseM, baseN, baseK, mte2Bw, minMte2Bw, bwRatio, 0.0};
                }
            }
        }
    }
    return out;
}
```

遍历顺序与 `CreateOffsetTable` 完全一致（保证偏移对齐），唯一区别是这里实际写入 `BasicBlock`。`baseK` 默认值 = `FloorAlign(16384 / max(baseM,baseN), 16)`，其中 `BASE_MK_LIMIT = 256*64 = 16384`。

> **表项排序约定**（被 `GetHalfSingleShape` 依赖）：外层 `baseM` 升序、内层 `baseN` 降序。因此每行内：首项 `front()` = 最小 `baseM`（及其最大 `baseN`），末项 `back()` = 最大 `baseM`（及其最小 `baseN=16`）。

### 3.4 `CreateRowViews`：切成 6 行

```cpp
template <size_t... Is, std::size_t TableSize, std::size_t OffsetSize>
static constexpr std::array<RowView, sizeof...(Is)> CreateRowViewsImpl(
    std::index_sequence<Is...>, const std::array<BasicBlock, TableSize>& table,
    const std::array<std::size_t, OffsetSize>& rowOffsets)
{
    return {{RowView{&table[rowOffsets[Is]], rowOffsets[Is + 1] - rowOffsets[Is]}...}};
}
```

用偏移数组把扁平 `table` 切成 6 段，每段一个 `RowView{ptr=&table[offset[i]], len=offset[i+1]-offset[i]}`。`sizeof...(Is) = OffsetSize-1 = 6`。

### 3.5 两张表：A16W8 与 A16W4

类内静态成员实例化了两套表（`basic_block_table.h:187-201`）：

| 表 | 模板实参 | `StartM` | 适用 weight |
|---|---|---|---|
| `A16W8_BASIC_BLOCK_TABLE_V100` | `<BlockNum=32, BitsA=16, BitsB=8, StartM=96>` | `BASE_BLOCK_MIN=96` | INT8 / FP8 / HIFLOAT8 |
| `A16W4_BASIC_BLOCK_TABLE_V100` | `<BlockNum=32, BitsA=16, BitsB=4, StartM=48>` | `BASE_BLOCK_MIN/2=48` | INT4 / FP4 |

> **W4 的 `StartM` 减半（96→48）**：INT4/FP4 每元素仅 4 bit，同等 `baseM` 下 weight 数据量减半，L1/UB 可容纳更小 `baseM` 的块；且 W4 路径对 `baseM` 下界要求更松（寄存器拆包以字节为单位），故下探到 48 以扩展候选空间。

---

## 4. 带宽建模常量

表生成的核心是两个带宽公式，定义在 `WeightQuantBatchMatmulV2Detail` 命名空间（`basic_block_table.h:59-104`）。它们用 V100 平台常量预估某 `(baseM, baseN, mDim, nDim)` 下的 MTE2 供给能力与 Cube 需求能力，以此判断形状是否 cube-bound 可达。

### 4.1 平台建模常量

```cpp
static constexpr double FREQUENCY_v100 = 0.0016;  // 1.6 GHz，量纲已含 *0.001 缩放（见 §4.4）
static constexpr double HBM_BW_V100    = 1.6;     // HBM 带宽 (TB/s)
static constexpr double L2_BW_V100      = 5.4;     // L2 cache 带宽 (TB/s)
```

> 注意 `FREQUENCY_v100 = 0.0016` 与运行期 `PlatformParam.frequency = 1.6`（`reg_base_tiling.cpp:101` 传 `FREQUENCY_v100`）数值一致但量纲不同：编译期 `CalcMinMte2Bw` 内部再 `*0.001` 把 GHz·周期 转成 TB/s；运行期 `GetMinMte2BW`（`basic_block_tiling.cpp:219`）也显式 `* 0.001`。二者最终结果完全等价（见 §4.4）。

### 4.2 `CalcMte2Bw`：综合 MTE2 带宽（供给）

```cpp
template <int64_t BitsA, int64_t BitsB>
static constexpr double CalcMte2Bw(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim)
{
    double denom = static_cast<double>(mDim * baseM * BitsA + nDim * baseN * BitsB) / HBM_BW_V100 +
                   static_cast<double>((mDim * nDim - mDim) * baseM * BitsA +
                                        baseN * (mDim * nDim - nDim) * BitsB) / L2_BW_V100;
    if (denom == 0) { return 0.0; }
    return (static_cast<double>(mDim * nDim) * (baseM * BitsA + BitsB * baseN)) / denom *
           (static_cast<double>(mDim * nDim) / static_cast<double>(BLOCK_NUM));
}
```

建模思路：把 MTE2 搬运分为「首次命中 HBM」与「复用命中 L2」两部分，按各自带宽求时间，再反推有效带宽。

- **HBM 部分搬运量**：`mDim*baseM*BitsA + nDim*baseN*BitsB`。A 在 M 维分核间无复用（每核独占自己的 M 行），B 在 N 维分核间无复用，故首次加载量与分核数成正比。
- **L2 部分搬运量**：`(mDim*nDim - mDim)*baseM*BitsA + baseN*(mDim*nDim - nDim)*BitsB`。这是「总搬运量 - 首次量」= 复用量。当 `(mDim, nDim)` 网格上多个核沿 M/K 迭代时，A 的 `baseM` 块在 N 维被其他核复用（命中 L2），B 的 `baseN` 块在 M 维被复用。
- **有效带宽** = 总数据量 / (HBM 时间 + L2 时间) × **核并行度因子** `(mDim*nDim)/BLOCK_NUM`。`BLOCK_NUM=32` 是表生成假设的总 Cube 核数；分核越多，并行 MTE2 越多，有效带宽越高。

### 4.3 `CalcMinMte2Bw`：cube-bound 最低带宽（需求）

```cpp
template <int64_t BitsA, int64_t BitsB>
static constexpr double CalcMinMte2Bw(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim)
{
    if (baseM == 0 || baseN == 0) { return 0.0; }
    return BLOCK_CUBE * BLOCK_CUBE * BLOCK_CUBE * FREQUENCY_v100 *
           static_cast<double>(mDim * nDim) *
           (BitsA / static_cast<double>(baseN) + BitsB / static_cast<double>(baseM)) / BITS_PER_BYTE;
}
```

建模思路：估算 Cube MMAD 的数据消耗速率，即「要让 Cube 不饿肚子，MTE2 至少得供多少」。

- **Cube 吞吐**：`BLOCK_CUBE^3 * FREQUENCY`。`BLOCK_CUBE=16` 是 MMAD 的基本宏块（16×16×16），每周期完成 `16^3 = 4096` 次 FMA，乘以频率得每秒 FMA 数。
- **数据复用因子**：`(BitsA/baseN + BitsB/baseM)`。一次 MMAD 宏块消耗 `baseM*baseK` 个 A 与 `baseN*baseK` 个 B，但 A 在 N 方向被 `baseN/16` 次宏块复用、B 在 M 方向被 `baseM/16` 次宏块复用。`baseN` 越大，A 复用越多→A 的带宽需求越低；`baseM` 越大，B 复用越多→B 的带宽需求越低。这正是大块更易 cube-bound 的物理直觉。
- **`/BITS_PER_BYTE`**：把 bit 转成 byte，与 HBM/L2 带宽的 TB/s 量纲对齐。

### 4.4 `mte2BWRatio` 与入表筛选

```cpp
double bwRatio = mte2Bw / minMte2Bw;
if (bwRatio > 1.0) { /* 入表 */ }
```

- `mte2BWRatio > 1.0`：MTE2 供给 > Cube 需求，**Cube 不被 MTE2 拖累**，即 cube-bound 可达。这是入表的唯一硬筛选。
- `mte2BWRatio ≤ 1.0`：MTE2 成为瓶颈（mte2-bound），该形状不进表，求解器不会在主路径选它。

> **编译期 vs 运行期等价性**：运行期求解器的 `GetMte2BW / GetMinMte2BW / GetMte2BWRatio`（`basic_block_tiling.cpp:211-260`）用 `platformParam_` 与 `aByteSize_/bByteSize_`（= bits/8）计算。当 `platformParam_` 取 V100 默认值（`frequency=1.6, hbmBW=1.6, l2BW=5.4`）时，运行期公式与编译期 `CalcMte2Bw/CalcMinMte2Bw` **数学等价**：运行期用 byte、编译期用 bit，但分子分母同除以 8 抵消；运行期 `*0.001` 对应编译期 `FREQUENCY_v100=0.0016` 的量纲缩放。故表中预存的 `mte2BWRatio` 与运行期重算值一致，可直接复用。

### 4.5 带宽建模数值算例

为直观理解入表/剪枝机理，下面给出若干典型形状的编译期计算结果（复现 `CalcMte2Bw / CalcMinMte2Bw`，单位 TB/s）：

**A16W8（BitsA=16, BitsB=8）**：

| 形状 | mDim×nDim | mte2BW | mte2MinBW | mte2BWRatio | 是否入表 |
|---|---|---|---|---|---|
| (256, 256) | 1×32 | 2.933 | 2.458 | 1.193 | ✓ 入表 |
| (256, 256) | 4×8 | 3.869 | 2.458 | 1.574 | ✓ 入表 |
| (96, 512) | 1×32 | 1.965 | 3.004 | 0.654 | ✗ 剪枝 |
| (96, 512) | 32×1 | 3.173 | 3.004 | 1.056 | ✓ 入表 |
| (16, 16) | 4×8 | 3.869 | 39.322 | 0.098 | ✗ 剪枝 |
| (96, 16) | 4×8 | 4.092 | 28.399 | 0.144 | ✗ 剪枝 |

**A16W4（BitsA=16, BitsB=4）**：

| 形状 | mDim×nDim | mte2BW | mte2MinBW | mte2BWRatio | 是否入表 |
|---|---|---|---|---|---|
| (256, 256) | 1×32 | 3.519 | 2.048 | 1.718 | ✓ 入表 |
| (256, 256) | 4×8 | 3.982 | 2.048 | 1.944 | ✓ 入表 |
| (48, 512) | 4×8 | 3.570 | 3.004 | 1.188 | ✓ 入表 |
| (16, 16) | 4×8 | 3.982 | 32.768 | 0.122 | ✗ 剪枝 |

**观察**：

1. **小块 `(16,16)` 必被剪枝**：`minBW` 高达 ~39 TB/s（A16W8），因 `BitsA/baseN + BitsB/baseM = 16/16 + 8/16 = 1.5` 极大 → Cube 数据复用极差 → MTE2 需求远超供给。
2. **同一形状不同分核结果不同**：`(96, 512)` 在 1×32 分核下被剪枝（ratio=0.654），在 32×1 分核下入表（ratio=1.056）。说明分核方式直接影响 `CalcMte2Bw` 的 HBM/L2 复用建模。
3. **W4 比 W8 更易入表**：`(256,256)` 在 W4 下 ratio=1.718（4×8），W8 下 ratio=1.574；W4 的 `minBW` 更低（`BitsB/baseM` 项减半），故同形状更易 cube-bound。这与 §5.3 中「W4 表项数 ≈ 1.8×W8」一致。

---

## 5. 表的内容与组织

### 5.1 关键尺寸常量

```cpp
constexpr int64_t BASE_MN_LIMIT = 256 * 256;  // = 65536，baseM*baseN 上界（L0C 约束）
constexpr int64_t BASE_MK_LIMIT = 256 * 64;   // = 16384，baseM/bK 比例上界（baseK 默认推导）
constexpr int64_t BLOCK_NUM     = 32;          // 表生成假设的总 Cube 核数
constexpr int64_t BASE_BLOCK_MIN = 96;         // A16W8 的 baseM 下界
constexpr int64_t BASE_BLOCK_MAX = 512;        // baseM/baseN 上界
constexpr int64_t BLOCK_CUBE     = 16;         // 步长与 NZ C0
constexpr int64_t FACTOR_2       = 2;
```

### 5.2 六行分核方式

表固定按 `BLOCK_NUM=32` 核生成 6 行，每行 `(mDim, nDim)` 满足 `mDim*nDim=32`：

| 行索引 `i` | `mDim` | `nDim` | 含义 |
|---|---|---|---|
| 0 | 1 | 32 | M 不分核，N 分 32 核 |
| 1 | 2 | 16 | M 分 2，N 分 16 |
| 2 | 4 | 8 | M 分 4，N 分 8 |
| 3 | 8 | 4 | M 分 8，N 分 4 |
| 4 | 16 | 2 | M 分 16，N 分 2 |
| 5 | 32 | 1 | M 分 32，N 不分核 |

> 运行期 `GetBasicBlockTiling()`（`basic_block_tiling.cpp:941-955`）按 `for (i=0..5) { mDim=1<<i; nDim=32/mDim; }` 遍历这 6 行，要求 `mDim*nDim == platformParam_.blockNum`（即满 32 核）且 `singleM/singleN` 能被整除，才对该行调用 `SingleShapeTiling`。

### 5.3 表项规模与筛选率

由于 `bwRatio > 1.0` 的筛选，每行实际入表项数远少于穷举量。穷举量上限（单行）约：

- `baseM` ∈ [StartM, 512] 步长 16：A16W8 约 26 档（96..512），A16W4 约 30 档（48..512）。
- `baseN` 对每个 `baseM` 从 `FloorAlign(65536/baseM, 16)` 递减到 16。

筛选后总项数 `N = A16W8_ROW_OFFSET.back()` / `A16W4_ROW_OFFSET.back()` 为编译期常量。通过复现 `CreateOffsetTable` 的 `constexpr` 遍历逻辑，可得到两张表的**精确规模**（A16W8 `StartM=96`、A16W4 `StartM=48`）：

**A16W8 表（767 项）**：

| 行 | mDim | nDim | 入表项数 | 首项 (baseM, baseN) | 末项 (baseM, baseN) |
|---|---|---|---|---|---|
| 0 | 1 | 32 | 75 | (176, 368) | (512, 128) |
| 1 | 2 | 16 | 176 | (112, 512) | (512, 112) |
| 2 | 4 | 8 | 202 | (96, 512) | (512, 128) |
| 3 | 8 | 4 | 175 | (96, 512) | (448, 144) |
| 4 | 16 | 2 | 110 | (96, 512) | (304, 208) |
| 5 | 32 | 1 | 29 | (96, 512) | (192, 336) |

**A16W4 表（1379 项）**：

| 行 | mDim | nDim | 入表项数 | 首项 (baseM, baseN) | 末项 (baseM, baseN) |
|---|---|---|---|---|---|
| 0 | 1 | 32 | 241 | (80, 512) | (512, 96) |
| 1 | 2 | 16 | 293 | (64, 512) | (512, 112) |
| 2 | 4 | 8 | 306 | (48, 512) | (512, 112) |
| 3 | 8 | 4 | 264 | (48, 512) | (448, 144) |
| 4 | 16 | 2 | 191 | (48, 512) | (336, 192) |
| 5 | 32 | 1 | 84 | (48, 512) | (208, 304) |

> **规模规律**：
> 1. A16W4 总项数（1379）≈ 1.8 × A16W8 总项数（767）。原因有二：① `StartM` 减半（48 vs 96）扩展了 `baseM` 下界；② W4 每元素仅 4 bit，相同形状下 `CalcMinMte2Bw` 的 `BitsB/baseM` 项减半 → `minBW` 更低 → `bwRatio` 更易超过 1 → 更多形状入表。
> 2. 两张表均在**行 2（mDim=4, nDim=8）项数最多**，行 0 与行 5 项数最少。这是因为：`CalcMte2Bw` 的核并行因子 `(mDim*nDim)/BLOCK_NUM` 在满核时恒为 1，但 `CalcMinMte2Bw` 中的数据复用项 `(BitsA/baseN + BitsB/baseM)` 受 `baseM/baseN` 取值范围影响——极端分核（1×32 或 32×1）下，一侧 baseM 或 baseN 的可选范围收窄，能整除且 `bwRatio > 1` 的组合更少。
> 3. 注意「行 0 首项 baseM=176」而非 `StartM=96`：说明 (96, *) 在 mDim=1, nDim=32 分核下 `bwRatio ≤ 1`，被剪枝。这与行 2（4×8）首项 baseM=96 形成对比——分核越均衡，小块越易达到 cube-bound。

### 5.4 `baseK` 默认值

表中的 `baseK = FloorAlign(BASE_MK_LIMIT / max(baseM, baseN), BLOCK_CUBE) = FloorAlign(16384 / max(baseM,baseN), 16)`：

- `baseM=baseN=256` → `baseK = FloorAlign(64, 16) = 64`。
- `baseM=512, baseN=128` → `baseK = FloorAlign(32, 16) = 32`。

> 这个 `baseK` 只是默认占位，**运行期会被 `GetBaseK()` 重算**（见 §7），考虑 groupSize、kSize 对齐等约束。表中保留它是为了 `BasicBlock` 结构完整，且在非 group 场景下默认值已接近最终值。

---

## 6. 运行期消费流程

基础块表由 `WeightQuantBatchMatmulV2BasicBlockTiling` 求解器消费。求解器定义在 `weight_quant_batch_matmul_v2_basic_block_tiling.h/.cpp`，由 `WeightQuantBatchMatmulV2RegBase` 持有为成员 `tilingSolver_`（`reg_base_tiling.h:54`）。

### 6.1 求解器接口与状态

求解器对外接口（`basic_block_tiling.h:101-117`）：

```cpp
class WeightQuantBatchMatmulV2BasicBlockTiling {
public:
    void Init();
    void Reset();
    void SetPlatformParam(const PlatformParam& param);   // 频率、HBM/L2 带宽、L1/L0/UB 容量等
    void SetShape(int64_t mSize, int64_t nSize, int64_t kSize, int64_t groupSize);
    void SetAttr(const char* opName, const WeightQuantBmmAttr& attr); // transA/B、hasBias、weightNz、hasOffset
    void SetDtypeBits(int64_t aDtypeBits, int64_t bDtypeBits, int64_t biasDtypeBits);
    void SetQuantType(QuantType antiquantType);
    bool GetBasicBlockTiling();                          // 主求解入口
    const BasicBlockParam& GetTilingResult() const;      // 取结果
};
```

内部维护两个候选解集（`basic_block_tiling.h:483-484`）：

- `cubeBoundResults_`：cube-bound 解（无尾块或尾块亦接近 cube-bound），优先级最高。
- `mte2BoundResults_`：mte2-bound 解（尾块较大或带宽不足），作为退路。

### 6.2 主入口 `GetBasicBlockTiling`

（`basic_block_tiling.cpp:930-963`）

```cpp
bool GetBasicBlockTiling() {
    Reset();
    auto& basicBlockRow = WeightQuantBatchMatmulV2BasicBlockTable::GetBasicBlockTable(aDtypeBits, bDtypeBits);

    // 1) 遍历 6 种满核分核方式
    for (size_t i = 0; i < basicBlockRow.size(); ++i) {
        mDim = 1 << i;
        nDim = 32 / mDim;                       // 假设 blockNum=32
        singleM = CeilAlign(CeilDiv(mSize, mDim), 16);
        singleN = CeilAlign(CeilDiv(nSize, nDim), 16);
        if (mDim * nDim != platformParam_.blockNum || ...) { continue; }  // 必须满核且能整除
        // 2) 对该行查表选块
        SingleShapeTiling(basicBlockRow[i]);
    }

    // 3) 选最终解；若无满核解则走兜底
    if (!GetFinalResult()) {
        return GetDefaultBasicBlockTiling();    // 非满核兜底（见 §8）
    }
    return true;
}
```

> **满核约束**：主路径要求 `mDim*nDim == platformParam_.blockNum`（32）。若 shape 无法被 32 核整除，主路径无解，转入 `GetDefaultBasicBlockTiling()` 兜底（§8）。

### 6.3 `SingleShapeTiling`：查表选块与尾块判定

（`basic_block_tiling.cpp:710-772`）

对给定行的每个 `BasicBlock` 表项，按「能否整除 singleM/singleN」判定尾块类型，共 **5 个分支、3 大类尾块**（无尾块 / 单轴尾块 / L 型尾块），全部加入 `cubeBoundResults_`：

```cpp
void SingleShapeTiling(const RowView& basicBlockTable) {
    InitL1TilingParam();
    int64_t halfSingleM = singleM, halfSingleN = singleN;
    if (!GetHalfSingleShape(basicBlockTable, halfSingleM, halfSingleN)) { return; } // 单核 shape 小于表下界则放弃

    for (auto& bb : basicBlockTable) {
        basicBlock = bb;                        // 复用表中的 mte2BW/minBW/bwRatio
        basicBlock.baseK = GetBaseK(bb.baseM, bb.baseN);  // 运行期重算 baseK（§7）
        if (GetInvalidFlagForBasicBlock()) { continue; }

        if (singleM % baseM == 0 && singleN % baseN == 0) {
            // 1) 特解：同时整除 singleM、singleN → 无尾块，最优
            basicBlock.mte2TailBWRatio = MTE2_TAIL_BW_RATIO_MAX + 1;  // 标记无尾块
            cubeBoundResults_.push_back(basicBlockParam_);
        } else if (singleM % baseM == 0 && singleN >= baseN) {
            // 2) M 整除、N 有尾块：尾块 (baseM, singleN%baseN) 的 bwRatio
            basicBlock.mte2TailBWRatio = GetMte2BWRatio(baseM, singleN % baseN, mDim, nDim);
            cubeBoundResults_.push_back(basicBlockParam_);
        } else if (singleN % baseN == 0 && singleM >= baseM) {
            // 3) N 整除、M 有尾块：尾块 (singleM%baseM, baseN) 的 bwRatio
            basicBlock.mte2TailBWRatio = GetMte2BWRatio(singleM % baseM, baseN, mDim, nDim);
            cubeBoundResults_.push_back(basicBlockParam_);
        } else if (halfSingleM % baseM == 0 && singleN >= baseN) {
            // 4) 折半后 M 整除、N 有尾块（L 型尾块）
            basicBlock.mte2TailBWRatio = GetMte2BWRatio(baseM, singleN % baseN, mDim, nDim);
            cubeBoundResults_.push_back(basicBlockParam_);
        } else if (halfSingleN % baseN == 0 && singleM >= baseM) {
            // 5) 折半后 N 整除、M 有尾块（对称情况）
            basicBlock.mte2TailBWRatio = GetMte2BWRatio(singleM % baseM, baseN, mDim, nDim);
            cubeBoundResults_.push_back(basicBlockParam_);
        }
    }
}
```

关键点：

- **复用表的带宽指标**：`basicBlock = bb` 直接复用表中预计算的 `mte2BW/mte2MinBW/mte2BWRatio`（主块指标），不重算。仅在尾块处调 `GetMte2BWRatio()` 运行期重算 `mte2TailBWRatio`。
- **`MTE2_TAIL_BW_RATIO_MAX = 10000`**：无尾块特解的 `mte2TailBWRatio` 设为 `10001`（`> MAX`），在排序时被识别为「无尾块」，优先级最高。
- **`GetHalfSingleShape`**（`:669-703`）：若 `singleM/singleN` 超过表的上界 `maxBaseM/maxBaseN`，反复折半（对齐到 16）直到落入表的可选范围。利用了「表项连续性」——若 singleM 落在 `[minBaseM, maxBaseM]` 内，必存在某 `baseM` 整除它。折半后尾块与主块尺寸接近，尾块 bwRatio 也接近主块，利于 cube-bound。

### 6.4 `GetFinalResult`：排序选优

（`basic_block_tiling.cpp:871-890`）

```cpp
bool GetFinalResult() {
    if (cubeBoundResults_.empty() && mte2BoundResults_.empty()) {
        return false;                                  // 无解 → 兜底
    } else if (!cubeBoundResults_.empty() && mte2BoundResults_.empty()) {
        stable_sort(cubeBoundResults_, CompareCubeBoundResult);
        return DoL1TilingForCubeBoundResult();         // 对最优 cube-bound 解求 L1 tiling
    } else if (cubeBoundResults_.empty() && !mte2BoundResults_.empty()) {
        stable_sort(mte2BoundResults_, CompareMTE2BoundResult);
        basicBlockParam_ = mte2BoundResults_.front();  // 直接取最优 mte2-bound 解
    }
    return ret && ValidateTilingResult();
}
```

### 6.5 cube-bound 排序：`CompareCubeBoundResult`

（`basic_block_tiling.h:151-173`）

```
1) 分核数 mDim*nDim 越大越优（满核优先）
2) 无尾块（mte2TailBWRatio > MAX）> 有尾块
3) 无尾块解之间，比主块 mte2BWRatio 越大越优
4) 有尾块解之间，比尾块 mte2TailBWRatio 越大越优
```

> 即：先保证满核，再优先消灭尾块，最后用带宽比微调。`mte2BWRatio` 越接近 1（实际是越 > 1）表示 MTE2 供给越充裕、Cube 越不易被拖累；但排序取「越大越优」是因为更大的 ratio 意味着 L0 切分越好、越接近 cube-bound 理论上界（见 `CompareMTE2BoundResultA16W4PriorBND` 注释 `basic_block_tiling.h:263-265`）。

### 6.6 L1 tiling 求解：`DoL1TilingForCubeBoundResult` + `DoL1Tiling`

（`basic_block_tiling.cpp:856-869`、`:557-604`）

选出最优 cube-bound 解后，还需确定 L1 的 `stepKa/stepKb/A1BufferNum/B1BufferNum`：

```cpp
bool DoL1TilingForCubeBoundResult() {
    for (auto& cubeRes : cubeBoundResults_) {           // 按排序依次试
        basicBlockParam_ = cubeRes;
        DoL1Tiling(true);                                // 遍历 stepKa×stepKb 组合
        if (!mte2BoundResults_.empty()) {
            stable_sort(mte2BoundResults_, CompareMTE2BoundResult);
            basicBlockParam_ = mte2BoundResults_.front();
            return true;                                  // 首个成功求解的即返回
        }
    }
    return false;
}
```

`DoL1Tiling(isCubeBoundSolution)` 遍历 `stepKa`（A 的 K 块数因子）与 `stepKb`（B 的 K 块数因子），对每个组合：

1. `GetL1Param()`（`:516-550`）：按 groupSize、全载条件计算 `A1BufferNum/B1BufferNum`（1/2/4 buffer），剔除 3-buffer（kernel 不支持）。
2. `GetInvalidFlag()`（`:485-514`）：校验 L1 容量、groupSize 对齐、stepKa/stepKb 整除关系、A16W4/A16W8 各自的 UB/cacheline 约束。
3. `UpdateMte2DataSize()`（`:275-310`）：估算 MTE2 总搬运量（含 A/B 全载判定与迭代序选择）。
4. 合法组合入 `mte2BoundResults_`。

### 6.7 mte2-bound 排序：`CompareMTE2BoundResult`

（`basic_block_tiling.h:384-449`）按 `bDtypeBits` 分派：

- **A16W4**（`CompareMTE2BoundResultA16W4`，`:384-399`）：
  1. 分核数 ≥ `MIN_CORE_DIM(28)` 优先（保证核数充足）。
  2. 按 `bSize vs aSize` 选「B 优先」或「A 优先」子排序：
     - **B 优先 ND**（`CompareMTE2BoundResultA16W4PriorBND`，`:219-275`）：① B 内轴 cacheline 对齐 → ② per-group NK 小于 cacheline 时优先 K 全载 → ③ BL1 载入量大 → ④ A cacheline 对齐 → ⑤ `mte2BWRatio` 大 → ⑥ AL1 载入量大。
     - **B 优先 NZ**（`...PriorBNZ`，`:277-312`）：① Bub 载入量大 → ② `mte2BWRatio` 大 → ③ AL1 尾块大、载入量大。
     - **A 优先**（`...PriorA`，`:323-382`）：① A cacheline 对齐 → ② per-group NK 全载 → ③ AL1 载入量达 `MIN_A1_MTE2_LOAD_SIZE(32KB)` → ④ B cacheline 对齐(ND) → ⑤ `mte2BWRatio` 大 → ⑥ BL1 载入量大。
- **A16W8**（`CompareMTE2BoundResultA16W8`，`:401-435`）：
  1. 分核数大优先。
  2. `mte2BWRatio` 大优先。
  3. 按 `bSize vs aSize` 选 A/B 优先，比尾块大小（尾块越大越好，即越接近整除）。

> 这些排序函数大量使用表中的 `mte2BWRatio` 字段作为「L0 切分质量」代理指标（注释 `:263-265`、`:292-293`：`mte2BWRatio` 越大，L0 切分越好，越接近 cube-bound；且 L0 切分好时 MTE2 重复载入也小）。这正是基础块表带宽建模的核心用途。

### 6.8 结果校验 `ValidateTilingResult`

（`basic_block_tiling.cpp:818-854`）最终解需通过：

1. `mDim*nDim*kDim ≤ blockNum`（核数不超）。
2. `GetL1LoadSize ≤ l1Size`（L1 容量）。
3. L0A/L0B 双缓冲尺寸 ≤ `l0aSize/l0bSize`。
4. `stepKa` 与 `stepKb` 必须一个整除另一个（K 维同步约束）。

---

## 7. baseK 的运行期重算

表中 `baseK` 是默认占位值，运行期 `SingleShapeTiling` 与 `GetBasicBlockTable` 都会调 `GetBaseK(baseM, baseN)`（`basic_block_tiling.cpp:606-646`）重算：

```cpp
int64_t GetBaseK(int64_t baseM, int64_t baseN) const {
    // 默认：取能开启 L0 DB 的最大值，32 对齐（便于 cacheline 对齐）
    int64_t baseK = std::max(FloorAlign(BASE_MK_LIMIT / std::max(baseM, baseN), UB_ALIGN_SIZE), UB_ALIGN_SIZE);

    if (groupSize > 0) {  // PerGroup 场景
        if (groupSize > baseK) {
            // baseK 须为 groupSize 的因子（且 32 倍数）
            while (baseK > UB_ALIGN_SIZE && groupSize % baseK > 0) { baseK -= UB_ALIGN_SIZE; }
        } else {
            // baseK 须为 groupSize 的倍数，且为 4-buffer 最大载入量的因子
            baseK = baseK / groupSize * groupSize;
            int64_t alignSize = (bDtypeBits==4 && weightNzFlag) ? A16W4_MAX_BUB_ELEM_SIZE_NZ  // 24KB
                                                                : A16W4_MAX_BUB_ELEM_SIZE_ND;  // 32KB
            while (alignSize % groupSize == 0 && baseK > groupSize && alignSize % baseK > 0) {
                baseK -= groupSize;
            }
        }
        baseK = std::min(FloorAlign(CeilAlign(kSize, 16), groupSize), baseK);
        return baseK;
    }

    // 非 group 场景：baseK 须为 256 的因子（便于 kL1 cacheline 对齐）
    // BASE_K_LIST = {256, 128, 64, 32, 16}
    if (baseK >= 256) { baseK = FloorAlign(baseK, 256); }
    else if (baseK > 0 && 256 % baseK > 0) {
        for (auto tmp : {256,128,64,32,16}) { if (baseK >= tmp) { baseK = tmp; break; } }
    }
    baseK = std::min(CeilAlign(kSize, 16), baseK);
    return baseK;
}
```

要点：

- **L0 DB（双缓冲）导向**：`baseK` 默认取 `FloorAlign(16384/max(baseM,baseN), 32)`，保证 L0A/L0B 双缓冲可开启（`baseM*baseK*2 ≤ L0A`、`baseN*baseK*2 ≤ L0B`）。
- **PerGroup 对齐**：`kBL1 = stepKb*baseK` 必须与 `groupSize` 满足倍数或因子关系，否则 group 跨 L1 块导致 scale/offset 错位。
- **4-buffer 因子约束**（W4 场景）：`baseK` 还需整除 `A16W4_MAX_BUB_ELEM_SIZE_NZ/ND`（24KB/32KB 元素数），保证 UB 4-buffer 能均分。
- **非 group 的 256 因子**：`BASE_K_LIST = {256,128,64,32,16}`，`baseK` 取不大于默认值的最大列表项，便于 kL1 cacheline（256B）对齐。

> 这意味着：表中同一 `(baseM, baseN)` 在不同 `groupSize/kSize` 下会得到不同 `baseK`。表中预存 `baseK` 主要服务于编译期结构完整性，运行期实际值由 `GetBaseK` 决定。

---

## 8. 兜底路径：运行期表再生

当满核（32 核）主路径无解时（shape 无法被 32 核整除、或所有候选块都不合法），`GetBasicBlockTiling` 转入 `GetDefaultBasicBlockTiling()`（`basic_block_tiling.cpp:895-923`）。

### 8.1 非满核搜索

```cpp
bool GetDefaultBasicBlockTiling() {
    Reset();
    int64_t mDimMax = std::min(CeilDiv(mSize, 16), blockNum);
    for (int64_t mDim = mDimMax; mDim >= 1; mDim--) {
        int64_t nDimMax = std::min(CeilDiv(nSize, 16), blockNum / mDim);
        for (int64_t nDim = nDimMax; nDim >= 1; nDim--) {
            if ((!cubeBoundResults_.empty() || !mte2BoundResults_.empty()) &&
                mDim * nDim < 0.8 * blockNum) { continue; }   // 已有解时剪枝 < 0.8 满核的解
            singleM = CeilAlign(CeilDiv(mSize, mDim), 16);
            singleN = CeilAlign(CeilDiv(nSize, nDim), 16);
            if (CeilDiv(mSize, singleM) != mDim || CeilDiv(nSize, singleN) != nDim) { continue; }
            GetBasicBlockTable();                              // 运行期再生表（见 §8.2）
        }
    }
    return GetFinalResult();
}
```

- 从满核 `mDim*nDim` 向下搜索，允许非满核。
- **0.8 剪枝**：已有候选解时，丢弃核数 < 0.8×总核 的分核方式，避免核数过少导致性能劣化。

### 8.2 运行期表再生 `GetBasicBlockTable`

（`basic_block_tiling.cpp:648-667`）注意此函数名与顶层 `WeightQuantBatchMatmulV2BasicBlockTable::GetBasicBlockTable` 同名但**完全不同**——这里是求解器的成员函数，**运行期动态生成**候选块：

```cpp
void GetBasicBlockTable() {
    for (int64_t baseM = 16; baseM <= singleM; baseM += 16) {           // 下界 16，上界 singleM
        int64_t baseNMax = std::min(512, FloorAlign(65536 / baseM, 16));
        baseNMax = std::min(singleN, baseNMax);                          // 上界 singleN
        for (int64_t baseN = baseNMax; baseN >= 16; baseN -= 16) {
            int64_t baseK = GetBaseK(baseM, baseN);
            basicBlock = {baseM, baseN, baseK, GetMte2BW(...), GetMinMte2BW(...), GetMte2BWRatio(...), 0.0};
            if (baseM*baseN > 65536 || baseM > 512 || baseN > 512 || GetInvalidFlagForBasicBlock()) { continue; }
            DoL1Tiling(false);                                           // 直接求 L1 tiling → mte2BoundResults_
        }
    }
}
```

与编译期表的差异：

| 维度 | 编译期表（`basic_block_table.h`） | 运行期表（`GetBasicBlockTable` 成员） |
|---|---|---|
| 生成时机 | 编译期 `constexpr` | 运行期 |
| `baseM` 范围 | `[StartM(48/96), 512]` | `[16, singleM]`（受单核 shape 约束） |
| `baseN` 上界 | `min(512, 65536/baseM)` | `min(singleN, 512, 65536/baseM)` |
| 带宽计算 | `CalcMte2Bw/CalcMinMte2Bw`（V100 常量） | `GetMte2BW/GetMinMte2BW`（`platformParam_`） |
| 筛选 | `bwRatio > 1.0` 才入表 | 不筛选 ratio，靠 `DoL1Tiling` 的合法性校验 |
| 输出 | `cubeBoundResults_`（经 `SingleShapeTiling`） | `mte2BoundResults_`（经 `DoL1Tiling(false)`） |

> 兜底路径直接生成 mte2-bound 解（不做 cube-bound 的整除判定），因为非满核场景下整除条件更难满足，转而以「最小 mte2Cost」为目标。运行期表用真实 `platformParam_` 计算带宽，故在非 V100 默认参数下也能自适应。

---

## 9. 端到端求解算例

为把前述机制串起来，下面模拟一个具体的 tiling 求解过程。

### 9.1 输入条件

假设 A16W8（INT8 weight）、PerGroup 反量化，输入 shape `(M, N, K) = (2048, 4096, 1024)`，`groupSize = 128`，`blockNum = 32`，平台参数取 V100 默认值。

### 9.2 主路径遍历 6 行分核

`GetBasicBlockTiling` 按 `i = 0..5` 遍历 6 种满核分核方式，对每行计算 `singleM/singleN` 并校验整除性：

| i | mDim | nDim | singleM | singleN | `CeilDiv(M,singleM)==mDim?` | `CeilDiv(N,singleN)==nDim?` | 是否进入 `SingleShapeTiling` |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 32 | 2048 | 128 | ✓ | ✓（4096/128=32） | ✓ |
| 1 | 2 | 16 | 1024 | 256 | ✓ | ✓ | ✓ |
| 2 | 4 | 8 | 512 | 512 | ✓ | ✓ | ✓ |
| 3 | 8 | 4 | 256 | 1024 | ✓ | ✓ | ✓ |
| 4 | 16 | 2 | 128 | 2048 | ✓ | ✓ | ✓ |
| 5 | 32 | 1 | 64 | 4096 | ✓ | ✓ | ✓ |

> 本例 6 行全部满足整除条件。对每行调用 `SingleShapeTiling(row[i])`，从该行的表项中挑出能整除 `singleM/singleN`（或折半后整除）的候选块，填入 `cubeBoundResults_`。

### 9.3 某行的选块过程（以 i=2, mDim=4, nDim=8 为例）

行 2（A16W8 表）含 202 项，范围 `(baseM, baseN)` 从 `(96, 512)` 到 `(512, 128)`。`singleM=512, singleN=512`。

- **无尾块特解**：凡 `baseM` 整除 512 且 `baseN` 整除 512 的项均命中分支 1。例如 `(256, 256)`、`(128, 512)`、`(512, 128)` 等，`mte2TailBWRatio` 被置为 `10001`。
- **单轴尾块解**：如 `(96, 512)`，`512 % 96 = 32 ≠ 0` 但 `512 % 512 = 0` → 命中分支 3（N 整除、M 尾块 `(512%96=32, 512)`），调 `GetMte2BWRatio(32, 512, 4, 8)` 运行期计算尾块带宽比。
- 所有命中项的 `baseK` 由 `GetBaseK()` 按 `groupSize=128` 重算：`baseK` 须为 128 的因子或倍数，且 32 对齐。

### 9.4 排序选优

`GetFinalResult` 发现 `cubeBoundResults_` 非空，调 `CompareCubeBoundResult` 稳定排序：

1. **优先级 1（分核数）**：6 行均为满核（32），同级。
2. **优先级 2（无尾块 > 有尾块）**：无尾块解（`mte2TailBWRatio = 10001 > MAX`）排前。
3. **优先级 3（无尾块解间比 `mte2BWRatio`）**：在无尾块解中，`(256, 256)` 在 4×8 分核下 `mte2BWRatio = 1.574`（见 §4.5 算例），优于 `(128, 512)` 等。

### 9.5 L1 tiling 联合求解

`DoL1TilingForCubeBoundResult` 对排序最优的 cube-bound 解（设为 `(256, 256, baseK)`）调 `DoL1Tiling(true)`：

- `stepKMax = CeilDiv(singleK=1024, baseK)`。若 `baseK = 64`（`GetBaseK` 按 groupSize=128 重算后取 64），则 `stepKMax = 16`。
- 遍历 `stepKa ∈ [stepKaMin, stepKaMax]`、`stepKb ∈ [stepKbMin, stepKbMax]`，对每个组合：
  - `GetL1Param` 求 `A1BufferNum/B1BufferNum`（group 场景，剔除 3-buffer）。
  - `GetInvalidFlag` 校验 L1 容量、groupSize 对齐、stepKa/stepKb 整除、UB/cacheline 约束。
  - `UpdateMte2DataSize` 估算 MTE2 总搬运量。
  - 合法组合入 `mte2BoundResults_`。

### 9.6 最终输出

`mte2BoundResults_` 经 `CompareMTE2BoundResult`（A16W8 分支）排序后取 `front()`，再经 `ValidateTilingResult` 校验（核数、L1、L0A/B 双缓冲、stepKa/stepKb 整除）。最终 `SetMatmulTiling` 把结果写入 tilingData，例如：

```
baseM=256, baseN=256, baseK=64
mDim=4, nDim=8
stepKa=2, stepKb=2, A1BufferNum=2, B1BufferNum=2
singleCoreM=256, singleCoreN=256, singleCoreK=128
cubeNumBlocksM=4, cubeNumBlocksN=8, blockDim=32
```

### 9.7 若主路径无解：兜底

若 `(M, N, K) = (2048, 4096, 1024)` 改为 `(2000, 4000, 1024)`（非 32 整除友好），主路径 6 行大多无法满足 `CeilDiv == mDim`，`cubeBoundResults_` 可能为空 → `GetDefaultBasicBlockTiling` 从满核向下搜索非满核分核，调用运行期 `GetBasicBlockTable()`（§8.2）动态生成候选块（`baseM` 下界 16），直接走 `DoL1Tiling(false)` 生成 `mte2BoundResults_`，按 `CompareMTE2BoundResult` 取最优。

---

## 10. 与其他模块的关系

### 10.1 上游：RegBase Tiling 模板

`WeightQuantBatchMatmulV2RegBase`（`reg_base_tiling.h`）持 `tilingSolver_` 成员，在 `DoOpTiling()`（`reg_base_tiling.cpp:89-123`）中：

1. 构造 `PlatformParam`（`l1Size`、`L0A/B/C`、`frequency=1.6`、`hbmBW=1.6`、`l2BW=5.4`、`cacheLine=256`、`minCacheLine=128`）。
2. `SetShape/SetAttr/SetDtypeBits/SetQuantType`。
3. `tilingSolver_.GetBasicBlockTiling()` 求解。
4. `SetMatmulTiling()`（`:198-244`）把结果写入 `tilingData_->matmulTiling`：

```cpp
tilingData_->matmulTiling.baseM      = tilingRes.basicBlock.baseM;
tilingData_->matmulTiling.baseN      = tilingRes.basicBlock.baseN;
tilingData_->matmulTiling.baseK      = tilingRes.basicBlock.baseK;
tilingData_->matmulTiling.singleCoreM = stepM * baseM;
tilingData_->matmulTiling.singleCoreN = stepN * baseN;
tilingData_->matmulTiling.singleCoreK = stepKa * baseK;
tilingData_->matmulTiling.stepKa/stepKb/depthA1/depthB1/iterateOrder ...;
tilingData_->cubeNumBlocksM = mDim;  tilingData_->cubeNumBlocksN = nDim;
```

5. `SetBubTiling()`（`:183-196`）按 dtype/format 求 `nBubSize/kBubSize`（UB 切块），亦依赖 `tilingRes`。
6. `PostTiling()` 设 `blockDim = cubeNumBlocksM * cubeNumBlocksN`。

### 10.2 下游：内核侧 RegBase 路径

`tilingData_->matmulTiling` 经 `PostTiling` 的 `memcpy_s` 写入 RawTilingData，下发到内核侧 `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` / `weight_quant_batch_matmul_v2_reg_base.h` / `weight_quant_batch_matmul_v2_vf.h`。内核据 `baseM/baseN/baseK/stepKa/stepKb` 配置 L1/L0 切分与寄存器级反量化微核。

### 10.3 与 AS（Adaptive Split）路径的对比

AS 路径（`adaptive_split_tiling.cpp`，下发内核侧 N-first BasicBlock 路径）**不使用**基础块表，其 `baseM/baseN` 由 `ComputeMatmulTiling`（通用 CANN matmul tiling）与 `ComputeBasicTiling()`（`:797-828`，做 N 方向尾块重切分 `mainBlockL1Size/firstTailBlockL1Size/secondTailBlockL1Size`）求得。两者分工：

| | 基础表路径（RegBase） | AS 路径 |
|---|---|---|
| Host 求解器 | `BasicBlockTiling` + 基础块表 | `ComputeMatmulTiling` + `ComputeBasicTiling` |
| 内核 sub_algo | `ANTI_REG_SCSC` (5) | `N_FIRST_BASIC_BLOCK` (3) 等 |
| 块形状来源 | 编译期表查表 + 带宽建模 | 运行期通用 matmul tiling |
| 适用场景 | PerGroup 矢量核反量化（寄存器级） | 通用矢量核反量化（UB 级，全 dtype/粒度） |

### 10.4 与带宽建模常量的复用

基础块表的带宽建模常量（`FREQUENCY_v100/HBM_BW_V100/L2_BW_V100`）与 `arch35_tiling.md` §2 所列平台参数一致，亦被 `reg_base_tiling.cpp:98-101` 的 `PlatformParam` 构造复用。`tool_arch35.h` 中的 `BLK_NUM_V100=32` 与表中 `BLOCK_NUM=32` 同源。详见 [arch35 Tiling 详细介绍](arch35_tiling.md) 与 [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)。

---

## 11. 小结

基础块表是 arch35 RegBase Tiling 路径的**性能建模核心**：

1. **编译期预计算**：`constexpr` 模板元编程生成两张静态表（A16W8 共 767 项、A16W4 共 1379 项），每张 6 行（对应 6 种满核分核），仅保留 `mte2BWRatio > 1.0` 的 cube-bound 可达形状。
2. **带宽建模筛选**：`CalcMte2Bw`（HBM+L2 复用模型）与 `CalcMinMte2Bw`（Cube 吞吐需求模型）之比，提前剪除 MTE2 瓶颈形状。
3. **运行期查表选块**：`SingleShapeTiling` 按整除性把表项分为无尾块 / N 尾 / M 尾 / L 型尾块（5 个分支、3 大类），填 `mte2TailBWRatio`，经 `CompareCubeBoundResult` 排序选最优。
4. **L1 tiling 联合求解**：`DoL1Tiling` 遍历 `stepKa×stepKb`，以 `CompareMTE2BoundResult`（cacheline 对齐、载入量、`mte2BWRatio`）排序，最终经 `ValidateTilingResult` 校验。
5. **兜底再生**：满核无解时 `GetDefaultBasicBlockTiling` 用运行期 `GetBasicBlockTable`（真实平台参数、非满核、`baseM` 下界 16）重新生成候选。

整套机制把「形状搜索 + 带宽建模 + L1/L0 切分」耦合在一份编译期表 + 运行期求解器中，是 RegBase 路径在 PerGroup 矢量核反量化场景下高效切分的关键。

---

## 12. 术语表

| 术语 | 含义 |
|---|---|
| 基础块（BasicBlock） | 表项代表的 L1 级计算块形状 `(baseM, baseN, baseK)`，是 tiling 切分的最小调度单元 |
| 基础块表 | 本文主角，编译期生成的候选 BasicBlock 查找表，供 RegBase 求解器消费 |
| cube-bound | Cube（MMAD）是性能瓶颈的状态，即 MTE2 供给充足、Cube 满载；`mte2BWRatio > 1.0` |
| mte2-bound | MTE2（L1↔L2/HBM 搬运）是性能瓶颈的状态，Cube 等待数据；`mte2BWRatio ≤ 1.0` |
| `mte2BWRatio` | MTE2 供给带宽 / Cube 需求带宽，> 1.0 表示 cube-bound 可达 |
| `mte2TailBWRatio` | 尾块（非整除残余块）的 `mte2BWRatio`，运行期填充；`> MTE2_TAIL_BW_RATIO_MAX(=10000)` 表示无尾块 |
| 满核 | `mDim * nDim == platformParam_.blockNum`（V100 即 32 核全用） |
| `SingleShapeTiling` | 单核 shape 切分：对某行表项按整除性挑候选块，填 `cubeBoundResults_` |
| `DoL1Tiling` | L1 tiling 求解：遍历 `stepKa × stepKb` 组合，求 `A1BufferNum/B1BufferNum` 等参数 |
| 尾块（tail block） | `singleM/baseM` 或 `singleN/baseN` 不能整除时的残余块 |
| L 型尾块 | M、N 两轴均不整除，经 `GetHalfSingleShape` 折半后单轴整除，产生两轴均有残余的尾块 |
| `stepKa/stepKb` | L1→L0 的 K 维块数因子（A/B 各自），决定 L0A/L0B 双缓冲深度 |
| cacheline 对齐 | 数据搬运量是 256B（`CACHELINE_SIZE`）或 128B（`minCacheLine`）的整数倍，影响 MTE2 效率 |
| 兜底路径 | 满核主路径无解时，`GetDefaultBasicBlockTiling` 搜索非满核分核 + 运行期表再生 |
| A16W8 / A16W4 | weight 位宽 8 bit（INT8/FP8）/ 4 bit（INT4/FP4），A 矩阵恒 16 bit（FP16/BF16） |

---

## 13. 相关文档

- [arch35 总览](arch35_overview.md)
- [arch35 Tiling 详细介绍](arch35_tiling.md)
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)
- [arch35 L1 详细介绍](arch35_l1.md)
- [arch35 基础块路径（N-first BasicBlock 内核路径）详细介绍](arch35_basic_block.md)
- [arch35 反量化详细介绍](arch35_antiquant.md)
