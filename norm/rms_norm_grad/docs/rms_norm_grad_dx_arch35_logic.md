# RmsNormGrad arch35 DX 模板逻辑总结

> 基于代码路径：`op_kernel/arch35/rms_norm_grad_regbase_dx_full_load.h`、`op_kernel/arch35/rms_norm_grad_regbase_dx_split_d.h` 及对应 Tiling 代码。

---

## 1. 调度决策：全载 vs 非全载

Tiling 在 `op_host/rms_norm_grad_regbase_tiling.cpp` 的 `CalcTilingDataDx()` 中决定使用哪种 DX 模板：

```cpp
constexpr int64_t DX_UB_FACTOR = 6144;

blockFactorDx_ = Ops::Base::CeilDiv(rows_, static_cast<int64_t>(aivCoreNum_));
usedCoreNumDx_ = Ops::Base::CeilDiv(rows_, blockFactorDx_);
if (cols_ > DX_UB_FACTOR) {
    tilingKey_ += DX_SPLIT_KEY; // +10
    bodyPart_ = 1;
    while (bodyPart_ < cols_ / 2) {
        bodyPart_ = std::pow(2, powerofTwoValueDx);
    }
}
```

| 条件 | 模板 | TilingKey 示例 | 说明 |
|------|------|----------------|------|
| `cols_ <= 6144` | **FullLoad（全载）** | 7000/7001/9000 | 一行的列数据可全部载入 UB |
| `cols_ > 6144` | **SplitD（非全载）** | 7010/7011/9010 | 列维度超限，必须按列分块 |

- 核间按 **N 轴（行）** 分块：`blockFactorDx = ceilDiv(rows_, aivCoreNum_)`
- 每个核处理连续的多行数据。

---

## 2. 数学公式

RMSNorm 反向求 `dx` 的公式为：

```
rstd = 1 / rms
mean = sum(dy * gamma * x * rstd) / cols
dx = (dy * gamma - x * rstd * mean) * rstd
```

两个模板都严格遵循该公式，差异仅在于 **UB 数据装载策略** 和 **Reduce 实现方式**。

---

## 3. 全载模板：RegbaseDxFullLoad

### 3.1 核心思想

将 **一整行的所有列** 一次性载入 UB，对同一行数据在 UB 内完成：
1. 逐元素计算 `dy * gamma * x * rstd`
2. 对该行结果做 ReduceSum 得到 `mean`
3. 再次逐元素计算最终 `dx`

因为一行能全载入，所以 **不需要对列方向做多次 GM 搬运**。

### 3.2 UB 分块参数

```cpp
constexpr uint32_t UB_FACTOR_DX_FULL_LOAD = 6144;
ubFactor_   = 6144;               // 总 float 元素数
ubFactorD_  = colsAlign2VL_;      // 一行对齐到 2*VL（512B）后的元素数
ubFactorN_  = ubFactor_ / ubFactorD_; // 一次 SubProcess 处理的行数
colsAlignBlock_ = AlignUp(cols_, FLOAT_NUM_BLOCK); // 按 block 对齐
colsAlign2VL_   = AlignUp(cols_, FLOAT_NUM_2VL);   // 按 2*VL 对齐
```

- `ubFactorN_` 决定了一个 SubProcess 能处理几行（例如 cols=4096 时，ubFactorN_=1；cols=1024 时，ubFactorN_=6）。
- 使用 **Double Buffer**（`DB_NUM = 2`）掩盖搬运延迟。

### 3.3 核心流程（SubProcess）

```
CopyInGamma (仅首次，gamma 全局共享)
For rowBatch = 0; rowBatch < calcRowNum; rowBatch += ubFactorN_:
    CopyInDy  -> inQueueDy_.EnQue
    CopyInX   -> inQueueX_.EnQue
    CopyInRstd -> inQueueRstd_.EnQue

    DeQue 获取 dyLocal, xLocal, rstdLocal

    // -------- 第一阶段：计算中间项并 ReduceSum --------
    For r in [0, calcRowNumSub):
        Load rstdReg (broadcast)
        For i in [0, repeatCount):
            gammaReg = LoadAndCast(gamma)
            dyReg    = LoadAndCast(dy)
            mulReg2  = dyReg * gammaReg
            xReg     = LoadAndCast(x)
            mulReg0  = xReg * rstdReg
            mulReg3  = mulReg2 * mulReg0        // dy * gamma * x * rstd
            Store mulReg3 -> reduceBuf (对齐到 colsAlign2VL_)

    MultiReduceSum(tmpSumLocal, reduceLocal, calcRowNumSub)
    // 结果：tmpSumLocal[r] = sum(dy*gamma*x*rstd) for row r

    // -------- 第二阶段：计算最终 dx --------
    dxLocal = outQueueDx_.AllocTensor
    For r in [0, calcRowNumSub):
        Load rstdReg, meanReg (tmpSumLocal[r])
        meanReg = meanReg * (1.0f / cols_)      // 求平均
        For i in [0, repeatCount):
            gammaReg = LoadAndCast(gamma)
            dyReg    = LoadAndCast(dy)
            mulReg2  = dyReg * gammaReg         // dy * gamma
            xReg     = LoadAndCast(x)
            mulReg0  = xReg * rstdReg           // x * rstd
            mulReg4  = mulReg0 * meanReg        // x * rstd * mean
            subReg   = mulReg2 - mulReg4        // dy*gamma - x*rstd*mean
            dxReg    = subReg * rstdReg         // * rstd
            Store dxReg -> dxLocal (支持 float16 cast)

    EnQue dxLocal
    CopyOutDx
```

### 3.4 ReduceSum 实现（MultiReduceSum）

全载模板使用 **AR Pattern 的 `AscendC::ReduceSum`**，但为了处理尾块对齐，内部做了特殊处理：

1. **尾部清零**：如果 `colsAlign2VL_ > colsAlignBlock_`，对超出实际列数的对齐区域用 `Duplicate(0.0f)` 清零，避免脏数据参与求和。
2. **调用 ReduceSum**：
   ```cpp
   uint32_t srcShape[2] = {rows, colsAlign2VL_};
   AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dstLocal, srcLocal, srcShape, false);
   ```
   按行求和，每行输出一个标量到 `dstLocal`。

---

## 4. 非全载模板：RegbaseDxSplitD

### 4.1 核心思想

当列数 `cols_ > 6144`，UB 无法容纳一整行时，**按 D 轴（列）切分**：
- 对每行数据，分 **两次遍历** 所有列块：
  1. **FormerProcess**：遍历所有列块，计算 `dy * gamma * x * rstd` 并 ReduceSum，得到 `mean`
  2. **LatterProcess**：再次遍历所有列块，利用已求得的 `mean` 计算最终 `dx`

### 4.2 UB 分块参数

```cpp
constexpr uint32_t UB_FACTOR_DX_SPLIT_D = 4096;
ubFactorD_ = 4096;          // 单次处理的列元素数（float）
bodyPart_  = 小于 cols_ 的最大二次幂;  // Tiling 计算，用于 Reduce 对齐
```

- `ubFactorD_` 是固定的列分块大小。
- `bodyPart_` 决定了 ReduceSum 的“主体”长度（2 的幂次，便于 half-add 归约）。

### 4.3 核心流程（SubProcess，按行处理）

```
For rowIdx = 0; rowIdx < calcRowNum; rowIdx++:
    CopyInRstd(rowIdx, 1)
    rstdLocal = DeQue

    // ========== FormerProcess：求 mean ==========
    InitLevelLocal(level0/1/2 清零)
    For colIdx = 0; colIdx < bodyPart_; colIdx += ubFactorD_:
        CopyInGamma(colIdx, ubFactorD_)
        CopyInDy(rowIdx, colIdx, ubFactorD_)
        CopyInX(rowIdx, colIdx, ubFactorD_)
        ComputeMul<true>(rstdLocal, ubFactorD_)
        // reduceBuf[0 : ubFactorD_] = dy * gamma * x * rstd

        // Tail 块（bodyPart_ 之后的剩余列，与下一列块组成一个 2*ubFactorD_ 的幂次）
        if (bodyPart_ + colIdx < cols_):
            tailCount = Min(cols_ - bodyPart_ - colIdx, ubFactorD_)
            CopyInGamma(bodyPart_ + colIdx, tailCount)
            CopyInDy(rowIdx, bodyPart_ + colIdx, tailCount)
            CopyInX(rowIdx, bodyPart_ + colIdx, tailCount)
            ComputeMul<false>(rstdLocal, tailCount)
            // reduceBuf[ubFactorD_ : ubFactorD_+tailCount] = tail 数据

        reduceCount = ubFactorD_ + tailCount  // [4096, 8192]
        WholeReduceSum(...)                   // half-add 归约，结果写入多级 level buffer

    FinalLevelReduce(...)                     // 从 level buffer 得到最终 sum
    tmpSumLocal[0] = sum * (1.0f / cols_)     // mean

    // ========== LatterProcess：求 dx ==========
    For colIdx = 0; colIdx < cols_; colIdx += ubFactorD_:
        calcCount = Min(cols_ - colIdx, ubFactorD_)
        CopyInGamma(colIdx, calcCount)
        CopyInDy(rowIdx, colIdx, calcCount)
        CopyInX(rowIdx, colIdx, calcCount)
        ComputeLatter(rstdLocal, calcCount)
        // dx = (dy*gamma - x*rstd*mean) * rstd
        CopyOutDx(rowIdx, colIdx, calcCount)
```

### 4.4 ReduceSum 实现（WholeReduceSum / ReduceSumImpl）

SplitD 模板不调用库级 `ReduceSum`，而是使用 **自定义 Half-Add 归约**（`ReduceSumImpl`），原因：
- 列块长度不固定，且需要支持 `bodyPart_` 非 2 的幂次的尾部处理。
- `ReduceSumImpl` 将数据按 `powerSplit`（2 的幂次）拆分为 **main + tail**，分别两两相加、逐级归约。

**ReduceSumImpl 算法**：

```
count2VLAlign = AlignUp(count, FLOAT_NUM_2VL)
power = (count2VLAlign == 2*ubFactorD_) ? ubFactorD_ : 2*ubFactorD_;

remainTile   = count2VLAlign - power
masterTile   = power - remainTile
mergeTile    = power / 2

Phase 1 (remainRepeats):
    mainA = src[0..], mainB = src[1..]
    tailA = src[power..], tailB = src[power+1..]
    add = mainA + tailA + mainB + tailB
    ReduceSum -> workBuf[i]

Phase 2 (masterRepeats):
    处理 masterTile 剩余段
    ReduceSum -> workBuf[remainRepeats + i]

LocalMemBar

Phase 3 (mergeRepeats):
    对 workBuf 继续两两相加、ReduceSum

LocalMemBar

Phase 4 (final):
    最后一次 ReduceSum -> dst[offset]
```

此外，SplitD 使用了 **三级 Level Buffer**（`level0/1/2`）缓存多轮 Reduce 的中间结果：
- 每处理完一个列块的 `WholeReduceSum`，得到一个标量和。
- 当 `level0` 累积满 256 个时，触发 `LevelMerge` 归约到 `level1`；`level1` 满 256 个时再归约到 `level2`。
- 最后 `FinalLevelReduce` 从 `level0/1/2` 中选出有效层级，做最终归约。

---

## 5. 全载 vs 非全载对比总结

| 维度 | FullLoad（全载） | SplitD（非全载） |
|------|------------------|------------------|
| **触发条件** | `cols <= 6144` | `cols > 6144` |
| **行处理粒度** | 多行一批（`ubFactorN_`） | **每行独立处理** |
| **列处理方式** | 整行一次性 CopyIn | 按 `ubFactorD_=4096` 分块多次 CopyIn |
| **GM 搬运次数** | 少（一行只搬 1 次 dy/x） | 多（每行搬 `2 * ceil(cols/4096)` 次） |
| **ReduceSum** | 库级 `ReduceSum<AR>` + 尾部清零 | 自定义 `ReduceSumImpl`（half-add）+ 三级 level buffer |
| **UB 利用率** | 高（同时存多行，向量流水线友好） | 较低（单列块，reduce buffer 占用大） |
| **精度保障** | 尾部对齐区显式清零 | `bodyPart_` 取最大二次幂，tail 与 body 合并归约 |
| **同步特点** | 行内无额外同步，仅需队列 EnQue/DeQue | 每行内 Former/Latter 两阶段顺序执行，多列块间通过 buffer 复用衔接 |

---

## 6. 关键代码文件索引

| 文件 | 作用 |
|------|------|
| `op_kernel/arch35/rms_norm_grad_regbase_dx_full_load.h` | 全载 DX Kernel 类 |
| `op_kernel/arch35/rms_norm_grad_regbase_dx_split_d.h` | 非全载 SplitD DX Kernel 类 |
| `op_kernel/arch35/rms_norm_grad_regbase_common.h` | Regbase 公共工具（LoadAndCast、LevelMerge、ReduceSumImpl、MultiReduceSumImpl） |
| `op_kernel/rms_norm_grad_apt.cpp` | Kernel 入口，根据 TilingKey 分发模板 |
| `op_host/rms_norm_grad_regbase_tiling.cpp` | Tiling 逻辑，决定全载/非全载及 bodyPart_ |
| `op_host/rms_norm_grad_tiling.h` | TilingData 结构定义 |

---

## 7. 注意事项

1. **对齐要求**：
   - `colsAlignBlock_`：按 block（float 为 8，half 为 16）对齐，满足 DataCopyPad 的硬件对齐要求。
   - `colsAlign2VL_`：按 `2*VL = 128 float = 512B` 对齐，满足 `ReduceSum<AR>` 的对齐要求。

2. **类型转换**：
   - `LoadAndCast` 在输入为 `float16/bfloat16` 时，自动从 UB 解压并 `Cast` 到 float32 寄存器。
   - 输出 `dx` 为 `float16/bfloat16` 时，通过 `Cast<T_X, float, castTraitB322B16>` 回写。

3. **Gamma 共享**：
   - 全载模板在 `rowIdx==0` 时只拷贝一次 `gamma` 到 `gammaBuf_`（VECCALC）。
   - SplitD 模板每列块都需从 GM 重新拷贝 `gamma`，因为列块不连续复用同一 UB buffer。

4. **Tiling Key 组合**：
   - `700x`：标准 Regbase Dgamma 模板
   - `900x`/`901x`：BigM Dgamma 模板（M 极大时的特殊优化）
   - `8000`：Dgamma 为空（不需要计算 dgamma 的场景）
