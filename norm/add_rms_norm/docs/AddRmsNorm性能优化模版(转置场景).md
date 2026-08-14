# AddRmsNorm性能优化模版(转置场景)


# 修改记录

| 时间          | 特性                     | 修改人 | 涉及章节 |
| ------------- | ------------------------ | ------ | -------- |
| 2026年8月11日 | AddRmsNorm转置模版设计   | xxx    | 建档     |

# 1. 需求分析

## 1.1 需求背景

- AddRmsNorm算子在reduce轴（R轴）较小时，原有模板沿R轴做reduce时向量寄存器利用率极低。例如 `R=16, fp16` 时，VL=64，每次reduce只处理16个元素，利用率仅25%。
- 需要在R轴较小时，将数据转置使R轴变为外层维度，一次reduce可处理多行A轴数据，将向量寄存器利用率提升到100%。
- 参考实现：`activation/softmax_v2` 的 `ar_small_r` 转置方案。

## 1.2 基准分析

### 1.2.1 接口定义

```markup
func: npu_add_rms_norm(Tensor x1, Tensor x2, Tensor gamma, float epsilon=1e-06) -> (Tensor, Tensor, Tensor)
```

### 1.2.2 功能逻辑

```python
x = x1 + x2
rstd = 1 / sqrt(mean(x^2) + epsilon)
y = x * rstd * gamma
```

输出三个tensor：`y`（归一化结果）、`rstd`（每行一个float32）、`x`（x1+x2的结果）。

### 1.2.3 参数约束

| 参数    | 参数类型 | 数据类型                   | format | 说明                                 |
| ------- | -------- | -------------------------- | ------ | ------------------------------------ |
| x1      | input    | float16, float32, bfloat16 | ND     | 输入tensor，shape支持1-8维度         |
| x2      | input    | float16, float32, bfloat16 | ND     | 输入tensor，shape, dtype与x1一致     |
| gamma   | input    | float16, float32, bfloat16 | ND     | 输入tensor，shape与x最后几维保持一致 |
| y       | output   | float16, float32, bfloat16 | ND     | 输出tensor，shape, dtype与x1一致     |
| rstd    | output   | float32                    | ND     | 输出tensor，用于训练                 |
| x       | output   | float16, float32, bfloat16 | ND     | 输出tensor，shape, dtype与x1一致     |
| epsilon | attr     | float                      |        | 可选attr，默认1e-6，用来防止除0错误  |

## 1.3 需求分析总结

### 1.3.1 运行环境

Ascend950 (arch35)，AIV核数=56（UT环境配置 CORE_NUM=64 为总核数）。

### 1.3.2 交付件

| 序号 | 交付件              | 是否需要 | 涉及变动 | 备注           |
| ---- | ------------------- | -------- | -------- | -------------- |
| 01   | 算子kernel实现      | 是       | 是       | 新增kernel类   |
| 02   | 算子tiling函数      | 是       | 是       | 新增转置tiling逻辑 |
| 03   | TilingData结构定义  | 是       | 是       | 新增结构体     |
| 04   | Kernel入口分发      | 是       | 是       | 新增key=4000分发 |

# 2. 方案设计

## 2.1 核心思路

### 2.1.1 问题

数据排布 `[A, R]`，A = numRow（行数），R = numCol（reduce轴大小，最后一维连续）。

原有模板（key=1000）在UB中保持 `(A, R)` 排布，沿R轴做reduce。当R很小时，每次reduce只处理少量元素，向量寄存器利用率极低：

```
场景：numRow=256, numCol=16, dtype=fp16, VL=64

原有模板 UB内存排布 (A, R) = (5, 16)：

     R轴 →  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
   ┌─────────────────────────────────────────────────────────┐
A0 │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
A1 │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
A2 │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
A3 │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
A4 │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
   └─────────────────────────────────────────────────────────┘

reduce方向：行内reduce，每次只处理16个元素
向量寄存器利用率：16/64 = 25%
每行需要单独reduce，串行度高
```

### 2.1.2 方案

转置模板：将数据从 `(A, R)` 转置为 `(R, A)`，使R轴变为外层维度。一次 `ReduceSum<RA>` 可处理 `tileA0Len` 个行，向量寄存器利用率达100%。

三步转置方案（参考 softmax_v2 `ar_small_r`）：

```
场景：numRow=256, numCol=16, dtype=fp16, tileA0Len=128

步骤1: MultiCopy 转置搬入
  GM (A0=128, R=16) → UB (R=16, A0=128)

  GM内存 (A, R)：
       R轴 →  0  1  2 ... 15
   ┌──────────────────────┐
A0  │ x0 x1 x2 ... x15     │
A1  │ x0 x1 x2 ... x15     │
... │                      │
A127│ x0 x1 x2 ... x15     │
   └──────────────────────┘

  转置后 UB内存 (R, A0)：
        A轴 → 0   1   2  ... 127
   ┌────────────────────────────┐
R0  │ x0  x0  x0 ...  x0        │  ← 128个行的R0分量
R1  │ x1  x1  x1 ...  x1        │  ← 128个行的R1分量
... │                            │
R15 │ x15 x15 x15 ... x15       │
   └────────────────────────────┘

步骤2: ReduceSum<RA>（沿R外层reduce）
  对每个A0列（128列），把16个R行reduce成1个sum：

        A轴 → 0   1   2  ... 127
   ┌────────────────────────────┐
R0  │ x0  x0  x0 ...  x0        │
R1  │ x1  x1  x1 ...  x1        │  ReduceSum<RA>
... │                            │  → 一次处理128行！
R15 │ x15 x15 x15 ... x15       │
   └────────────────────────────┘
              ↓
   sum[0] sum[1] ... sum[127]   ← 128个sum，一次算完

  向量寄存器利用率：128/128 = 100%

步骤3: TransDataTo5HD 转置搬出
  计算完y后，UB (R, A0) → GM (A0, R)
```

### 2.1.3 性能对比

| | 原有模板 (key=1000) | 转置模板 (key=4000) |
|---|---|---|
| UB排布 | (A, R) | (R, A) |
| reduce方向 | 行内reduce R=16 | 列reduce，一次128行 |
| 向量寄存器利用率 | 16/64 = 25% | 64/64 = 100% |
| reduce次数 | 每行1次，A_ub次串行 | 1次ReduceSum处理全部A0行 |
| 跨核同步 | 无 | 无（R完整，同核reduce完） |

## 2.2 准入条件

```
!enableBatchInvariant && numCol <= 16 && dataType != ge::DT_FLOAT && numRow < numCore * 5 && UB空间足够
```

| 条件 | 原因 |
|------|------|
| `!enableBatchInvariant` | 转置后 `ReduceSum<RA>` 累加顺序随A轴排布变化，破坏batch一致性（`GetDeterministicLevel()==3`时禁用） |
| `numCol <= 16` | `TransDataTo5HD` 要求5HD格式（16的倍数），`numCol < 16` 时 `rAligned` 对齐到 16，padding 行和列需 zero-pad |
| `numRow < numCore * 5` | 参考 softmax_v2 ar_small_r 的 ARA 让位机制，numRow >= 280 时让位给 R 全载（性能更好） |
| `dataType != fp32` | `TransDataTo5HD` 的fp32参数在 `repeatTimes > 1` 时不可靠，会出错 |
| `UB空间足够` | 转置模板需要额外UB空间存转置数据，UB不够时fallback到SplitD |

### 2.2.1 batch一致性约束

```cpp
bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL); // == 3
```

- 转置后数据排布从 `(A, R)` 变为 `(R, A)`，`ReduceSum<RA>` 沿R轴外层reduce
- reduce的累加顺序与转置前的行内reduce不同，浮点累加顺序变化导致结果有微小差异
- 因此batch一致性场景禁用此模板，fallback到R全载模板（key=1000）或SplitD（key=2000）

### 2.2.2 numCol <= 16 约束

`TransDataTo5HD` 指令将 `(R, A0)` 转置回 `(A0, R)` 时，输出为5HD格式（R方向按16对齐）：

- `numCol == 16` 时，`rAligned == rTileBase == 16`，5HD格式无padding，输出正确
- `numCol < 16` 时，`rAligned = 16`（对齐到 `rTileBase`），padding 行和列需 zero-pad
- `numCol < 16` 时 `ReduceSum<RA>` 在 `tileA0Len == VL_FP32` 时精度异常，通过 tiling 强制 `a0TileNum >= 2`（即 `tileA0Len >= 2*VL_FP32`）规避
- `numCol < 16` 时需 zero-pad sq 的 padding R 行（numCol 到 rAligned-1），避免未初始化数据影响 ReduceSum
- `VL_FP32 = 64`（Ascend950，`GetVRegSize()=256 bytes`）

因此要求 `numCol == DATA_BLOCK_COUNT(16)`，即R轴恰好等于16。

### 2.2.3 fp32排除

`TransDataTo5HD` 的fp32模式存在已知问题：
- `repeatTimes > 1` 时参数计算不可靠，转置结果可能出错
- fp32场景下转置搬入（MultiCopy）和转置搬出（TransDataTo5HD）都受影响

因此fp32直接排除，走其他模板。

### 2.2.4 fallback逻辑

```
转置模板准入判断
  │
  ├─ UB 不够（a0TileNumMax < 1）? → TilingSplitD (key=2000)
  │
  └─ 否则 → 转置模板 (key=4000)
```

## 2.3 多核切分策略

### 2.3.1 切分计算

转置模板沿A轴切多核，R轴保持完整（不切R）。A轴按 `tileA0Len` 分tile，每个核处理若干tile：

```
a0TileBase = vlfp32                          // A轴每tile基准大小（VL_FP32=64，Ascend950）
a0TileNumMax = ubSize / (a0TileBase * (rFactor + FLOAT_BYTE_SIZE))  // UB能容纳的tile数
a0TileNumTmp = CeilDiv(numRow, a0TileBase)   // 总共需要的tile数
a0TileNum = min(a0TileNumMax, a0TileNumTmp)  // 取小值
a0TileNum = min(a0TileNum, MAX_A_LEN / a0TileBase)  // ReduceSum<RA> 限制
tileA0Len = a0TileNum * a0TileBase            // 每tile的A0行数
a0Outer = CeilDiv(numRow, tileA0Len)          // 总tile数
tilesPerCore = CeilDiv(a0Outer, numCore)      // 每核tile数
usedCoreNum = CeilDiv(a0Outer, tilesPerCore)  // 实际使用核数
tileA0Tail = numRow - tileA0Len * (a0Outer - 1)  // 最后一个tile的行数
```

### 2.3.2 地址偏移

每核负责的tile范围：

```
beginIdx = blockIdx * tilesPerCore
endIdx = min(beginIdx + tilesPerCore, totalTiles)

对每个tile curIdx:
  curTileA0Len = (curIdx == totalTiles - 1) ? tileA0Tail : tileA0Len
  xOffset = curIdx * tileA0Len * numCol       // GM偏移
```

### 2.3.3 完整示例

```
输入：numRow=256, numCol=16, numCore=56, dtype=fp16, vlfp32=128

计算：
  rTileBase  = 16                             // fp16，DATA_BLOCK_COUNT
  rAligned   = CeilDiv(16, 16) * 16 = 16
  a0TileBase = 64                             // VL_FP32 (Ascend950)
  rFactor    = 16 * (2*2 + 2*2 + 4*2) = 192   // fp16: 2bytes, double buffer=2
  a0TileNumMax = ubSize / (64 * (192 + 4)) ≈ 若干（取决于UB大小）
  a0TileNumTmp = CeilDiv(256, 64) = 4
  a0TileNum   = min(a0TileNumMax, 4) = 4
  tileA0Len   = 4 * 64 = 256
  a0Outer     = CeilDiv(256, 256) = 1         // 只有1个tile
  tilesPerCore = CeilDiv(1, 56) = 1
  usedCoreNum  = CeilDiv(1, 1) = 1            // 只用1个核

→ 256行一次全载，1个核处理完

如果 numRow=4096:
  a0TileNumTmp = CeilDiv(4096, 64) = 64
  a0TileNum   = min(a0TileNumMax, 64)（取决于UB）
  假设 a0TileNum = 4, tileA0Len = 256
  a0Outer     = CeilDiv(4096, 256) = 16       // 16个tile
  tilesPerCore = CeilDiv(16, 56) = 1
  usedCoreNum  = 16                           // 用16个核
```

## 2.4 转置技术详解

### 2.4.1 MultiCopy 转置搬入

使用 `DataCopy<T, CONST_TWO, config>` 的 MultiCopy 功能实现 GM → UB 的转置搬入：

```cpp
static constexpr MultiCopyConfig config = {false};
MultiCopyLoopInfo<TRANS_CONST_TWO> copyLoopInfo;
copyLoopInfo.loopSrcStride[0] = 1;            // 源内层stride：R方向连续
copyLoopInfo.loopSrcStride[1] = numCol;        // 源外层stride：跳到下一行
copyLoopInfo.loopDstStride[0] = tileA0Len;     // 目的内层stride：跳到下一个A0
copyLoopInfo.loopDstStride[1] = 1;             // 目标外层stride：A0方向连续
copyLoopInfo.loopSize[0] = numCol;             // 外层循环：R次
copyLoopInfo.loopSize[1] = curTileA0Len;       // 内层循环：A0次

DataCopy<T, TRANS_CONST_TWO, config>(x1Local, xGm1[xGmOffset], params);
```

效果：
```
GM (A0, R) → UB (R, A0)

GM:  行优先存储，A0连续，每行R个元素
     x[A0_0][R_0], x[A0_0][R_1], ..., x[A0_0][R_15],
     x[A0_1][R_0], x[A0_1][R_1], ..., x[A0_1][R_15],
     ...

UB:  转置后，R在外层，A0在内层
     x[R_0][A0_0], x[R_0][A0_1], ..., x[R_0][A0_127],
     x[R_1][A0_0], x[R_1][A0_1], ..., x[R_1][A0_127],
     ...
     x[R_15][A0_0], x[R_15][A0_1], ..., x[R_15][A0_127],
```

### 2.4.2 ReduceSum<RA>

转置后数据排布为 `(R, A0)`，使用 `ReduceSum<Pattern::Reduce::RA>` 沿R轴（外层）做reduce：

```cpp
uint32_t srcShape[2] = {numCol, tileA0Len};  // {R, A0}
AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(sumLocal, sq, srcShape, false);
```

- `srcShape = {R, A0}`：外层R=16行，内层A0=tileA0Len列
- reduce方向：沿外层R轴reduce，每列（A0方向）的16个元素求和
- 输出：`sumLocal[0..tileA0Len-1]`，每个A0列对应一个sum
- `true`：表示reduce后结果保留在UB中（不搬出）

```
        A轴 → 0   1   2  ... tileA0Len-1
   ┌────────────────────────────────────────┐
R0  │ sq  sq  sq ... sq                     │
R1  │ sq  sq  sq ... sq                     │  ReduceSum<RA>
... │                                        │  沿R方向reduce
R15 │ sq  sq  sq ... sq                     │
   └────────────────────────────────────────┘
              ↓
   sum[0]  sum[1]  sum[2] ... sum[tileA0Len-1]
```

### 2.4.3 TransDataTo5HD 转置搬出

计算完y后，需要将 `(R, A0)` 转置回 `(A0, R)` 搬出到GM。使用 `TransDataTo5HD` 指令：

```
UB (R, A0) → UB (A0, R) → GM (A0, R)

fp16/bf16 版本：
  rRepeartTimes = CeilDiv(rAligned, rTileBase)  // = CeilDiv(16, 16) = 1
  aRepeartTimes = CeilDiv(curTileA0Len, rTileBase)

  对每个R块（rTileBase=16行一组）：
    srcLocalList[16] = 源的16个R行指针
    dstLocalList[16] = 目标的16个A0行指针
    TransDataTo5HD(dstLocalList, srcLocalList, params)

  结果：(R=16, A0) → (A0, R=16)，每行R=16个元素，连续存储
```

转置后用 `DataCopyPad` 搬出到GM，`srcStride` 跳过 5HD 对齐的 padding。

## 2.5 Kernel实现设计

### 2.5.1 类结构

```cpp
template <typename T>
class KernelAddRmsNormRegBaseTrans {
    // 入口
    void Init(GM_ADDR x1, x2, gamma, y, rstd, x, const AddRMSNormRegbaseTransTilingData* tiling);
    void Process();

    // 搬入
    void CopyInGamma();                          // DataCopyPad 搬入gamma
    void CopyInX(int64_t xGmOffset, uint32_t curTileA0Len);  // MultiCopy 转置搬入

    // 计算
    void Compute(uint32_t curTileA0Len, LocalTensor<T>& gammaLocal);
    void ComputeRstd(LocalTensor<float>& sumLocal, LocalTensor<float>& rstdLocal, uint32_t curTileA0Len);

    // 搬出
    void CopyOutY(int64_t yGmOffset, uint32_t curTileA0Len);   // TransDataTo5HD 转置 + DataCopyPad 搬出
    void CopyOutX(int64_t xGmOffset, uint32_t curTileA0Len);   // TransDataTo5HD 转置 + DataCopyPad 搬出
    void CopyOutRstd(int64_t rstdOffset, uint32_t curTileA0Len);  // DataCopyPad 搬出

    // 转置辅助
    void CalcTransposeFp16(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileA0Len);
    void CalcTransposeFp32(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileA0Len);

    // Queue/Buffer
    TQue<VECIN, 2>  x1Queue_, x2Queue_, gammaQueue_;
    TQue<VECOUT, 2> yQueue_, xOutQueue_;
    TBuf<VECCALC>   xAddBuf_, sqBuf_, tmpBuf_, sumBuf_, rstdBuf_;

    // GM
    GlobalTensor<T> xGm1, xGm2, gammaGm, yGm, xOutGm;
    GlobalTensor<float> rstdGm;

    // Tiling参数
    uint64_t numRow, numCol, rAligned, rTileBase;
    uint64_t tileA0Len, tileA0Tail, totalTiles, tilesPerCore;
    float epsilon, avgFactor;
};
```

### 2.5.2 Process 主流程

```cpp
void Process() {
    int64_t blockIdx = GetBlockIdx();
    int64_t beginIdx = blockIdx * tilesPerCore;
    int64_t endIdx = min(beginIdx + tilesPerCore, totalTiles);

    CopyInGamma();
    LocalTensor<T> gammaLocal = gammaQueue_.DeQue<T>();

    for (int64_t curIdx = beginIdx; curIdx < endIdx; curIdx++) {
        uint32_t curTileA0Len = (curIdx == totalTiles - 1) ? tileA0Tail : tileA0Len;
        int64_t xOffset = curIdx * tileA0Len * numCol;

        CopyInX(xOffset, curTileA0Len);              // MultiCopy 转置搬入
        Compute(curTileA0Len, gammaLocal);            // x1+x2, sq, ReduceSum<RA>, rstd, y
        CopyOutY(xOffset, curTileA0Len);              // TransDataTo5HD 转置搬出 y
        CopyOutX(xOffset, curTileA0Len);              // TransDataTo5HD 转置搬出 xOut
        CopyOutRstd(curIdx * tileA0Len, curTileA0Len); // 搬出 rstd
    }
    gammaQueue_.FreeTensor(gammaLocal);
}
```

### 2.5.3 Compute 详细流程

```
1. DeQue x1Local, x2Local（已是 (R, A0) 排布，由 MultiCopy 转置）

2. x1+x2 → xAdd(fp32):
   - fp32: Add(xAdd, x1Local, x2Local, totalLen)
   - fp16/bf16: Cast(x1Fp32, x1Local) + Cast(x2Fp32, x2Local) + Add(xAdd, x1Fp32, x2Fp32)

3. sq = xAdd * xAdd

4. pad 末尾 A0 tail（如果 curTileA0Len < tileA0Len）:
   对每个R行 i: Duplicate(sq[i*tileA0Len + curTileA0Len], 0.0f, padLen)
   → 保证 ReduceSum<RA> 结果正确

5. ReduceSum<RA>(sumLocal, sq, {numCol, tileA0Len})
   → sumLocal[0..curTileA0Len-1]，每个A0列一个sum

6. ComputeRstd:
   rstd = 1 / sqrt(sum * avgFactor + epsilon)
   → rstdLocal[0..curTileA0Len-1]

7. Compute 中计算 y（在 (R, A0) 排布上）:
   Cast gamma 到 gammaFp32
   V→S 同步读 gamma 标量数组
   对每个R行 i:
     yFp32 = Muls(xAdd[i*tileA0Len..], gammaVals[i], curTileA0Len)  // x * gamma
     yFp32 = Mul(yFp32, rstdLocal, curTileA0Len)                    // * rstd
     yLocal[i*tileA0Len..] = Cast(yFp32)
     xOutLocal[i*tileA0Len..] = Cast(xAdd[i*tileA0Len..])

8. pad padding 行（numCol 到 rAligned-1）为 0（防御性代码，当前准入 numCol==16 下不执行）:
   → 供 TransDataTo5HD 正确处理

9. EnQue yLocal, xOutLocal
```

#### y 计算在 (R, A0) 排布上

数据是 `(R, A0)` 排布：外层R行，每行 `tileA0Len` 个A0元素。

```
     A轴 → 0    1    2  ... tileA0Len-1
   ┌──────────────────────────────────────┐
R0  │ y00  y01  y02 ... y0n               │  y = xAdd * gamma[0] * rstd[0..n-1]
R1  │ y10  y11  y12 ... y1n               │  y = xAdd * gamma[1] * rstd[0..n-1]
... │                                      │
R15 │ y150 y151 y152 ... y15n              │  y = xAdd * gamma[15] * rstd[0..n-1]
   └──────────────────────────────────────┘

gamma 是 R 标量数组（16个值），逐R行广播
rstd 是 A0 向量（curTileA0Len个值），通过向量广播
```

对每个R行 `i`：
1. `Muls(yFp32, xAdd[i*tileA0Len..], gammaVals[i], curTileA0Len)` — x * gamma标量广播
2. `Mul(yFp32, yFp32, rstdLocal, curTileA0Len)` — * rstd向量
3. `Cast(yLocal[i*tileA0Len..], yFp32, CAST_DOWN)` — 转回T类型

gamma 通过 V→S 同步读到标量数组 `gammaVals[16]`，逐R行用标量广播。这是因为 gamma 是 1D 的 R 维向量，在 `(R, A0)` 排布下每行只有一个标量值。

### 2.5.4 CopyOutY / CopyOutX 转置搬出

```
1. DeQue yLocal（(R, A0) 排布）

2. TransDataTo5HD 转置: (R, A0) → (A0, R)
   yTrans = xAddBuf_.Get<T>()   // 复用 xAddBuf 作为转置输出
   CalcTransposeFp16(yLocal, yTrans, curTileA0Len)

3. DataCopyPad 搬出:
   params.blockCount = curTileA0Len    // A0行数
   params.blockLen = numCol * sizeof(T)  // 每行R个元素
   params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE
   DataCopyPad(yGm[yGmOffset], yTrans, params)

4. FreeTensor yLocal
```

`srcStride` 跳过 5HD 格式中 R 方向的对齐 padding。例如 fp16 `numCol=16, rAligned=16`，`srcAlignLen = 16*2 = 32 bytes`，`rAligned*sizeof(T) = 32 bytes`，`srcStride = 0`（无padding需要跳过）。

## 2.6 UB空间分配

### 2.6.1 Buffer列表

| Buffer     | 位置   | 大小 | 用途 |
| ---------- | ------ | ---- | ---- |
| x1Queue_   | VECIN  | 2 * tileA0Len * rAligned * sizeof(T) | 转置搬入x1（双buffer） |
| x2Queue_   | VECIN  | 2 * tileA0Len * rAligned * sizeof(T) | 转置搬入x2（双buffer） |
| yQueue_    | VECOUT | 2 * tileA0Len * rAligned * sizeof(T) | 输出y（双buffer） |
| xOutQueue_ | VECOUT | 2 * tileA0Len * rAligned * sizeof(T) | 输出xOut（双buffer） |
| gammaQueue_| VECIN  | 2 * rAligned * sizeof(T) | 搬入gamma（双buffer） |
| xAddBuf_   | VECCALC| 2 * tileA0Len * rAligned * sizeof(float) | x1+x2的fp32结果 + 转置输出复用 |
| sqBuf_     | VECCALC| 2 * tileA0Len * rAligned * sizeof(float) | sq=xAdd^2 + 转置中间复用 |
| tmpBuf_    | VECCALC| tileA0Len * rAligned * sizeof(float) | gammaFp32 / x1Fp32中间结果 |
| sumBuf_    | VECCALC| tileA0Len * sizeof(float) | ReduceSum输出 |
| rstdBuf_   | VECCALC| tileA0Len * sizeof(float) | rstd计算结果 |

其中 `rAligned = CeilDiv(numCol, rTileBase) * rTileBase`，`numCol==16` 时 `rAligned==16`。

### 2.6.2 UB总空间估算

```
rFactor = rAligned * (curElementByte * 2 + curElementByte * 2 + FLOAT_BYTE_SIZE * 2)
        = 16 * (2*2 + 2*2 + 4*2) = 16 * 16 = 256 bytes（fp16）

UB总空间 ≈ 5 * 2 * tileA0Len * rAligned * sizeof(T)     // 5个双buffer Queue
         + 2 * 2 * tileA0Len * rAligned * sizeof(float)   // xAddBuf + sqBuf（双倍供转置）
         + tileA0Len * rAligned * sizeof(float)             // tmpBuf
         + 2 * tileA0Len * sizeof(float)                    // sumBuf + rstdBuf
```

`xAddBuf_` 和 `sqBuf_` 需要双倍空间（`BUFFER_NUM * xShapeLen * sizeof(float)`），因为 `ReduceSum<RA>` 需要工作空间，且转置搬出时复用作为 `TransDataTo5HD` 的输出buffer。

### 2.6.3 a0TileNumMax 计算

tiling 中根据UB大小计算每tile最多能容纳的A0行数：

```cpp
int64_t a0TileNumMax = ubSize / (a0TileBase * (rFactor + FLOAT_BYTE_SIZE));
```

- `a0TileBase = vlfp32`（Ascend950 上为 64）
- `rFactor` 是每A0行的R方向总字节数（含所有buffer）
- `FLOAT_BYTE_SIZE` 是额外的sumBuf/rstdBuf开销
- 如果 `a0TileNumMax < 1`，说明UB不够，fallback到SplitD

### 2.6.4 MAX_A_LEN 限制

`ReduceSum<RA>` 对 `tileA0Len` 有上限要求（`MAX_A_LEN = 128`，即 `2*VL_FP32`），tiling 中限制：

```cpp
a0TileNum = min(a0TileNum, MAX_A_LEN / a0TileBase);
```

`tileA0Len > 128`（即 `2*VL_FP32`）时 `ReduceSum<RA>` 会崩溃，因此通过 `MAX_A_LEN` 限制 `a0TileNum`。
`numCol < 16` 时额外强制 `a0TileNum >= 2`，确保 `tileA0Len >= 2*VL_FP32`，规避 `ReduceSum<RA>` 在 `tileA0Len == VL_FP32` 时的精度异常。

## 2.7 Tiling数据结构

```cpp
BEGIN_TILING_DATA_DEF(AddRMSNormRegbaseTransTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);        // A轴行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);         // R轴长度
TILING_DATA_FIELD_DEF(uint64_t, rAligned);       // R轴对齐后长度（=numCol，因为numCol==16）
TILING_DATA_FIELD_DEF(uint64_t, rTileBase);      // R轴tile基准（fp16/bf16=16）
TILING_DATA_FIELD_DEF(uint64_t, totalTiles);     // 总tile数
TILING_DATA_FIELD_DEF(uint64_t, tilesPerCore);   // 每核tile数
TILING_DATA_FIELD_DEF(uint64_t, tileA0Len);      // 每tile的A0行数
TILING_DATA_FIELD_DEF(uint64_t, tileA0Tail);     // 最后一个tile的A0行数
TILING_DATA_FIELD_DEF(float, epsilon);           // epsilon
TILING_DATA_FIELD_DEF(float, avgFactor);         // 1/numCol
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddRmsNorm_4000, AddRMSNormRegbaseTransTilingData)
```

## 2.8 模板选择优先级

```
TilingAddRmsNormRegbase(context)
  │
  ├─ 1. !enableBatchInvariant && numCol <= 16 && dataType != fp32 && numRow < numCore*5 ?
  │     YES → 转置模板 (key=4000)
  │            └─ UB 不够? → fallback 切 R (key=2000)
  │
  ├─ 2. !enableBatchInvariant && numRow < numCore ?
  │     YES → 多核切 reduce 模板 (key=3000)
  │            └─ coresPerGroup < 2? → fallback 切 R (key=2000)
  │
  ├─ 3. rowFactor >= 1 ? (R 能全载)
  │     YES → R 全载模板 (key=1000)
  │
  └─ 4. fallback → 切 R 模板 (key=2000)
```

转置模板优先级最高的原因：`numCol==16 && numRow<56` 时转置模板和SplitAR都能进入，但SplitAR会把R=16拆给多核（每核只分1-2个元素），SyncAll开销远大于计算量。转置模板保持R完整，`ReduceSum<RA>` 一次处理128行，效率远高于SplitAR。

## 2.9 跨pipe同步

### 2.9.1 gamma 标量读取（V→S）

`Compute` 中需要将 gamma 向量读到标量寄存器，逐R行广播：

```cpp
event_t event_v_s = FetchEventID(HardEvent::V_S);
SetFlag<HardEvent::V_S>(event_v_s);
WaitFlag<HardEvent::V_S>(event_v_s);

float gammaVals[16];
for (uint32_t i = 0; i < numCol && i < 16; i++) {
    gammaVals[i] = gammaFp32.GetValue(i);
}
```

### 2.9.2 rstd 标量广播（S→V）

每个R行的计算需要将 gamma 标量传到 Vector pipe：

```cpp
for (uint32_t i = 0; i < numCol; i++) {
    event_t event_s_v = FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(event_s_v);
    WaitFlag<HardEvent::S_V>(event_s_v);
    Muls(yFp32, xAdd[offset], gammaVals[i], curTileA0Len);
    ...
}
```

## 2.10 函数原型

```cpp
extern "C" __global__ __aicore__ void add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma,
    GM_ADDR y, GM_ADDR rstd, GM_ADDR x,
    GM_ADDR workspace, GM_ADDR tiling)
```

## 2.11 涉及文件

| 文件 | 操作 |
|------|------|
| `op_host/add_rms_norm_tiling.h` | 修改：新增 `AddRMSNormRegbaseTransTilingData` 结构 + REGISTER |
| `op_host/add_rms_norm_tiling_arch35.cpp` | 修改：新增转置模板选择逻辑 + tiling计算 |
| `op_kernel/add_rms_norm_apt.cpp` | 修改：新增 key=4000 分发 |
| `op_kernel/arch35/add_rms_norm_regbase_trans.h` | **新增**：转置模板kernel |
| `norm/inplace_add_rms_norm/op_kernel/inplace_add_rms_norm_apt.cpp` | 修改：同步新增 key=4000 分发 |

# 3. 验证情况

## 3.1 ST验证

### 转置模板命中的 case（key=4000）

| case | shape | dtype | 实际key | 结果 |
|------|-------|-------|---------|------|
| AddRmsNorm_transpose_fp16_256_16 | [256, 16] | fp16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_256_16 | [256, 16] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_fp16_192_16 | [192, 16] | fp16 | 4000 | PASS（tail tile 路径） |
| AddRmsNorm_transpose_bf16_176_16 | [176, 16] | bf16 | 4000 | PASS（tail tile 路径） |
| AddRmsNorm_transpose_fp16_64_8 | [64, 8] | fp16 | 4000 | PASS（numCol<16，强制tileA0Len>=2*VL_FP32） |
| AddRmsNorm_transpose_fp16_128_8 | [128, 8] | fp16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_256_8 | [256, 8] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_fp16_128_4 | [128, 4] | fp16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_64_8 | [64, 8] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_128_4 | [128, 4] | bf16 | 4000 | PASS |

### fallback case（命名为 transpose_* 但实际不走 key=4000）

| case | shape | dtype | 实际key | fallback 原因 |
|------|-------|-------|---------|------|
| AddRmsNorm_transpose_fp16_512_16 | [512, 16] | fp16 | 1000 | numRow=512 >= 280，让位给 R 全载 |
| AddRmsNorm_transpose_fp32_64_8 | [64, 8] | fp32 | 1000 | fp32 被排除 |
| AddRmsNorm_transpose_fp32_256_16 | [256, 16] | fp32 | 1000 | fp32 被排除 |

ST 101/101 PASS（包含其他模板的case）。

## 3.2 UT验证

| 测试 | shape | dtype | 预期key | 结果 |
|------|-------|-------|---------|------|
| add_rms_norm_tiling_transpose_001 | [64, 16] | fp16 | 4000 | PASS |
| add_rms_norm_tiling_transpose_batch_invariant | [64, 16] fp16, deterministic=3 | ≠4000 | PASS（禁用转置） |
| add_rms_norm_tiling_transpose_fp32_excluded | [64, 16] | fp32 | 1000 | PASS（fp32排除） |
| add_rms_norm_tiling_split_ar_batch_invariant | [1, 8192] fp16, deterministic=3 | ≠3000 | PASS（禁用SplitAR） |

UT 15/15 PASS。
