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
A │ x  x  x  x  x  x  x  x  x  x  x  x  x  x  x  x         │ ← reduce这16个→1个sum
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

转置模板：将数据从 `(A, R)` 转置为 `(R, A)`，使R轴变为外层维度。一次 `ReduceSum<RA>` 可处理 `tileALen` 个行，向量寄存器利用率达100%。

三步转置方案（参考 softmax_v2 `ar_small_r`）：

```
场景：numRow=256, numCol=16, dtype=fp16, tileALen=128

步骤1: MultiCopy 转置搬入
  GM (A=128, R=16) → UB (R=16, A=128)

  GM内存 (A, R)：
       R轴 →  0  1  2 ... 15
   ┌──────────────────────┐
A  │ x0 x1 x2 ... x15     │
A1  │ x0 x1 x2 ... x15     │
... │                      │
A127│ x0 x1 x2 ... x15     │
   └──────────────────────┘

  转置后 UB内存 (R, A)：
        A轴 → 0   1   2  ... 127
   ┌────────────────────────────┐
R0  │ x0  x0  x0 ...  x0        │  ← 128个行的R0分量
R1  │ x1  x1  x1 ...  x1        │  ← 128个行的R1分量
... │                            │
R15 │ x15 x15 x15 ... x15       │
   └────────────────────────────┘

步骤2: ReduceSum<RA>（沿R外层reduce）
  对每个A列（128列），把16个R行reduce成1个sum：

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
  计算完y后，UB (R, A) → GM (A, R)
```

### 2.1.3 性能对比

| | 原有模板 (key=1000) | 转置模板 (key=4000) |
|---|---|---|
| UB排布 | (A, R) | (R, A) |
| reduce方向 | 行内reduce R=16 | 列reduce，一次128行 |
| 向量寄存器利用率 | 16/64 = 25% | 64/64 = 100% |
| reduce次数 | 每行1次，A_ub次串行 | 1次ReduceSum处理全部A行 |
| 跨核同步 | 无 | 无（R完整，同核reduce完） |

## 2.2 准入条件

```
!enableBatchInvariant && numCol <= DATA_BLOCK_COUNT && !inFullLoadPreferredRange
```

| 条件 | 原因 |
|------|------|
| `!enableBatchInvariant` | 转置后 `ReduceSum<RA>` 累加顺序随A轴排布变化，破坏batch一致性（`GetDeterministicLevel()==3`时禁用） |
| `numCol <= DATA_BLOCK_COUNT` | `TransDataTo5HD` 要求5HD格式（rTileBase的倍数），`numCol < rTileBase` 时 `rAligned` 对齐到 `rTileBase`，padding 行和列需 zero-pad |
| `!inFullLoadPreferredRange` | `numRow >= numCore * MIN_A_LEN` 时让位给 R 全载（性能更好），参考 softmax_v2 ar_small_r 的 ARA 让位机制 |
| `UB空间足够` | 转置模板需要额外UB空间存转置数据，UB不够时fallback到SplitD |

### 2.2.1 batch一致性约束

```cpp
bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL); // == 3
```

- 转置后数据排布从 `(A, R)` 变为 `(R, A)`，`ReduceSum<RA>` 沿R轴外层reduce
- reduce的累加顺序与转置前的行内reduce不同，浮点累加顺序变化导致结果有微小差异
- 因此batch一致性场景禁用此模板，fallback到R全载模板（key=1000）或SplitD（key=2000）

### 2.2.2 numCol <= DATA_BLOCK_COUNT 约束

`TransDataTo5HD` 指令将 `(R, A)` 转置回 `(A, R)` 时，输出为5HD格式（R方向按 `rTileBase` 对齐）：

- `rTileBase`：fp16/bf16 时为 `DATA_BLOCK_COUNT = 16`，fp32 时为 `DATA_BLOCK_COUNT / 2 = 8`（fp32 元素 4 字节，32B/4B=8 个元素 per TransDataTo5HD tensor）
- `numCol == rTileBase` 时，`rAligned == rTileBase`，5HD格式无padding，输出正确
- `numCol < rTileBase` 时，`rAligned = rTileBase`（对齐到 `rTileBase`），padding 行和列需 zero-pad
- `numCol < rTileBase` 时 `ReduceSum<RA>` 在 `tileALen == VL_FP32` 时精度异常，通过 tiling 强制 `aTileNum >= 2`（即 `tileALen >= 2*VL_FP32`）规避
- `numCol < rTileBase` 时需 zero-pad sq 的 padding R 行（numCol 到 rAligned-1），避免未初始化数据影响 ReduceSum
- `VL_FP32 = 64`（Ascend950，`GetVRegSize()=256 bytes`）

因此要求 `numCol <= DATA_BLOCK_COUNT`，即R轴不超过16。

### 2.2.3 fp32 支持

转置模板现已支持 fp32，关键改动：

- **rTileBase = 8**：fp32 元素 4 字节，`TransDataTo5HD` 每次 32B/4B=8 个元素，因此 `rTileBase = DATA_BLOCK_COUNT / 2 = 8`
- **CalcTransposeFp32**：fp32 转置路径实际使用，`TransDataTo5HD` 的 `srcLocalList`/`dstLocalList` 按 8 行一组组织（而非 fp16/bf16 的 16 行一组）
- **gamma fp32 处理**：使用 `Adds(gammaFp32, gammaLocal, 0.0f, numCol)` 而非 `Cast(gammaFp32, gammaLocal, CAST_NONE, numCol)`，因为 `Cast` 在源类型和目标类型相同时被编译器优化为 no-op，导致后续 V→S 同步读取到未初始化数据。`Adds` 加 0.0f 虽然语义上等价于拷贝，但会生成实际的 Vector 指令，确保 V→S 同步正确

### 2.2.4 fallback逻辑

```
转置模板准入判断
  │
  ├─ UB 不够（aTileNumMax < 1）? → TilingSplitD (key=2000)
  │
  └─ 否则 → 转置模板 (key=4000)
```

## 2.3 多核切分策略

### 2.3.1 切分计算

转置模板沿A轴切多核，R轴保持完整（不切R）。A轴按 `tileALen` 分tile，每个核处理若干tile：

```
aTileBase = vlfp32                          // A轴每tile基准大小（VL_FP32=64，Ascend950）
aTileNumMax = ubSize / (aTileBase * (rFactor + FLOAT_BYTE_SIZE))  // UB能容纳的tile数
aTileNumTmp = CeilDiv(numRow, aTileBase)   // 总共需要的tile数
aTileNum = min(aTileNumMax, aTileNumTmp)  // 取小值
aTileNum = min(aTileNum, MAX_A_LEN / aTileBase)  // ReduceSum<RA> 限制
tileALen = aTileNum * aTileBase            // 每tile的A行数
aOuter = CeilDiv(numRow, tileALen)          // 总tile数
tilesPerCore = CeilDiv(aOuter, numCore)      // 每核tile数
usedCoreNum = CeilDiv(aOuter, tilesPerCore)  // 实际使用核数
tileATail = numRow - tileALen * (aOuter - 1)  // 最后一个tile的行数
```

### 2.3.2 地址偏移

每核负责的tile范围：

```
beginIdx = blockIdx * tilesPerCore
endIdx = min(beginIdx + tilesPerCore, totalTiles)

对每个tile curIdx:
  curTileALen = (curIdx == totalTiles - 1) ? tileATail : tileALen
  xOffset = curIdx * tileALen * numCol       // GM偏移
```

### 2.3.3 完整示例

```
输入：numRow=256, numCol=16, numCore=56, dtype=fp16, vlfp32=128

计算：
  rTileBase  = 16                             // fp16/bf16，DATA_BLOCK_COUNT；fp32 时为 8（DATA_BLOCK_COUNT/2）
  rAligned   = CeilDiv(16, 16) * 16 = 16
  aTileBase = 64                             // VL_FP32 (Ascend950)
  rFactor    = 16 * (2*2 + 2*2 + 4*2) = 192   // fp16: 2bytes, double buffer=2
  aTileNumMax = ubSize / (64 * (192 + 4)) ≈ 若干（取决于UB大小）
  aTileNumTmp = CeilDiv(256, 64) = 4
  aTileNum   = min(aTileNumMax, 4) = 4
  tileALen   = 4 * 64 = 256
  aOuter     = CeilDiv(256, 256) = 1         // 只有1个tile
  tilesPerCore = CeilDiv(1, 56) = 1
  usedCoreNum  = CeilDiv(1, 1) = 1            // 只用1个核

→ 256行一次全载，1个核处理完

如果 numRow=4096:
  aTileNumTmp = CeilDiv(4096, 64) = 64
  aTileNum   = min(aTileNumMax, 64)（取决于UB）
  假设 aTileNum = 4, tileALen = 256
  aOuter     = CeilDiv(4096, 256) = 16       // 16个tile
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
copyLoopInfo.loopDstStride[0] = tileALen;     // 目的内层stride：跳到下一个A
copyLoopInfo.loopDstStride[1] = 1;             // 目标外层stride：A方向连续
copyLoopInfo.loopSize[0] = numCol;             // 外层循环：R次
copyLoopInfo.loopSize[1] = curTileALen;       // 内层循环：A次

DataCopy<T, TRANS_CONST_TWO, config>(x1Local, xGm1[xGmOffset], params);
```

效果：
```
GM (A, R) → UB (R, A)

GM:  行优先存储，A连续，每行R个元素
     x[A_0][R_0], x[A_0][R_1], ..., x[A_0][R_15],
     x[A_1][R_0], x[A_1][R_1], ..., x[A_1][R_15],
     ...

UB:  转置后，R在外层，A在内层
     x[R_0][A_0], x[R_0][A_1], ..., x[R_0][A_127],
     x[R_1][A_0], x[R_1][A_1], ..., x[R_1][A_127],
     ...
     x[R_15][A_0], x[R_15][A_1], ..., x[R_15][A_127],
```

### 2.4.2 ReduceSum<RA>

转置后数据排布为 `(R, A)`，使用 `ReduceSum<Pattern::Reduce::RA>` 沿R轴（外层）做reduce：

```cpp
uint32_t srcShape[2] = {numCol, tileALen};  // {R, A}
AscendC::ReduceSum<float, Pattern::Reduce::RA, true>(sumLocal, sq, srcShape, false);
```

- `srcShape = {R, A}`：外层R=16行，内层A=tileALen列
- reduce方向：沿外层R轴reduce，每列（A方向）的16个元素求和
- 输出：`sumLocal[0..tileALen-1]`，每个A列对应一个sum
- `true`：表示reduce后结果保留在UB中（不搬出）

```
        A轴 → 0   1   2  ... tileALen-1
   ┌────────────────────────────────────────┐
R0  │ sq  sq  sq ... sq                     │
R1  │ sq  sq  sq ... sq                     │  ReduceSum<RA>
... │                                        │  沿R方向reduce
R15 │ sq  sq  sq ... sq                     │
   └────────────────────────────────────────┘
              ↓
   sum[0]  sum[1]  sum[2] ... sum[tileALen-1]
```

### 2.4.3 TransDataTo5HD 转置搬出

计算完y后，需要将 `(R, A)` 转置回 `(A, R)` 搬出到GM。使用 `TransDataTo5HD` 指令：

```
UB (R, A) → UB (A, R) → GM (A, R)

fp16/bf16 版本（rTileBase=16）：
  rRepeartTimes = CeilDiv(rAligned, rTileBase)  // = CeilDiv(16, 16) = 1
  aRepeartTimes = CeilDiv(curTileALen, rTileBase)

  对每个R块（rTileBase=16行一组）：
    srcLocalList[16] = 源的16个R行指针
    dstLocalList[16] = 目标的16个A行指针
    TransDataTo5HD(dstLocalList, srcLocalList, params)

  结果：(R=16, A) → (A, R=16)，每行R=16个元素，连续存储

fp32 版本（rTileBase=8）：
  rRepeartTimes = CeilDiv(rAligned, rTileBase)  // = CeilDiv(8, 8) = 1（numCol<=8时）
  aRepeartTimes = CeilDiv(curTileALen, TRANS_DATA_BLOCK_COUNT)  // TRANS_DATA_BLOCK_COUNT=16

  对每个R块（rTileBase=8行一组），srcLocalList/dstLocalList 按 8+8 分两组填充：
    CalcTransposeFp32(src, dst, curTileALen)  // 实际调用的转置函数

  结果：(R, A) → (A, R)，每行R=numCol个元素，连续存储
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
    void CopyInX(int64_t xGmOffset, uint32_t curTileALen);  // MultiCopy 转置搬入

    // 计算
    void Compute(uint32_t curTileALen, LocalTensor<T>& gammaLocal);
    void ComputeRstd(LocalTensor<float>& sumLocal, LocalTensor<float>& rstdLocal, uint32_t curTileALen);

    // 搬出
    void CopyOutY(int64_t yGmOffset, uint32_t curTileALen);   // TransDataTo5HD 转置 + DataCopyPad 搬出
    void CopyOutX(int64_t xGmOffset, uint32_t curTileALen);   // TransDataTo5HD 转置 + DataCopyPad 搬出
    void CopyOutRstd(int64_t rstdOffset, uint32_t curTileALen);  // DataCopyPad 搬出

    // 转置辅助
    void CalcTransposeFp16(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileALen);  // fp16/bf16 转置，rTileBase=16
    void CalcTransposeFp32(LocalTensor<T>& src, LocalTensor<T>& dst, uint32_t curTileALen);  // fp32 转置，rTileBase=8

    // Queue/Buffer
    TQue<VECIN, 2>  x1Queue_, x2Queue_, gammaQueue_;
    TQue<VECOUT, 2> yQueue_, xOutQueue_;
    TBuf<VECCALC>   xAddBuf_, sqBuf_, tmpBuf_, sumBuf_, rstdBuf_;

    // GM
    GlobalTensor<T> xGm1, xGm2, gammaGm, yGm, xOutGm;
    GlobalTensor<float> rstdGm;

    // Tiling参数
    uint64_t numRow, numCol, rAligned, rTileBase;
    uint64_t tileALen, tileATail, totalTiles, tilesPerCore;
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
        uint32_t curTileALen = (curIdx == totalTiles - 1) ? tileATail : tileALen;
        int64_t xOffset = curIdx * tileALen * numCol;

        CopyInX(xOffset, curTileALen);              // MultiCopy 转置搬入
        Compute(curTileALen, gammaLocal);            // x1+x2, sq, ReduceSum<RA>, rstd, y
        CopyOutY(xOffset, curTileALen);              // TransDataTo5HD 转置搬出 y
        CopyOutX(xOffset, curTileALen);              // TransDataTo5HD 转置搬出 xOut
        CopyOutRstd(curIdx * tileALen, curTileALen); // 搬出 rstd
    }
    gammaQueue_.FreeTensor(gammaLocal);
}
```

### 2.5.3 Compute 详细流程

```
1. DeQue x1Local, x2Local（已是 (R, A) 排布，由 MultiCopy 转置）

2. x1+x2 → xAdd(fp32):
   - fp32: Add(xAdd, x1Local, x2Local, totalLen)
   - fp16/bf16: Cast(x1Fp32, x1Local) + Cast(x2Fp32, x2Local) + Add(xAdd, x1Fp32, x2Fp32)

3. sq = xAdd * xAdd

4. pad 末尾 A tail（如果 curTileALen < tileALen）:
   对每个R行 i: Duplicate(sq[i*tileALen + curTileALen], 0.0f, padLen)
   → 保证 ReduceSum<RA> 结果正确

5. ReduceSum<RA>(sumLocal, sq, {numCol, tileALen})
   → sumLocal[0..curTileALen-1]，每个A列一个sum

6. ComputeRstd:
   rstd = 1 / sqrt(sum * avgFactor + epsilon)
   → rstdLocal[0..curTileALen-1]

7. Compute 中计算 y（在 (R, A) 排布上）:
   gamma 转 fp32: fp16/bf16 用 Cast(gammaFp32, gammaLocal, CAST_UP)；fp32 用 Adds(gammaFp32, gammaLocal, 0.0f)
   （fp32 不能用 Cast，因为同类型 Cast 被编译器优化为 no-op，导致 V→S 同步读未初始化数据）
   V→S 同步读 gamma 标量数组
   对每个R行 i:
     yFp32 = Muls(xAdd[i*tileALen..], gammaVals[i], curTileALen)  // x * gamma
     yFp32 = Mul(yFp32, rstdLocal, curTileALen)                    // * rstd
     yLocal[i*tileALen..] = Cast(yFp32)
     xOutLocal[i*tileALen..] = Cast(xAdd[i*tileALen..])

8. pad padding 行（numCol 到 rAligned-1）为 0（numCol < rTileBase 时执行）:
   → 供 TransDataTo5HD 正确处理

9. EnQue yLocal, xOutLocal
```

#### y 计算在 (R, A) 排布上

数据是 `(R, A)` 排布：外层R行，每行 `tileALen` 个A元素。

```
     A轴 → 0    1    2  ... tileALen-1
   ┌──────────────────────────────────────┐
R0  │ y00  y01  y02 ... y0n               │  y = xAdd * gamma[0] * rstd[0..n-1]
R1  │ y10  y11  y12 ... y1n               │  y = xAdd * gamma[1] * rstd[0..n-1]
... │                                      │
R15 │ y150 y151 y152 ... y15n              │  y = xAdd * gamma[15] * rstd[0..n-1]
   └──────────────────────────────────────┘

gamma 是 R 标量数组（16个值），逐R行广播
rstd 是 A 向量（curTileALen个值），通过向量广播
```

对每个R行 `i`：
1. `Muls(yFp32, xAdd[i*tileALen..], gammaVals[i], curTileALen)` — x * gamma标量广播
2. `Mul(yFp32, yFp32, rstdLocal, curTileALen)` — * rstd向量
3. `Cast(yLocal[i*tileALen..], yFp32, CAST_DOWN)` — 转回T类型

gamma 通过 V→S 同步读到标量数组 `gammaVals[16]`，逐R行用标量广播。这是因为 gamma 是 1D 的 R 维向量，在 `(R, A)` 排布下每行只有一个标量值。

### 2.5.4 CopyOutY / CopyOutX 转置搬出

```
1. DeQue yLocal（(R, A) 排布）

2. TransDataTo5HD 转置: (R, A) → (A, R)
   yTrans = yQueue_.AllocTensor<T>()   // 复用 yQueue_ 分配转置输出
   if fp32: CalcTransposeFp32(yLocal, yTrans, curTileALen)
   else:    CalcTransposeFp16(yLocal, yTrans, curTileALen)
   PipeBarrier<PIPE_V>()
   FreeTensor yLocal

3. EnQue/DeQue 提供 V→MTE3 同步:
   yQueue_.EnQue<T>(yTrans)            // V pipe 写入完成
   yTransOut = yQueue_.DeQue<T>()      // MTE3 pipe 可安全读取

4. DataCopyPad 搬出:
   params.blockCount = curTileALen    // A行数
   params.blockLen = numCol * sizeof(T)  // 每行R个元素
   params.srcStride = (rAligned * sizeof(T) - srcAlignLen) / BLOCK_SIZE
   DataCopyPad(yGm[yGmOffset], yTransOut, params)

5. FreeTensor yTransOut
```

CopyOutY/CopyOutX 使用 TQue 的 EnQue/DeQue（而非 TBuf）管理转置输出，因为 `TransDataTo5HD` 通过 V pipe 写入，而 `DataCopyPad` 通过 MTE3 pipe 读取，需要跨 pipe 同步。TQue 的 EnQue/DeQue 自动提供 V→MTE3 同步，无需手动 `SetFlag`/`WaitFlag`。CopyOutX 逻辑与 CopyOutY 完全一致，复用 `xOutQueue_`。

`srcStride` 跳过 5HD 格式中 R 方向的对齐 padding。例如 fp16 `numCol=16, rAligned=16`，`srcAlignLen = 16*2 = 32 bytes`，`rAligned*sizeof(T) = 32 bytes`，`srcStride = 0`（无padding需要跳过）。

## 2.6 UB空间分配

### 2.6.1 Buffer列表

| Buffer     | 位置   | 大小 | 用途 |
| ---------- | ------ | ---- | ---- |
| x1Queue_   | VECIN  | 2 * tileALen * rAligned * sizeof(T) | 转置搬入x1（双buffer） |
| x2Queue_   | VECIN  | 2 * tileALen * rAligned * sizeof(T) | 转置搬入x2（双buffer） |
| yQueue_    | VECOUT | 2 * tileALen * rAligned * sizeof(T) | 输出y（双buffer） |
| xOutQueue_ | VECOUT | 2 * tileALen * rAligned * sizeof(T) | 输出xOut（双buffer） |
| gammaQueue_| VECIN  | 2 * rAligned * sizeof(T) | 搬入gamma（双buffer） |
| xAddBuf_   | VECCALC| 2 * tileALen * rAligned * sizeof(float) | x1+x2的fp32结果 + 转置输出复用 |
| sqBuf_     | VECCALC| 2 * tileALen * rAligned * sizeof(float) | sq=xAdd^2 + 转置中间复用 |
| tmpBuf_    | VECCALC| tileALen * rAligned * sizeof(float) | gammaFp32 / x1Fp32中间结果 |
| sumBuf_    | VECCALC| tileALen * sizeof(float) | ReduceSum输出 |
| rstdBuf_   | VECCALC| tileALen * sizeof(float) | rstd计算结果 |

其中 `rAligned = CeilDiv(numCol, rTileBase) * rTileBase`，`rTileBase` 为 fp16/bf16=16、fp32=8。`numCol==rTileBase` 时 `rAligned==rTileBase`。

### 2.6.2 UB总空间估算

```
rFactor = rAligned * (curElementByte * 2 + curElementByte * 2 + FLOAT_BYTE_SIZE * 2)
        = 16 * (2*2 + 2*2 + 4*2) = 16 * 16 = 256 bytes（fp16）

UB总空间 ≈ 5 * 2 * tileALen * rAligned * sizeof(T)     // 5个双buffer Queue
         + 2 * 2 * tileALen * rAligned * sizeof(float)   // xAddBuf + sqBuf（双倍供转置）
         + tileALen * rAligned * sizeof(float)             // tmpBuf
         + 2 * tileALen * sizeof(float)                    // sumBuf + rstdBuf
```

`xAddBuf_` 和 `sqBuf_` 需要双倍空间（`BUFFER_NUM * xShapeLen * sizeof(float)`），因为 `ReduceSum<RA>` 需要工作空间，且转置搬出时复用作为 `TransDataTo5HD` 的输出buffer。

### 2.6.3 aTileNumMax 计算

tiling 中根据UB大小计算每tile最多能容纳的A行数：

```cpp
int64_t aTileNumMax = ubSize / (aTileBase * (rFactor + FLOAT_BYTE_SIZE));
```

- `aTileBase = vlfp32`（Ascend950 上为 64）
- `rFactor` 是每A行的R方向总字节数（含所有buffer）
- `FLOAT_BYTE_SIZE` 是额外的sumBuf/rstdBuf开销
- 如果 `aTileNumMax < 1`，说明UB不够，fallback到SplitD

### 2.6.4 MAX_A_LEN 限制

`ReduceSum<RA>` 对 `tileALen` 有上限要求（`MAX_A_LEN = 128`，即 `2*VL_FP32`），tiling 中限制：

```cpp
aTileNum = min(aTileNum, MAX_A_LEN / aTileBase);
```

`tileALen > 128`（即 `2*VL_FP32`）时 `ReduceSum<RA>` 会崩溃，因此通过 `MAX_A_LEN` 限制 `aTileNum`。
`numCol < 16` 时额外强制 `aTileNum >= 2`，确保 `tileALen >= 2*VL_FP32`，规避 `ReduceSum<RA>` 在 `tileALen == VL_FP32` 时的精度异常。

## 2.7 Tiling数据结构

```cpp
BEGIN_TILING_DATA_DEF(AddRMSNormRegbaseTransTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);        // A轴行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);         // R轴长度
TILING_DATA_FIELD_DEF(uint64_t, rAligned);       // R轴对齐后长度（=numCol，因为numCol==16）
TILING_DATA_FIELD_DEF(uint64_t, rTileBase);      // R轴tile基准（fp16/bf16=16，fp32=8）
TILING_DATA_FIELD_DEF(uint64_t, totalTiles);     // 总tile数
TILING_DATA_FIELD_DEF(uint64_t, tilesPerCore);   // 每核tile数
TILING_DATA_FIELD_DEF(uint64_t, tileALen);      // 每tile的A行数
TILING_DATA_FIELD_DEF(uint64_t, tileATail);     // 最后一个tile的A行数
TILING_DATA_FIELD_DEF(float, epsilon);           // epsilon
TILING_DATA_FIELD_DEF(float, avgFactor);         // 1/numCol
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddRmsNorm_4000, AddRMSNormRegbaseTransTilingData)
```

## 2.8 模板选择优先级

```
TilingAddRmsNormRegbase(context)
  │
  ├─ 1. !enableBatchInvariant && numCol <= DATA_BLOCK_COUNT && !inFullLoadPreferredRange ?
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

转置模板优先级最高的原因：`numCol<=16 && numRow<numCore*MIN_A_LEN` 时转置模板和SplitAR都能进入，但SplitAR会把R拆给多核（每核只分1-2个元素），SyncAll开销远大于计算量。转置模板保持R完整，`ReduceSum<RA>` 一次处理128行，效率远高于SplitAR。

## 2.9 跨pipe同步

### 2.9.1 gamma 标量读取（V→S）

`Compute` 中需要将 gamma 向量读到标量寄存器，逐R行广播。

gamma 先转为 fp32 tensor `gammaFp32`：fp16/bf16 用 `Cast(gammaFp32, gammaLocal, CAST_UP, numCol)`；fp32 用 `Adds(gammaFp32, gammaLocal, 0.0f, numCol)`（不能用 `Cast`，同类型 Cast 被编译器优化为 no-op，V→S 同步会读到未初始化数据）。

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
    Muls(yFp32, xAdd[offset], gammaVals[i], curTileALen);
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
| AddRmsNorm_transpose_fp16_64_8 | [64, 8] | fp16 | 4000 | PASS（numCol<16，强制tileALen>=2*VL_FP32） |
| AddRmsNorm_transpose_fp16_128_8 | [128, 8] | fp16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_256_8 | [256, 8] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_fp16_128_4 | [128, 4] | fp16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_64_8 | [64, 8] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_bf16_128_4 | [128, 4] | bf16 | 4000 | PASS |
| AddRmsNorm_transpose_fp32_64_8 | [64, 8] | fp32 | 4000 | PASS（rTileBase=8） |
| AddRmsNorm_transpose_fp32_256_16 | [256, 16] | fp32 | 4000 | PASS（rTileBase=8） |
| AddRmsNorm_transpose_fp32_128_4 | [128, 4] | fp32 | 4000 | PASS（rTileBase=8） |
| AddRmsNorm_transpose_fp32_128_8 | [128, 8] | fp32 | 4000 | PASS（rTileBase=8） |
| AddRmsNorm_transpose_fp32_192_16 | [192, 16] | fp32 | 4000 | PASS（rTileBase=8，tail tile 路径） |

### fallback case（命名为 transpose_* 但实际不走 key=4000）

| case | shape | dtype | 实际key | fallback 原因 |
|------|-------|-------|---------|------|
| AddRmsNorm_transpose_fp16_512_16 | [512, 16] | fp16 | 1000 | numRow=512 >= 280，让位给 R 全载 |

ST 102/102 PASS（包含其他模板的case）。

## 3.2 UT验证

| 测试 | shape | dtype | 预期key | 结果 |
|------|-------|-------|---------|------|
| add_rms_norm_tiling_transpose_001 | [64, 16] | fp16 | 4000 | PASS |
| add_rms_norm_tiling_transpose_batch_invariant | [64, 16] fp16, deterministic=3 | ≠4000 | PASS（禁用转置） |
| add_rms_norm_tiling_transpose_fp32 | [64, 16] | fp32 | 4000 | PASS（fp32支持，rTileBase=8） |
| add_rms_norm_tiling_split_ar_batch_invariant | [1, 8192] fp16, deterministic=3 | ≠3000 | PASS（禁用SplitAR） |

UT 15/15 PASS。
