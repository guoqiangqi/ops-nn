# AddRmsNorm性能优化模版(多核切Reduce轴场景)


# 修改记录

| 时间          | 特性                         | 修改人 | 涉及章节 |
| ------------- | ---------------------------- | ------ | -------- |
| 2026年8月10日 | AddRmsNorm多核切Reduce轴模版 | xxx    | 建档     |

# 1. 需求分析

## 1.1 需求背景

- AddRmsNorm算子在A轴（行数）小于核数时，原有模板只沿A轴切多核，导致大量核空闲。例如 `numRow=4, numCore=56` 时仅4个核工作，52个核浪费。
- 需要在A轴行数不足时，将R轴（reduce轴）也切分到多核，充分利用核数提升并行度。
- 参考实现：`norm/group_norm_silu_quant` 的 `split_reduce` 两阶段跨核归约方案。

## 1.2 基准分析

### 1.2.1 接口定义

```markup
func: npu_add_rms_norm(Tensor x1, Tensor x2, Tensor gamma, float epsilon=1e-06) -> (Tensor, Tensor, Tensor)
```

### 1.2.2 功能逻辑

返回归约结果：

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

Ascend950 (arch35)，AIV核数=56。

### 1.3.2 交付件

| 序号 | 交付件              | 是否需要 | 涉及变动 | 备注           |
| ---- | ------------------- | -------- | -------- | -------------- |
| 01   | 算子kernel实现      | 是       | 是       | 新增kernel类   |
| 02   | 算子tiling函数      | 是       | 是       | 新增TilingSplitAR |
| 03   | TilingData结构定义  | 是       | 是       | 新增结构体     |
| 04   | Kernel入口分发      | 是       | 是       | 新增key=3000分发 |

# 2. 方案设计

## 2.1 核心思路

### 2.1.1 问题

数据排布 `[A, R]`，A = numRow（行数），R = numCol（reduce轴大小，最后一维连续）。

原有模板（key=1000/2000）只沿A轴切多核，每核处理若干行，R保持完整。当 `numRow < numCore` 时核数浪费严重：

```
场景：numRow=4, numCol=8192, numCore=56

原有模板只切A轴：
              R轴 (8192)
       ┌──────────────┐
  A=0  │  核0  全部R   │
  A=1  │  核1  全部R   │
  A=2  │  核2  全部R   │
  A=3  │  核3  全部R   │
       └──────────────┘
  核4~55 ← 空闲，浪费52个核
```

### 2.1.2 方案

多核切reduce轴模板（SplitAR）：A轴全切，剩余核数继续切R轴。

```
场景：numRow=4, numCol=8192, numCore=56

coresPerGroup = 56 / 4 = 14       // 每行分配14个核
rBlockFactor  = CeilDiv(8192, 14) = 586   // 每核负责586个R元素
rBlockNum     = 14
useCoreNum    = 4 * 14 = 56       // 全部核用上

              R轴 (8192) → 切成14段
       ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
  A=0  │核0│核1│核2│核3│核4│核5│核6│核7│核8│核9│10│11│12│13│
       ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
  A=1  │14│15│16│17│18│19│20│21│22│23│24│25│26│27│
       ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
  A=2  │28│29│30│31│32│33│34│35│36│37│38│39│40│41│
       ├──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┼──┤
  A=3  │42│43│44│45│46│47│48│49│50│51│52│53│54│55│
       └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘

       每格 = 586个R元素，56个核全部利用
```

### 2.1.3 核索引映射

```
rowIdx    = blockIdx / rBlockNum    // 负责哪一行（A轴）
rBlockIdx = blockIdx % rBlockNum    // 负责该行哪段R
```

以 `blockIdx=7` 为例：
```
rowIdx    = 7 / 14 = 0    → 行0
rBlockIdx = 7 % 14 = 7    → R段7
curRStart = 7 * 586 = 4202
curRLen   = 586
→ 负责行0的R元素 [4202, 4787]
```

## 2.2 准入条件

```
!enableBatchInvariant && numRow < numCore && coresPerGroup >= 2
```

| 条件 | 原因 |
|------|------|
| `!enableBatchInvariant` | 跨核切R后各核partial sum的累加顺序不确定，破坏batch一致性（`GetDeterministicLevel()==3`时禁用） |
| `numRow < numCore` | A轴行数不够核数时才需要切R轴 |
| `coresPerGroup >= 2` | 每行至少分到2个核才有切R的意义，否则fallback到SplitD |

### 2.2.1 batch一致性约束

```cpp
bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL); // == 3
```

- `GetDeterministicLevel()` 返回3时表示开启batch一致性
- 跨核切R后，各核partial sum通过workspace交换后求和，浮点累加顺序与R轴切分方式相关，不同切分方式结果有微小差异
- 因此batch一致性场景禁用此模板，fallback到SplitD（切R模板key=2000），后者在同核内完成完整reduce

### 2.2.2 fallback逻辑

```
TilingSplitAR
  │
  ├─ coresPerGroup < 2? → TilingSplitD (key=2000)
  │
  └─ 否则 → SplitAR (key=3000)
```

## 2.3 多核切分策略

### 2.3.1 切分计算

```
coresPerGroup = numCore / numRow;               // 每行分配的核数
rBlockFactor = CeilDiv(numCol, coresPerGroup);   // R轴每核切分大小
rBlockFactor = CeilAlign(rBlockFactor, dataPerBlock);  // 按block对齐
rBlockNum = CeilDiv(numCol, rBlockFactor);       // R轴实际切分块数
if (rBlockNum > coresPerGroup) → rBlockNum = coresPerGroup;  // 不超过核数
tailR = numCol - (rBlockNum - 1) * rBlockFactor; // 最后一块的R长度
useCoreNum = numRow * rBlockNum;                 // 实际使用的核数
```

### 2.3.2 地址偏移

每核负责的GM地址偏移：

```
xGm1 = x1 + rowIdx * numCol + curRStart    // 行偏移 + R段起始
xGm2 = x2 + rowIdx * numCol + curRStart
yGm  = y  + rowIdx * numCol + curRStart
xGm  = x  + rowIdx * numCol + curRStart
gammaGm = gamma + curRStart                // gamma是1D，只偏移R段
rstdGm  = rstd + rowIdx                    // rstd每行一个float32
```

### 2.3.3 完整示例

```
输入：numRow=4, numCol=8192, numCore=56, dtype=fp16

计算：
  coresPerGroup = 56 / 4 = 14
  rBlockFactor  = CeilDiv(8192, 14) = 586
  rBlockFactor  = CeilAlign(586, 16) = 592    // fp16 dataPerBlock=16
  rBlockNum     = CeilDiv(8192, 592) = 14
  tailR         = 8192 - 13 * 592 = 496       // 最后一块496个元素
  useCoreNum    = 4 * 14 = 56
  SetBlockDim(56)

核7的地址：
  rowIdx    = 7 / 14 = 0
  rBlockIdx = 7 % 14 = 7
  curRStart = 7 * 592 = 4144
  curRLen   = 592
  xGm1      = x1 + 0 * 8192 + 4144 = x1 + 4144
  gammaGm   = gamma + 4144
  rstdGm    = rstd + 0
```

## 2.4 两阶段跨核归约

### 2.4.1 整体流程

因为R轴被拆到多个核，一行的reduce sum需要跨核合并。采用两阶段归约：

```
Phase 1: DoPass1PartialReduce（每核独立）
  │
  ├─ 搬入自己R段的 x1, x2
  ├─ x1+x2 → xFp32, xOut(T)
  ├─ sq = xFp32 * xFp32
  ├─ ReduceSum(acc, sq)           → partial sum
  ├─ V→S 同步读 acc GetValue(0)
  └─ DataCopyPad(wsGm[blockIdx], part)  → 写workspace
  │
  ↓ SyncAll() 跨核同步 ↓
  │
Phase 1.5: ComputeRstd（每组归约）
  │
  ├─ 读回本组 rBlockNum 个 partial sum（wsGm[rowIdx*rBlockNum]）
  ├─ MTE2→S 同步
  ├─ gSum = Σ comb[i]             → 标量累加
  ├─ mean = gSum * avgFactor
  ├─ S→V 同步, Sqrt(mean+eps), Div(1/sqrt)
  ├─ V→S 同步读 rstdVal
  └─ rBlockIdx==0 的核写 rstd 到 GM
  │
  ↓ (无SyncAll，各核独立进入Phase 2) ↓
  │
Phase 2: ComputeYAndOut
  │
  ├─ CopyInGamma()
  ├─ y = xFp32 * rstd * gamma    → Muls + Mul + Cast
  └─ DataCopyPad(yGm, xOutGm)    → 搬出 y 和 xOut
```

### 2.4.2 以行0为例的详细图示

```
目标：对行0的8192个元素求 sq 的 sum，再算 rstd

═══ Phase 1：每核独立算 partial sum ═══

核0:  sum += x[0]^2 + ... + x[591]^2       → ws[0]
核1:  sum += x[592]^2 + ... + x[1183]^2    → ws[1]
...
核13: sum += x[7696]^2 + ... + x[8191]^2   → ws[13]

         workspace: [ws[0], ws[1], ..., ws[13], ws[14], ...]
                       ↑ 行0的14个partial sum    ↑ 行1的...

═══ SyncAll() ═══

═══ Phase 1.5：核0读回本组14个partial sum ═══

核0: 读 ws[0..13]
     gSum = ws[0] + ws[1] + ... + ws[13]
     mean = gSum / 8192
     rstd = 1 / sqrt(mean + eps)
     → 写 rstd 到 GM（仅核0写，rBlockIdx==0）
     核1~13也各自算出相同的rstd（读同样的ws[0..13]）

═══ Phase 2：每核用rstd算自己段的y ═══

核0:  y[0..591]    = x[0..591]    * rstd * gamma[0..591]
核1:  y[592..1183] = x[592..1183] * rstd * gamma[592..1183]
...
核13: y[7696..8191] = x[7696..8191] * rstd * gamma[7696..8191]
```

### 2.4.3 Phase 2 中 xFp32 的复用

Phase 1 中计算的 `xFp32`（x1+x2 的 fp32 结果）在 Phase 2 中需要复用来算 `y = xFp32 * rstd * gamma`。因此 `xFp32Buf` 在 Phase 1 结束后不释放，保留到 Phase 2 使用。

同时 `xOut`（x1+x2 的 T 类型结果）也在 Phase 1 中算好并存在 `outQueX` 中，Phase 2 直接搬出。

## 2.5 跨核同步机制

### 2.5.1 SyncAll

使用 `SyncAll()` 实现跨核同步，确保 Phase 1 所有核写完 workspace 后再进入 Phase 1.5。

- **不使用 `SetScheduleMode`**：参考 `group_norm_silu_quant` 的实现，arch35 上 SyncAll 不需要额外设置调度模式。

### 2.5.2 workspace 设计

```
workspaceSize = 16MB(系统空间) + useCoreNum * sizeof(float)
```

- 前 16MB 为系统 workspace（runtime 管理）
- 用户数据从 `workspace[0]` 开始，每核写 1 个 float partial sum 到 `workspace[blockIdx]`
- `ComputeRstd` 读回本组 `rBlockNum` 个 partial sum，从 `workspace[rowIdx * rBlockNum]` 开始

### 2.5.3 跨 pipe 同步

ReduceSum 在 Vector pipe 执行，结果需要传到 Scalar pipe 读取标量值，再通过 MTE3 pipe 写到 workspace。使用 `FetchEventID` + `SetFlag`/`WaitFlag` 实现：

| 同步方向 | 用途 |
|---------|------|
| V→S (`HardEvent::V_S`) | ReduceSum 结果从 Vector 传到 Scalar，`GetValue(0)` 读标量 |
| S→MTE3 (`HardEvent::S_MTE3`) | 标量 partial sum 写入 workspace |
| MTE2→S (`HardEvent::MTE2_S`) | 读回 workspace partial sum 到 Scalar |
| S→V (`HardEvent::S_V`) | rstd 标量传到 Vector 做后续计算 |

## 2.6 Kernel实现设计

### 2.6.1 类结构

```cpp
template <typename T>
class KernelAddRmsNormRegBaseSplitAR {
    // 入口
    void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd,
              GM_ADDR x, GM_ADDR workspace, const AddRMSNormRegbaseSplitARTilingData* tiling);
    void Process();

    // Phase 1: 每核partial reduce
    void DoPass1PartialReduce(event_t evV2S, event_t evS2M3);
    // Phase 1.5: 跨核归约算rstd
    float ComputeRstd(event_t evM2S, event_t evS2V);
    // Phase 2: 算y并搬出
    void CopyInGamma();
    void ComputeYAndOut(float rstdVal);

    // Queue/Buffer
    TQue<VECIN, 2>  inQueX1, inQueX2, inQueGamma;
    TQue<VECOUT, 2> outQueY, outQueX;
    TBuf<VECCALC>   xFp32Buf, sqBuf, workBuf, accBuf, partBuf, combBuf, rstdBuf;

    // GM
    GlobalTensor<T> xGm1, xGm2, gammaGm, yGm, xOutGm;
    GlobalTensor<float> rstdGm, wsGm;

    // Tiling参数
    uint64_t numRow, numCol, blockFactor, rBlockFactor, rBlockNum, tailR;
    float epsilon, avgFactor;
    int64_t rowIdx, rBlockIdx, curRStart, curRLen;
};
```

### 2.6.2 Process 主流程

```cpp
void Process() {
    event_t evV2S = FetchEventID(V_S);
    event_t evS2M3 = FetchEventID(S_MTE3);
    event_t evM2S = FetchEventID(MTE2_S);
    event_t evS2V = FetchEventID(S_V);

    // Phase 1: 每核搬入x1/x2，算x1+x2, sq, partial sum → workspace
    DoPass1PartialReduce(evV2S, evS2M3);

    // 跨核同步：等所有核写完workspace
    SyncAll();

    // Phase 1.5: 读回本组partial sum，算rstd
    float rstdVal = ComputeRstd(evM2S, evS2V);

    if (curRLen == 0) return;  // 空段直接返回

    // S→V 同步：rstd标量传到Vector
    SetFlag<S_V>(evS2V);
    WaitFlag<S_V>(evS2V);

    // Phase 2: 搬入gamma，算y = xFp32 * rstd * gamma，搬出y和xOut
    CopyInGamma();
    ComputeYAndOut(rstdVal);
}
```

### 2.6.3 DoPass1PartialReduce 详细流程

```
1. DataCopyPad 搬入 x1, x2（自己R段，curRLen个元素）
2. x1+x2 → xFp32:
   - fp32: Add(xFp32, x1, x2)
   - fp16/bf16: Cast(xFp32, x1) + Cast(xFp32, x2) + Add
3. xOut = Cast(xFp32) → 存入 outQueX（保留到Phase2搬出）
4. sq = xFp32 * xFp32
5. ReduceSum(acc, sq, workLocal, curRLen)
6. V→S 同步 → sqSum = acc.GetValue(0)
7. S→MTE3 同步 → DataCopyPad(wsGm[blockIdx], part) → MTE3_S 同步确保写完成
```

### 2.6.4 ComputeRstd 详细流程

```
1. 读回本组 rBlockNum 个 partial sum:
   DataCopyPad(comb, wsGm[rowIdx * rBlockNum], rBlockNum * sizeof(float))
2. MTE2→S 同步
3. gSum = Σ comb.GetValue(i)  (i=0..rBlockNum-1)  // 标量累加
4. mean = gSum * avgFactor
5. meanEps = mean + epsilon
6. S→V 同步 → sbuf.SetValue(0, meanEps)
7. Duplicate(onev, 1.0f) → Sqrt(sbuf, sbuf) → Div(onev, onev, sbuf)
8. V→S 同步 → rstdVal = onev.GetValue(0)
9. rBlockIdx==0 的核写 rstd 到 GM:
   S→MTE3 同步 → DataCopyPad(rstdGm, rstdLocal)
```

注意：**所有核都执行ComputeRstd**，各自读回本组的partial sum独立算出相同的rstd值。只有 `rBlockIdx==0` 的核负责写rstd到GM，避免重复写。

### 2.6.5 ComputeYAndOut 详细流程

```
1. 从 outQueX DeQue 得到 xOutLocal（Phase1已算好的x1+x2）
2. 复用 xFp32Buf 中的 xFp32（Phase1已算好的fp32结果）
3. 搬入 gamma → Cast 到 gammaFp32
4. yFp32 = Muls(xFp32, rstdVal)      // x * rstd（标量广播）
5. yFp32 = Mul(yFp32, gammaFp32)     // * gamma
6. yLocal = Cast(yFp32) → 存入 outQueY
7. 搬出 y 和 xOut 到 GM
```

## 2.7 UB空间分配

### 2.7.1 Buffer列表

| Buffer     | 位置   | 大小                              | 用途                         |
| ---------- | ------ | --------------------------------- | ---------------------------- |
| inQueX1    | VECIN  | 2 * rAlign * sizeof(T)            | 搬入x1（双buffer）           |
| inQueX2    | VECIN  | 2 * rAlign * sizeof(T)            | 搬入x2（双buffer）           |
| inQueGamma | VECIN  | 2 * rAlign * sizeof(T)            | 搬入gamma（双buffer）        |
| outQueY    | VECOUT | 2 * rAlign * sizeof(T)            | 输出y（双buffer）            |
| outQueX    | VECOUT | 2 * rAlign * sizeof(T)            | 输出xOut（双buffer）         |
| xFp32Buf   | VECCALC| rAlign * sizeof(float)            | x1+x2的fp32结果（跨Phase复用）|
| sqBuf      | VECCALC| rAlign * sizeof(float)            | sq = xFp32^2 / gamma fp32   |
| workBuf    | VECCALC| max(rAlign, VL_FP32) * sizeof(float) | ReduceSum tmp / onev        |
| accBuf     | VECCALC| 32 * sizeof(float)                | ReduceSum 输出               |
| partBuf    | VECCALC| BLOCK_SIZE                        | partial sum 写workspace暂存  |
| combBuf    | VECCALC| rBlockNum * sizeof(float) + BLOCK_SIZE | 读回本组partial sum     |
| rstdBuf    | VECCALC| VL_FP32 * sizeof(float)           | rstd计算（Sqrt/Div）         |

其中 `rAlign = CeilAlign(curRLen, dataPerBlock)`，`VL_FP32 = VRegSize / sizeof(float)`。

### 2.7.2 UB总空间估算

```
UB总空间 ≈ 5 * 2 * rAlign * sizeof(T)    // 5个双buffer Queue
         + 2 * rAlign * sizeof(float)     // xFp32Buf + sqBuf
         + 3 * VL_FP32 * sizeof(float)    // workBuf + rstdBuf + accBuf(32)
         + BLOCK_SIZE                     // partBuf
         + rBlockNum * sizeof(float)      // combBuf
```

由于每核只处理 R 的一段（`rBlockFactor` 个元素），`rAlign` 远小于完整R，UB空间充足。

## 2.8 Tiling数据结构

```cpp
BEGIN_TILING_DATA_DEF(AddRMSNormRegbaseSplitARTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);       // A轴行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);        // R轴长度
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);   // R轴对齐后长度
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);   // 固定=1
TILING_DATA_FIELD_DEF(uint64_t, rBlockFactor);  // R轴每核切分大小
TILING_DATA_FIELD_DEF(uint64_t, rBlockNum);     // R轴切分块数
TILING_DATA_FIELD_DEF(uint64_t, tailR);         // 最后一块R长度
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);     // 固定=1
TILING_DATA_FIELD_DEF(float, epsilon);          // epsilon
TILING_DATA_FIELD_DEF(float, avgFactor);        // 1/numCol
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);// 固定=0
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddRmsNorm_3000, AddRMSNormRegbaseSplitARTilingData)
```

## 2.9 模板选择优先级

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

转置模板优先级最高的原因：R<=16时SplitAR会把R拆给多核，每核只分1-2个元素，SyncAll开销远大于计算量。转置模板保持R完整更高效。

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
| `op_host/add_rms_norm_tiling.h` | 修改：新增 `AddRMSNormRegbaseSplitARTilingData` 结构 + REGISTER |
| `op_host/add_rms_norm_tiling_arch35.cpp` | 修改：新增 `TilingSplitAR` 函数 + 模板选择逻辑 |
| `op_kernel/add_rms_norm_apt.cpp` | 修改：新增 key=3000 分发 |
| `op_kernel/arch35/add_rms_norm_regbase_split_ar.h` | **新增**：多核切reduce kernel |
| `norm/inplace_add_rms_norm/op_kernel/inplace_add_rms_norm_apt.cpp` | 修改：同步新增 key=3000 分发 |

# 3. 验证情况

## 3.1 ST验证

| case | shape | dtype | 实际key | 结果 |
|------|-------|-------|---------|------|
| AddRmsNorm_split_ar_fp16_1_8192 | [1, 8192] | fp16 | 3000 | PASS |
| AddRmsNorm_split_ar_fp16_2_4096 | [2, 4096] | fp16 | 3000 | PASS |
| AddRmsNorm_split_ar_fp16_4_8192 | [4, 8192] | fp16 | 3000 | PASS |
| AddRmsNorm_split_ar_fp16_8_4096 | [8, 4096] | fp16 | 3000 | PASS |
| AddRmsNorm_split_ar_bf16_1_8192 | [1, 8192] | bf16 | 3000 | PASS |
| AddRmsNorm_split_ar_bf16_2_4096 | [2, 4096] | bf16 | 3000 | PASS |
| AddRmsNorm_split_ar_fp32_1_8192 | [1, 8192] | fp32 | 3000 | PASS |
| AddRmsNorm_split_ar_fp32_4_4096 | [4, 4096] | fp32 | 3000 | PASS |
| AddRmsNorm_split_ar_bf16_1_8192 | [1, 8192] | bf16 | 3000 | PASS |

ST 102/102 PASS（包含其他模板的case）。

## 3.2 UT验证

| 测试 | shape | dtype | 预期key | 结果 |
|------|-------|-------|---------|------|
| add_rms_norm_tiling_004 | [4, 1, 8192] | fp32 | 3000 | PASS |
| add_rms_norm_tiling_split_ar_001 | [1, 8192] | fp16 | 3000 | PASS |
| add_rms_norm_tiling_split_ar_batch_invariant | [1, 8192] fp16, deterministic=3 | ≠3000 | PASS（禁用SplitAR） |

UT 15/15 PASS。
