# add_rms_norm 转置模板与多核切 reduce 模板设计文档

## 1. 算子概述

### 1.1 算子公式

```
x = x1 + x2
rstd = 1 / sqrt(mean(x^2) + epsilon)
y = x * rstd * gamma
```

输入：`x1`、`x2`（同 shape）、`gamma`（1D，长度 = reduce 轴大小）
输出：`y`（normalized 结果）、`rstd`（每行一个 float32）、`x`（x1+x2 的结果）

### 1.2 数据排布

AR pattern：数据排布 `[A, R]`，A = numRow（batch 行数），R = numCol（reduce 轴，最后一维连续）。

## 2. 模板体系总览

改造前只有 2 个模板，改造后变为 4 个：

| Tiling Key | 模板 | TilingData 结构 | Kernel 类 | 适用场景 | batch 一致性 |
|------------|------|-----------------|-----------|---------|-------------|
| 1000 (MODE_NORMAL) | R 全载 | `AddRMSNormRegbaseRFullLoadTilingData` | `KernelAddRmsNormRegBase` | R 能全载进 UB | 天然支持 |
| 4000 (MODE_TRANSPOSE) | **转置（新增）** | `AddRMSNormRegbaseTransTilingData` | `KernelAddRmsNormRegBaseTrans` | numCol<=DATA_BLOCK_COUNT 且 !inFullLoadPreferredRange 且非 batch 一致性 | **不支持** |
| 3000 (MODE_SPLIT_AR) | **多核切 reduce（新增）** | `AddRMSNormRegbaseSplitARTilingData` | `KernelAddRmsNormRegBaseSplitAR` | numRow < numCore 且 coresPerGroup >= 2 且非 batch 一致性 | **不支持** |
| 2000 (MODE_SPLIT_D) | 切 R | `AddRMSNormRegbaseTilingData` | `KernelAddRmsNormRegBaseSplitD` | R 太大，fallback | 天然支持 |

### 2.1 模板选择优先级

```
TilingAddRmsNormRegbase(context)
  │
  ├─ 1. !enableBatchInvariant && numCol <= DATA_BLOCK_COUNT && !inFullLoadPreferredRange ?
  │     YES → 转置模板 (key=4000)
  │            └─ UB 不够? → fallback 切 R (key=2000)
  │
  ├─ 2. numRow < numCore ?
  │     YES → 多核切 reduce 模板 (key=3000)
  │            └─ coresPerGroup < 2? → fallback 切 R (key=2000)
  │
  ├─ 3. rowFactor >= 1 ? (R 能全载)
  │     YES → R 全载模板 (key=1000)
  │
  └─ 4. fallback → 切 R 模板 (key=2000)
```

设计考量：
- **转置模板优先级最高**：R <= 16 时转置后用 `ReduceSum<RA>` 沿外层 reduce 效率最高；若此时走 SplitAR 会把 R 拆给多核，每核只分 1-2 个元素，SyncAll 开销远大于计算量
- **多核切 reduce 次之**：numRow < numCore 时核数浪费严重，切 R 提升并行度（仅在转置模板不适用时才尝试）
- **R 全载和切 R**：原有的 fallback 逻辑，保持不变

### 2.2 batch 一致性判断

```cpp
bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL); // == 3
```

- `GetDeterministicLevel()` 返回 3 时表示开启 batch 一致性
- **转置模板**受此约束：转置后 `ReduceSum<RA>` 累加顺序随 A 轴排布变化，破坏 batch 一致性
- **多核切 reduce 模板**同样受此约束：跨核切 R 后各核 partial sum 的累加顺序不确定，破坏 batch 一致性
- 两个原有模板（R 全载 key=1000、切 R key=2000）不受约束，天然支持 batch 一致性

## 3. 转置模板详细设计 (key=4000)

### 3.1 准入条件

```
!enableBatchInvariant && numCol <= DATA_BLOCK_COUNT && !inFullLoadPreferredRange
```

参考 softmax_v2 `ar_small_r` 的转置实现。要求 `numCol <= rTileBase`（`rTileBase` 为 fp16/bf16=16、fp32=8），
`TransDataTo5HD` 在 `rAligned > numCol` 时输出 5HD 格式包含 garbage 行，需 zero-pad。

### 3.2 核心技术

参考 softmax_v2 `ar_small_r` 的三步转置方案：

1. **MultiCopy 转置搬入**：`DataCopy<T, CONST_TWO, config>` 将 GM (A,R) 转置为 UB (R,A)
2. **ReduceSum<RA>**：沿 R 外层 reduce（转置后 R 在外层，reduce 效率更高）
3. **TransDataTo5HD 转置搬出**：(R,A) 转回 (A,R) 后 DataCopyPad 搬出

### 3.3 Kernel 流程

```
Process()
  │
  ├─ CopyInGamma()                    // DataCopyPad 搬入 gamma
  ├─ gamma 转 fp32 (fp16/bf16 用 Cast；fp32 用 Adds + 0.0f，避免 Cast 同类型 no-op 导致 V→S 读未初始化)
  │
  └─ for each tile:
       ├─ CopyInX()                   // MultiCopy 转置搬入 (A,R)→(R,A)
       ├─ Compute()
       │    ├─ x1+x2 → xAdd(fp32), xOut(T)    // 普通 AscendC Add/Cast
       │    ├─ sq = xAdd * xAdd
       │    ├─ pad 末尾 A tail 到 tileALen
       │    ├─ ReduceSum<RA>(sumLocal, sq, {numCol, tileALen})
       │    ├─ ComputeRstd: rstd = 1/sqrt(sum*avgFactor+eps)
       │    └─ CalculateY: 逐 R 行 y = xAdd * rstd * gamma
        ├─ CopyOutY()                  // TransDataTo5HD 转置 + TQue EnQue/DeQue (V→MTE3 同步) + DataCopyPad 搬出
        ├─ CopyOutX()                  // TransDataTo5HD 转置 + TQue EnQue/DeQue (V→MTE3 同步) + DataCopyPad 搬出
       └─ CopyOutRstd()               // DataCopyPad 搬出
```

#### CalculateY 在 (R,A) 排布上的计算

数据是 (R,A) 排布：外层 R 行，每行 tileALen 个 A 元素。
- rstd 是 A 向量（curTileALen 个 float），通过 V→S 同步读标量
- gamma 是 R 标量数组，逐 R 行广播

```
for each R row i:
    yFp32 = xAdd[i*tileALen..] * rstdVals[i]     // Muls 标量广播
    yFp32 = yFp32 * gammaFp32                     // Mul gamma 向量（但 gamma 是标量）
    yLocal[i*tileALen..] = cast(yFp32)           // Cast 回 T
    xOutLocal[i*tileALen..] = cast(xAdd[i*tileALen..])
```

### 3.4 UB 空间分配

```
x1Queue_    : BUFFER_NUM * tileALen * rAligned * sizeof(T)
x2Queue_    : BUFFER_NUM * tileALen * rAligned * sizeof(T)
yQueue_     : BUFFER_NUM * tileALen * rAligned * sizeof(T)
xOutQueue_  : BUFFER_NUM * tileALen * rAligned * sizeof(T)
gammaQueue_ : BUFFER_NUM * rAligned * sizeof(T)
xAddBuf_    : BUFFER_NUM * tileALen * rAligned * sizeof(float)  // 双倍供 TransDataTo5HD
sqBuf_      : BUFFER_NUM * tileALen * rAligned * sizeof(float)  // 双倍供 ReduceSum<RA>
tmpBuf_     : tileALen * rAligned * sizeof(float)               // gammaFp32 + yFp32
sumBuf_     : tileALen * sizeof(float)                          // ReduceSum 输出 + rstd
rstdBuf_    : tileALen * sizeof(float)
```

## 4. 多核切 reduce 模板详细设计 (key=3000)

### 4.1 准入条件

```
!enableBatchInvariant && numRow < numCore && coresPerGroup = numCore / numRow >= 2
```

batch 一致性时禁用：跨核切 R 后各核 partial sum 的累加顺序不确定。

### 4.2 多核切分策略

参考 group_norm_silu_quant `split_reduce` 的两阶段跨核归约方案：

```
coresPerGroup = numCore / numRow;               // 每行分配的核数
rBlockFactor = CeilDiv(numCol, coresPerGroup);   // R 轴每核切分大小
rBlockFactor = CeilAlign(rBlockFactor, dataPerBlock);
rBlockNum = CeilDiv(numCol, rBlockFactor);
tailR = numCol - (rBlockNum - 1) * rBlockFactor;
useCoreNum = numRow * rBlockNum;

if (useCoreNum > numCore) → fallback 到 SplitD (key=2000)
```

核索引映射：
```
rowIdx   = blockIdx / rBlockNum    // 负责哪一行
rBlockIdx = blockIdx % rBlockNum   // 负责该行哪个 R 块
```

### 4.3 Workspace

```
workspaceSize = 16MB(sysWorkspace) + useCoreNum * sizeof(float)
```

每核写 1 个 float partial sum 到 `workspace[blockIdx]`。
`ComputeRstd` 读回本组 `rBlockNum` 个 partial sum 从 `workspace[rowIdx * rBlockNum]`。

### 4.4 Kernel 流程（两阶段跨核归约）

```
Process()
  │
  ├─ Phase 1: DoPass1PartialReduce
  │   ├─ CopyInX(x1, x2)              // 搬入自己 R 段的 x1/x2
  │   ├─ x1+x2 → xFp32, xOut(T)       // cast + add
  │   ├─ sq = xFp32 * xFp32
  │   ├─ ReduceSum(acc, sq, workBuf)   // partial sum
  │   ├─ V→S 同步读 acc GetValue(0)
  │   └─ DataCopyPad(wsGm[blockIdx], part)  // 写 workspace
  │   └─ MTE3_S 同步确保写完成
  │
  ├─ SyncAll()                        // 跨核同步
  │
  ├─ Phase 1.5: ComputeRstd
  │   ├─ DataCopyPad(comb, wsGm[rowIdx*rBlockNum])  // 读回本组 partial
  │   ├─ MTE2→S 同步
  │   ├─ gSum = Σ comb[i]
  │   ├─ mean = gSum * avgFactor
  │   ├─ S→V 同步, Sqrt(mean+eps), Div(1/sqrt)
  │   ├─ V→S 同步读 rstdVal
  │   └─ rBlockIdx==0 的核写 rstd 到 GM
  │
  ├─ Phase 2: ComputeYAndOut
  │   ├─ CopyInGamma()
  │   ├─ y = xFp32 * rstd * gamma    // Muls + Mul + Cast
  │   └─ DataCopyPad(yGm, xOutGm)    // 搬出 y 和 xOut
```

### 4.5 跨核同步机制

使用 `SyncAll()` + workspace 跨核交换 partial sum：
- **不使用 `SetScheduleMode`**（参考 group_norm_silu_quant，arch35 上 SyncAll 不需要）
- workspace 前 16MB 为系统空间，用户数据从 `workspace[0]` 开始
- 跨 pipe 同步用 `FetchEventID` + `SetFlag`/`WaitFlag`（V_S / S_MTE3 / MTE2_S / S_V）

### 4.6 UB 空间分配

```
inQueX1      : DOUBLE_BUFFER_NUM * rAlign * sizeof(T)
inQueX2      : DOUBLE_BUFFER_NUM * rAlign * sizeof(T)
inQueGamma   : DOUBLE_BUFFER_NUM * rAlign * sizeof(T)
outQueY      : DOUBLE_BUFFER_NUM * rAlign * sizeof(T)
outQueX      : DOUBLE_BUFFER_NUM * rAlign * sizeof(T)
xFp32Buf     : rAlign * sizeof(float)
sqBuf        : rAlign * sizeof(float)
workBuf      : max(rAlign, VL_FP32) * sizeof(float)  // ReduceSum tmpBuffer + rstd 计算
accBuf       : 32 * sizeof(float)             // ReduceSum 输出
partBuf      : BLOCK_SIZE                     // partial sum 写 workspace 暂存
combBuf      : rBlockNum * sizeof(float) + BLOCK_SIZE  // combine 读回
rstdBuf      : VL_FP32 * sizeof(float)        // rstd 计算
```

## 5. Kernel 入口分发

### 5.1 add_rms_norm_apt.cpp

```cpp
if (TILING_KEY_IS(1000)) {
    // R 全载
    KernelAddRmsNormRegBase<DTYPE_X1>
} else if (TILING_KEY_IS(4000)) {
    // 转置模板
    GET_TILING_DATA_WITH_STRUCT(AddRMSNormRegbaseTransTilingData, ...)
    KernelAddRmsNormRegBaseTrans<DTYPE_X1>
} else if (TILING_KEY_IS(3000)) {
    // 多核切 reduce
    GET_TILING_DATA_WITH_STRUCT(AddRMSNormRegbaseSplitARTilingData, ...)
    KernelAddRmsNormRegBaseSplitAR<DTYPE_X1>
} else if (TILING_KEY_IS(2000)) {
    // 切 R
    KernelAddRmsNormRegBaseSplitD<DTYPE_X1>
}
```

### 5.2 inplace_add_rms_norm_apt.cpp

InplaceAddRmsNorm 有独立的 kernel 入口文件，复用 add_rms_norm 的 kernel 类，分发逻辑完全一致。

## 6. 验证情况

### 6.1 编译

```bash
bash build.sh --ops=add_rms_norm --soc=ascend950 -O0 -j8
# → [SUCCESS] Build binary success!
```

### 6.2 Tiling UT

| 测试 | shape | 预期 key | 结果 |
|------|-------|---------|------|
| test_004 | [4, 1, 8192] fp32 | 3000 | PASSED |
| test_005 | [4096, 1, 2304] fp32 | 1000 | PASSED |
| transpose_001 | [64, 16] fp16 | 4000 | PASSED |
| split_ar_001 | [1, 8192] fp16 | 3000 | PASSED |
| 其他 8 个原有测试 | - | - | PASSED |

全 12 个 tiling UT PASSED。

### 6.3 ST 用例

新增 22 个 ST case，102 个 case 全部 PASSED（100% pass rate）：

**转置模板（9 个）**：
| case | shape | dtype | 实际 key |
|------|-------|-------|---------|
| AddRmsNorm_transpose_fp16_256_16 | [256, 16] | fp16 | 4000 |
| AddRmsNorm_transpose_fp16_64_8 | [64, 8] | fp16 | 1000 (fallback) |
| AddRmsNorm_transpose_fp16_128_4 | [128, 4] | fp16 | 1000 (fallback) |
| AddRmsNorm_transpose_bf16_64_8 | [64, 8] | bf16 | 1000 (fallback) |
| AddRmsNorm_transpose_bf16_128_4 | [128, 4] | bf16 | 1000 (fallback) |
| AddRmsNorm_transpose_fp32_64_8 | [64, 8] | fp32 | 4000 |
| AddRmsNorm_transpose_fp32_256_16 | [256, 16] | fp32 | 4000 |
| AddRmsNorm_transpose_fp32_128_4 | [128, 4] | fp32 | 4000 |
| AddRmsNorm_transpose_fp32_192_16 | [192, 16] | fp32 | 4000 |

> numCol < rTileBase 时通过强制 tileALen >= 2*VL_FP32 和 zero-pad sq padding 行解决 ReduceSum<RA> 精度问题，走转置 key=4000。

**多核切 reduce（6 个）**：
| case | shape | dtype | 实际 key |
|------|-------|-------|---------|
| AddRmsNorm_split_ar_fp16_1_8192 | [1, 8192] | fp16 | 3000 |
| AddRmsNorm_split_ar_fp16_2_4096 | [2, 4096] | fp16 | 3000 |
| AddRmsNorm_split_ar_fp16_4_8192 | [4, 8192] | fp16 | 3000 |
| AddRmsNorm_split_ar_bf16_1_8192 | [1, 8192] | bf16 | 3000 |
| AddRmsNorm_split_ar_bf16_2_4096 | [2, 4096] | bf16 | 3000 |
| AddRmsNorm_split_ar_fp32_1_8192 | [1, 8192] | fp32 | 3000 |

## 7. 涉及文件清单

| 文件 | 操作 |
|------|------|
| `op_host/add_rms_norm_tiling.h` | 修改：新增 2 个 TilingData 结构 + 4 个 REGISTER + 2 个函数声明 |
| `op_host/add_rms_norm_tiling_arch35.cpp` | 修改：batch 判断、模板优先级、TilingSplitD 提取、TilingSplitAR 新增 |
| `op_kernel/add_rms_norm_apt.cpp` | 修改：新增 key=3000/4000 分发 |
| `op_kernel/arch35/add_rms_norm_regbase_trans.h` | **新增**：转置模板 kernel（MultiCopy + ReduceSum<RA> + TransDataTo5HD） |
| `op_kernel/arch35/add_rms_norm_regbase_split_ar.h` | **新增**：多核切 reduce kernel（SyncAll + workspace 跨核切 R） |
| `norm/inplace_add_rms_norm/op_kernel/inplace_add_rms_norm_apt.cpp` | 修改：同步新增 key=3000/4000 分发 |
| `tests/ut/op_host/test_add_rms_norm_tiling.cpp` | 修改：新增 5 个 UT + 更新期望值 |
| `tests/st/arch35/ttk_kernel_add_rms_norm_st.csv` | 修改：新增 22 个 ST case |
