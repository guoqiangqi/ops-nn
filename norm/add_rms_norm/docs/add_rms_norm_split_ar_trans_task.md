# add_rms_norm 算子新增转置模板与多核切 reduce 模板任务

## 1. 背景

**算子**：`add_rms_norm`，位于 `norm/add_rms_norm/`
**目标架构**：arch35（Ascend950）
**公式**：`y = (x1 + x2) / sqrt(mean((x1+x2)^2) + epsilon) * gamma`，输出 `x = x1 + x2`、`rstd`

## 2. 先验知识

### 2.1 Batch 一致性定义

vector 算子除了常见的 NCHW 和 NHWC 格式之外，还有 ND 格式。在 ND 格式下无法明确知道哪根轴是 batch 轴，通常情况下是第 0 轴，但是也存在转置之后 batch 轴在中间的场景。考虑算子支持的泛化性，**除 reduce 轴之外的所有轴都可以认为是 batch 轴**。

### 2.2 AR pattern 对 batch 一致性的支持

| 模板 | batch 一致性 | 说明 |
|------|-------------|------|
| R 轴全载模板 | 天然支持 | 所有的变化均在 A 轴上，不需要额外处理 |
| R 轴非全载模板（切 R） | 天然支持 | R 轴切分长度不随 A 轴变化而变化，A 轴的变化不会导致 R 轴计算变化，不需要额外处理 |
| 小 shape 转置模板 | **不支持** | 当 R 轴较小时，会被转置到外轴计算，reduce 指令的累加顺序发生变化，无法保持一致。此模板是为了优化 R 轴较小时的计算效率，属于优化模板，**当开启 batch 一致性之后不能选择此模板** |

### 2.3 小 shape 转置模板准入条件（非 batch 一致性下）

- last 轴小于 128B
- 并且多核切分之后 UB 中剩余的轴大于 last 轴
- 并且 tile 块至少大于 16K

### 2.4 不使能转置模板的性能影响评估

影响性能的 shape 范围：last 轴小于 128B，并且多核切分之后 UB 中剩余的轴大于 last 轴，并且 tile 块至少大于 16K。

性能影响评估：假设 last 轴为 r，多核切分后 UB 中剩余的数据为 a，性能损失倍数为：`min(a * dtype, 256) / (r * dtype)`。256 是数据处理的最大并行度。当 r 为 2、dtype 为 4（一定会按照 fp32 计算）时性能损失最大，为 **32 倍**。

## 3. 现状

### 3.1 arch35 模板体系（仅 AR 状态，2 个模板）

| Tiling Key | 模板 | TilingData 结构 | Kernel 类 | 适用场景 |
|------------|------|-----------------|-----------|---------|
| `1000` (MODE_NORMAL) | R 全载 | `AddRMSNormRegbaseRFullLoadTilingData` | `KernelAddRmsNormRegBase` | numCol 能全载进 UB |
| `2000` (MODE_SPLIT_D) | 切 R | `AddRMSNormRegbaseTilingData` | `KernelAddRmsNormRegBaseSplitD` | numCol 太大，切分 R |

### 3.2 当前多核切分策略

文件：`op_host/add_rms_norm_tiling_arch35.cpp:157-161`

```
blockFactor = static_cast<uint32_t>(1);                              // :157
tileNum = CeilDiv(numRow, numCore);                                  // :158
blockFactor *= tileNum;                                              // :159
useCoreNum = CeilDiv(numRow, blockFactor);                           // :160
context->SetBlockDim(useCoreNum);                                    // :161
```

**问题**：只切 A 轴。当 `numRow < numCore` 时核数利用不足（如 numRow=1 只有 1 个核工作）。

### 3.3 当前无 batch 一致性判断

旧架构（非 arch35 路径 `Tiling4AddRmsNorm`）有 `is_performance` 标志：字段定义在 `add_rms_norm_tiling.h:42`，`getPerformanceFlag` 函数在 `add_rms_norm_tiling.cpp:67-84`，`set_is_performance` 调用在 `add_rms_norm_tiling.cpp:389`。arch35 路径 `TilingAddRmsNormRegbase` 完全未引用此字段，也无 batch 一致性判断。

### 3.4 参考实现：softmax_v2 arch35 模板体系

**AR 状态**（数据排布 `[A, R]`，reduce 沿 R 最后一维）：
| 模板 | Tiling Key | 说明 |
|------|-----------|------|
| ar_small_r | 500 | **转置模板**，用 `TransDataTo5HD` 做 `(A, R) → (R, A)` |
| ar_full_load | 1000 | 全载模板 |
| ar_recompute | 2000 | 重计算模板 |

**ARA 状态**（数据排布 `[A1, R, A]`，合轴，reduce 沿 R 中间维）：
| 模板 | Tiling Key | 说明 |
|------|-----------|------|
| ara_full_load | 10000 | 全载模板 |
| ara_recompute | 20000 | 重计算模板 |

## 4. 任务目标

给 add_rms_norm arch35 新增两个模板：

### 任务 1：多核切 reduce 模板

**目标**：多核切分策略改为"先全切 A，不够再切 R"

- 当 `numRow >= numCore`：维持现有逻辑，只切 A
- 当 `numRow < numCore`：A 每核分 1 行，剩余核切 R 轴
- **天然支持 batch 一致性**（R 轴切分长度不随 A 轴变化，A 轴的变化不会导致 R 轴计算变化，无需额外处理）

### 任务 2：转置模板（小 shape 转置模板）

**目标**：参考 softmax_v2 的 `ar_small_r`，做 `(A, R) → (R, A)` 转置后再 reduce

- **batch 一致性（`deterministicLevel == 3`）时不使能**（转置后 reduce 指令累加顺序变化，无法保持一致）
- 非 batch 一致性下准入条件（参考 `softmax_v2_ar_small_r_tiling.cpp:30-33`）：reduce 沿最后一维（add_rms_norm 只有一个 A 轴，天然满足）且 `r <= 16`（`DATA_BLOCK_COUNT = 16`）且 numRow 不在 R 全载优选区间

## 5. 详细设计

### 5.1 Tiling Key 规划

| Tiling Key | 模板 | 说明 |
|------------|------|------|
| `1000` (MODE_NORMAL) | R 全载（现有） | 不变 |
| `2000` (MODE_SPLIT_D) | 切 R（现有） | 不变 |
| `3000` (MODE_SPLIT_AR) | **多核切 reduce（新增）** | 先全切 A，不够再切 R |
| `4000` (MODE_TRANSPOSE) | **转置（新增）** | TransDataTo5HD 转置 |

### 5.2 TilingData 结构新增

文件：`op_host/add_rms_norm_tiling.h`

```cpp
// 多核切 reduce 模板
BEGIN_TILING_DATA_DEF(AddRMSNormRegbaseSplitARTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);
TILING_DATA_FIELD_DEF(uint64_t, numCol);
TILING_DATA_FIELD_DEF(uint64_t, numColAlign);
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);    // A 轴每核行数
TILING_DATA_FIELD_DEF(uint64_t, rBlockFactor);   // R 轴每核切分大小（新增）
TILING_DATA_FIELD_DEF(uint64_t, rowFactor);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);
TILING_DATA_FIELD_DEF(uint64_t, binAddQuotient);
END_TILING_DATA_DEF;

// 转置模板
BEGIN_TILING_DATA_DEF(AddRMSNormRegbaseTransTilingData)
TILING_DATA_FIELD_DEF(uint64_t, numRow);         // A 轴总行数
TILING_DATA_FIELD_DEF(uint64_t, numCol);         // R 轴总列数
TILING_DATA_FIELD_DEF(uint64_t, rAligned);       // R 对齐后长度
TILING_DATA_FIELD_DEF(uint64_t, rTileBase);      // r 基础块，用于 TransDataTo5HD
TILING_DATA_FIELD_DEF(uint64_t, blockFactor);    // A 轴每核行数
TILING_DATA_FIELD_DEF(uint64_t, ubFactor);       // UB 内一次循环处理的行数
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avgFactor);
END_TILING_DATA_DEF;
```

注册：
```cpp
REGISTER_TILING_DATA_CLASS(AddRmsNorm_3000, AddRMSNormRegbaseSplitARTilingData)
REGISTER_TILING_DATA_CLASS(AddRmsNorm_4000, AddRMSNormRegbaseTransTilingData)
REGISTER_TILING_DATA_CLASS(InplaceAddRmsNorm_3000, AddRMSNormRegbaseSplitARTilingData)
REGISTER_TILING_DATA_CLASS(InplaceAddRmsNorm_4000, AddRMSNormRegbaseTransTilingData)
```

### 5.3 Tiling 逻辑修改

文件：`op_host/add_rms_norm_tiling_arch35.cpp`

#### 5.3.1 batch 一致性判断

`GetDeterministicLevel()` API 已验证存在，softmax_v2、lp_norm_v2、matmul 等算子均在使用。参考 `softmax_v2_base_tiling.cpp:204` 和 `lp_norm_v2_tiling_arch35.cpp:245`。

```cpp
constexpr int32_t BATCH_INVARIANT_LEVEL = 3;
bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL);
```

#### 5.3.2 模板选择优先级

两个模板是正交维度的优化：转置针对 R 小（`r <= 16`），多核切 reduce 针对 A 小（`numRow < numCore`）。优先级按性能收益排序：

```
1. 尝试 R 全载（key=1000）          —— 现有逻辑，numCol 能全载
2. 尝试转置模板（key=4000）          —— 新增，!enableBatchInvariant && r<=16 && numRow<numCore*5
3. 尝试多核切 reduce（key=3000）     —— 新增，numRow < numCore（无 batch 一致性约束）
4. 回退到切 R（key=2000）            —— 现有逻辑，fallback
```

当同时满足 2 和 3 时（r<=16 且 numRow<numCore），优先选转置模板（R 小时转置收益更大）。

#### 5.3.3 多核切 reduce tiling 逻辑

```
if (numRow >= numCore) {
    // 现有逻辑：只切 A
    blockFactor = CeilDiv(numRow, numCore);
    rBlockFactor = numCol;  // R 不切
} else {
    // 新增：A 全切，剩余切 R
    blockFactor = 1;  // 每核 1 行
    uint32_t remainingCores = CeilDiv(numCore, numRow);  // 每行可用的核数，向上取整避免浪费
    rBlockFactor = CeilDiv(numCol, remainingCores);
    rBlockFactor = CeilAlign(rBlockFactor, dataPerBlock);  // 32B 对齐
}
uint64_t rBlockNum = CeilDiv(numCol, rBlockFactor);
uint64_t tailR = numCol - (rBlockNum - 1) * rBlockFactor;  // 尾块处理
useCoreNum = CeilDiv(numRow, blockFactor) * rBlockNum;
SetBlockDim(useCoreNum);

// workspace：每核写自己的部分 reduce sum
workspaceSize = numRow * rBlockNum * sizeof(float) + sysWorkspaceSize;
```

#### 5.3.4 转置模板 tiling 逻辑

参考 `softmax_v2_ar_small_r_tiling.cpp`，真实准入条件（已验证源码 `IsCapable()` 第 27-33 行）：
- `!enableBatchInvariant`（batch 一致性时不使能）
- reduce 轴为最后一维（add_rms_norm 只有一个 A 轴，天然满足；softmax_v2 中对应 `a0 == 1`）
- `r <= 16`（`DATA_BLOCK_COUNT = 16`，即 last 轴 ≤ 16 个元素）
- 非处于 ARA 模板的优选区间（`a1 >= numBlocks * MIN_A_LEN && a1 <= numBlocks * MAX_A_LEN` 时让位给 ARA）

计算逻辑：
- `rTileBase`：fp32 时为 `DATA_BLOCK_COUNT / 2 = 8`，fp16/bf16 时为 `DATA_BLOCK_COUNT = 16`（用于 TransDataTo5HD 对齐）
- `rAligned = CeilDiv(r, rTileBase) * rTileBase`
- `aTileBase = vlFp32`（计算按 fp32 处理）
- `rFactor = rAligned * (xDtypeSize * DOUBLE_BUFFER + yDtypeSize * DOUBLE_BUFFER + FLOAT32_BYTES * DOUBLE_BUFFER)`（单输入单输出）
- **add_rms_norm 双输入调整**：`rFactor` 需按双输入(x1,x2) + 双输出(y,x) + rstd 重新计算，不能直接套 softmax_v2 的公式
- `aTileNumMax = ubSize / (aTileBase * (rFactor + FLOAT32_BYTES))`，`aTileNumMax >= 1` 才可用
- `tileALen = min(aTileNumMax, CeilDiv(a0New, aTileBase)) * aTileBase`
- `aOuter = CeilDiv(a0New, tileALen)`，按核均分 `aOuter`

### 5.4 Kernel 新增

#### 5.4.1 多核切 reduce kernel

文件：`op_kernel/arch35/add_rms_norm_regbase_split_ar.h`（新增）

- 当 R 被切分时，每核只有部分 reduce 结果
- **跨核同步方式**：使用 `CrossCoreSetFlag<0x0, PIPE_MTE3>` / `CrossCoreWaitFlag`（已验证 norm 类算子 `ada_layer_norm_grad`、`layer_norm_grad_v3` 均使用此方式），替代 `SyncAll` 避免死锁风险。无需 `SetScheduleMode(1)` 批处理模式。
- 流程：
  1. 每核 CopyIn 自己负责的 `[A_block, R_block]`
  2. 计算 `x1+x2`，square，部分 reduce sum
  3. 写部分和到 workspace
  4. `CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_FLAG)` + `CrossCoreWaitFlag(SYNC_FLAG)`
  5. 负责同一行的核汇总部分和，计算 rstd
  6. 计算 y 和 x 输出

#### 5.4.2 转置模板 kernel

文件：`op_kernel/arch35/add_rms_norm_regbase_trans.h`（新增）

参考 `softmax_v2_ar_small_r.h`，流程：
1. `CopyInAndTransPose`：用 `MultiCopy<Tx, CONST_TWO>` 转置 DataCopy 搬入 `(A, R) → (R, A)`（**不是 TransDataTo5HD**，通过 `loopSrcStride`/`loopDstStride` 配置实现转置）
2. 沿 R 外层 `ReduceSum<float, Pattern::Reduce::RA, true>`（**不是二分累加**，二分累加是 ar_recompute 模板的逻辑）
3. 计算 rstd
4. normalize 输出 y
5. `CalcTranspose`：用 `TransDataTo5HD` 把 `(R, A)` 转回 `(A, R)`（**TransDataTo5HD 用于出方向**）
6. `CopyOutY` 搬出

add_rms_norm 比 softmax 多一步：先 `x1+x2`，再 square reduce sum，再 normalize。且需处理双输入(x1,x2)搬入和双输出(y,x)搬出。

### 5.5 Kernel 入口分发更新

文件：`op_kernel/add_rms_norm_apt.cpp` 和 `norm/inplace_add_rms_norm/op_kernel/inplace_add_rms_norm_apt.cpp`（InplaceAddRmsNorm 有独立 kernel 入口，复用 add_rms_norm 的 kernel 类，两个文件都需更新）

```cpp
if (TILING_KEY_IS(1000)) {
    // 现有：R 全载
} else if (TILING_KEY_IS(4000)) {
    // 新增：转置
    GET_TILING_DATA_WITH_STRUCT(AddRMSNormRegbaseTransTilingData, aptTilingDataIn, tiling);
    KernelAddRmsNormRegBaseTrans<DTYPE_X1> op(&aptPipe);
    op.Init(x1, x2, gamma, y, rstd, x, &aptTilingDataIn);
    op.Process();
} else if (TILING_KEY_IS(3000)) {
    // 新增：多核切 reduce
    GET_TILING_DATA_WITH_STRUCT(AddRMSNormRegbaseSplitARTilingData, aptTilingDataIn, tiling);
    KernelAddRmsNormRegBaseSplitAR<DTYPE_X1> op(&aptPipe);
    op.Init(x1, x2, gamma, y, rstd, x, workspace, &aptTilingDataIn);
    op.Process();
} else if (TILING_KEY_IS(2000)) {
    // 现有：切 R
}
```

### 5.6 UT 更新

| 文件 | 内容 | 必要性 |
|------|------|--------|
| `tests/ut/op_host/test_add_rms_norm_tiling.cpp` | 新增模板选择 tiling 单测 | 必须修改 |
| `tests/ut/op_kernel/test_add_rms_norm_regbase.cpp` | 新增 kernel 单测 | 必须修改 |
| `tests/ut/op_kernel/add_rms_norm_regbase_tiling.h` | 新增 tiling data 结构 | 必须修改 |
| `tests/ut/op_host/test_add_rms_norm_tiling.h` | tiling 测试辅助结构 | 可选修改 |
| `tests/ut/op_kernel/add_rms_norm_tiling_def.h` | 非 arch35 路径 tiling def | 可选修改 |
| `tests/ut/op_host/test_AddRmsNorm_infershape.cpp` | infershape 单测（新模板不影响 inferhape） | 一般无需修改 |
| `tests/ut/op_kernel/test_add_rms_norm.cpp` | 非 arch35 路径单测 | 一般无需修改 |

## 6. 涉及文件清单

| 文件 | 操作 |
|------|------|
| `op_host/add_rms_norm_tiling.h` | 修改：新增 TilingData 结构和注册 |
| `op_host/add_rms_norm_tiling_arch35.h` | 修改：新增常量定义（如 `MODE_SPLIT_AR`、`MODE_TRANSPOSE`） |
| `op_host/add_rms_norm_tiling_arch35.cpp` | 修改：新增模板选择、batch 判断、两个新模板 tiling 逻辑 |
| `op_host/config/ascend950/add_rms_norm_binary.json` | 修改：新增 tiling key 的 binary 配置（如需要） |
| `op_kernel/add_rms_norm_apt.cpp` | 修改：新增 tiling key 分发 |
| `op_kernel/arch35/add_rms_norm_regbase_split_ar.h` | **新增**：多核切 reduce kernel |
| `op_kernel/arch35/add_rms_norm_regbase_trans.h` | **新增**：转置模板 kernel |
| `norm/inplace_add_rms_norm/op_kernel/inplace_add_rms_norm_apt.cpp` | 修改：InplaceAddRmsNorm 独立 kernel 入口，同步新增 tiling key 分发 |
| `tests/ut/op_host/test_add_rms_norm_tiling.cpp` | 修改：新增单测 |
| `tests/ut/op_kernel/test_add_rms_norm_regbase.cpp` | 修改：新增单测 |
| `tests/ut/op_kernel/add_rms_norm_regbase_tiling.h` | 修改：新增 tiling data 结构 |

> 注：add_rms_norm 无 `op_kernel/CMakeLists.txt`（kernel 通过 binary json 编译），也无 `simplified_key.ini`。

## 7. 风险与注意点

1. **多核切 reduce 的跨核同步**：R 被切分后使用 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 做跨核同步（参考 `ada_layer_norm_grad`、`layer_norm_grad_v3`），注意 flag id 不可冲突、`CrossCoreSetFlag` 计数器上限 15 次
2. **转置模板的 TransDataTo5HD 对齐要求**：`rTileBase` 需满足 5HD 格式对齐约束（fp32 时为 8，fp16/bf16 时为 16）
3. **转置模板的 batch 一致性约束**：转置后 reduce 指令累加顺序变化，`deterministicLevel == 3` 时必须跳过此模板，性能损失最大 32 倍（r=2, dtype=4 时）
4. **add_rms_norm 双输入双输出**：转置和切 reduce 模板都需要处理 x1、x2 两个输入和 y、x 两个输出，比 softmax_v2 多一倍搬入搬出量。转置模板的 UB 空间评估需按双输入+双输出+rstd 重新计算 `rFactor`，不能直接套 softmax_v2 的单输入单输出公式
5. **InplaceAddRmsNorm**：有独立 kernel 入口 `inplace_add_rms_norm_apt.cpp`，复用 add_rms_norm 的 kernel 类，新增 tiling key 分发需同步更新两个文件
6. **多核切 reduce workspace**：需 `numRow * rBlockNum * sizeof(float)` 的 workspace 存储部分 reduce sum，注意 workspace 大小计算
