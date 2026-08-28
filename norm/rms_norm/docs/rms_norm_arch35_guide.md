# RmsNorm 算子 Arch35（Ascend 950）Tiling + Kernel 实现详解

> 本文只聚焦 `arch35 / DAV_3510 / Ascend 950` 平台的逻辑，适合零基础读者阅读。

---

## 一、RmsNorm 算子是干什么的？

RmsNorm（Root Mean Square Normalization）对输入张量 **按行** 做归一化，公式：

```
rstd = 1 / sqrt(mean(x^2) + epsilon)
y = x * rstd * gamma
```

- `x`：输入，形状 `[numRow, numCol]`（可多维展平为二维理解）
- `gamma`：缩放权重，形状 `[numCol]`
- `epsilon`：防止除零的小常数
- `rstd`：每行的逆标准差，输出标量
- `y`：归一化后的输出

**简单理解**：对每一行，先算 x^2 的均值，再取倒数开根号得到缩放系数，最后乘回 x 和 gamma。

---

## 二、整体架构概览

```
┌──────────────────────────────────────────────────────────┐
│                     Host 侧 (Tiling)                     │
│  rms_norm_tiling.cpp                                     │
│    ├─ 判断是否 arch35 → IsRegbaseSocVersion()            │
│    └─ 是 → TilingArch354RmsNorm()                        │
│            rms_norm_tiling_arch35.cpp                     │
│              ├─ 分支1: Normal 模式 (tilingKey=5000)       │
│              └─ 分支2: Split-D 模式 (tilingKey=2001)      │
└──────────────────────────┬───────────────────────────────┘
                           │ tiling data
                           ▼
┌──────────────────────────────────────────────────────────┐
│                   Device 侧 (Kernel)                     │
│  rms_norm.cpp                                             │
│    ├─ tilingKey == 5000 → KernelRmsNormRegBase           │
│    │   (arch35/rms_norm_regbase.h + regbase_common.h)    │
│    └─ tilingKey == 2001 → KernelRmsNormRegBaseSplitD     │
│        (arch35/rms_norm_regbase_split_d.h)               │
└──────────────────────────────────────────────────────────┘
```

---

## 三、Tiling 详解（Host 侧）

### 3.1 入口：如何走到 arch35 分支？

在 `rms_norm_tiling.cpp` 的 `Tiling4RmsNorm()` 中：

```cpp
if (Ops::NN::OpTiling::IsRegbaseSocVersion(context)) {
    RMSNormArch35TilingData arch35TilingData;
    return TilingArch354RmsNorm(context, numRow, numCol, numCore,
                                ubSize, xDataType, gammaDataType, *epsilon,
                                tiling, arch35TilingData);
}
```

**关键判断**：`IsRegbaseSocVersion()` 检测当前平台是否为 RegBase 架构（即 arch35/950）。如果是，直接走 arch35 专用 tiling，不走其他平台的逻辑。

### 3.2 两种 Tiling 模式

arch35 的 tiling 根据列方向是否需要切分，分为两个分支：

| 模式 | tilingKey | 条件 | 含义 |
|------|-----------|------|------|
| **Normal** | 5000 | UB 能装下整行数据（`ubFactor >= 1` 且 `numColAlignFullLoad <= 16384`） | 一行一次性处理，最高效 |
| **Split-D** | 2001 | UB 装不下整行 | 列方向需要切分，分多次 reduce |

### 3.3 Normal 模式 Tiling 逻辑（tilingKey=5000）

#### Step 1：计算多核切分——每核处理多少行

```cpp
uint64_t tileNum = CeilDiv(numRow, numCore);  // 每核至少处理的行数
blockFactor = tileNum;                          // 每核实际处理的行数
uint32_t useCoreNum = CeilDiv(numRow, blockFactor);  // 实际使用的核数
```

**人话**：尽量均匀地把行分配给各核。比如 1000 行、10 核，每核 100 行。

#### Step 2：计算列方向对齐后的长度

```cpp
uint64_t numColAlignFullLoad = CeilDiv(numCol * curElementByteX, blockSize) 
                               * blockSize / curElementByteX;
```

**人话**：数据搬运需要 32 字节对齐，所以 numCol 要向上对齐到 32 字节边界。比如 FP16（2字节）的 numCol=100，对齐到 16 的倍数就是 112。

#### Step 3：计算二分累加折叠点 colFlodFactor

```cpp
uint64_t powerFactor = std::floor(std::log(numColAlignFullLoad - 1) / std::log(2));
powerFactor = std::pow(2, powerFactor);  // 取 <= numColAlignFullLoad 的最大 2 的幂
uint64_t colFlodFactor = powerFactor;     // 二分累加的折叠点
```

**人话**：找不超过 numColAlign 的最大 2 的幂。比如 numColAlign=6000，则 colFlodFactor=4096。这个值决定了 reduce 求和时"主块"和"尾部块"的分界。

#### Step 4：计算 UB 内可以同时处理多少行（ubFactor）

```cpp
ubFactor = (ubSize - RETAINED_SIZE_1K - numColAlignFullLoad * curElementByteGamma) /
           (numColAlignFullLoad * curElementByteX * 2 * 2 +   // X 双缓冲×2行
            FLOAT_BYTE_SIZE * (2 + 1) +                         // rstd + x_reduce_tmp
            firstVcaddLength);                                  // 首次 vcadd 中间结果
ubFactor = std::min(ubFactor, blockFactor);  // 不超过每核分配的行数
```

**人话**：从可用 UB 大小中，扣除 gamma 和保留空间后，看剩余空间能放几行的 X 数据。这个值决定了 kernel 一次循环处理多少行。

#### Step 5：填充 TilingData

```cpp
RMSNormArch35TilingData 字段：
  num_row          = numRow            // 总行数
  num_col          = numCol            // 原始列数
  num_col_align    = numColAlignFullLoad // 对齐后的列数
  block_factor     = blockFactor       // 每核行数
  col_flod_factor  = colFlodFactor     // 二分折叠点
  ub_factor        = ubFactor          // 一次处理行数
  epsilon          = epsilon           // 防除零常数
  avg_factor       = 1.0f / numCol     // 求均值的系数
  last_block_factor= numRow - (useCoreNum-1)*blockFactor  // 最后一核行数
```

### 3.4 Split-D 模式 Tiling 逻辑（tilingKey=2001）

当整行放不进 UB 时，列方向需要切分：

#### 核心思路

- `ubFactor`：列方向每次处理的列数（从 1 开始倍增，直到放不下）
- `ubLoop`：整块循环次数（每 ubFactor 列为一块，可以连续处理几个整块）
- `colBufferLength = ubFactor`：单次列方向 buffer 长度
- `isNddma`：当 numCol >= 512 时用普通 DataCopy，< 512 时用 NDDMA（更高效的非连续搬运）

#### 关键参数计算

```cpp
// ubFactor 从 1 开始倍增，直到 UB 放不下
ubFactor = 1UL;
while (ComputeTotalBufSize(...) < ubSize) {
    ubFactor *= 2;
    computeTotalBufSizeParam.length = ubFactor * 2;
}

// ubLoop: 连续可以处理多少个 ubFactor 宽的块
ubLoop = 1UL;
while (ubLoop * 2 * ubFactor <= numCol) {
    ubLoop *= 2;
}
```

Split-D 使用的是通用 `RMSNormTilingData`（而非 arch35 专用结构），因为字段更多。

### 3.5 Tiling 数据结构对比

| 字段 | Normal (Arch35TilingData) | Split-D (RMSNormTilingData) | 说明 |
|------|---------------------------|------------------------------|------|
| num_row | ✅ | ✅ | 总行数 |
| num_col | ✅ | ✅ | 原始列数 |
| num_col_align | ✅ | ✅ | 对齐列数 |
| block_factor | ✅ | ✅ | 每核行数 |
| col_flod_factor | ✅ | ❌ | 二分折叠点（Normal 专用） |
| ub_factor | ✅ | ✅ | 每次处理行数 / 列块大小 |
| epsilon | ✅ | ✅ | 防除零常数 |
| avg_factor | ✅ | ✅ | 均值系数 |
| last_block_factor | ✅ | ❌ | 最后一核行数 |
| ub_loop | ❌ | ✅ | 列方向循环次数 |
| col_buffer_length | ❌ | ✅ | 列 buffer 长度 |
| multi_n_num | ❌ | ✅ | 多行并行数 |
| is_nddma | ❌ | ✅ | 搬运模式 |

---

## 四、Kernel 详解（Device 侧）

### 4.1 Kernel 入口路由

在 `rms_norm.cpp` 中，arch35 通过宏判断进入对应分支：

```cpp
#if (__CCE_AICORE__ == 310 || __NPU_ARCH__ == 5102) && !(__NPU_ARCH__ == 3113)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(5000)) {
        KernelRmsNormRegBase<DTYPE_X, DTYPE_GAMMA, false> op;
        op.Init(x, gamma, y, rstd, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2001)) {
        KernelRmsNormRegBaseSplitD<DTYPE_X, DTYPE_GAMMA, false> op;
        op.Init(x, gamma, y, rstd, &tilingData);
        op.Process();
    }
#endif
```

- `__CCE_AICORE__ == 310` 或 `__NPU_ARCH__ == 5102` 标识 arch35/950 平台
- `KERNEL_TYPE_AIV_ONLY`：纯向量核任务（arch35 是 AIV-only 架构）
- 模板参数 `IS_GEMMA=false` 表示普通 RmsNorm（GemmaRmsNorm 为 true，此时 gamma 会加 1）

### 4.2 Normal 模式 Kernel：KernelRmsNormRegBase

#### 整体流程

```
Init() → Process()
            ├─ CopyInGamma()     // 一次性搬入 gamma
            └─ 循环每 rowFactor 行:
                 └─ SubProcess()
                      ├─ 循环每 multiNNum 行:
                      │    ├─ CopyInX (NDDMA 或 DataCopyPad)
                      │    ├─ Compute()
                      │    │    ├─ 补零对齐
                      │    │    ├─ ComputeFormerImplV1MultiN() → 算 rstd
                      │    │    └─ ComputeYMultiN() → 算 y = x * rstd * gamma
                      │    └─ CopyOutY()
                      └─ CopyOutRstd()
```

#### 4.2.1 Init 阶段：Buffer 分配

```cpp
pipe.InitBuffer(inQueueX,     2, colBufferLength * sizeof(DX) * multiNNum);  // X 输入队列（双缓冲）
pipe.InitBuffer(inQueueGamma, 2, colBufferLength * sizeof(DG));               // gamma 队列（双缓冲）
pipe.InitBuffer(outQueueY,    2, colBufferLength * sizeof(DX) * multiNNum);  // Y 输出队列（双缓冲）
pipe.InitBuffer(outQueueRstd, 2, rowFactor * sizeof(float));                  // rstd 输出队列
// 如果 X 不是 float，还需 FP32 转换空间：
pipe.InitBuffer(xFp32Buf, numColAlign * sizeof(float) * multiNNum);
// 归约中间结果空间：
pipe.InitBuffer(workLocalBuf, ONCE_VECTOR_SIZE * UNROLL_NUM * sizeof(float));
```

**图示 UB 布局**：
```
┌─────────────────────────────────────────────────────────┐
│ UB                                                      │
│ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐    │
│ │ inQueueX │ │inQueueGmm│ │outQueueY │ │outQueueR │    │
│ │ (双缓冲) │ │ (双缓冲) │ │ (双缓冲) │ │ (双缓冲) │    │
│ └──────────┘ └──────────┘ └──────────┘ └──────────┘    │
│ ┌──────────┐ ┌──────────────────────────────────────┐   │
│ │xFp32Buf  │ │ workLocalBuf (归约中间结果)           │   │
│ │(非FP32时)│ │ ONCE_VECTOR_SIZE * 2 = 512 floats    │   │
│ └──────────┘ └──────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

#### 4.2.2 Compute 阶段：计算 rstd 的核心算法

这是 arch35 kernel 最核心的部分，使用了**二分折叠归约**（Binary Folding Reduce）。

##### 算法思路

假设 `numColAlign = 6000`，`colFlodFactor = 4096`：

```
输入: x[0..5999]  (一行 6000 个元素)

1. 分为三段:
   - main段:   x[0..4095]        (长度 = colFlodFactor = 4096)
   - tail段:   x[4096..5999]     (长度 = remainTile = 6000-4096 = 1904)
   - master段: x[1904..5999]     (长度 = masterTile = 4096-1904 = 2192)

2. remain 处理 (main 和 tail 对应位置相加):
   对 i=0..remainRepeats-1:
     square(main[2i], main[2i+1]) + square(tail[2i], tail[2i+1])
     → ReduceSum → work[i]

3. master 处理 (master 段独立平方求和):
   对 i=0..masterRepeats-1:
     square(master[2i], master[2i+1])
     → ReduceSum → work[remainRepeats + i]

4. merge (对 work 数组反复二分合并):
   反复将相邻两块相加 + ReduceSum → 写回

5. 最终求 rstd:
   ReduceSum(work) → avgFactor * sum + epsilon → sqrt → 1/sqrt = rstd
```

##### 为什么这样分？

- **remain** 部分：main 和 tail 有对应位置，可以"成对平方相加"，效率翻倍
- **master** 部分：只有 main 段的剩余位置，单独平方求和
- 这样保证所有 `numCol` 个元素的 x^2 都被计入，不会遗漏也不会重复

##### 代码简化版（ComputeFormerImplV1MultiN）

```
对每行:
  // 第1步: remain 部分 - 成对求平方和
  for i in 0..remainRepeats-1:
    tmpA = x_main[2i]^2 + x_main[2i+1]^2
    tmpB = x_tail[2i]^2 + x_tail[2i+1]^2
    work[i] = ReduceSum(tmpA + tmpB)

  // 第2步: master 部分 - 独立求平方和
  for i in 0..masterRepeats-1:
    tmpA = x_master[2i]^2 + x_master[2i+1]^2
    work[remainRepeats + i] = ReduceSum(tmpA)

  // 第3步: merge - 反复二分合并 work 数组
  for i in 0..mergeRepeats-1:
    work[i] = ReduceSum(work[2i] + work[2i+1])

  // 第4步: 求 rstd
  sum = ReduceSum(work)
  rstd = 1.0 / sqrt(avgFactor * sum + epsilon)
```

#### 4.2.3 计算 Y 的核心算法（ComputeYMultiN）

```
对每行:
  rstd_reg = rstd[row]  (广播到向量寄存器)

  // 列方向分块, 每块 2*V_LENGTH 个元素, 两路并行
  for i in 0..repeatTimes-1:
    // 第一路
    x1 = x[row][2i*VLEN .. (2i+1)*VLEN]
    gamma1 = gamma[2i*VLEN .. (2i+1)*VLEN]
    y1 = x1 * rstd_reg * gamma1

    // 第二路 (与第一路同时执行)
    x2 = x[row][(2i+1)*VLEN .. (2i+2)*VLEN]
    gamma2 = gamma[(2i+1)*VLEN .. (2i+2)*VLEN]
    y2 = x2 * rstd_reg * gamma2
```

**Gemma 特殊处理**：如果是 GemmaRmsNorm，`gamma` 会被加 1（即 `y = x * rstd * (gamma + 1)`）。

#### 4.2.4 数据搬运方式

- **NDDMA**（`isNddma=1`）：当 numCol < 512 时，使用 NDDMA 五维参数做非连续搬运，效率更高
- **DataCopyPad**（`isNddma=0`）：当 numCol >= 512 时，使用普通的 DataCopyPad，行间 stride 更简单

### 4.3 Split-D 模式 Kernel：KernelRmsNormRegBaseSplitD

当列方向太长，UB 装不下一整行时使用。

#### 整体流程

```
Init() → Process()
            └─ 循环每 rowFactor 行:
                 └─ SubProcess()
                      ├─ ComputeFormer()     → 先 reduce 求各列块的平方和
                      │    ├─ stage1: 处理整尾块
                      │    ├─ stage2: 处理非整尾块
                      │    ├─ stage3: 处理主块
                      │    └─ 多级归约 → 得到 rstd
                      ├─ ComputeRstd()       → rstd = 1/sqrt(avg*sum + eps)
                      └─ ComputeLatter()     → 用 rstd 算 y = x * rstd * gamma
```

#### 与 Normal 的核心区别

| 对比项 | Normal | Split-D |
|--------|--------|---------|
| 列方向 | 一次处理整行 | 分多次处理，每次 ubFactor 列 |
| Reduce | 二分折叠归约 | 分块归约 + 多级合并 |
| 两遍扫描 | 否 | 是（先 reduce 求和，再用 rstd 算 y） |
| Buffer | 较少 | 更多（需要 level1/2/3 多级归约缓冲） |

#### Split-D 的三级归约

```
level1 (256 floats) → level2 (256 floats) → level3 (256 floats)
   ↓ 每256个和合并       ↓ 每256个和合并       ↓ 最终结果

当 level1 满了(256个) → 合并写入 level2
当 level2 满了(256个) → 合并写入 level3
最后从 level1/2/3 取出所有部分和 → 最终 ReduceSum → rstd
```

### 4.4 Perf 模式 Kernel：KernelRmsNormRegBasePerf

这是 Normal 模式的性能优化版本，主要区别：

1. **不使用双缓冲队列的 EnQue/DeQue 机制**，直接操作 UB 地址，减少队列管理开销
2. **使用通用的 `CalculateSquareReduceSum` 函数**（来自 `reduce_common_regbase.h`）
3. **使用 Newton-Raphson 方法计算 1/sqrt**（`ComputeRstdNewtonRaphson`），比直接 Sqrt+Div 更高效
4. **循环粒度**：按 `ubFactor` 行一批处理，每批内逐行遍历列方向

> 注：Perf 模式目前代码中未被 tiling 路由使用（tiling 只产生 5000 和 2001 两个 key），保留作为后续性能优化路径。

---

## 五、数据类型支持

arch35 (950) 平台支持的数据类型组合（来自 `rms_norm_binary.json`）：

| 组合 | X 类型 | Gamma 类型 | Y 类型 | rstd 类型 |
|------|--------|-----------|--------|-----------|
| 混合精度1 | FP16 | FP32 | FP16 | FP32 |
| 混合精度2 | BF16 | FP32 | BF16 | FP32 |
| 全 FP16 | FP16 | FP16 | FP16 | FP32 |
| 全 FP32 | FP32 | FP32 | FP32 | FP32 |
| 全 BF16 | BF16 | BF16 | BF16 | FP32 |

**注意**：rstd 始终为 FP32，因为中间计算（归约求和、开方、除法）都需要 FP32 精度。

---

## 六、关键常量速查

| 常量 | 值 | 含义 |
|------|-----|------|
| `RMSNORM_REGBASE_NORMAL` | 5000 | Normal 模式 tilingKey |
| `RMSNORM_REGBASE_SPLIT` | 2001 | Split-D 模式 tilingKey |
| `V_LENGTH` | 64 (arch35) | 向量寄存器长度（float 个数） |
| `ONCE_VECTOR_SIZE` | 256 | 一次归约的元素数 |
| `FULL_LOAD_R_MAX` | 16384 | Normal 模式允许的最大对齐列数 |
| `NDDMA_BETTER_STAGE` | 512 | NDDMA 与 DataCopyPad 的列数分界 |
| `RETAINED_SIZE_1K` | 2048 | Normal 模式保留的 UB 空间 |
| `DOUBLE_BUFFER_NUM` | 2 | 双缓冲 |

---

## 七、代码文件索引

| 文件 | 职责 |
|------|------|
| `op_host/rms_norm_tiling.h` | Tiling 数据结构定义 + 常量 |
| `op_host/rms_norm_tiling.cpp` | 主 tiling 入口，路由到 arch35 |
| `op_host/rms_norm_tiling_arch35.cpp` | arch35 专用 tiling 逻辑 |
| `op_host/rms_norm_def.cpp` | 算子定义，950 配置使用 regbase config |
| `op_kernel/rms_norm.cpp` | Kernel 入口路由 |
| `op_kernel/arch35/rms_norm_regbase.h` | Normal 模式 kernel 类 |
| `op_kernel/arch35/rms_norm_regbase_common.h` | 公共计算函数（二分折叠归约、ComputeY 等） |
| `op_kernel/arch35/rms_norm_regbase_split_d.h` | Split-D 模式 kernel 类 |
| `op_kernel/arch35/rms_norm_regbase_perf.h` | 性能优化版 kernel（预留） |
| `op_kernel/rms_norm_base.h` | 基础工具函数和常量 |
