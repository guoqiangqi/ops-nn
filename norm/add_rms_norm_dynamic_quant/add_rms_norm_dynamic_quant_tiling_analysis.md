# AddRmsNormDynamicQuant Tiling 逻辑分析

## 一、整体流程概览

```
Tiling4AddRmsNormDynamicQuant (入口)
  ├── IsRegbaseSocVersion? → 走 arch35 regbase 分支（不在本次分析范围）
  └── AddRmsNormDynamicQuantTilingHelper::DoTiling()
        ├── GetBaseInfo()        → 读取平台参数、epsilon、outputMask属性
        ├── GetShapeInfo()       → 解析形状 [N, D]，对齐，设置 smooth/beta 标志
        ├── DoBlockTiling()      → 按行(N维)切分到多核
        ├── DoUbTiling()         → 依次尝试 Normal → SingleRow → SliceD 三种 UB 策略
        └── SetTilingDataAndTilingKeyAndWorkSpace() → 设置 tilingKey 和 workspace
```

输入张量形状被抽象为 `[N=numFirstDim, D=numLastDim]`，其中 N 是外层维度的乘积，D 是 gamma 维度的乘积（即最后一维）。

## 二、分核逻辑（DoBlockTiling）

相关代码：`op_host/add_rms_norm_dynamic_quant_tiling.cpp:166-177`

```cpp
firstDimPerCore_ = CeilDiv(numFirstDim_, socCoreNums_);    // 初步计算每核行数
useCore_         = CeilDiv(numFirstDim_, firstDimPerCore_); // 反算实际用核数
firstDimPerCore_ = CeilDiv(numFirstDim_, useCore_);         // 重新均匀分配
firstDimPerCoreTail_ = numFirstDim_ - firstDimPerCore_ * (useCore_ - 1); // 尾核行数
```

### 核心思路

按 N 维（行数）均匀切分到可用核。

| 步骤 | 说明 |
|------|------|
| 第1步 | `firstDimPerCore = ceil(N / totalCores)` 初步估算每核行数 |
| 第2步 | `useCore = ceil(N / firstDimPerCore)` 反算需要多少核（可能少于总核数） |
| 第3步 | 再用 `useCore` 重新计算 `firstDimPerCore`，使负载更均匀 |
| 尾核 | 前 `useCore-1` 个核处理 `firstDimPerCore` 行，最后一个核处理 `firstDimPerCoreTail` 行 |

### Kernel 侧对应

相关代码：`op_kernel/add_rms_norm_dynamic_quant_base.h:45-54`

```cpp
blockIdx_ = GetBlockIdx();
if (blockIdx_ != numCore - 1) {
    rowWork = firstDimPerCore;      // 非尾核：正常行数
} else {
    rowWork = firstDimPerCoreTail;  // 尾核：剩余行数
}
gmOffset_ = firstDimPerCore * numLastDim;  // 每核 GM 偏移量
```

## 三、分 UB 逻辑（DoUbTiling）

按优先级依次尝试三种策略，命中即停止：

```cpp
// tiling.cpp:373-379
DoUbTiling() {
    CheckUbNormalTiling()    → 优先
    CheckUbSingleRowTiling() → 次选
    CheckUbSliceDTiling()    → 兜底（始终返回 true）
}
```

### 3.1 Normal 模式（tilingKey=1）

**适用条件**：UB 足够放下 >=1 组"多行数据 + 权重"

**UB 容量计算**（`tiling.cpp:381-411`）：

```
ubConst = NUM_WITH_BETA(4) 或 NUM_WITHOUT_BETA(3) x D_aligned x sizeof(T) + 768B  // 权重常驻
ubAvailable = ubSize - ubConst
coexistingRowsNum = 2*sizeof(T) + 2*sizeof(T) + sizeof(float) + sizeof(float)  // 每行的空间系数
                   ^ x1/x2输入    ^ 输出x/y    ^ xFp32       ^ yFp32
rowCommons = coexistingRowsNum x D_aligned + 2*sizeof(float)  // 含 scale 缓存
rowStep = ubAvailable / rowCommons
```

`rowStep` 是一次可同时处理的行数，**上限为 16**（`MAX_ROW_STEP`）。

**UB 布局**（`op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h:45-56`）：

| Buffer | 大小 | 用途 |
|--------|------|------|
| `inRowsQue` | `2 x rowStep x D_aligned x 2B` | x1+x2 输入 |
| `outRowsQue` | `2 x rowStep x D_aligned x 2B` | y1+y2 量化输出 |
| `xBufFp32` | `rowStep x D_aligned x 4B` | fp32 中间结果(x) |
| `yBufFp32` | `rowStep x D_aligned x 4B` | fp32 中间结果(y) |
| `weightBuf01~04` | `D_aligned x 2B` x 3~4 | gamma/smooth1/smooth2/beta |
| `scalesBuf` | `2 x numRowsAligned x 4B` | scale1 + scale2 |

**特点**：
- 权重只拷贝一次，多行共享
- 一次处理多行（最多16行），向量计算效率高
- 需要 `rowStep x D_aligned` 能放进 UB

### 3.2 SingleRow 模式（tilingKey=2）

**适用条件**：放不下多行，但能放下 **1行完整 D 维**

**UB 容量计算**（`tiling.cpp:413-428`）：

```
ubRequired = ((2+1+1)*sizeof(T) + 2*sizeof(float)) x D_aligned + 2*ROW_FACTOR*sizeof(float)
              ^ x1,x2+out+smooth    ^ xFp32+yFp32       ^ scales批量缓存
```

`firstDimPerLoop = 1`，每次只处理1行，但 scale 按 128 行批量写出。

**UB 布局**（`op_kernel/add_rms_norm_dynamic_quant_single_row_kernel.h:44-52`）：

| Buffer | 大小 | 用途 |
|--------|------|------|
| `inRowsQue` | `2 x D_aligned x 2B` | x1+x2（1行） |
| `yQue` | `1 x D_aligned x 2B` | 输出缓存（y1+y2 拼在一起） |
| `xBufFp32` | `D_aligned x 4B` | fp32 中间值 |
| `yBufFp32` | `D_aligned x 4B` | fp32 中间值 |
| `smoothBuf` | `D_aligned x 2B` | smooth1 缓存 |
| `scalesQue` | `2 x 128 x 4B` | 128个 scale 值批量输出 |

**特点**：
- 每行独立处理，逐行串行
- smooth1 预先拷贝一次常驻 UB
- scale 按 128 行一块批量 DataCopy，减少 GM 写入次数
- 权重（gamma/smooth2）每行都重新拷贝

### 3.3 SliceD 模式（tilingKey=3）

**适用条件**：单行 D 维都放不下 UB 时的兜底方案

**切分方式**（`tiling.cpp:430-445`）：

```cpp
lastDimSliceLen = (dstType == INT4) ? 8832 : 8864;  // 固定切片长度
lastDimLoopNum = (D - lastDimSliceLenTail) / lastDimSliceLen;  // 完整切片次数
lastDimSliceLenTail = D % lastDimSliceLen (或 lastDimSliceLen 如果整除);
```

**关键差异**：D 维被切成固定大小的片段（约8864元素），每行需要多轮处理。

**需要 workspace**（`tiling.cpp:119-121`）：
```cpp
workspaceRowsNum = 根据输出数量决定(1或2)
usrSize = useCore_ x numLastDim_ x sizeof(float) x workspaceRowsNum;
```

**UB 布局**（`op_kernel/add_rms_norm_dynamic_quant_cut_d_kernel.h:50-57`）：

| Buffer | 大小 | 用途 |
|--------|------|------|
| `inRowsQue` | `2 x sliceLen x 2B` | x1+x2 片段 |
| `outRowQue` | `1 x sliceLen x 2B` | 输出片段 |
| `tmpOutQue` | `1 x sliceLen x 4B` | 中间 fp32 片段（写 workspace） |
| `xBufFp32` | `sliceLen x 4B` | fp32 计算 |
| `yBufFp32` | `sliceLen x 4B` | fp32 计算 |
| `zBufFp32` | `sliceLen x 4B` | fp32 计算 |
| `scalesQue` | `2 x 8 x 4B` | scale 输出（仅1个值+对齐） |

**SliceD 的处理流程最复杂**：

```
对每一行:
  Pass1: 逐片段 Add(x1,x2) -> 结果写 workspace(fp32) + GM(bf16)
         同时累加 ReduceSquareSum 到 localSum
  Pass2: 算 rstd = 1/sqrt(localSum * avgFactor + eps)
         逐片段: 读workspace -> x rstd -> x gamma -> +beta -> x smooth -> 写回workspace
         同时累积 localMax1/localMax2
  Pass3: scale = quantMax / localMax
         逐片段: 读workspace -> x scale -> 量化 -> 写GM(y1/y2)
```

## 四、三种模板差异总结

| 维度 | Normal (key=1) | SingleRow (key=2) | SliceD (key=3) |
|------|---------------|-------------------|----------------|
| **D维处理** | 一次性完整处理 | 一次性完整处理 | 分片(约8864)多次 |
| **每次处理行数** | rowStep(1~16行) | 1行 | 1行 |
| **权重复用** | gamma/smooth/beta 只拷贝1次 | smooth1 拷贝1次，其余每行拷贝 | 每行每片段都拷贝 |
| **Reduce** | 多行reduce串行循环 | 单行reduce | 跨片段累加后统一reduce |
| **Scale输出** | 逐块 DataCopy | 128行批量 DataCopy | 逐行输出1个scale |
| **需 workspace** | 否(1B) | 否(1B) | 是(useCore x D x 4B x 1~2) |
| **UB空间需求** | 最大(rowStep x D) | 中等(1 x D) | 最小(约8864) |
| **性能** | 最优 | 次优 | 最差(多次GM读写) |
| **适用场景** | D 较小 | D 较大但能放入UB | D 非常大(>8864) |

**选择优先级**：Normal -> SingleRow -> SliceD，前两者放不下时逐级降级。

## 五、关键细节补充

### 对齐处理

相关代码：`tiling.cpp:297-300`

- INT8 输出：D 向上对齐到 32（`BLOCK_SIZE`）
- INT4 输出：D 向上对齐到 64（`INT4_ALIGN_SIZE`）

### 量化路径选择

kernel 侧通过 `outQuant1Flag` / `outQuant2Flag` 控制：

| 标志值组合 | 含义 |
|-----------|------|
| `(-1, -1)` | 旧模式：根据 smooth 是否存在自动决定 |
| `(1, 0)` | 只输出 y1 + scale1 |
| `(0, 1)` | 只输出 y2 + scale2 |
| `(1, 1)` | 双路输出 |

### SliceD 的 workspace 用途

因为 D 维分片后，每行需要存储完整的 smooth x norm 结果供后续量化使用，workspace 作为中间结果的暂存区。workspace 行数取决于是否需要双路量化输出（1或2行 float/D）。

## 六、文件索引

| 文件路径 | 说明 |
|---------|------|
| `op_host/add_rms_norm_dynamic_quant_tiling.cpp` | Tiling 主逻辑（分核 + 分UB） |
| `op_host/add_rms_norm_dynamic_quant_tiling.h` | Tiling 数据结构定义 |
| `op_kernel/add_rms_norm_dynamic_quant.cpp` | Kernel 入口，根据 tilingKey 分发到三个模板 |
| `op_kernel/add_rms_norm_dynamic_quant_base.h` | 三个模板的公共基类（GM 指针、公共参数） |
| `op_kernel/add_rms_norm_dynamic_quant_normal_kernel.h` | Normal 模板：多行并行，权重复用 |
| `op_kernel/add_rms_norm_dynamic_quant_single_row_kernel.h` | SingleRow 模板：单行处理，scale批量输出 |
| `op_kernel/add_rms_norm_dynamic_quant_cut_d_kernel.h` | SliceD 模板：D维分片，需要 workspace |
| `op_kernel/add_rms_norm_dynamic_quant_helper.h` | 公共辅助函数（DataCopy封装、Reduce、量化） |
