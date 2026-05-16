# AddRmsNormDynamicQuant 910B Tiling 模式切换分析

## 前提条件

| 参数 | 值 |
|------|------|
| 平台 | Ascend 910B |
| socCoreNum | 40 |
| ubSize_ | 196352 bytes |
| 输入 dtype | bfloat16 (dtSize_ = 2) |
| 输出 | y1(int8), y2(int8), x(bfloat16), scale1(float32), scale2(float32) |
| 假设 | betaFlag = 0（无 beta 输入）|

## 关键常量

| 常量 | 值 | 含义 |
|------|------|------|
| `SIZEOF_B16` | 2 | bfloat16 字节数 |
| `BLOCK_SIZE` | 32 | int8 输出的对齐粒度 |
| `UB_RESERVED_BYTE` | 768 | UB 预留开销 |
| `NUM_WITHOUT_BETA` | 3 | 权重 tensor 数 (x1, x2, gamma) |
| `NUM_WITH_BETA` | 4 | 权重 tensor 数 (x1, x2, gamma, beta) |
| `ROW_FACTOR` | 128 | reduce 缓冲区行因子 |
| `MAX_ROW_STEP` | 16 | Normal 模式最大同时处理行数 |
| `SLICE_COL_LEN` | 8864 | SliceD 固定列切片长度 |

## numLastDimAligned 计算

```
numLastDimAligned = CeilDiv(numCol, 32) * 32
```

## Tiling 模式判断流程

模式按优先级依次检查（代码位于 `DoUbTiling()`，文件 `add_rms_norm_dynamic_quant_tiling.cpp:373`）：

1. `CheckUbNormalTiling()` → 若返回 true，选择 NORMAL
2. `CheckUbSingleRowTiling()` → 若返回 true，选择 SINGLE_ROW
3. `CheckUbSliceDTiling()` → 兜底，始终返回 true

**关键：模式选择仅取决于 numCol（通过 numLastDimAligned），与 numRow 无关。numRow 只影响 block tiling（行在 40 个核间如何分配）。**

---

## 1. Normal 模式 (`CheckUbNormalTiling`)

### UB 空间计算公式（betaFlag = 0）

```
ubConst     = numLastDimAligned * dtSize * NUM_WITHOUT_BETA + UB_RESERVED_BYTE
            = D * 2 * 3 + 768
            = 6D + 768

ubAvailable = ubSize - ubConst
            = 196352 - 6D - 768

coexistingRowsNum = 2*dtSize + 2*dtSize + 1*sizeof(float) + 1*sizeof(float)
                  = 2*2 + 2*2 + 4 + 4
                  = 16  (bytes per element per row)

rowCommons  = coexistingRowsNum * numLastDimAligned + 2 * sizeof(float)
            = 16D + 8

rowStep     = ubAvailable / rowCommons
```

### 生效条件

`rowStep >= 1`

求解过程：

```
ubAvailable >= rowCommons
196352 - 6D - 768 >= 16D + 8
195576 >= 22D
D <= 8890
```

对齐到 32 的倍数：**numLastDimAligned <= 8864**，即 **numCol <= 8864**

### 验证

| numLastDimAligned | ubAvailable | rowCommons | rowStep | 结果 |
|-------------------|-------------|------------|---------|------|
| 8864 | 142400 | 141832 | 1 | ✓ Normal |
| 8896 | 142208 | 142344 | 0 | ✗ 切换到 SingleRow |

### firstDimPerLoop 随 numCol 变化

Normal 模式下 `firstDimPerLoop = min(rowStep, MAX_ROW_STEP)`：

| numCol | numLastDimAligned | rowStep | firstDimPerLoop |
|--------|-------------------|---------|-----------------|
| 1 ~ 32 | 32 | 375 | **16** (cap) |
| 512 | 512 | 22 | **16** (cap) |
| 1024 | 1024 | 10 | **10** |
| 2048 | 2048 | 4 | **4** |
| 4096 | 4096 | 2 | **2** |
| 8000 | 8000 | 1 | **1** |
| 8864 | 8864 | 1 | **1** |

---

## 2. SingleRow 模式 (`CheckUbSingleRowTiling`)

### UB 空间计算公式

```
ubRequired = ((2 + 1 + 1) * dtSize + 2 * sizeof(float)) * numLastDimAligned + 2 * ROW_FACTOR * sizeof(float)
           = (4 * 2 + 2 * 4) * D + 2 * 128 * 4
           = 16D + 1024
```

其中：
- `(2 + 1 + 1) * dtSize`：2 份输入 copy-in + 1 份 gamma + 1 份 copy-out（均为 bfloat16）
- `2 * sizeof(float)`：2 个 float32 tmp buffer（reduce 中间结果）
- `2 * ROW_FACTOR * sizeof(float)`：2 个 reduce 缓冲区

### 生效条件

`ubSize >= ubRequired`

求解过程：

```
196352 >= 16D + 1024
D <= (196352 - 1024) / 16
D <= 12208
```

对齐到 32 的倍数：**numLastDimAligned <= 12192**，即 **8865 <= numCol <= 12192**

### 验证

| numLastDimAligned | ubRequired | 结果 |
|-------------------|------------|------|
| 12192 | 196096 <= 196352 | ✓ SingleRow |
| 12224 | 196608 > 196352 | ✗ 切换到 SliceD |

---

## 3. SliceD 模式 (`CheckUbSliceDTiling`)

当 Normal 和 SingleRow 都不满足时的兜底模式，**numCol >= 12193**。

### 参数

- `firstDimPerLoop = 1`（单行处理）
- `lastDimSliceLen = 8864`（固定列切片长度）
- 列方向需要多次迭代：`lastDimLoopNum = (numCol - lastDimSliceLenTail) / 8864`

---

## 切换点汇总

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                                                                                  │
│  Normal                              SingleRow                   SliceD         │
│  ├──── numCol: 1 ~ 8864 ────────────┼── 8865 ~ 12192 ──────────┼── ≥ 12193 ──► │
│  │                                  │                            │               │
│  │  多行+整列同时放进 UB             │  单行+整列放进 UB           │  单行+列切片   │
│  │  firstDimPerLoop: 1~16           │  firstDimPerLoop: 1       │  sliceLen: 8864│
│  │  权重份数: 3 (x1,x2,gamma)       │  权重份数: 2              │  需多次迭代    │
│  │                                  │  (无 double buffer)       │               │
│  └──────────────────────────────────┴────────────────────────────┴──────────────►│
│                                                                                  │
│  UB 使用量趋势:  low ──────────────────────────────────────────────► high        │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 精确切换点

| 切换 | 触发条件 | numLastDimAligned 阈值 |
|------|---------|----------------------|
| Norm → SingRow | numCol = **8865** | D = **8896** |
| SingRow → SliceD | numCol = **12193** | D = **12224** |

## 对角增长序列中的切换时刻

(numRow, numCol) 按对角线增长：

```
(1,1) (1,2) (2,1) (1,3) (2,2) (3,1) (1,4) (2,3) (3,2) (4,1) ...
```

由于 **numRow 不影响 tiling 模式选择**，切换完全由 numCol 决定：

- **Norm → SingRow**：序列中 **numCol 第一次达到 8865** 时切换（无论此时 numRow 是多少）
- **SingRow → SliceD**：序列中 **numCol 第一次达到 12193** 时切换

## 物理含义

| 模式 | 策略 | UB 瓶颈分析 |
|------|------|------------|
| Normal | 多行 + 整列同时放进 UB | 需要 6D 字节权重 + 16D 字节/行计算缓冲 |
| SingleRow | 放弃多行并行，1行+整列 | 减少到 2 份 bfloat16 空间（无 double buffer x 输入），节省约 2D 字节 |
| SliceD | 1行也放不下整列，列方向切片 | 每次只处理 8864 列，需要多次迭代 + workspace 中转 |

本质上是一个逐级"降级"过程：列维度增长导致 UB 空间不足，先放弃多行并行（Norm→SingRow），再放弃整列处理（SingRow→SliceD）。

## 代码位置索引

| 功能 | 文件 | 行号 |
|------|------|------|
| Tiling 模式枚举定义 | `add_rms_norm_dynamic_quant_tiling.h` | L116-L121 |
| DoUbTiling 入口 | `add_rms_norm_dynamic_quant_tiling.cpp` | L373-L379 |
| CheckUbNormalTiling | `add_rms_norm_dynamic_quant_tiling.cpp` | L381-L411 |
| CheckUbSingleRowTiling | `add_rms_norm_dynamic_quant_tiling.cpp` | L413-L428 |
| CheckUbSliceDTiling | `add_rms_norm_dynamic_quant_tiling.cpp` | L430-L445 |
| SetTilingDataAndTilingKey | `add_rms_norm_dynamic_quant_tiling.cpp` | L90-L150 |
