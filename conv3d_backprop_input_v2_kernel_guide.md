# Conv3DBackpropInputV2 Kernel 实现详解

## 1. 算子语义

Conv3DBackpropInputV2 是 3D 卷积的反向输入算子（即 deconv 的正向计算）。
给定 `out_backprop(dedy)` 和 `filter(weight)`，计算 `dx(input grad)`：

```
dx[n, cin, di, hi, wi] = Σ_{cout} Σ_{dk, hk, wk}
    dedy[n, cout, dout, ho, wo] × filter[(cout, cin, dk, hk, wk)]
```

其中 `dout = di + padFront - dk * dilationD`（类似 h/w），需满足 stride 关系。

---

## 2. 矩阵视角与三维尺寸

将算子视为矩阵乘法 `C = A × B`：

| 矩阵 | 含义 | 维度展开 |
|------|------|----------|
| **A (dedy)** | 输出梯度 | M × K：M = `hi × wi`（输出空间位置），K = `cout × hk × wk` |
| **B (filter)** | 卷积核 | K × N：K = `cout × hk × wk`，N = `cin` |
| **C (dx)** | 输入梯度 | M × N：M = `hi × wi`，N = `cin` |

外层还有 `batch`、`group`、`depth(Din)` 三个循环维度。

---

## 3. Base 块层次

整个计算被切分为多层嵌套的块：

```
整个计算
├── 基本块 (Basic Block)：按 (batch, group, Din, M, N) 切分后每个核负责的一个子区域
│   ├── M 方向：singleShapeM (= hi×wi 的一个分片)，进一步切为 baseM 的小块
│   ├── N 方向：singleShapeN (= cinPerGroup 的一个分片)，进一步切为 baseN 的小块
│   ├── K 方向：singleShapeK (= cout×hk×wk 的一个分片)，进一步切为 baseK 的小块
│   └── Din 方向：singleShapeDin（深度方向分片）
│
└── 每个核的 calRound 轮：遍历分配给该核的所有基本块
```

**尺寸关系（从 tiling data 获取）：**

| 变量 | 含义 | 来源 |
|------|------|------|
| `singleShapeM` | 单核 M 方向大小 (hi×wi 的分片) | `tiling->singleCoreM` |
| `singleShapeN` | 单核 N 方向大小 (cin 的分片) | `tiling->singleCoreCin` |
| `singleShapeK` | 单核 K 方向大小 (cout×hk×wk 的分片) | `cout×hk×wk` 或 `cout×wk` 或 `cout`（取决于 loadB1Condition） |
| `singleShapeDin` | 单核 Din 方向大小 | `tiling->singleCoreDin` |
| `baseM` | L0 级 M 块大小 | `tiling->baseM`（如 256, 512） |
| `baseK` | L0 级 K 块大小 | `tiling->baseK`（如 128） |
| `baseN` | L0 级 N 块大小 | `tiling->baseN`（如 256） |
| `stepKa` | L1 级 A 矩阵一次加载多少个 baseK | `tiling->stepKa` |
| `stepKb` | L1 级 B 矩阵一次加载多少个 baseK | `tiling->stepKb` |

**迭代次数：**

```
mIter = ceil(singleShapeM / baseM)    -- M 方向 L0 块数
nIter = ceil(singleShapeN / baseN)    -- N 方向 L0 块数
kIter = ceil(singleShapeK / baseK)    -- K 方向 L0 块数（累加轴迭代次数）
```

---

## 4. K 轴含义

K 轴是矩阵乘法的**累加轴**（reduction dimension），在 Conv3DBackpropInput 中代表：

```
K = cout × hk × wk
```

即：**输出通道数 × 卷积核高度的乘积 × 卷积核宽度的乘积**。

> 注意：dk（深度方向 kernel）不在 K 轴中，而是作为**外层循环**处理（在 `ComputeForNoTilingHWk` 中迭代），这样设计是为了支持深度方向 stride/dilation 的灵活映射。

K 轴内部的细分层次：

```
K_total = cout × hk × wk
    │
    ├── [loadB1Condition = TPL_GM_TO_L1]     → singleShapeK = cout × hk × wk (全量)
    ├── [loadB1Condition = TPL_GM_TO_L1_NO_HK] → singleShapeK = cout × wk    (去掉 hk)
    └── [loadB1Condition = TPL_GM_TO_L1_NO_HK_WK] → singleShapeK = cout      (只留 cout)
```

`loadB1Condition` 决定是否在 L1 加载阶段跳过 hk/wk 维度——当 hk/wk 较大导致 L1 放不下时，将其拆到外层 Dk 循环或逐 hk×wk 位置加载。

---

## 5. 顶层调用链

```
conv3d_backprop_input_v2_arch35()  -- 全局入口 (kernel launch)
│
├── [可选] InitOutput       -- 清零输出 GM 缓冲区
│
├── [AIV] VecTranspose      -- enableVecTrans=1 时，AIV 核心将 filter 从
│                              (cout, dk×hk×wk, cin) 转为 (cout, dk×hk×wk, cin1×cin0)
│                              写入 workspace，然后通知 Cube 核心
│
└── Conv3dDxOswBlock::Process()  -- 每个 AIC 核心的主流程
    │
    ├── CalBasicBlockCore()     -- 遍历 calRound 轮基本块
    │   │
    │   └── for j in 0..calRound:
    │       ├── CalBasicBlockIdx()       -- 从线性索引解码 (batch, group, din, m, n)
    │       ├── SetSingleShape()         -- 设置 singleShapeM/K/N/Din
    │       ├── CalcBlockOffset()        -- 计算 A/B/C/bias/scale 的 GM 偏移
    │       ├── SetOutBackprop()         -- 设置 A 矩阵 GM 起始地址
    │       ├── SetWeight()              -- 设置 B 矩阵 GM 起始地址
    │       ├── CrossCoreWaitVecTrans()  -- 首轮等待 VecTranspose 完成
    │       └── IterateAll()             -- ★ 主计算循环
    │
    └── End()                            -- 释放资源
```

---

## 6. Iterate 循环结构

`IterateAll` 驱动基本块内 M/N/Din 三个方向的嵌套遍历，每次 `Iterate()` 处理一个 `(baseM, baseN)` 组合：

```
IterateAll():
    while Iterate():                    -- 推进 M/N/Din 索引
        VecPreProcess()                 -- splitDk 场景下的同步
        GetTensorC() → Fixpipe          -- L0C → GM (Nz2Dn)
        VecPostProcess()                -- splitDk cast/重排
```

**索引推进顺序（默认 ORDER_N）：**

```
Din (最外层)                          -- 深度方向
  └── N: nIter 步                     -- cin 方向
        └── M: mIter 步 (最内层)      -- hi×wi 方向
```

每次 `Iterate` 调用执行：
1. 索引推进：`curM++`，溢出则 `curM=0, curN++`，再溢出则 `curN=0, curDin++`
2. `UpdateL1ComputeInfo()`：更新 `baseUseM_`、`baseUseN_`、`curHoSize_`、是否跳过计算等
3. `Compute()`：执行一个 (baseM, baseN) 块的 K 轴累加

---

## 7. Compute 流程（单 base 块计算）

```
Compute()
├── ComputeStart()                    -- 分配 L0C，初始化 MMAD 参数
│
├── ComputeForNoTilingHWk()           -- 标准路径（无 hk/wk 切分）
│   │
│   └── for curInnerKdIdx (Dk 外层循环):
│       ├── CalcCurDoutIdx()          -- 根据 dilD/strideD 计算对应的 dout 索引
│       │   dTmp = curDinIdx + padFront - curInnerKdIdx × dilationD
│       │   if dTmp < 0 or dTmp % strideD != 0 or dTmp >= dout × strideD: 跳过
│       │
│       └── ComputeForKIter()         -- ★ K 轴内循环
│           │
│           └── for kIdx = 0 to kIter-1:
│               ┌──────────────────────────────────────────────────┐
│               │ LoadA1:  GM(dedy)    → L1A  [MTE2]             │
│               │ LoadB1:  GM(filter)  → L1B  [MTE2]             │
│               │ PreLoadA1: 预加载下一块 A1    [MTE2]             │
│               │ PreLoadB1: 预加载下一块 B1    [MTE2]             │
│               │                                                    │
│               │ WaitFlag(M_MTE1)      -- 等上轮 MMAD 完成        │
│               │ L0 PingPong 切换                                  │
│               │ LoadA2:  L1A → L0A   [MTE1] (Load3D, img2col)  │
│               │ LoadB2:  L1B → L0B   [MTE1] (转置/逆序)         │
│               │                                                    │
│               │ SetFlag(MTE1_M) + WaitFlag(MTE1_M)               │
│               │ MmadLocal: L0C += L0A × L0B  [Cube]            │
│               │ SetFlag(M_MTE1)       -- 标记 MMAD 完成          │
│               │ l0PingPongFlag ^= 1   -- PingPong 翻转           │
│               │ CalcL0KIdx()          -- 更新 K 索引             │
│               └──────────────────────────────────────────────────┘
│
├── ComputeForBias()      -- 如果有 bias，累加到 L0C
│
└── ComputeEnd()          -- 入队 L0C
```

---

## 8. L1→L0 数据搬运详解

### A 矩阵: L1A → L0A (Load3D)

使用 `LoadData`（对应 Load3D 硬件指令），实现 **img2col** 效果：
- 从 L1A 中按 stride 读取 dedy 数据，自动处理 stride/padding
- `load3d_.mStartPt`：当前 M 起始位置（wi 方向偏移）
- `load3d_.kStartPt`：当前 K 起始位置（cout 方向偏移）

### B 矩阵: L1B → L0B (Load2D)

B 矩阵搬运由 `loadB2Condition` 控制四种行为：

| loadB2Condition | 操作 | 场景 |
|-----------------|------|------|
| `TPL_TRANSPOSE_AND_REVERSE` | 转置 K/N + HW 逆序 | 默认，卷积核需要翻转用于反向传播 |
| `TPL_TRANSPOSE_ONLY` | 仅转置 | dk=hk=wk=1 无需逆序 |
| `TPL_REVERSE_ONLY` | 仅 HW 逆序 | enableVecTrans 已做转置、特定 kernelSplit 场景 |
| `TPL_NO_TRANSPOSE_NO_REVERSE` | 直接拷贝 | C04 模式、FractalZ 格式 |

**转置**：交换 K 维（cout×hk×wk）和 N 维（cin），使矩阵乘法方向正确。
**逆序**：将 hk×wk 维度的访问顺序反转，对应卷积核的空间翻转（反向传播的数学要求）。

---

## 9. enableVecTrans 前置转置

### 9.1 机制概述

`enableVecTrans=1` 将原本在 LoadB1 阶段完成的 **filter 格式转换（ND → NZ）** 提前到 **计算前**由 AIV（Vector unit）在 workspace 中完成。

#### 无前置转置（enableVecTrans=0）

```
filter(GM, ND格式) --LoadB1(ND→NZ via DMA)--> L1 --LoadB2--> L0
```

#### 有前置转置（enableVecTrans=1）

```
filter(GM, ND格式) --VecTranspose(AIV, TransDataTo5HD)--> workspace(GM, NZ格式)
workspace(GM, NZ格式) --LoadB1(简单Copy via DMA)--> L1 --LoadB2--> L0
```

具体实现见 `conv3d_backprop_input_v2_vec_transpose.h`：

- **CopyInToUB()**：从 filter GM 读入 UB，shape: `(cout, cin, dk, hk, wk)`
  - 每次加载一个 `cin0(=16) × dkhkwk` 的数据块
  - DataCopyPad 带 padding 对齐参数（hifloat8/fp8/int8 需伪装为 uint8 处理）
- **TransFormat()**：执行 `TransDataTo5HD`（VNCHWCONV 硬件指令），将 cin 轴拆为 `(cin1, cin0)`，cin0=16
  - 16bit：每个 dataBlock 含 16 个 point，dstRepStride = `cin0 * 16 * sizeof(type) / 32B`
  - 32bit：每个 dataBlock 含 8 个 point，dstRepStride = `cin0 * 8 * sizeof(type) / 32B`
  - 8bit（hifloat8/fp8/int8）：需要分高低位各执行一次 TransDataTo5HD
- **CopyOutToGm()**：写出到 workspace，shape: `(cout1, cin1*cin0_aligned, cin0_effective)`，dkhkwk 为 blockCount

### 9.2 LoadB1 阶段对 Filter 的不同处理

| 维度 | `enableVecTrans=0` | `enableVecTrans=1` |
|------|---------------------|---------------------|
| **数据源** | 原始 filter GM | workspace GM（已预转置） |
| **cin 轴 stride** | `cinG`（原始，不保证对齐） | `AlignUp16(cinG)`（已 16 对齐） |
| **B 方向步长** | `dk×hk×wk×cinG` | `dk×hk×wk×AlignUp16(cinG)` |
| **ND→NZ 转换** | LoadB1 时由 DMA 完成 `Dn2NzParams`，处理非对齐 stride | LoadB1 时直接 copy（数据已是 NZ 格式） |
| **地址计算** | `cout * cinG * dkHkWk + cin * dkHkWk + dk * hkwk + hk * wk + wk` | `cout * AlignUp16(cinG) * dkHkWk + cin + dk * hkwk * AlignUp16(cinG)` |

关键代码（`conv3d_dx_block_base.h:161-173`）：

```cpp
if (this->enableVecTrans_) {
    cinStrideB_ = 1;  // cin 已经连续且 16 对齐
} else {
    // 根据 filterCubeFormat 分别处理，stride 不同
    cinStrideB_ = tiling->dk * tiling->hk * tiling->wk;  // NCDHW
    cinStrideB_ = 1;                                       // NDHWC
    cinStrideB_ = tiling->c0;                              // FRACTALZ
    cinStrideB_ = tiling->cout;                            // DHWCN
}
```

LoadB1 加载时，enableVecTrans 分支会直接执行 `Dn2NzParams`（数据已在 NDHWC1C0 格式），无需再做 ND→NZ 转换。

### 9.3 LoadB2 阶段与 enableVecTrans 无关

**LoadB2** 的行为由 `loadB2Condition` 控制，与 `enableVecTrans` 完全解耦：

| `loadB2Condition` | 操作 | 作用 |
|---|---|---|
| `TPL_TRANSPOSE_AND_REVERSE` | 转置 K 轴 + 逆序 HW 轴 | 将 filter 从卷积核格式转为"翻转"后用于转置卷积 |
| `TPL_TRANSPOSE_ONLY` | 仅转置 K 轴 | `dk=hk=wk=1` 时无需逆序 |
| `TPL_REVERSE_ONLY` | 仅逆序 HW 轴 | 特定 kernelSplit 场景 |
| `TPL_NO_TRANSPOSE_NO_REVERSE` | 无操作 | 直接加载（如 C04 特性、FractalZ 格式） |

> **总结**：`enableVecTrans=1` 是为了减轻 **LoadB1（GM→L1）** 的压力——将原本在 DMA 搬运时需要同时完成的 ND→NZ 格式转换（硬件 DMA 处理非 16 对齐 stride 效率较低），提前交给 AIV 的 `TransDataTo5HD` 专用硬件指令完成。LoadB2 的处理逻辑不受影响，由 `loadB2Condition` 独立控制 filter 的 transposed/reversed 操作。

### 9.4 enableVecTrans 对 loadB2Condition 的影响

当 `enableVecTransFlag == true` 时，`GetLoadB2Condition()` 会强制返回 `TPL_REVERSE_ONLY`（只逆序HW，不转置K轴），因为转置已经在前置阶段完成：

```cpp
if (groupConvMode_ == TILING_GROUP_MODE_ENLARGE || tilingRunInfo_.enableVecTransFlag ||
    dtypeByteL0b_ == sizeof(float) || dtypeByteL0b_ == sizeof(hifloat8)) {
    return B2_REVERSE_ONLY; // 功能约束, 只逆序不转置
}
```

**影响**：
- `cinStrideB_` = 1（数据已连续对齐）
- LoadB1 地址偏移使用 `AlignUp16(cinG)` 代替原始 `cinG`
- Cube 核心首轮迭代前通过 `CrossCoreWaitVecTrans()` 等待 AIV 完成

---

## 10. enableVecTrans 取值依据

`enableVecTrans` 的取值由两个 tiling 路径分别决定：**Inner Product（内积）tiling** 和 **Kernel Split（核拆分）tiling**。

### 10.1 Inner Product Tiling 路径

由 `CheckVecTransEnable()` 函数判断（`conv3d_backprop_input_v2_inner_product_tiling.cpp:567`），必须**同时满足以下所有条件**才为 true：

#### 硬性约束（不满足直接 false）

| 条件 | 原因 |
|---|---|
| `groups == 1` | 不支持分组卷积场景 |
| `filterFormat == FORMAT_NCDHW` | 仅 NCDHW 格式 |
| `dedx_cin <= 65535` | DataCopy 指令的 cin 上限 |
| `!enableC04Flag` | 与 C04 特性互斥 |
| `tilingHkWkMode == NO_TILING_HWK` | 与切 hkwk 互斥 |
| `kernel_d × kernel_h × kernel_w > 1` | `dk=hk=wk=1` 走其他优化路径，无需前置转置 |
| `dedx_cin == 16 \|\| dedx_cin >= 32` | 16 和 32 为经验阈值，cin 太小时转置收益低 |
| `dedx_cin > kernel_h × kernel_w` | DN2NZ 效率判定条件 |
| `vector_UB_occupancy <= platform.ub_size` | VecTranspose 的 UB 需求 `n0 × dk × hk × wk × dtype_bytes × 2` 不能超过半个 UB（8bit 时需 ×4） |
| 非 "多轮 LoadToB1 + MMAD 能掩盖 MTE2" 的冗余场景 | 见下方效率判定 |

#### 效率判定（避免"转置了反而更慢"）

```cpp
isMultiLoadToB1 = (ceilDiv(kValue, stepKb * baseK) > 1) || (kernel_d > 1 && dedx_d > 1);

// 根据数据类型调整 MMAD 掩盖 MTE2 的 baseM 阈值：
isMmadCoverMte2:
  - FP32 (non-hf32): baseM >= 256
  - BF16 (kernel_h<=3, kernel_w<=3): baseM >= 384
  - 其他（正常FP16）: baseM >= 512
```

若 `isMultiLoadToB1 && isMmadCoverMte2` 同时为 true → **return false**（MTE2 已被 MMAD 掩盖，转置无收益）

#### 16bit 额外校验 `CheckVecTrans16bitPlus()`

仅 BF16/FP16（16bit）时调用（`conv3d_backprop_input_v2_inner_product_tiling.cpp:533`），额外要求：

| 条件 | 含义 |
|---|---|
| `kernel_d > 1 && dedx_d > 1` | 16bit 只支持 Dk>1 且 Din>1 |
| `filterCubeLoadRepeats >= cubeTotalCnt` | Filter 重复加载次数越多，"回本"预转换开销的概率越大 |
| 以下任一为 true 即可：<br>1. `vecLoopTime <= 1`（转置开销被 scalar 启动掩盖）<br>2. `ceilDiv(filterCubeLoadRepeats, cubeTotalCnt) > 1`（重复加载>1轮）<br>3. `baseM × 5 <= baseN`（LoadB1 是主要瓶颈，N 远大于 M，经验值） | 转置收益的量化评估 |

### 10.2 Kernel Split Tiling 路径

由 `conv3d_backprop_input_v2_kernel_split_tiling.cpp:69` 直接内联判定：

```cpp
enableVecTransFlag = filterFormat == FORMAT_NCDHW
                  && !kSCoutFullLoad_
                  && (vecUseSize <= ub_size)        // ub占用足够小
                  && (dk * hk * wk != 1);           // 非小kernel
```

四个条件相对简单：NCDHW 格式、cout 未全载、UB 满足约束、kernel 非 1×1×1。

### 10.3 最终写入

| 代码位置 | 操作 |
|---|---|
| `conv3d_backprop_input_v2_inner_product_tiling.cpp:717` | `dxt.enableVecTrans = tilingRunInfo_.enableVecTransFlag;` |
| `conv3d_backprop_input_v2_kernel_split_tiling.cpp:914` | tunerTiling 从 repo 恢复时也会传递该字段 |

### 10.4 设计思路总结

> `enableVecTrans` 的启用是**成本-收益**的权衡：
> 1. **收益**：将 filter ND→NZ 转换提前完成，LoadB1 阶段从复杂的 DMA 格式转换变为简单的 copy，减少 MTE2 压力
> 2. **成本**：需要额外的 `TransDataTo5HD` 计算（AIV 指令）+ workspace 暂存
>
> 仅当 **cin 足够大、filter 复用率高、MTE2 是瓶颈（MMAD 无法掩盖搬运）** 时才有正收益。

---

## 11. 双缓冲 (PingPong) 机制

### L0 级双缓冲

L0A/L0B 各有 **Ping/Pong** 两块存储空间，实现搬运与计算重叠：

```
时间线：
  ──────►
  ┌─────────────┐  ┌─────────────┐
  │ Load Pong   │  │ Load Ping   │  ...  [MTE1]
  └─────────────┘  └─────────────┘
         ┌─────────────┐  ┌─────────────┐
         │ MMAD Ping    │  │ MMAD Pong   │  ...  [Cube]
         └─────────────┘  └─────────────┘
```

- `l0PingPongFlag`（0 或 1）选择当前使用的半块
- 同步信号：`MTE1_M`（MTE1 完成→通知 Cube）、`M_MTE1`（Cube 完成→通知 MTE1）
- 每次 MMAD 结束后 `l0PingPongFlag ^= enableL0PingPong_` 翻转

### L1 级双缓冲

通过 `stepKa`/`stepKb` 控制：

- **stepKa**：A 矩阵在 L1 中驻留的 baseK 块数（一次从 GM 加载 stepKa × baseK 的数据）
- **stepKb**：B 矩阵在 L1 中驻留的 baseK 块数
- 当前步的 L1 数据正被消费时，`ComputeL1APreLoad/B1PreLoad` 预加载下一步的数据

```
L1 驻留示例 (stepKb = 2, baseK = 64):
  一次 LoadB1 从 GM 加载 2 × 64 = 128 个 K 轴元素到 L1B
  内部 K 循环分 2 次 LoadB2 消费完，然后再加载下一批
```

---

## 12. cmatrixInitVal（C 矩阵初始化控制）

L0C 的初始化（清零）由 `cmatrixInitVal` 控制：

| 条件 | cmatrixInitVal | 行为 |
|------|----------------|------|
| `kIdx == 0 && isFirstDk` | 1 | **清零** L0C 后写入（累加从零开始） |
| 其他情况 | 0 | **累加** 到 L0C 现有值上 |

这确保了 K 轴跨多次迭代的正确累加，同时在每个基本块的起始处正确初始化。

---

## 13. 完整数据流图

```
GM (Global Memory)
│
├── dedy (A) ──MTE2──► L1A ──MTE1(Load3D)──► L0A ──Cube(MMAD)──► L0C
│                         │                    │                     │
├── filter(B)─MTE2──► L1B ──MTE1(Load2D)──► L0B ──────────────────┘
│                  (转置/逆序)                                    │
│                                                                │
│                    Fixpipe(Nz2Dn)◄────────────────────────── L0C
│                        │
│                        ▼
└── dx (C) ◄────────────── GM (output)
```

- **MTE2**：GM ↔ L1 搬运单元
- **MTE1**：L1 ↔ L0 搬运单元（Load3D 支持 img2col，Load2D 支持转置/逆序）
- **Cube**：MMAD 乘加运算单元
- **Fixpipe**：L0C → GM 写出单元（NZ → ND 格式转换）

---

## 14. 具体实例：各层级切块与计算流程

### 14.1 实例参数

| 参数 | 值 |
|------|----|
| batch | 1 |
| group | 1 |
| cin | 16 |
| cout | 32 |
| di, hi, wi | 4, 8, 8 |
| dk, hk, wk | 3, 3, 3 |
| stride/dilation | 全1 |
| padFront/padBack | 1, 1（同理 h/w） |
| dout, ho, wo | 4, 8, 8 |

**矩阵视角：**

- M = hi × wi = 8 × 8 = **64**
- N = cin = **16**
- K = cout × hk × wk = 32 × 3 × 3 = **288**
- 外层循环：batch=1, group=1, Din=di=4

### 14.2 第一层：多核切分（核间并行）

假设 4 个 AIC 核，tiling 将 `(batch × group × Din × M × N)` 空间切为 4 个基本块：

| 核号 | batch | group | Din 范围 | M 范围 | N 范围 | singleShapeM | singleShapeN | singleShapeK |
|------|-------|-------|----------|--------|--------|-------------|-------------|-------------|
| Core0 | 0 | 0 | 0~1 | 0~31 | 0~15 | 32 | 16 | 288 |
| Core1 | 0 | 0 | 0~1 | 32~63 | 0~15 | 32 | 16 | 288 |
| Core2 | 0 | 0 | 2~3 | 0~31 | 0~15 | 32 | 16 | 288 |
| Core3 | 0 | 0 | 2~3 | 32~63 | 0~15 | 32 | 16 | 288 |

**关键点：K 维度（288）不做核间切分，每个核都完整遍历整个 K 轴。** 这保证了每个核独立产出最终结果，无需核间通信做累加。

### 14.3 第二层：基本块内 L0 切块（IterateAll 循环）

以 **Core0** 为例，`singleShapeM=32, singleShapeN=16, singleShapeK=288`。

假设 tiling 参数：`baseM=16, baseN=16, baseK=96`

```
mIter = ceil(32/16) = 2
nIter = ceil(16/16) = 1
kIter = ceil(288/96) = 3
```

`IterateAll` 按 `Din → N → M` 顺序遍历：

```
Din=0:
  n=0:
    m=0: Compute()  → 处理 M[0:16], N[0:16], K[0:288]
    m=1: Compute()  → 处理 M[16:32], N[0:16], K[0:288]
Din=1:
  n=0:
    m=0: Compute()  → 处理 M[0:16], N[0:16], K[0:288]
    m=1: Compute()  → 处理 M[16:32], N[0:16], K[0:288]
```

每次 `Compute()` 内部完成**整个 K 轴的累加**，然后将 L0C 通过 Fixpipe 写回 GM。

### 14.4 第三层：Compute 内 K 轴累加（ComputeForKIter）

以 Core0 的 `Din=0, m=0, n=0` 这次 `Compute()` 为例：

```
Compute():
  ComputeStart()  → 分配 L0C

  ComputeForNoTilingHWk():
    for curInnerKdIdx in 0..2:          ← Dk 外层循环 (dk=3)
      ├─ CalcCurDoutIdx():
      │    dTmp = Din(0) + padFront(1) - curInnerKdIdx × dilationD(1)
      │    curInnerKdIdx=0: dTmp=1, 1%1==0, dout_idx=1 ✓
      │    curInnerKdIdx=1: dTmp=0, 0%1==0, dout_idx=0 ✓
      │    curInnerKdIdx=2: dTmp=-1 < 0 → 跳过（padding 区域）
      │
      └─ ComputeForKIter():             ← K 轴内循环
           for kIdx = 0..2 (kIter=3):
             ┌────────────────────────────────────────────────────────┐
             │ kIdx=0: K[0:96]                                       │
             │   cmatrixInitVal = 1 (kIdx==0 && isFirstDk) → L0C清零 │
             │   LoadA1: GM dedy[M[0:16], K[0:96]]   → L1A          │
             │   LoadB1: GM filter[K[0:96], N[0:16]]  → L1B          │
             │   LoadA2: L1A → L0A (Load3D, img2col)                 │
             │   LoadB2: L1B → L0B (转置+逆序)                       │
             │   Mmad: L0C = 0 + L0A × L0B                           │
             │                                                        │
             │ kIdx=1: K[96:192]                                     │
             │   cmatrixInitVal = 0 → 累加到 L0C                      │
             │   LoadA1: GM dedy[M[0:16], K[96:192]] → L1A           │
             │   LoadB1: GM filter[K[96:192], N[0:16]] → L1B         │
             │   Mmad: L0C += L0A × L0B                               │
             │                                                        │
             │ kIdx=2: K[192:288]                                    │
             │   cmatrixInitVal = 0 → 累加到 L0C                      │
             │   LoadA1: GM dedy[M[0:16], K[192:288]] → L1A          │
             │   LoadB1: GM filter[K[192:288], N[0:16]] → L1B        │
             │   Mmad: L0C += L0A × L0B                               │
             └────────────────────────────────────────────────────────┘

  ComputeEnd() → L0C 入队 Fixpipe → 写回 GM dx
```

### 14.5 第四层：L1 双缓冲（stepKa/stepKb）

假设 `stepKb=2, baseK=96`，则 L1B 一次从 GM 加载 `2×96=192` 个 K 元素：

```
kIdx=0: LoadB1 加载 K[0:192] 到 L1B（含 step0 和 step1）
         LoadB2 消费 K[0:96]   → MMAD
         PreLoadB1 预加载 K[192:288]
kIdx=1: LoadB2 消费 K[96:192]  → MMAD（L1B 中已有的第二批）
         LoadB1 加载 K[192:288] → L1B（覆盖已消费部分）
kIdx=2: LoadB2 消费 K[192:288] → MMAD
```

A 矩阵同理，由 `stepKa` 控制。

### 14.6 第五层：L0 PingPong 双缓冲

在 `ComputeForKIter` 的 k 循环内部，L0A/L0B 使用 Ping/Pong 两块交替：

```
kIdx=0: l0PingPongFlag=0
  LoadA2/B2 → L0A[Ping], L0B[Ping]
  Mmad → 使用 Ping 数据计算

kIdx=1: l0PingPongFlag=1
  LoadA2/B2 → L0A[Pong], L0B[Pong]    ← MTE1 搬运
  Mmad → 使用 Pong 数据计算            ← Cube 计算（与上一步 MTE1 重叠）
```

同步信号保证 `MTE1 完成 → Cube 才开始`（`MTE1_M`），`Cube 完成 → MTE1 才覆盖`（`M_MTE1`）。

### 14.7 K 维度累加正确性保证

| 层级 | 机制 | 说明 |
|------|------|------|
| **核间** | K 不切分 | 每个核独立遍历完整 K 轴，无需核间 reduce |
| **Dk 循环** | `cmatrixInitVal` | `kIdx==0 && isFirstDk` 时清零 L0C，后续 Dk 迭代累加 |
| **K 轴 kIter** | `cmatrixInitVal` | 仅首次（kIdx=0）清零，kIdx=1,2 累加到同一 L0C |
| **L0 PingPong** | 同步信号 | `MTE1_M` / `M_MTE1` 保证搬运和计算不冲突 |
| **L1 双缓冲** | stepKa/stepKb | 预加载与消费重叠，不影响累加语义 |

**核心原则：一个 `(baseM, baseN)` 输出块对应的 K 轴累加，始终在同一个核的同一个 L0C 寄存器上完成，从不清零中间结果（除首次），从而保证数学等价性。**

---

## 15. 具体实例：loadB1Condition = TPL_GM_TO_L1_NO_HK 场景

### 15.1 场景背景

当 `hk` 较大时，`cout × hk × wk` 的 K 轴数据量超出 L1 容量，需要将 `hk` 从 K 轴中拆出，作为外层循环逐行处理。这就是 `TPL_GM_TO_L1_NO_HK` 的设计动机。

**与默认路径的核心差异：**

| 对比项 | TPL_GM_TO_L1（默认） | TPL_GM_TO_L1_NO_HK |
|--------|----------------------|---------------------|
| 计算函数 | `ComputeForNoTilingHWk` | `ComputeForTilingHkWk` |
| singleShapeK | `cout × hk × wk` | `cout × wk` |
| hk 处理 | 在 K 轴内部 | 外层循环，每次只处理 1 行 hk |
| wk 处理 | 在 K 轴内部 | 仍在 K 轴内部（`wkIter=1`） |
| Load3D filterH | `hk` | `1` |
| isFirst 变量 | `isFirstDk` | `isFirstDHWk`（跨 dk/hk/wk 三层） |

### 15.2 实例参数

| 参数 | 值 |
|------|----|
| batch | 1 |
| group | 1 |
| cin | 16 |
| cout | 32 |
| di, hi, wi | 4, 16, 16 |
| dk, hk, wk | 3, 5, 3 |
| stride/dilation | 全1 |
| padD/padH/padW | 1, 2, 1 |
| dout, ho, wo | 4, 16, 16 |

**矩阵视角（NO_HK 模式）：**

- M = hi × wi = 16 × 16 = **256**
- N = cin = **16**
- K_full = cout × hk × wk = 32 × 5 × 3 = **480**（完整 K 轴，但不在一次矩阵乘中完成）
- **singleShapeK = cout × wk = 32 × 3 = 96**（每次 K 轴累加的实际大小）
- hk = 5 作为外层循环
- 外层循环：batch=1, group=1, Din=di=4

### 15.3 第一层：多核切分

假设 4 个 AIC 核，tiling 将 `(batch × group × Din × M × N)` 空间切为 4 个基本块：

| 核号 | Din 范围 | M 范围 | N 范围 | singleShapeM | singleShapeN | singleShapeK |
|------|----------|--------|--------|-------------|-------------|-------------|
| Core0 | 0~1 | 0~127 | 0~15 | 128 | 16 | 96 |
| Core1 | 0~1 | 128~255 | 0~15 | 128 | 16 | 96 |
| Core2 | 2~3 | 0~127 | 0~15 | 128 | 16 | 96 |
| Core3 | 2~3 | 128~255 | 0~15 | 128 | 16 | 96 |

**K 维度（singleShapeK=96）不做核间切分**，每个核独立遍历完整的 dk × hk × K 轴。

### 15.4 第二层：基本块内 L0 切块

以 **Core0** 为例，`singleShapeM=128, singleShapeN=16, singleShapeK=96`。

假设 tiling 参数：`baseM=64, baseN=16, baseK=96`

```
mIter = ceil(128/64) = 2
nIter = ceil(16/16) = 1
kIter = ceil(96/96) = 1     ← 注意：kIter 基于 singleShapeK=96，而非 K_full=480
```

`IterateAll` 按 `Din → N → M` 顺序遍历：

```
Din=0:
  n=0:
    m=0: Compute()  → 处理 M[0:64], N[0:16], 完整 dk×hk×K[0:96]
    m=1: Compute()  → 处理 M[64:128], N[0:16], 完整 dk×hk×K[0:96]
Din=1:
  n=0:
    m=0: Compute()  → ...
    m=1: Compute()  → ...
```

### 15.5 第三层：Compute 内 dk × hk 双层外循环 + K 轴累加

以 Core0 的 `Din=0, m=0, n=0` 这次 `Compute()` 为例，这是 NO_HK 场景的核心：

```
Compute():
  ComputeStart()  → 分配 L0C

  ComputeForTilingHkWk():          ← 注意：不是 ComputeForNoTilingHWk
    isFirstDHWk = true              ← 跨 dk/hk/wk 三层的全局"首次"标记

    ┌─ for curInnerKdIdx in 0..2 (dk=3):
    │    CalcCurDoutIdx():
    │      dTmp = Din(0) + padD(1) - curInnerKdIdx × 1
    │      kIdx=0: dTmp=1 → dout_idx=1 ✓
    │      kIdx=1: dTmp=0 → dout_idx=0 ✓
    │      kIdx=2: dTmp=-1 → 跳过
    │
    │    curHoIdx_ += khDilation - 1     ← 调整 ho 起始位置
    │
    │  ┌─ for curHkIdx in 0..4 (hk=5):
    │  │    ho = curHoIdx_ - curHkIdx × dilationH
    │  │    if ho < 0 or ho >= ho(16): 跳过该 hk 位置
    │  │
    │  │    wkIter = 1                   ← NO_HK 模式下 wk 不外层循环
    │  │
    │  │  ┌─ for curWkIdx in 0..0 (单次):
    │  │  │
    │  │  │  ComputeForKIter(isFirstDHWk):
    │  │  │    ┌──────────────────────────────────────────────────────────────┐
    │  │  │    │ kIdx=0 (唯一一次，kIter=1): K[0:96] = cout[0:32]×wk[0:3]   │
    │  │  │    │                                                              │
    │  │  │    │  cmatrixInitVal = (kIdx==0 && isFirstDHWk)                  │
    │  │  │    │    → 仅当 isFirstDHWk=true 时清零 L0C                       │
    │  │  │    │                                                              │
    │  │  │    │  LoadA1: GM dedy[M[0:64], K_hk_slice] → L1A               │
    │  │  │    │    K_hk_slice = cout[0:32] × wk[0:3]                        │
    │  │  │    │    dedy 的 ho 行偏移由 curHkIdx 决定（Load3D filterH=1）    │
    │  │  │    │                                                              │
    │  │  │    │  LoadB1: GM filter[curDk, curHk, cout[0:32], wk[0:3],      │
    │  │  │    │          N[0:16]] → L1B                                     │
    │  │  │    │    仅加载当前 (dk, hk) 对应的一行 filter 切片               │
    │  │  │    │                                                              │
    │  │  │    │  LoadA2: L1A → L0A (Load3D, filterH=1, filterW=wk=3)      │
    │  │  │    │  LoadB2: L1B → L0B (转置+逆序，仅 wk 方向逆序)             │
    │  │  │    │                                                              │
    │  │  │    │  Mmad: L0C = L0C × cmatrixInitVal + L0A × L0B              │
    │  │  │    └──────────────────────────────────────────────────────────────┘
    │  │  │
    │  │  │  isFirstDHWk = false          ← 第一次有效 (dk,hk) 之后全部累加
    │  │  └─
    │  │
    │  │  curHoIdx_ -= dilationH          ← 恢复 ho 位置
    │  └─
    └─

  ComputeEnd() → L0C 入队 Fixpipe → 写回 GM dx
```

### 15.6 完整累加序列（Din=0, m=0, n=0 的 L0C 变化）

下表展示 `isFirstDHWk` 如何控制清零/累加，以及每次 MMAD 对应的数据切片：

```
┌─────────────────┬────────┬─────────────────────────────────────────────────────────┐
│ (dk, hk) 组合   │ cmInit │ L0C 操作                                                │
├─────────────────┼────────┼─────────────────────────────────────────────────────────┤
│ dk=0, hk=0      │   1    │ L0C  = 0 + dedy[ho=f(Din,hk=0)] × filter[dk=0,hk=0,:] │
│ dk=0, hk=1      │   0    │ L0C += dedy[ho=f(Din,hk=1)] × filter[dk=0,hk=1,:]     │
│ dk=0, hk=2      │   0    │ L0C += dedy[ho=f(Din,hk=2)] × filter[dk=0,hk=2,:]     │
│ dk=0, hk=3      │   0    │ L0C += dedy[ho=f(Din,hk=3)] × filter[dk=0,hk=3,:]     │
│ dk=0, hk=4      │   0    │ L0C += dedy[ho=f(Din,hk=4)] × filter[dk=0,hk=4,:]     │
├─────────────────┼────────┼─────────────────────────────────────────────────────────┤
│ dk=1, hk=0      │   0    │ L0C += dedy[ho=f(Din,hk=0)] × filter[dk=1,hk=0,:]     │
│ dk=1, hk=1      │   0    │ L0C += dedy[ho=f(Din,hk=1)] × filter[dk=1,hk=1,:]     │
│ dk=1, hk=2      │   0    │ L0C += dedy[ho=f(Din,hk=2)] × filter[dk=1,hk=2,:]     │
│ dk=1, hk=3      │   0    │ L0C += dedy[ho=f(Din,hk=3)] × filter[dk=1,hk=3,:]     │
│ dk=1, hk=4      │   0    │ L0C += dedy[ho=f(Din,hk=4)] × filter[dk=1,hk=4,:]     │
├─────────────────┼────────┼─────────────────────────────────────────────────────────┤
│ dk=2, hk=0      │   0    │ L0C += dedy[ho=f(Din,hk=0)] × filter[dk=2,hk=0,:]     │
│ dk=2, hk=1      │   0    │ L0C += dedy[ho=f(Din,hk=1)] × filter[dk=2,hk=1,:]     │
│ dk=2, hk=2      │   0    │ L0C += dedy[ho=f(Din,hk=2)] × filter[dk=2,hk=2,:]     │
│ dk=2, hk=3      │   0    │ L0C += dedy[ho=f(Din,hk=3)] × filter[dk=2,hk=3,:]     │
│ dk=2, hk=4      │   0    │ L0C += dedy[ho=f(Din,hk=4)] × filter[dk=2,hk=4,:]     │
└─────────────────┴────────┴─────────────────────────────────────────────────────────┘

共 3(dk) × 5(hk) × 1(kIter) = 15 次 MMAD，全部累加到同一个 L0C
```

> 注：部分 (dk, hk) 组合可能因 padding 被跳过（`CalcCurDoutIdx` / `ho` 越界检查），跳过的组合不会调用 `ComputeForKIter`，也不影响 `isFirstDHWk` 的状态。

### 15.7 A 矩阵 Load3D 的 ho 行偏移

NO_HK 模式下，Load3D 的 `filterH=1`，每次只加载 dedy 的**一行** ho 数据。不同 hk 位置通过 `curHoIdx_` 偏移选择不同的 ho 行：

```
Load3D 参数（NO_HK 模式）:
  filterH = 1           ← 每次只取 1 行（而非 hk 行）
  filterW = wk = 3      ← wk 仍在 K 轴内，宽度方向完整取
  dilationH = 1         ← hk 外层循环已处理 dilation

A 矩阵 GM 地址偏移（简化）:
  dedy_addr = base_addr + n × (cout × dout × ho × wo)
                        + curHoIdx_ × (cout × wo)      ← 由 curHkIdx 决定
                        + mStartPt                      ← 由 curM (wi 方向) 决定
                        + kStartPt                      ← 由 kIdx (cout 方向) 决定
```

### 15.8 B 矩阵 GM 地址偏移

每次 `curHkIdx` 变化时，LoadB1 从 GM 加载不同 hk 切片的 filter 数据：

```
filter GM 地址偏移（NO_HK 模式）:
  filter_addr = base_addr + cout_idx × (cin × dk × hk × wk)
                          + cin_idx × (dk × hk × wk)
                          + curDkIdx × (hk × wk)
                          + curHkIdx × wk              ← 当前 hk 行偏移
                          + curWkIdx                   ← NO_HK 时为 0
```

**关键**：每次只加载 `cout × wk` 大小的 filter 切片（而非 `cout × hk × wk`），L1 数据量缩小 hk 倍。

### 15.9 K 维度累加正确性保证（NO_HK 场景）

| 层级 | 机制 | 说明 |
|------|------|------|
| **核间** | K 不切分 | 每个核独立遍历完整 dk × hk × K 轴 |
| **dk × hk 双层循环** | `isFirstDHWk` | 第一个有效 (dk,hk) 组合时 `cmatrixInitVal=1` 清零 L0C，之后全部设为 `false` 累加 |
| **K 轴 kIter** | `cmatrixInitVal` | 仅在 `kIdx==0 && isFirstDHWk` 时清零，其余累加 |
| **L0C 生命周期** | `ComputeStart` → `ComputeEnd` | L0C 在整个 Compute() 期间驻留，dk×hk×kIter 次 MMAD 后才写出 |

**与默认路径的等价性证明：**

```
默认路径（TPL_GM_TO_L1）：
  L0C = Σ_{dk} Σ_{hk} Σ_{k∈[0, cout×hk×wk)} dedy[...] × filter[...]
        └─ 一次 ComputeForKIter 完成全部 kIter = ceil(cout×hk×wk / baseK) 次 MMAD

NO_HK 路径（TPL_GM_TO_L1_NO_HK）：
  L0C = Σ_{dk} Σ_{hk} Σ_{k∈[0, cout×wk)} dedy[...] × filter[...]
        └─ hk 次 ComputeForKIter，每次 kIter = ceil(cout×wk / baseK) 次 MMAD
        └─ 总 MMAD 次数 = dk × hk × ceil(cout×wk / baseK)

两者数学等价：都是对 cout × hk × wk 个元素的完整累加。
NO_HK 只是将 hk 维度的累加从 K 轴内部移到了外层循环，
通过 isFirstDHWk 保证 L0C 仅在第一次 MMAD 时清零，其余全部正确累加。
```
