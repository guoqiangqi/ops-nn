# MatMulActKernel 执行流程总结

本文档总结 `MatMulActKernel`（arch35）的完整执行流程，覆盖从 kernel 入口到单 tile 计算的完整调用链。

## 1. 入口：`batch_mat_mul_v3.cpp:171-370`

`__aicore__ void batch_mat_mul_v3(...)` 根据 tiling key 模板参数（`BATCH_API_LEVEL`、`BMODEL`、`BATCH_FULL_LOAD`、`BATCH_L0C2OUT_MODEL`、`BATCH_ITER_MODEL`）在编译期分支选择具体 Kernel 实现。

当条件命中 `MAT_MUL_BASIC_LEVEL` / `MAT_MUL_BASIC` / `MAT_MUL_ON_THE_FLY` / `MAT_MUL_FOR_BATCH` 等（含 A 全载、B 全载变体），通过 `GET_TILING_DATA_WITH_STRUCT` 取出 tiling 后调用：

```cpp
MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor>(
    aGM, bGM, biasGM, cGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
```

## 2. 薄包装：`MatMulActKernel`（`mat_mul_pingpong_basic_cmct.h:27-71`）

这是一个 `__aicore__ inline` 模板函数，负责**类型与策略装配**，本身不写循环：

1. 定义矩阵类型与布局：`AType/BType/OutType/BiasType`、`LayoutA/LayoutB/LayoutC`。
2. `L1TileShape` / `L0TileShape` 均设为 `Shape<_0,_0,_0>`（交由 scheduler 根据 tiling 推导）。
3. 选择调度器：`BlockScheduler = BuiltInAswtScheduler<FULL_LOAD_MODE>`。
4. 选择 dispatch policy：`DispatchPolicy = MatmulMultiBlockWithOutQue<Shape<_0,_0,_0,_0>, FULL_LOAD_MODE, FUSED_OP_TYPE>`。
5. 构建 Block：`BlockMmad = Block::BlockMmadBuilder<...>`（产出 `BlockMmadOp` 实际计算单元）。
6. Epilogue：`BlockEpilogueEmpty`（无尾融合）。
7. `ProblemShape = MatmulShape`（m, n, k, batch）。
8. 装配 `MatmulKernel = Kernel::KernelMatmulWithoutQue<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>`。
9. 组装 `Params`：
   ```cpp
   Params params = {{tilingData.m, tilingData.n, tilingData.k, batch},  // shape
                    {aGM, bGM, cGM, biasGM, nullptr, nullptr, x3GM},     // gm addr
                    {},                                                  // epilogue args
                    {&tilingData}};
   ```
10. 实例化 `MatmulKernel mm; mm(params);` 触发执行。

## 3. 核心执行：`KernelMatmulWithoutQue::operator()`（`kernel_matmul_without_que.h:201-299`）

特化条件：`BlockEpilogue == BlockEpilogueEmpty`。

### 初始化阶段
- `if ASCEND_IS_AIV { return; }`：纯 AIC kernel，向量核直接返回。
- 构造 `BlockMmadOp blockMmadOp`；取 `curBlockIdx`、`blockNum`。
- `Init(params)`：把 `problemShape_` 转为 `{m,n,k,b}`；为 `aGlobal_/bGlobal_/cGlobal_/biasGlobal_` 调 `SetGlobalBuffer` 绑定 GM 地址（bias 非空则置 `isBias_=true`）。
- 构造 `BlockSchedulerOp bs(problemShape, curBlockIdx, blockNum, schParams, isFp32, isNdFormat)`。
- 按 `bs.GetAL2CacheDisable()` / `GetBL2CacheDisable()` 给 A/B 设置 L2 Cache hint。
- 取 `tileNum`、`tileL1`、`tileL0`、`realBlockNum`；`curBlockIdx >= realBlockNum` 则直接返回。
- `SetMMLayoutTransform(true)` 开启 matmul layout 转换；按需 `SetHF32Mode`。
- `blockMmadOp.Init<FULL_LOAD_MODE>(problemShape_, tileL1, tileL0, isBias_, bs.GetL1BuferNum_(), bs.GetL0cDB(), bs.GetNonContinuousParams(), bs.isSplitSingleK_, bs.GetShiftValue())`：记录 m/n/k、L1/L0 tile 尺寸、bias、buffer 数、pingpong 计数器等。
- 若 dispatch policy 启用 quant，`CacheQuantScalar(...)`。

### 预加载阶段（按全载模式）
- `B_FULL_LOAD_MODE`：`CopyInB1`（整 B 进 L1）+ `CopyInC1`（bias 进 L1）。
- `A_FULL_LOAD_MODE`：`CopyInA1`（整 A 进 L1）。
- 普通模式：无预加载。

### 主 Tile 循环（block 级并行 + 内部 m/n/k 迭代）
```cpp
for (tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum)   // 多 block 跨步
  for (mOffset = 0; mOffset < curML1; mOffset += baseM)               // mIter
    for (nOffset = 0; nOffset < curNL1; nOffset += baseN)             // nIter
      for (kOffset = 0; kOffset < bs.k_; kOffset += bs.blkK_)         // kIter
```

每个内层 tile：
1. `bs.GetBlockShape(...)` 计算当前 block 的真实形状（处理 tail）。
2. `bs.GetBlockCoord(tileIdx)` 计算 block 坐标；NZ 走 `GetSingleBlockCoord`，SplitSingleK 走 `GetSplitKBlockCoord`。
3. `GetOffsetWithoutLayout<...>(...)` 算出 `(offsetA, offsetB, offsetC, offsetBias)`。
4. `offsetC += mOffset * n + nOffset` 修正 C 偏移。
5. 若 `blockShape` 任一维 <= 0，提前 `UnsetHf32` 并返回。
6. 调用：
   ```cpp
   blockMmadOp.operator()<..., formatB>(cGlobal[offsetC], aGlobal[offsetA], bGlobal[offsetB],
       biasGlobal[offsetBias], blockShape, mOffset, nOffset,
       isFirstTile=(tileIdx==curBlockIdx), false, bs.blkK_,
       isFirstSplitK, isEndSplitK);
   ```

### 收尾
- `SetMMLayoutTransform(false)`，`UnsetHf32(isHf32)`。

## 4. BlockMmad 类型装配：BlockMmadBuilder -> BlockMmadOp

`MatMulActKernel` 中通过 `Block::BlockMmadBuilder<...>` 间接实例化 `block_mmad_pingpong_without_que.h` 中的 `BlockMmad`。链路如下（`block_mmad_builder.h`）：

1. `BlockMmadBuilder` 接收 `AType/LayoutA/BType/LayoutB/.../BlockMatmulPolicy` 等模板参数。
2. 从 `LayoutA/LayoutB` 推导 `transA/transB`、`formatA/formatB/formatC/formatBias`（`TagToTrans`/`TagToFormat`）。
3. 将用户类型转为 `AscendC::MatmulType` 形式：`AMatmulType/BMatmulType/CMatmulType/BiasMatmulType`（带 `TPosition`）。
4. **产出实际计算单元类型**：
   ```cpp
   using BlockMmadOp = Block::BlockMmad<BlockMatmulPolicy, L1TileShape, L0TileShape,
                                        AMatmulType, BMatmulType, CMatmulType, BiasMatmulType, TileCopyParam>;
   ```
5. 在 `batch_mat_mul_v3` 场景下 `BlockMatmulPolicy = MatmulMultiBlockWithOutQue<...>`，因此 `BlockMmad` 主模板命中 `block_mmad_pingpong_without_que.h` 中的 `enable_if` 偏特化（匹配 `is_base_of_v<MatmulMultiBlockWithOutQue<>, DispatchPolicy_>` 及其所有 `FULL_LOAD_MODE`/`FUSED_OP_TYPE` 组合）。

因此 `KernelMatmulWithoutQue` 中 `BlockMmadOp blockMmadOp;` 实际构造的就是 `block_mmad_pingpong_without_que.h` 里特化的 `BlockMmad` 类。

## 5. BlockMmad 类结构（`block_mmad_pingpong_without_que.h:90-177`）

### 成员变量（运行时状态）
| 类别 | 成员 | 用途 |
|------|------|------|
| 问题规模 | `m_/n_/k_/blkK_` | 矩阵 M/N/K 及当前 tile 的 K |
| L1 tile | `mL1_/nL1_/kL1_` | L1 层 tile 的 M/N/K |
| L0 tile | `baseM_/baseN_/baseK_` | L0 层 tile 的 M/N/K |
| buffer | `l1BufNum_`/`aL1OneBuffer_`/`bL1OneBuffer_` | L1 buffer 数与单 buffer 大小 |
| pingpong 计数器 | `l0PingPong_`/`abL1LoopCnt_`/`l0cPingPong_` | L0/L1/L0C 双缓冲翻转 |
| 标志 | `isBias_`/`isSplitSingleK_`/`enableL0cPingPong_`/`fullLoadMode_` | bias/分K/双缓冲/全载模式 |
| 非连续 | `sliceM_`/`srcNdStride_`/`innerBatch_` | 切M/ND stride/inner batch 场景 |

### 硬件 LocalTensor（`block_mmad_pingpong_without_que.h:1106-1110`）
```cpp
LocalTensor<A_T>      l0aLocal_{TPosition::A2,  ...};  // L0A
LocalTensor<B_T>      l0bLocal_{TPosition::B2,  ...};  // L0B
LocalTensor<L0cType>  c1Local_ {TPosition::CO1, ...};  // L0C
LocalTensor<L0cType>  biasBt_  {TPosition::C2,  ...};  // C2 (bias 中转)
LocalTensor<A_T>      l1Local_ {TPosition::A1,  ...};  // L1 (A/B/bias 共用)
```

### 构造/析构函数（`:149-177`）
构造时（仅 AIC/耦合架构）预置 `HardEvent` flag：
- `MTE1_MTE2`：ZERO/FIRST/SECOND/THIRD（4 个 L1 buffer 槽位就绪）。
- `FIX_M`：ZERO/FIRST（L0C pingpong 两个槽位就绪）。
- `M_MTE1`：SIXTH/SEVENTH（L0 pingpong 两个槽位就绪）。

析构时 `WaitFlag` 回收上述 flag，保证流水排空。

## 6. BlockMmad::Init：配置 tile 与 buffer（`:180-226`）

由 `KernelMatmulWithoutQue::operator()` 调用，记录运行时参数：
```cpp
template <uint64_t FULL_LOAD_MODE_ = B_FULL_LOAD_MODE>
void Init(shape, tileL1, tileL0, isBias, l1BufNum, l0cDB, nonContinuousParam, isSplitSingleK, shiftValue)
```
- 从 `shape` 取 `m_/n_/k_`；从 `tileL1` 取 `mL1_/nL1_/kL1_`；从 `tileL0` 取 `baseM_/baseN_/baseK_`。
- `kAlign_ = Align(blkK_, BLOCK_CUBE)`；`kL1Iter_ = CeilDiv(blkK_, kL1_)`（K 在 L1 维的迭代次数）。
- 按 `FULL_LOAD_MODE_` 计算单 buffer 大小：
  - A 全载：`aL1OneBuffer_ = mL1_ * kAlign_`（整 K 一次拷完）。
  - 其它：`aL1OneBuffer_ = mL1_ * kL1_`（分块拷）。
  - B 全载：`bL1OneBuffer_ = nL1_ * kAlign_`；其它：`nL1_ * kL1_`。
- 记录 `isBias_/l1BufNum_/enableL0cPingPong_/fullLoadMode_`、非连续参数 `sliceM_/srcNdStride_/innerBatch_`。
- 初始化 pingpong 计数器为 0。

## 7. 数据搬运原语（GM <-> L1 <-> L0 <-> L0C -> GM/UB）

### 7.1 GM -> L1（`CopyInA1`/`CopyInB1`/`CopyInC1`）
- **`CopyInA1`（`:233-273`）**：`DataCopy` + `Nd2NzParams`，按 `sliceM_`/`innerBatch_`/普通三种模式设置 ndNum/nValue/dValue/srcDValue，将 GM 的 ND 矩阵转为 L1 的 NZ 布局。
- **`CopyInB1`（`:276-316`）**：ND 走 `DataCopy`+`Nd2NzParams`（按 transB 决定 nDim/dDim）；NZ 走 `DataCopyPad`+`DataCopyExtParams`（按 C0 分 blockCount 拷贝）。
- **`CopyInC1`（`:343-350`）**：bias 走 `DataCopyPad`，单行 `curNL1 * sizeof(Bias_T)`。
- 预加载重载（`:319-341`）：A 全载的 `CopyInA1(gm, m, k)` 内部调 `CopyInA1(gm, l1Local_, ...)`；B 全载的 `CopyInB1` 内部指向 `l1Local_[aL1OneBuffer_ * l1BufNum_]`。

### 7.2 L1 -> L0（`CopyInA2`/`CopyInB2`/`CopyInC2`）
- **`CopyInA2`（`:369-405`）**：`LoadData2D`，按 transA 选择 `(M,K)` 或 `(K,M)` 参数；half/bf16 与 fp32 的 `kStep`/`dstStride` 不同（fp32 需 `* TWO_ALIGN`）。
- **`CopyInB2`（`:407-449`）**：transB 走 `LoadData2D`（与 A2 类似）；非 transB 走 `LoadData2D` 的转置模式（`ifTranspose=true`）。
- **`CopyInC2`（`:352-367`）**：bias 从 L1 搬到 C2（`biasBt_`），`DataCopy`，按 `BIAS_C0` 对齐。

### 7.3 L0C -> GM/UB（`CopyOut`/`DoubleCopyOut`）
- **`CopyOut(GM)`（`:518-526`）**：定点场景走 `CopyOutForFixedPoint`（`Fixpipe` + quantPre=DEQF16/REQ8）；其它走 `CopyOutForOther`（`DataCopy` CO12Dst，按 dtype 设 quantPre=F322BF16/F322F16/NoQuant，`nz2ndEn=true`）。
- **`CopyOut(UB)`（`:529-553`）**：`Fixpipe` + `CFG_ROW_MAJOR_UB`，可选 `DUAL_DST_SPLIT_M`（splitM）。
- **`DoubleCopyOut(GM)`（`:556-561`）**：取 `c1Local_[l0cOffset]` 后调 `CopyOut(GM)`。
- **`DoubleCopyOut(UB)`（`:632-641`）**：float 走 `DoubleCopyOutDualSplitM`（单指令 splitM）；非 float 走 `DoubleCopyOutTwoFixpipe`（两条 Fixpipe 分别给 aiv0/aiv1）。

## 8. 单 Tile 分派：`BlockMmad::operator()`（`:644-658`）

```cpp
template <typename T, CubeFormat LayoutB = CubeFormat::ND>
void operator()(T cTensor, aGlobal, bGlobal, biasGlobal, tileShape,
                mOffset, nOffset, isFirstTile, isAllLoc2Ub, blkK, isFirstSplitK, isEndSplitK)
```
按 `fullLoadMode_` / `isAllLoc2Ub` 三分派：
```cpp
if (fullLoadMode_ == A_FULL_LOAD_MODE)     return DoAFullLoad(...);      // A 全载
else if (isAllLoc2Ub)                       return DoAllLoc2UbAswt(...);  // L0C->UB
else                                        return DoBFullLoadOrAswt(...);// B 全载 / 普通 ASWT
```

## 9. 三条 Do* 路径详细流程

三条路径结构高度相似，均为**双层 K 循环 + pingpong 流水**，区别在于全载对象和 CopyOut 方式。

### 9.1 `DoBFullLoadOrAswt`（`:789-945`，通用/B全载）

**首轮减半优化**（`:827-840`）：若 `isFirstTile` 且 `kL1_/baseK_ >= 2`，首轮 K 分两半拷贝，提前启动 MMAD 掩盖延迟。

**外层 `kL1Iter` 循环（K 在 L1 维切块）**：
```
WaitFlag<MTE1_MTE2>(l1BufId)                    // 等 L1 buffer 空闲
CopyInA1(aGlobal[offsetA], l1Local_[offsetAl1]) // GM -> L1A (Nd2Nz)
if (普通模式 && isBias && iter0==0)
    CopyInC1(biasGlobal, biasL1Local)            // GM -> L1 bias
if (普通模式)
    CopyInB1(bGlobal[offsetB], bl1Local)         // GM -> L1B (Nd2Nz/DataCopyPad)
SetFlag<MTE2_MTE1>(l1BufId) / WaitFlag<MTE2_MTE1>(l1BufId)  // 等 MTE2->MTE1 完成
```
L1 buffer 偏移按 2buffer/4buffer 不同：2buffer 走 `HALF_L1_SIZE * l1BufId`，4buffer 走 `aL1OneBuffer_ * l1BufId`。

**内层 `kL0Iter` 循环（K 在 L0 维切块）**：
```
WaitFlag<M_MTE1>(mte1Flag)                      // 等 L0 buffer 空闲
CopyInA2(l0aLocal_[l0Offset], l1Local_[offsetAl1])  // L1A -> L0A (LoadData2D)
CopyInC2(biasL1Local, biasBt_[...])                 // L1 bias -> C2
CopyInB2(l0bLocal_[l0Offset], bl1Local[offsetBl1])  // L1B -> L0B (LoadData2D)
SetFlag<MTE1_M>(mte1Flag) / WaitFlag<MTE1_M>(mte1Flag)
mmadParams.k = curK0
mmadParams.unitFlag = enableL0cPingPong_ ? 0 :
    (最后一轮 ? FINAL_ACCUMULATION(3) : NON_FINAL_ACCUMULATION(2))
Mmad(c1Local_[l0cOffset], l0a, l0b, biasBt, mmadParams)  // L0A·L0B -> L0C
SetFlag<M_MTE1>(mte1Flag)
l0PingPong_++
```
循环结束后：
```
SetFlag<M_FIX>(l0cPingPong_&0x1) / WaitFlag<M_FIX>(...)  // 等 MMAD 完成
CopyOut(cTensor, c1Local, m, n)                           // L0C -> GM
SetFlag<FIX_M>(l0cPingPong_&0x1) / l0cPingPong_++
```

### 9.2 `DoAllLoc2UbAswt`（`:661-786`，L0C->UB）

结构与 `DoBFullLoadOrAswt` 几乎一致，区别：
- `mmadParams.unitFlag = 0`（无 unitFlag，因结果搬 UB 而非 GM）。
- 结束后走 `DoubleCopyOut(cTensor, ...)` 而非 `CopyOut`，支持 splitM 双路 Fixpipe 到 UB。
- 不走首轮减半优化。

### 9.3 `DoAFullLoad`（`:948-1060`，A 全载）

A 已在预加载阶段全载入 `l1Local_`，循环内只搬 B/bias：
```
WaitFlag<MTE1_MTE2>(l1BufId)
CopyInB1(bGlobal[offsetB], l1Local_[offsetBl1])     // GM -> L1B
if (isBias && iter0==0) CopyInC1(biasGlobal, ...)    // GM -> L1 bias
aL1Local = l1Local_                                  // A 已在 L1
SetFlag<MTE2_MTE1> / WaitFlag<MTE2_MTE1>
// 内层 kL0Iter: CopyInB2 + CopyInC2 + CopyInA2(从已全载的 aL1Local) + Mmad
DoubleCopyOut(cTensor, l0cOffset, m, n)              // L0C -> GM/UB
```

### 9.4 Mmad 辅助函数（`:1072-1086`）
```cpp
void Mmad(mmadParams, l0cOffset, l0abOffset, biasOffset, needBias) {
    mmadParams.cmatrixSource = needBias;
    if (needBias)
        AscendC::Mmad(c1Local_[l0cOffset], l0a, l0b, biasBt_[biasOffset], mmadParams);  // 带 bias
    else
        AscendC::Mmad(c1Local_[l0cOffset], l0a, l0b, mmadParams);                      // 不带 bias
}
```

### 9.5 NeedBias 辅助函数（`:1063-1070`）
仅在首个 K 块（`iter0==0 && iter1==0`）加 bias；SplitSingleK 场景仅在 `isFirstSplitK_` 时加。

## 10. 完整调用链（含 block_mmad_pingpong_without_que.h 细节）

```
batch_mat_mul_v3 (kernel 入口, 按 tiling key 分派)
  └─ MatMulActKernel (类型/策略装配)
     └─ KernelMatmulWithoutQue::operator()
        ├─ Init: 绑定 GM GlobalTensor
        ├─ BlockSchedulerOp: 推导 tileNum/tileL1/tileL0, L2 hint, hf32
        ├─ BlockMmadOp.Init  ←── block_mmad_pingpong_without_que.h: Init()
        │    记录 m/n/k, L1/L0 tile, buffer 数, pingpong 计数器, fullLoadMode
        ├─ (可选) 全载预拷贝
        │    B_FULL_LOAD: CopyInB1(整B) + CopyInC1(bias)
        │    A_FULL_LOAD: CopyInA1(整A)
        ├─ for tileIdx -> for mOffset -> for nOffset -> for kOffset
        │    └─ blockMmadOp.operator()  ←── :644
        │        ├─ DoAFullLoad      ←── :948  (A已全载, 循环搬B/bias)
        │        ├─ DoAllLoc2UbAswt  ←── :661  (L0C->UB, DoubleCopyOut)
        │        └─ DoBFullLoadOrAswt ←── :789  (通用/B全载, CopyOut)
        │             │  外层 kL1Iter:
        │             │    Wait<MTE1_MTE2> -> CopyInA1/B1/C1(GM->L1) -> Set/Wait<MTE2_MTE1>
        │             │  内层 kL0Iter:
        │             │    Wait<M_MTE1> -> CopyInA2/B2/C2(L1->L0/C2) -> Set/Wait<MTE1_M>
        │             │    -> Mmad(L0A·L0B->L0C) -> Set<M_MTE1>
        │             │  收尾: Set/Wait<M_FIX> -> CopyOut/DoubleCopyOut(L0C->GM/UB) -> Set<FIX_M>
        │             └ Mmad() ←── :1072  NeedBias() ←── :1063
        └─ SetMMLayoutTransform(false) / UnsetHf32
```

## 11. 关键特性总结

- **无队列（WithoutQue）**：不使用 AscendC 队列机制，直接管理 L1/L0/L0C 缓冲。
- **AIC-only**：仅在 AI Core（cube）执行，向量核直接返回。
- **多 block 并行**：通过 `curBlockIdx` 跨步 `tileNum` 实现多核任务划分。
- **L1/L0/L0C 三级 pingpong**：
  - L1：2buffer（`HALF_L1_SIZE` 翻转）或 4buffer（`aL1OneBuffer_` 翻转）。
  - L0：`HALF_L0_SIZE` 翻转，flag 用 `SIXTH_FLAG/SEVENTH_FLAG`。
  - L0C：`HALF_L0C_SIZE` 翻转，flag 用 `ZERO_FLAG/FIRST_FLAG`。
- **HardEvent 流水同步**：`MTE2`(GM->L1) -> `MTE1`(L1->L0) -> `M`(MMAD) -> `FIX`(L0C->GM/UB) 四级流水。
- **全载模式**：A 全载 / B 全载 / 无全载，编译期模板参数选择，影响预加载与循环内搬运对象。
- **首轮减半**（`DoBFullLoadOrAswt`）：首 tile 将首轮 K 减半，提前启动 MMAD 掩盖 L1 搬运延迟。
- **unitFlag 语义**：`3`=最终累加（最后一次 K），`2`=非最终累加（中间 K），`0`=pingpong 模式。
- **tiling 数据驱动**：tile 划分、偏移计算、buffer 数均由 host 侧 tiling 决定。
- **Scheduler = BuiltInAswtScheduler**：负责任务分配、tile 形状推导、L2 cache hint、hf32 配置等。
