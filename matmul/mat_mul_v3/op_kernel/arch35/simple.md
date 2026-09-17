阅读代码：
1./mnt/workspace/ops/ops-nn/matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp
2./mnt/workspace/ops/ops-nn/matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2.cpp
3./mnt/workspace/ops/ops-nn/matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h

当前的分核逻辑比较复杂,当前有很多的小shape用例分核只需要按行分核就行，主要是能减少索引的计算，帮忙设计一个新的模板，直接用最简单的分核方式来处理这些小shape用例，帮忙出一个设计方案

---

# 设计方案：小 shape 按行分核（RowSplit）模板

## 1. 现状分析

现有 ASW（adaptive sliding window）模板的分核逻辑复杂点集中在三处：

**Host 侧**（`weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`）：
- 把 M×N 输出按 baseM/baseN（均 ≤128）切成基本块，以 aicNum 个块为一个滑窗（`AnalyseSlidingWinInfo`）；
- 尾窗口不足一个满窗时，要在 `CalcTailBasicBlock` 里用 while 循环搜索 mTailTile/nTailTile 二次切分粒度，还要校验 weight NZ 场景下尾块切分的 32B 对齐（`IsValidWeightNzTailSplit`）。

**Kernel 侧**（`weight_quant_batch_matmul_v2_asw_block.h`）：
- `UpdateBasicIndex` 每个 round 都要做多次除法/取模反推 (mIndex, nIndex)，并处理 WINDOW_LEN=4 分组、mainRow/mTailCoreNum 尾段、N 方向 zigzag 蛇形翻转（`rowIdx & 1`）；
- `UpdateBlockParams` 还要处理尾窗口内 mTailTile/nTailTile 的块内二次切分与越界置空。

对小 shape 用例（M、N 较小，基本块总数与核数同量级，往往一个 round 就执行完），滑窗、蛇形、尾窗重切这些机制全部用不上，但每次 Iterate 前的索引反推（2~3 次除法 + 多次取模）是纯开销。按行（M 轴）直接分核后，索引计算可降为一次乘法 + 一次比较。

## 2. 设计目标与适用范围

新模板 **RowSplit**：仅沿 M 轴分核，N 轴整载不切（nIndex 恒 0），每个核处理连续的若干个 M 方向基本块。

适用条件（IsCapable 门控，不满足则回退现有 ASW 模板）：
- 走 FIXPIPE_ANTIQUANT 路径（`WQBMMV2_SOC_SUPPORT_MMAD_S8S4`），与 ASW 同一 checker 已通过；
- batch 轴全为 1（batchA == batchB == batchC == 1），多 batch 场景回退 ASW；
- N 轴可单块整载：`nSize <= 256`（保证 L1/L0C 放得下，见 §5 约束推导）；
- 小 shape 判定：`mBlockCnt * nBlockCnt <= aicNum * 2`（总块数不超过两轮满窗，滑窗无收益）；或更简单地直接 `nSize <= baseN && mBlockCnt <= aicNum * MAX_ROUND`；

## 3. Host 侧设计

新增 `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_row_split_tiling.{h,cpp}`，类 `WeightQuantBatchMatmulV2TilingRowSplit : public WeightQuantBatchMatmulV2Tiling`，整体骨架复用 ASW tiling：

- `DoOpTiling()`：InstantiateTilingData → CalcBasicBlock → CalRowSplitInfo → CalL1Tiling → SetTilingData → SetBatchParams。
- `CalcBasicBlock()`：直接复用 ASW 的对齐原则（L1 NZ 内轴 32B、外轴 16 对齐）。区别：**baseN = CeilAlign(nSize)（N 轴整载），nBlockCnt 恒为 1**；baseM = min(mSize, 128) 后按对齐取整；baseK 逻辑不变。
- `CalRowSplitInfo()`（替代 AnalyseSlidingWinInfo + CalcTailBasicBlock，核心简化点）：
  ```
  mBlockCnt   = CeilDiv(mSize, baseM);
  mTail       = mSize - (mBlockCnt - 1) * baseM;
  usedCoreNum = min(mBlockCnt, aicNum);
  round       = CeilDiv(mBlockCnt, usedCoreNum);
  ```
  无滑窗、无尾窗二次切分、无 while 搜索。
- `CalL1Tiling()`：沿用 ASW 的 depthA1/depthB1、stepKa/stepKb、dbL0c 计算，但 bias/scale 按 `baseN = nSize` 预留 L1 空间；需在 IsCapable 中保证 depthB1 ≥ 2（见 §5）。
- L2 cache disable 判断复用 `SetDisableL2cache` 的思路（N 整载天然满足"baseN >= nSize"，B 矩阵关 L2 的条件更容易命中）。
- 新增 tiling 结构体 `WeightQuantBatchMatmulV2RowSplitTilingDataParams`（8 字节对齐）：
  ```cpp
  struct WeightQuantBatchMatmulV2RowSplitTilingDataParams {
      uint32_t hasBias;
      uint32_t mTail;          // M 轴尾块行数
      uint32_t shiftValue;
      L2CacheMode l2CacheDisable;
      uint32_t mBlockCnt;      // M 轴基本块数
      uint32_t round;          // 每核轮数
      uint32_t reserved[2];
      AscendC::tiling::TCubeTiling matmulTiling;
      WeightQuantBatchMatmulV2BatchParams params;  // batch 信息，一期仅用 batchC
  };
  ```
- `GetTilingKey()`：新增算法小类枚举 `WQBMMV2_SUB_ALGO_ROW_SPLIT = 10`（SUB_ALGORITHM 为 4 bit 位宽，当前用到 9，余量足够），`OptimizationAlgorithmSubCategory` 同步加 `ROW_SPLIT = 10`；在 `weight_quant_batch_matmul_v2_arch35_tiling_key.h` 的 `ASCENDC_TPL_ARGS_DECL` SUB_ALGORITHM 列表追加该值，并新增一条 `ASCENDC_TPL_ARGS_SEL`（AIC_ONLY、SOC_SUPPORT_MMAD_S8S4、FIXPIPE_ANTIQUANT、SUB_ALGO_ROW_SPLIT、TRANS_A/B 0/1、PER_TENSOR/PER_CHANNEL、tiling struct 为新结构体）。
- 注册：`REGISTER_TILING_TEMPLATE("WeightQuantBatchMatmulV2", WeightQuantBatchMatmulV2TilingRowSplit, ROW_SPLIT_PRIORITY)`。经核实 `DoTilingImpl(context, priorities)` 按 registerList 的列表顺序匹配（第一个 IsCapable 的模板胜出），优先级数值只需唯一，因此实现中取 `ROW_SPLIT_PRIORITY = 12`（不改 ASW_CMCT=10 / ASW=11 既有数值），registerList 调整为 `{ITERBATCH_PRIORITY, ASW_CMCT_PRIORITY, ROW_SPLIT_PRIORITY, ASW_PRIORITY}`，小 shape 命中 RowSplit，其余回退 ASW，行为完全兼容。

## 4. Kernel 侧设计

新增 `op_kernel/arch35/weight_quant_batch_matmul_v2_row_split.h`，模板类 `WeightQuantBatchMatmulV2RowSplitKernel`，模板参数、`mm_`（MatmulImpl + MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG）、Init/UpdateGlobalAddr 结构与 ASW kernel 保持一致，**不引入新的 block 类**，索引内联在 kernel 里：

```cpp
__aicore__ inline void Process()
{
    if ASCEND_IS_AIV { return; }
    // batch 轴全为 1，无 batch 偏移；按行分核：核号即起始块号
    for (uint64_t r = 0, mIndex = blockIdx; r < round && mIndex < mBlockCnt; ++r, mIndex += usedCoreNum) {
        uint64_t singleCoreM = (mIndex == mBlockCnt - 1) ? mTail : baseM;
        uint64_t mOffset = mIndex * baseM;
        // offset 计算（nOffset 恒 0，无除法/取模/zigzag/尾窗重切）：
        // offsetA = aTrans ? mOffset : mOffset * K;  offsetB = 0;  offsetC = mOffset * N;
        // offsetScale = 0; offsetBias = 0
        mm_.SetSingleShape(singleCoreM, N, K);
        SetMMParaAndCompute();   // SetQuantScalar/Vector、SetBias、SetTensorA/B、Iterate、GetTensorC
    }
}
```

每个 round 的索引开销：1 次乘法（mOffset = mIndex * baseM）+ 1 次比较（是否尾块），对比 ASW 的 2~3 次除法 + 4 次以上取模 + 分支翻转，scalar 开销显著下降。

`weight_quant_batch_matmul_v2.cpp` 中新增 `INVOKE_WEIGHT_QUANT_BMM_OP_ROW_SPLIT_IMPL` 宏和 `SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ROW_SPLIT` 的 if constexpr 分支。实现说明：由于 SEL 声明了 TRANS_A/TRANS_B × PER_TENSOR/PER_CHANNEL × HAS_BIAS 的全部组合，为避免"SEL 命中但 kernel 无对应分支"的运行时风险，实现时完整镜像了 ASW 的 16 组组合（而非设计时设想的一期只覆盖高频组合）。

## 5. 约束推导（IsCapable 校验依据）

N 轴整载后 B 矩阵单块变大，需重新核对 buffer 约束（ASW 中 baseN ≤ 128 的隐含前提不再成立）：

- **L1**：`depthB1 = leftL1 / 2 / (baseN * baseK * sizeof(wType)) ≥ 2`，以 wType=int8、baseK=128、L1=512K 为例，N ≤ 256 时 depthB1 ≥ 4，安全；depthA1 不受影响（baseM/baseK 不变）。
- **L0C**：`baseM * nSize * 4B ≤ l0cSize`（dbL0c=1 时），baseM=128、L0C=256K 时 N ≤ 512；开 db 时要求减半。取保守门限 N ≤ 256 可同时满足两项。
- **M 轴尾块**：mTail 非对齐时由 MatmulImpl 的 `SetSingleShape` 处理，与 ASW 现状一致，无需额外逻辑。
- **scale/bias**：per-channel 场景 offsetScale/offsetBias 恒 0，每个核都加载完整 N 的 scale/bias，无尾块裁剪问题。

## 6. 验证方案

- UT 覆盖：M ∈ {16, 64, 128, 200}、N ∈ {64, 128, 256}、K ∈ {64, 128, 1024}，batch ∈ {1, 4}，per-tensor/per-channel、有无 bias、transA/transB 组合，与 ASW 模板输出做精度比对（fp16/bf16 误差容限沿用现有用例标准）；
- 边界用例：mBlockCnt < aicNum（核数用不满）、mSize 恰为 baseM 整数倍（无尾块）、mBlockCnt 非 usedCoreNum 整数倍（round 尾轮空块跳过）；
- 性能：选取目标小 shape 用例，对比 ASW 与 RowSplit 的 kernel 耗时，验证索引简化收益。

## 7. 实现变更：kernel 使用自定义 MatmulImpl

应后续要求，RowSplit kernel 不使用高阶 API `matmul::MatmulImpl`，改为手写指令版 matmul：从 api 分支引入 `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_custom_mmad.h`（`WeightQuantBatchMatmulV2CustomMmad`，数据流 GM -> L1(Nd2Nz) -> L0(LoadData2D) -> Mmad -> L0C -> Fixpipe 随路反量化），其对外接口（Init/SetSubBlockIdx/SetSingleShape/SetQuantScalar/SetQuantVector/SetBias/SetFixShiftValue/SetTensorA/SetTensorB/Iterate/GetTensorC）与 MatmulImpl 一致，RowSplit kernel 仅替换 `mm_` 成员类型，调度与偏移逻辑不变。约束承接：CustomMmad 使用 `stepKa/stepKb` 的较小者统一 A/B 的 L1 K 向切分（本模板 CalStepKs 保证两者互为整数倍），L1 双 buffer 容量由 IsCapable 的 CheckBufferCapable（depthB1 >= 2）保证。