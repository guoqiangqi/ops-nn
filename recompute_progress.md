# rms_norm_dynamic_mx_quant recompute 模板实现进度

## 状态：全部完成（2026-04-01）

---

## 已创建/修改的文件

### 1. op_host/arch35/rms_norm_dynamic_mx_quant_tiling_arch35.h（修改）
- 新增 `TEMPLATE_RECOMPUTE_PRIORITY = 200`
- 新增 `TILINGKEY_RECOMPUTE = 20000`
- 新增 `RmsNormDynamicMxQuantRecomputeTilingData`（tiling data 结构体）
  - 包含：usedCoreNum, mTailCores, numM, numN, baseM, baseN, mPerCore, mLastCore,
    nUbLoops, binAddQuotient, powerSplit, mainFoldCount, foldTail,
    mxBlockSize, nMxblockAligned, nMxblockNumAlignedTwo, nMxblockNum,
    needPadN, needPadScale, scaleAlg, roundMode, hasInputBeta, hasOutputRstd,
    epsilon, avgFactor
- 新增 `REGISTER_TILING_DATA_CLASS(RmsNormDynamicMxQuant_20000, RmsNormDynamicMxQuantRecomputeTilingData)`
- 新增 `RmsNormDynamicMxQuantRecomputeTiling` 类声明（含 GetPowerSplit/GetCacheId 私有方法）

### 2. op_host/arch35/rms_norm_dynamic_mx_quant_recompute_tiling.cpp（新建）
- `IsCapable()`：numN_ >= baseN_（64）才使用 recompute 模板
- `DoOpTiling()`：
  - UB 布局估算（含 gamma/beta 常驻、rstd buf、cache buf、x buf、norm out buf、scale buf、y buf）
  - 扩大 baseN（保持 2 次幂）直到 UB 放不下
  - 分核：mPerCore / mLastCore / mTailCores
  - 二分参数：binAddQuotient、powerSplit、mainFoldCount、foldTail
  - 填充全部 tiling data 字段
- `GetTilingKey()`：返回 20000
- `PostTiling()`：SetBlockDim + SaveToBuffer + workspace
- `REGISTER_OPS_TILING_TEMPLATE(..., 200)`

### 3. op_kernel/arch35/rms_norm_dynamic_mx_quant_recompute.h（新建）
- 模板类 `RmsNormDynamicMxQuantRecompute<T_X, T_GAMMA, T_Y>`
- `Init()`：GM 初始化、UB buffer 分配（gamma/beta 常驻、双 buffer x/xFold、fp32 tmp、binary add buf、cache buf、rstd buf、norm out buf、scale buf、y out buf）
- `Process()`：
  - 搬入 gamma/beta
  - 按 baseM 分批：第一遍逐行 ComputeOneLineXSquareSum → CalculateRstd → 第三四步逐行 ComputeNormAndQuantOneRow
- `ComputeOneLineXSquareSum()`：ub 间树形二分合并（FoldBlockVF + CalculateSquareReduceSum + UpdateCache）
- `FoldBlockVF()`：两块 x^2 相加
- `UpdateCache()`：树形 cache slot 合并
- `CalculateSquareReduceSum()`：块内二分归约（<VL / <2VL / Common×1 / Common×2）
- `CalculateRstd()`：调用 common.h 的 ComputeRstd（牛顿迭代精化 rsqrt）
- `ComputeNorm<needPad, hasInputBeta>()`：x * rstd * gamma [+ beta]，needPad 时超出 numN_ 的位置 ZEROING
- `ComputeMxQuantAndOutput()`：fp4/fp8 路径分发
- `ComputeFp4Mxquant()`：ComputeMaxExpOCP → ComputeScaleOCP → PadScaleData → ComputeDataMxfp4General → DeletePadData
- `ComputeFp8Mxquant()`：ComputeMaxExpOCP/cuBLAS → ComputeScaleOCP/cuBLAS → PadScaleData → ComputeData → DeletePadData
- `CopyOutScaleAndY()`：y / mxScale 写回 GM

### 4. op_kernel/rms_norm_dynamic_mx_quant_apt.cpp（修改）
- include `arch35/rms_norm_dynamic_mx_quant_recompute.h`
- 新增 `#define TILING_KEY_RECOMPUTE 20000`
- 新增 `TILING_KEY_IS(TILING_KEY_RECOMPUTE)` 分支，实例化并调用 `RmsNormDynamicMxQuantRecompute`

### 5. op_host/CMakeLists.txt
- 已验证 `TILING_DIR "arch35"` 会自动扫描目录，recompute_tiling.cpp 无需额外注册

---

## 关键设计决策

| 点 | 说明 |
|---|---|
| baseN 起始值 | 64（保证 2 次幂，与 rms_norm_quant_v2 recompute 一致） |
| baseM | 128（确保 rstd buf 32B 对齐，一个 vf 覆盖） |
| IsCapable 条件 | numN_ >= 64（至少可折叠一次） |
| UB 布局 | gamma/beta 全程常驻；x 双 buffer（二分和 norm 两个阶段复用同一队列）；norm 中间结果单 buf（单行处理不需要 double buffer） |
| MX quant 输出 | 完全复用 common.h 中的 ComputeMaxExpOCP/cuBLAS, ComputeScaleOCP/cuBLAS, ComputeData, ComputeDataMxfp4General, PadScaleData, DeletePadData |
| needPad 处理 | norm 阶段：ZEROING mask；quant 阶段：yOutTmpBuffer_ 临时暂存后 DeletePadData 裁剪 |
| rstd 输出 | 可选（hasOutputRstd），使用独立 double buffer queue |
| overflow 保护 | arch3510 下量化前 SetCtrlSpr=0，量化后恢复 oriOverflowMode_ |
