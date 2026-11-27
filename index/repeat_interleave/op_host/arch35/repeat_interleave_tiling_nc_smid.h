/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file repeat_interleave_tiling_nc_smid.h
 * \brief RepeatInterleave 非连续输入(NDDMA 直读) tiling, 4 维及以内视图, repeat 轴可为任意维。
 *
 * 形状抽象: 以 repeat 轴把 view 切成 (outer, K, inner) 三段;
 *           outer 维坐标参与基址计算, K 是 repeat 轴长度, inner 是轴右侧所有维;
 *           addr(o..., k, i...) = Σ o_d * outerDimStride[d] + k * axisStride + Σ i_d * tailDimStride[d]。
 * 搬运模型: 每一行(o..., k)由"行基址 + 行内 NDDMA"读取; 行内按"想把每行切成几块"反推目标列块,
 *           再选不超过目标列块的后缀块作为对齐粒度 alignUnitSize;
 *           单次填充不跨 alignUnitSize 块 -> NDDMA 描述符层数 dmaLevel 为 1~3。
 * 分核模型: 总行数 = outerCount * K, 行 * 行内 tile 二维切分, 每核处理一段连续行 + 一个行内 tile。
 *           行内 tile 的边界保证是 alignUnitSize 的整数倍, 因此填充起点恒在块边界上。
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t NC_DIM_NUM = 4;
constexpr int64_t NC_TAIL_DIM_NUM = 3;
constexpr int64_t NC_OUTER_DIM_NUM = 3;
constexpr int64_t NC_TILING_KEY = 103;            // tensor repeats GM 档(apt 相位前缀和)
constexpr int64_t NC_TILING_KEY_CUMSUMINUB = 104; // tensor repeats UB 档(小 repeats 主核内扫描)

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataNc)
TILING_DATA_FIELD_DEF(int64_t, rowCount);                             // 总行数 = outerCount * axisLen
TILING_DATA_FIELD_DEF(int64_t, rowElemCount);                         // 每行(inner)元素数
TILING_DATA_FIELD_DEF(int64_t, axisLen);                              // repeat 轴长度 K
TILING_DATA_FIELD_DEF(int64_t, axisStride);                           // repeat 轴步长
TILING_DATA_FIELD_DEF(int64_t, outerCount);                           // outer 元素个数
TILING_DATA_FIELD_DEF(int64_t, outerDimNum);                          // outer 中 size>1 的维数(0~3)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_OUTER_DIM_NUM, outerDimSize);   // outer 维长度(外 -> 内)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_OUTER_DIM_NUM, outerDimStride); // outer 维步长(外 -> 内)
TILING_DATA_FIELD_DEF(int64_t, totalOutAxis);                         // 输出 repeat 轴长度(sum repeats)
TILING_DATA_FIELD_DEF(int64_t, tailDimNum);                           // inner 中 size>1 的维数(0~3)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_TAIL_DIM_NUM, tailDimSize);     // inner 维长度(外 -> 内)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_TAIL_DIM_NUM, tailDimStride);   // inner 维步长(外 -> 内)
TILING_DATA_FIELD_DEF(int64_t, dmaLevel);                             // 单次填充使用的 NDDMA 层数(1~3)
TILING_DATA_FIELD_DEF(int64_t, alignUnitSize);     // 对齐粒度(最内若干 inner 维长度的乘积)
TILING_DATA_FIELD_DEF(int64_t, copyBlockSize);     // 单次填充元素数
TILING_DATA_FIELD_DEF(int64_t, xInCapacity);       // xIn 单缓冲元素数
TILING_DATA_FIELD_DEF(int64_t, xOutCapacity);      // xOut 单缓冲元素数
TILING_DATA_FIELD_DEF(int64_t, repeatCapacity);    // repeats 缓冲元素数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);       // 使用核数
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);       // 每核负责的行数
TILING_DATA_FIELD_DEF(int64_t, tailCoreRows);      // 尾核行数
TILING_DATA_FIELD_DEF(int64_t, colTileNum);        // 每行切分的列块数
TILING_DATA_FIELD_DEF(int64_t, colTileElemCount);  // 每个列块的元素数
TILING_DATA_FIELD_DEF(int64_t, repeatScalarValue); // -1: repeats 为 tensor; 否则为该标量值
TILING_DATA_FIELD_DEF(int64_t, isCumSumInUb);      // 1: 前缀和由主核 UB 冗余扫描(免 apt 相位与 SyncAll)
// cumSum* 与 mergedDims: 前缀和相位消费(apt 侧 CumSumExclusive 直接读该组字段, 参照 SIMT GM 档),
// 仅在 tensor repeats(非标量)时有效; mergedDims[1] = repeat 轴长, 为 coreSum 的 workspace 元素偏移
TILING_DATA_FIELD_DEF(int64_t, cumSumCoreNum);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreRepeatsCount);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreLoops);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumNormalCoreTailUbFactors);
TILING_DATA_FIELD_DEF(int64_t, cumSumTailCoreTailUbFactors);
TILING_DATA_FIELD_DEF_ARR(int64_t, REPEAT_INTERLEAVE_MERGED_DIM_LENGTH, mergedDims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_103, RepeatInterleaveTilingKernelDataNc)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_104, RepeatInterleaveTilingKernelDataNc)

class RepeatInterleaveTilingKernelNc : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelNc(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelNc() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void DumpTilingInfo() override;

private:
    void ComputeRowDims();
    void ComputeRowGroup();
    int64_t GetMaxInputElement();
    void ComputeNddmaPlan(int64_t targetTileSize);
    int64_t ComputeDesiredColTile();
    void FinalizeColTile(int64_t targetTileSize);
    void ComputeFillPlan();
    void ComputeBufferSizes();
    void SaveTilingData();

    int64_t outerCount_{1};
    int64_t outerDimNum_{0};
    int64_t outerDimSize_[NC_OUTER_DIM_NUM] = {0, 0, 0};
    int64_t outerDimStride_[NC_OUTER_DIM_NUM] = {0, 0, 0};
    int64_t axisLen_{1};
    int64_t axisStride_{0};
    int64_t rowCount_{0};
    int64_t rowElemCount_{1};
    int64_t tailDimNum_{0};
    int64_t tailDimSize_[NC_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t tailDimStride_[NC_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t alignUnitSize_{1};
    int64_t copyBlockSize_{1};
    int64_t dmaLevel_{1};
    int64_t maxUbElems_{1};
    int64_t elemBytes_{1};
    int64_t repeatElemBytes_{1};
    int64_t xInCapacity_{1};
    int64_t xOutCapacity_{1};
    int64_t repeatCapacity_{1};
    int64_t rowGroupNum_{1};
    int64_t desiredColTileNum_{1};
    int64_t colTileNum_{1};
    int64_t colTileElemCount_{1};
    int64_t writeAlignElems_{1}; // LoopMode 写回对齐粒度(32B 折算元素数), 列切分时约束 tile 边界
    int64_t rowsPerCore_{1};
    int64_t tailCoreRows_{1};
    int64_t repeatScalarValue_{-1};
    bool isCumSumInUb_{false}; // 小 repeats: 前缀和主核 UB 冗余扫描, 免 apt 相位
    int64_t totalOutAxis_{0};
    RepeatInterleaveTilingKernelDataNc tilingData_;
};
} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_
