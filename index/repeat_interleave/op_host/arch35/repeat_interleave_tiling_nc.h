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
 * \file repeat_interleave_tiling_nc.h
 * \brief RepeatInterleave 非连续输入(NDDMA 直读) tiling, 4 维及以内视图, repeat 轴固定 dim0。
 *
 * 形状抽象: viewShape 补齐为 (D, A, B, C), 缺失轴补 1;
 *           addr(d, a, b, c) = d * rowStride + a * strideA + b * strideB + c * strideC。
 * 搬运模型: 每次填 UB 的窗口保证落在"内层块"边界上(alignUnitSize 的整数倍), 一次 NDDMA 即可搬完,
 *           不跨内层边界 -> NDDMA 描述符层数 dmaLevel 恒为 1~3。
 * 分核模型: 行(D) * 行内 tile 二维切分, 每核处理一段连续行 + 一个行内 tile。
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_

#include "repeat_interleave_tiling_base.h"

namespace optiling {
constexpr int64_t NC_DIM_NUM = 4;
constexpr int64_t NC_TAIL_DIM_NUM = 3;
constexpr int64_t NC_TILING_KEY = 103;
constexpr int64_t NC_SIMT_TILING_KEY = 104;

BEGIN_TILING_DATA_DEF(RepeatInterleaveTilingKernelDataNc)
TILING_DATA_FIELD_DEF(int64_t, rowCount);                           // dim0 行数(repeat 轴)
TILING_DATA_FIELD_DEF(int64_t, rowElemCount);                       // 每行元素数(尾轴长度的乘积)
TILING_DATA_FIELD_DEF(int64_t, rowStride);                          // 行间步长(dim0 stride)
TILING_DATA_FIELD_DEF(int64_t, tailDimNum);                         // 尾轴中 size>1 的维数(0~3)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_TAIL_DIM_NUM, tailDimSize);   // 尾轴长度(外 -> 内)
TILING_DATA_FIELD_DEF_ARR(int64_t, NC_TAIL_DIM_NUM, tailDimStride); // 尾轴步长(外 -> 内)
TILING_DATA_FIELD_DEF(int64_t, dmaLevel);                           // 单次填充使用的 NDDMA 层数(1~3)
TILING_DATA_FIELD_DEF(int64_t, alignUnitSize);                      // 对齐粒度(最内若干尾轴长度的乘积)
TILING_DATA_FIELD_DEF(int64_t, copyBlockSize);                      // 单次填充元素数
TILING_DATA_FIELD_DEF(int64_t, innermostDimSize);                   // 最内层尾轴长度
TILING_DATA_FIELD_DEF(int64_t, ubFactor);                           // UB 缓冲元素数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);                        // 使用核数
TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);                        // 每核负责的行数
TILING_DATA_FIELD_DEF(int64_t, tailCoreRows);                       // 尾核行数
TILING_DATA_FIELD_DEF(int64_t, colTileNum);                         // 每行切分的列块数
TILING_DATA_FIELD_DEF(int64_t, colTileElemCount);                   // 每个列块的元素数
TILING_DATA_FIELD_DEF(int64_t, repeatScalarValue);                  // -1: repeats 为 tensor; 否则为该标量值
TILING_DATA_FIELD_DEF(int64_t, totalOutRows);                       // 输出 dim0 长度
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RepeatInterleave_103, RepeatInterleaveTilingKernelDataNc)
REGISTER_TILING_DATA_CLASS(RepeatInterleave_104, RepeatInterleaveTilingKernelDataNc)

class RepeatInterleaveTilingKernelNc : public RepeatInterleaveBaseTiling {
public:
    explicit RepeatInterleaveTilingKernelNc(gert::TilingContext* context) : RepeatInterleaveBaseTiling(context) {}
    ~RepeatInterleaveTilingKernelNc() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void DumpTilingInfo() override;

private:
    bool CanHandleNc();
    ge::graphStatus ParseViewInfo();
    ge::graphStatus ValidateNcParams();
    void ComputeTailDims();
    void ComputeFillPlan();
    void ComputeCoreSplit();
    void SaveTilingData();
    int64_t InnermostRunBytes() const;
    static int64_t CeilDivNc(int64_t a, int64_t b) { return b == 0 ? 0 : (a + b - 1) / b; }

    int64_t viewDimNum_{0};
    int64_t viewShape_[NC_DIM_NUM] = {1, 1, 1, 1};
    int64_t viewStride_[NC_DIM_NUM] = {0, 0, 0, 0};
    int64_t storageSize_{0};
    int64_t viewOffset_{0};

    int64_t rowCount_{0};
    int64_t rowElemCount_{1};
    int64_t tailDimNum_{0};
    int64_t tailDimSize_[NC_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t tailDimStride_[NC_TAIL_DIM_NUM] = {0, 0, 0};
    int64_t innermostDimSize_{1};
    int64_t alignUnitSize_{1};
    int64_t copyBlockSize_{1};
    int64_t dmaLevel_{1};
    int64_t colTileNum_{1};
    int64_t colTileElemCount_{1};
    int64_t rowsPerCore_{1};
    int64_t tailCoreRows_{1};
    int64_t repeatScalarValue_{-1};
    int64_t totalOutRows_{0};
    RepeatInterleaveTilingKernelDataNc tilingData_;
};
} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_REPEAT_INTERLEAVE_TILING_NC_H_
