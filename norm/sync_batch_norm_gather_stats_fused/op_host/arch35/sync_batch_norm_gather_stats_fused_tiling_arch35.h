/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_TILING_H

#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

constexpr int64_t FP32_SIZE = 4;
constexpr int64_t FP16_SIZE = 2;
constexpr int64_t BF16_SIZE = 2;
constexpr int64_t VL_FP32 = 64;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t ULONG_BIT_LEN = 64;
constexpr int64_t CONST_ZERO = 0;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_THREE = 3;

BEGIN_TILING_DATA_DEF(SyncBatchNormGatherStatsFusedTilingData)
TILING_DATA_FIELD_DEF(int64_t, nLength);
TILING_DATA_FIELD_DEF(int64_t, cLength);
TILING_DATA_FIELD_DEF(int64_t, tileC);
TILING_DATA_FIELD_DEF(int64_t, cTiles);
TILING_DATA_FIELD_DEF(int64_t, cTail);
TILING_DATA_FIELD_DEF(int64_t, cPerCore);
TILING_DATA_FIELD_DEF(int64_t, cTilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, cTailCoreTiles);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(float, momentum);
TILING_DATA_FIELD_DEF(float, eps);
TILING_DATA_FIELD_DEF(int64_t, isFP16);
TILING_DATA_FIELD_DEF(int64_t, isBF16);
TILING_DATA_FIELD_DEF(int64_t, hasRunningMean);
TILING_DATA_FIELD_DEF(int64_t, tmpBufSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_1, SyncBatchNormGatherStatsFusedTilingData)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_2, SyncBatchNormGatherStatsFusedTilingData)
REGISTER_TILING_DATA_CLASS(SyncBatchNormGatherStatsFused_3, SyncBatchNormGatherStatsFusedTilingData)

struct SyncBatchNormGatherStatsFusedCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
    int64_t ubBlockSize = UB_BLOCK_SIZE;
    int64_t vlFp32 = VL_FP32;
};

class SyncBatchNormGatherStatsFusedTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit SyncBatchNormGatherStatsFusedTiling(gert::TilingContext* context) 
        : Ops::NN::Optiling::TilingBaseClass(context) {}
    ~SyncBatchNormGatherStatsFusedTiling() override = default;

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    int64_t FindNearestPower2(int64_t value);
    int64_t ComputeTileC(int64_t ubSize, int64_t nLength, int64_t dtypeSize);

    SyncBatchNormGatherStatsFusedTilingData td_;

    int64_t nLength_ = 0;
    int64_t cLength_ = 0;
    float momentum_ = 0.0f;
    float eps_ = 0.0f;
    ge::DataType dtype_ = ge::DT_FLOAT;
    int64_t dtypeSize_ = FP32_SIZE;
    bool isFP16_ = false;
    bool isBF16_ = false;
    bool hasRunningMean_ = false;

    int64_t coreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t ubBlockSize_ = UB_BLOCK_SIZE;
    int64_t vlFp32_ = VL_FP32;
    int64_t usedCoreNum_ = 0;
};

ge::graphStatus TilingForSyncBatchNormGatherStatsFused(gert::TilingContext* context);
ge::graphStatus TilingPrepareForSyncBatchNormGatherStatsFused(gert::TilingParseContext* context);

}  // namespace optiling

#endif