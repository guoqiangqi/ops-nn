/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_mx_quant_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_H
#include <cstdint>
#include <vector>
#include <string>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/dynamic_mx_quant_struct.h"
#include "../../op_kernel/arch35/dynamic_mx_quant_tilingdata.h"

namespace optiling {
using namespace Ops::NN::Optiling;
using namespace DynamicMxQuantOp;

inline uint64_t GetDynamicMxQuantTplTilingKey(int64_t tilingKey)
{
    switch (tilingKey) {
        case 100:
            return GET_TPL_TILING_KEY(
                TPL_PATH_MAIN, TPL_IS_TAIL_AXIS_TRUE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND, TPL_CALC_MODE_0,
                TPL_SCALE_ALG_0);
        case 101:
            return GET_TPL_TILING_KEY(
                TPL_PATH_MAIN, TPL_IS_TAIL_AXIS_TRUE, TPL_NEED_POST_TRUE, TPL_ROUND_MODE_ROUND, TPL_CALC_MODE_0,
                TPL_SCALE_ALG_0);
        case 110:
            return GET_TPL_TILING_KEY(
                TPL_PATH_MAIN, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND, TPL_CALC_MODE_0,
                TPL_SCALE_ALG_0);
        case 111:
            return GET_TPL_TILING_KEY(
                TPL_PATH_MAIN, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_TRUE, TPL_ROUND_MODE_ROUND, TPL_CALC_MODE_0,
                TPL_SCALE_ALG_0);
        case 120:
            return GET_TPL_TILING_KEY(
                TPL_PATH_SMALL_TAIL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 121:
            return GET_TPL_TILING_KEY(
                TPL_PATH_SMALL_TAIL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_TRUE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 10000:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 10010:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 10040:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 10041:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_1, TPL_SCALE_ALG_0);
        case 10002:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 10012:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 10042:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 10003:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 10013:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 10043:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_SMALL, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 20000:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 20010:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 20040:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 20041:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_1, TPL_SCALE_ALG_0);
        case 20002:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 20012:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 20042:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_2, TPL_SCALE_ALG_0);
        case 20003:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 20013:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_FLOOR,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 20043:
            return GET_TPL_TILING_KEY(
                TPL_PATH_OPT_LARGE, TPL_IS_TAIL_AXIS_FALSE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_RINT,
                TPL_CALC_MODE_3, TPL_SCALE_ALG_0);
        case 10:
            return GET_TPL_TILING_KEY(
                TPL_PATH_TAIL_AXIS_BLOCK32, TPL_IS_TAIL_AXIS_TRUE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_0);
        case 11:
            return GET_TPL_TILING_KEY(
                TPL_PATH_TAIL_AXIS_BLOCK32, TPL_IS_TAIL_AXIS_TRUE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_1);
        case 12:
            return GET_TPL_TILING_KEY(
                TPL_PATH_TAIL_AXIS_BLOCK32, TPL_IS_TAIL_AXIS_TRUE, TPL_NEED_POST_FALSE, TPL_ROUND_MODE_ROUND,
                TPL_CALC_MODE_0, TPL_SCALE_ALG_2);
        default:
            return 0;
    }
}

struct DynamicMxQuantCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct DynamicMxQuantTilingParam {
    int64_t totalCoreNum{0};
    int64_t ubSize{0};
    uint32_t vfLen{0};
    uint32_t workspaceSize{0};
    int64_t axis{0};
    int64_t roundMode;
    int64_t dstType{0};
    int64_t blockSize{0};
    int64_t scaleAlg{0};
    bool isTailAxis{false};
    bool isPad{false};
    int64_t tailBlockSize{0};
    int64_t blockSizeNumInAxis{0};
    int64_t preAxisSize{1};
    int64_t axisSize{1};
    int64_t quantAxisSize{1};
    int64_t postAxisSize{1};
    int64_t mxScaleSize{0};
    int64_t ubDim{0};
    int64_t ubFactor{0};
    int64_t uo{1};
    int64_t usedCoreNum{0};
    int64_t tailUbFactor{0};
    int64_t blockFactor{0};
    int64_t tailBlockFactor{0};
    int64_t tilingKey{0};
    // not tail axis tiling data
    int64_t mAlignSize{1};
    int64_t nAlignSize{1};
    int64_t nAlignNum{1};
    int64_t mAlignBlockCount{1};
    int64_t nAlignBlockCount{1};
    int64_t mAlignGroupCount{1};
    int64_t quantAxisIsOdd{0};
    int64_t totalGroupNum{0};
    int64_t groupPerCore{0};
    int64_t groupPerTail{0};
    int64_t groupPerUb{0};
    int64_t totalBlockNum{0};
    int64_t blockNumPerTask{0};
    int64_t totalTaskNum{0};
    int64_t loopNumPerHeadCore{0};
    int64_t loopNumPerTailCore{0};
    int64_t calcMode{0};
    int64_t ubRowLen{0};
    int64_t ubRowLenTail{0};
    int64_t ubRowCount{0};
    int64_t ubRowCountTail{0};
    uint32_t subNumForScale{0};
    int64_t blockCountPerBatch{0};
    int64_t scaleRowCountPerBatch{0};
    bool needPadPostAxis{false};
    bool isOptimize{false};
    // tail axis tiling data
    bool isBlockSize32{false};
    int64_t colTileNum{0};
    int64_t rowTileNum{0};
    int64_t rowNum{1};
    int64_t colNum{1};
    int64_t colNormalBlockNum{0};
    int64_t colTailLen{0};
    int64_t rowNormalBlockNum{0};
    int64_t rowTailLen{0};
    int64_t maxUbBlockNum{0};
    int64_t rowBlockLoopNum{0};
    int64_t colBlockLoopNum{0};

    float dstTypeMax{0.0};
    float invDstTypeMax{0.0};
};

enum class RoundModeList
{
    MODE_ROUND = 0,
    MODE_FLOOR = 1,
    MODE_CEIL = 2,
    MODE_TRUNC = 3,
    MODE_RINT = 4,
    MODE_HYBRID = 5,
    MODE_UNDEFINED = -1,
};

class DynamicMxQuantOptimzieTiling {
public:
    explicit DynamicMxQuantOptimzieTiling(gert::TilingContext* context, const DynamicMxQuantTilingParam& tilingParam)
        : context_(context), tilingParam_(tilingParam)
    {}
    ~DynamicMxQuantOptimzieTiling()
    {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus SetTilingParam();
    void SetCalcMode();
    ge::graphStatus SetTilingData();
    void SetTilingKey();
    void PrintTilingData();
    void SplitCore();

private:
    gert::TilingContext* context_ = nullptr;
    DynamicMxQuant4OptimizeTilingData tilingData;
    DynamicMxQuantTilingParam tilingParam_;
};

class DynamicMxQuantTailAxisTiling {
public:
    explicit DynamicMxQuantTailAxisTiling(gert::TilingContext* context, const DynamicMxQuantTilingParam& tilingParam)
        : context_(context), tilingParam_(tilingParam)
    {}
    ~DynamicMxQuantTailAxisTiling()
    {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus SetTilingParams();
    void CalcTilingKeyForTail();
    void CalcAxisSize(const gert::Shape& xShape);
    void AutoTiling();
    std::set<int64_t> FindSplitCombo(int64_t usedCoreNum);
    ge::graphStatus SetTilingDataForTailAxis();
    void PrintTilingDataForTailAxis();

private:
    gert::TilingContext* context_ = nullptr;
    DynamicMxQuantTailAxisTilingData tilingData_;
    DynamicMxQuantTilingParam tilingParam_;
};

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_DYNAMIC_MX_QUANT_H
