/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_matmul_asw_basic_tiling.cpp
 * \brief
 */
#include "fused_matmul_asw_basic_tiling.h"
#include "fused_matmul_builtin_tiling_strategy.h"
#include "fused_matmul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"
#include "matmul/common/op_host/math_util.h"
#include "matmul/common/op_host/log_format_util.h"

namespace {
using namespace optiling;
using namespace optiling::matmul_v3_advanced;
using Ops::NN::MathUtil;
// ------------------------------ CheckBatch -------------------------------------------//
bool CheckBatchDefault(const MatMulV3Args& args)
{
    if (args.batchInfo->batchC > 1) {
        OP_LOGD(args.opName, "FusedMatMulAswBasicApiTiling does not support multiple batches");
        return false;
    }
    return true;
}

bool CheckBatchDav3510(const MatMulV3Args& args)
{
    if (args.batchInfo->batchC > 1) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            args.opName, "y", "",
            Ops::NN::FormatString("Batch-axis of y cannot be greater than 1").c_str());
        return false;
    }
    return true;
}

using CheckBatchFunc = bool (*)(const MatMulV3Args&);

const static std::map<NpuArch, CheckBatchFunc> CheckBatchFuncMap = {
    {NpuArch::DAV_3510, CheckBatchDav3510},
};
} // namespace

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulAswBasicApiTiling, DAV_3510, BASIC_ASWT_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulAswBasicApiTiling, DAV_RESV, BASIC_ASWT_INHERITED_FROM_MMV3);

bool FusedMatMulAswBasicApiTiling::CheckBatch() const
{
    auto iter = (CheckBatchFuncMap.find(compileInfo_.npuArch) == CheckBatchFuncMap.end()) ?
                    CheckBatchDefault :
                    CheckBatchFuncMap.at(compileInfo_.npuArch);
    return iter(args_);
}

bool FusedMatMulAswBasicApiTiling::IsCapable()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (!CheckBatch()) {
        return false;
    }
    if (args_.bFormat != ge::FORMAT_ND || args_.aFormat != ge::FORMAT_ND) {
        OP_LOGD(args_.opName, "ND is the only supported format for basic api");
        return false;
    }
    const bool isGeluOp = (opType == "gelu_erf" || opType == "gelu_tanh");
    if (opType == "add" || opType == "mul" || isGeluOp) {
        // AIV epilogue ops require one AIC paired with two AIVs.
        if (compileInfo_.aivNum != (compileInfo_.aicNum * NUM_TWO)) {
            OP_LOGD(args_.opName, "FusedMatMul aswt model only support aivNum == aicNum *2");
            return false;
        }
    }
    OP_LOGI(args_.opName, "FusedMatMul tiling enable state basic api");
    return true;
}

void FusedMatMulAswBasicApiTiling::UpdateAswDepth()
{
    uint64_t remainSizeForAL1BL1 =
        args_.hasBias ? (compileInfo_.l1Size - BIAS_TABLE_NUM * DATA_SIZE_FP32) : compileInfo_.l1Size;
    // A/B share the remaining L1 space, so keep stepKa and stepKb identical for ASWT.
    runInfo_.stepKa =
        remainSizeForAL1BL1 / NUM_TWO / ((runInfo_.baseM + runInfo_.baseN) * runInfo_.baseK) / args_.aDtypeSize;
    runInfo_.stepKb = runInfo_.stepKa;
    runInfo_.depthA1 = runInfo_.stepKa * DB_SIZE;
    runInfo_.depthB1 = runInfo_.stepKb * DB_SIZE;
}

bool FusedMatMulAswBasicApiTiling::NeedLimitWorkspaceFusedTile(const std::string& opType, int64_t innerPrecise) const
{
    const bool isWorkspaceFusedOp = (opType == "add" || opType == "mul");
    const bool isLowPrecisionOutput = (args_.cType == ge::DT_FLOAT16 || args_.cType == ge::DT_BF16);
    return isWorkspaceFusedOp && innerPrecise == 0 && isLowPrecisionOutput &&
        fullLoad_ == MatMulV3FullLoad::NONE_FULL_LOAD && l0C2Out_ == MatMulV3L0C2Out::ON_THE_FLY &&
        runInfo_.baseM > BASIC_BLOCK_SIZE_128;
}

void FusedMatMulAswBasicApiTiling::LimitWorkspaceFusedTile()
{
    uint64_t oldBaseM = runInfo_.baseM;
    uint64_t oldBaseN = runInfo_.baseN;
    runInfo_.baseM = BASIC_BLOCK_SIZE_128;
    runInfo_.baseN = std::min(runInfo_.baseN, BASIC_BLOCK_SIZE_256);

    CalcTailBasicBlock();
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);

    uint64_t mCore = MathUtil::CeilDivision(args_.mValue, runInfo_.baseM);
    uint64_t nCore = MathUtil::CeilDivision(args_.nValue, runInfo_.baseN);
    uint64_t batchNum = args_.batchInfo == nullptr ? 1UL : args_.batchInfo->batchA;
    runInfo_.usedCoreNum = std::min(batchNum * mCore * nCore, compileInfo_.aicNum);
    runInfo_.dbL0C =
        runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    runInfo_.mixInfo.ubDB =
        runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 <= compileInfo_.ubSize ? DB_SIZE : 1UL;

    printf("[FMM_INNER_TRACE][basic_aswt_tile_limit] baseM %lu->%lu baseN %lu->%lu "
           "mL1=%lu nL1=%lu kL1=%lu usedCore=%lu l0cDB=%lu ubDB=%lu\n",
           oldBaseM, runInfo_.baseM, oldBaseN, runInfo_.baseN,
           runInfo_.baseM * runInfo_.stepM, runInfo_.baseN * runInfo_.stepN,
           runInfo_.baseK * std::min(std::min(runInfo_.stepKa, runInfo_.stepKb), 4UL), runInfo_.usedCoreNum,
           runInfo_.dbL0C, runInfo_.mixInfo.ubDB);
}

ge::graphStatus FusedMatMulAswBasicApiTiling::DoOpTiling() {
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    const bool isGeluOp = (opType == "gelu_erf" || opType == "gelu_tanh");
    if (isGeluOp) {
        // AIV epilogue ops share ASWT tiling, but use different kernel epilogues.
        OP_TILING_CHECK(
            (MatMulV3AswTiling::DoOpTiling() != ge::GRAPH_SUCCESS),
            CUBE_INNER_ERR_REPORT(args_.opName, "Do MatMul AswTiling failed in FusedMatMul."), return ge::GRAPH_FAILED);
        // gelu 暂时只支持Basic模板
        fullLoad_ = MatMulV3FullLoad::NONE_FULL_LOAD;
        l0C2Out_ = MatMulV3L0C2Out::ON_THE_FLY;
        UpdateAswDepth();
        return ge::GRAPH_SUCCESS;
    }
    auto innerPrecise = attrs->GetAttrPointer<int64_t>(ATTR_INNER_PRECISE_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, innerPrecise);
    // 16cast32 "" 等支持基础API全载模板
    ge::graphStatus status = MatMulV3BasicAswtTiling::DoOpTiling();
    if (l0C2Out_ == MatMulV3L0C2Out::ND_FIXPIPE_1_1) {
        l0C2Out_ = MatMulV3L0C2Out::ON_THE_FLY;
    }
    if (status == ge::GRAPH_SUCCESS && NeedLimitWorkspaceFusedTile(opType, *innerPrecise)) {
        LimitWorkspaceFusedTile();
    }
    return status;
}

uint64_t FusedMatMulAswBasicApiTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType == "gelu_erf" || opType == "gelu_tanh") {
        // gelu 操作当前仅支持BASIC模板
        return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
            .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
            .SetModel(MatMulV3Model::BASIC)
            .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
            .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
            .GetTilingKey();
    }
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetFullLoad(fullLoad_)
        .SetModel(MatMulV3Model::BASIC)
        .SetL0C2Out(l0C2Out_)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .GetTilingKey();
}

} // namespace fused_matmul
} // namespace optiling
