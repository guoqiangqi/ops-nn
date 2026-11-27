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
 * \file batch_matmul_v3_fma_tiling.cpp
 */

#include "batch_matmul_v3_fma_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"

#include <cmath>

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3FmaTiling, DAV_3510, BATCH_FMA_MUL);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3FmaTiling, DAV_9201, BATCH_FMA_MUL);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3FmaTiling, DAV_9202, BATCH_FMA_MUL);

bool BatchMatMulV3FmaTiling::IsCapable()
{
    // int32×int32(+int32 bias/无bias) + ND: vector FMA直接乘(整数算术精确), 无需高精度开关
    if (args_.aType != ge::DT_INT32 || args_.bType != ge::DT_INT32) {
        return false;
    }
    if (args_.hasBias && args_.biasType != ge::DT_INT32) {
        return false;
    }
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND) {
        return false;
    }
    if (MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        return false;
    }
    // 一期仅支持等batch(前导维逐维相等, 无broadcast): batchNum为前导维乘积;
    // broadcast场景由融合pass回退cast到fp32分解, 不路由本策略
    auto aShape = context_->GetInputShape(0)->GetOriginShape();
    auto bShape = context_->GetInputShape(1)->GetOriginShape();
    auto cShape = context_->GetOutputShape(0)->GetOriginShape();
    const size_t aDims = aShape.GetDimNum();
    const size_t bDims = bShape.GetDimNum();
    const size_t cDims = cShape.GetDimNum();
    if (aDims != bDims || aDims != cDims || aDims < 2UL) {
        return false;
    }
    batchNum_ = 1;
    for (size_t i = 0; i + 2 < aDims; ++i) {
        const int64_t dimA = aShape.GetDim(i);
        const int64_t dimB = bShape.GetDim(i);
        const int64_t dimC = cShape.GetDim(i);
        if (dimA != dimB || dimA != dimC || dimA <= 0) {
            return false;
        }
        batchNum_ *= static_cast<uint64_t>(dimA);
    }
    return true;
}

ge::graphStatus BatchMatMulV3FmaTiling::DoOpTiling()
{
    // 前13字段复用2D FMA选型(baseN档/尾波均摊/分块累加链长), 详见matmul_v3_fma_tiling.cpp
    if (MatMulV3FmaTiling::DoOpTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // batch: 核占用按batchNum放大(上限aivNum); 档位选型与尾波均摊的波数比较对batchNum比例不变,
    // 沿用单矩阵选型即可(尾波均摊逐矩阵生效, 仅最后一批的尾波存在核空闲)
    const uint64_t aivNum = compileInfo_.aivNum;
    const uint64_t nCore = ops::CeilDiv(args_.nValue, runInfo_.baseN);
    const uint64_t fullWaves = args_.mValue / (aivNum * runInfo_.baseM);
    const uint64_t remainRows = args_.mValue - fullWaves * aivNum * runInfo_.baseM;
    const uint64_t spreadTiles = remainRows == 0UL ? 0UL : ops::CeilDiv(remainRows, runInfo_.baseMTail);
    const uint64_t mTileNum = runInfo_.mTileFull + spreadTiles;
    runInfo_.usedCoreNum = std::min(mTileNum * nCore * batchNum_, aivNum);
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchMatMulV3FmaTiling::GetTilingKey() const
{
    if (tilingKeyObj != nullptr) {
        tilingKeyObj->SetTrans(args_.isATrans, args_.isBTrans);
        tilingKeyObj->SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL);
        tilingKeyObj->SetBatchModel(MatMulV3BatchModel::BATCH_MODEL);
        tilingKeyObj->SetModel(MatMulV3Model::FMA_MUL);
        tilingKeyObj->SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD);
        tilingKeyObj->SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY);
        return tilingKeyObj->GetTilingKey();
    }
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::FMA_MUL)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3FmaTiling::GetTilingDataProcess(MatMulFmaTilingData& tilingData) const
{
    // 复用2D FMA的全部字段填充, 仅追加batchNum
    if (MatMulV3FmaTiling::GetTilingDataProcess(tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tilingData.batchNum = static_cast<uint32_t>(batchNum_);
    return ge::GRAPH_SUCCESS;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
