/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_fma_tiling.cpp
 * \brief fp32高精度模式vector FMA矩阵乘tiling模板:
 *        C[i][j:j+64] += A[i][k] * B[k][j:j+64], regbase大小256B, fp32一次处理64个数
 */

#include "matmul_v3_fma_tiling.h"
#include "matmul_tiling_registry.h"
#include "matmul_v3_tiling_strategy.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3FmaTiling, DAV_3510, TO_FMA_MUL);

bool MatMulV3FmaTiling::IsCapable()
{
    // 未使能高精度模式
    if (!args_.isForceGrpAccForFp32) {
        return false;
    }
    if (MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        return false;
    }
    // !ATrans && !BTrans: B为(k, n)行优先, 保证B[k][j:j+64]沿n方向连续
    if (args_.isATrans || args_.isBTrans) {
        return false;
    }
    // 暂时不支持bias
    if (args_.hasBias) {
        return false;
    }
    // A和B都是fp32
    if (args_.aDtypeSize != sizeof(float) || args_.bDtypeSize != sizeof(float)) {
        return false;
    }
    return true;
}

void MatMulV3FmaTiling::CalcBasicBlock()
{
    // baseN固定为regbase宽度64(内核按64分块搬运计算, 行宽须为64整数倍), n方向无法再切分,
    // 仅通过缩小baseM增加m方向分块数
    uint64_t nCore = ops::CeilDiv(args_.nValue, runInfo_.baseN);
    if (nCore == 0UL) {
        return;
    }
    uint64_t mCore = runInfo_.usedCoreNum / nCore;
    if (mCore == 0UL) {
        return;
    }
    runInfo_.baseM = ops::CeilDiv(args_.mValue, mCore);
}

ge::graphStatus MatMulV3FmaTiling::DoOpTiling()
{
    uint64_t m = args_.mValue;
    uint64_t n = args_.nValue;
    uint64_t k = args_.kValue;
    runInfo_.baseM = BASE;
    runInfo_.baseN = BASE;
    runInfo_.baseK = FMA_BASE_K;
    runInfo_.usedCoreNum = compileInfo_.aivNum;
    uint64_t mCore = ops::CeilDiv(m, runInfo_.baseM);
    uint64_t nCore = ops::CeilDiv(n, runInfo_.baseN);
    if (mCore * nCore < compileInfo_.aivNum) {
        CalcBasicBlock();
    }
    mCore = ops::CeilDiv(m, runInfo_.baseM);
    nCore = ops::CeilDiv(n, runInfo_.baseN);
    runInfo_.usedCoreNum = std::min(mCore * nCore, compileInfo_.aivNum);
    return ge::GRAPH_SUCCESS;
}

uint64_t MatMulV3FmaTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetApiLevel(MatMulV3ApiLevel::BASIC_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::FMA_MUL)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

ge::graphStatus MatMulV3FmaTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulToVectorBasicTilingData>(tiling);
}
} // namespace matmul_v3_advanced
} // namespace optiling
