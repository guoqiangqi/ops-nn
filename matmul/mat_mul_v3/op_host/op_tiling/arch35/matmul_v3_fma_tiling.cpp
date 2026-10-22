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
 *        C[i][j:j+baseN] += A[i][k] * B[k][j:j+baseN], regbase大小256B, fp32一次处理64个数,
 *        baseM/baseN按16对齐, baseN按64对齐支持多chunk(最多4个),
 *        n方向块数按流量模型 nTile*|A| + mTile*|B| 最优选取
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

ge::graphStatus MatMulV3FmaTiling::DoOpTiling()
{
    const uint64_t m = args_.mValue;
    const uint64_t n = args_.nValue;
    runInfo_.baseK = BASE;
    runInfo_.usedCoreNum = compileInfo_.aivNum;

    // 单核UB元素预算: A/B乒乓(2*baseM*baseK + 2*baseK*alignN) + C累加(baseM*alignN) <= ubSize
    const uint64_t ubFloat = compileInfo_.ubSize / sizeof(float);
    // n方向块数上限: nTile超过ceil(n/64)后baseN<64, alignN不再下降, 再切只会浪费lane
    const uint64_t nTileLimit = ops::CeilDiv(n, BASE);
    // 遍历n方向块数, 取流量模型最优: 总流量 ~ nTileReal*|A| + mTile*|B|(省略公共因子k)
    // tile数允许超过核数, kernel侧按tileIdx += blockNum多轮执行; UB装不下时通过
    // 增加tile数(缩小baseM/baseN)适配, baseK固定为64不参与UB适配
    uint64_t bestCost = UINT64_MAX;
    uint64_t bestBaseM = BASE;
    uint64_t bestBaseN = BASE;
    for (uint64_t nTile = 1UL; nTile <= nTileLimit; ++nTile) {
        // baseN按16向上对齐, 保证B行搬运blockLen为64B倍数, 方便GM到UB的常规搬运
        const uint64_t baseN = ops::CeilAlign(ops::CeilDiv(n, nTile), ALIGN_MN);
        const uint64_t alignN = ops::CeilAlign(baseN, BASE);
        if (alignN > MAX_N_CHUNK * BASE) {
            continue; // 超出kernel侧regbase分chunk能力
        }
        if (2UL * BASE * alignN >= ubFloat) {
            continue;
        }
        // baseM上限按16向下对齐, 保证16对齐后的baseM不超UB
        const uint64_t baseMUb = ops::FloorAlign((ubFloat - 2UL * BASE * alignN) / (2UL * BASE + alignN), ALIGN_MN);
        if (baseMUb == 0UL) {
            continue;
        }
        const uint64_t mCore = std::max(runInfo_.usedCoreNum / nTile, 1UL);
        // baseM按16向上对齐, tailM/baseM行组合保持搬运规整
        const uint64_t baseM = std::min(ops::CeilAlign(ops::CeilDiv(m, mCore), ALIGN_MN), baseMUb);
        const uint64_t mTile = ops::CeilDiv(m, baseM);
        const uint64_t nTileReal = ops::CeilDiv(n, baseN);
        const uint64_t cost = nTileReal * m + mTile * n;
        if (cost < bestCost) {
            bestCost = cost;
            bestBaseM = baseM;
            bestBaseN = baseN;
        }
    }
    // nTile=nTileLimit时baseN<=64必可行, bestBaseM/bestBaseN一定被赋值
    runInfo_.baseM = bestBaseM;
    runInfo_.baseN = bestBaseN;
    const uint64_t mCore = ops::CeilDiv(m, runInfo_.baseM);
    const uint64_t nCore = ops::CeilDiv(n, runInfo_.baseN);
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
