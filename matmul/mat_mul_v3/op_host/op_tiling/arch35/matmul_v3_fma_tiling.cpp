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
 *        C[i][j:j+128] += A[i][k] * B[k][j:j+128], regbase大小256B, fp32一次处理64个数, NR=2寄存器分块行宽128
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
    // kernel支持A/B转置输入(TN/NT/TT): transA为A tile原生[K,M]取向 + VF广播编译期步长交换,
    // transB为CopyIn阶段DataCopyGather两步直转; 仅支持ND布局(NZ路由至cube模板)
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND) {
        return false;
    }
    // bias经首k组C寄存器初值装载(免UB预清零), 仅支持fp32 bias
    if (args_.hasBias && args_.biasType != ge::DT_FLOAT) {
        return false;
    }
    // A和B都是fp32
    if (args_.aDtypeSize != sizeof(float) || args_.bDtypeSize != sizeof(float)) {
        return false;
    }
    return true;
}

uint64_t MatMulV3FmaTiling::CalcBaseM(uint64_t m, uint64_t n) const
{
    // UB上限(元素粒度, 布局公式与block_mmad_fma_mul.h的operator()一致):
    //   NN/TN: 2*A(baseM*baseK) + 2*B(baseK*baseN) + 2*C + Out(3*baseM*baseN) + bias(baseN)
    //   NT/TT: 2*A + staging(baseN*BSTRIDE) + 2*C(2*baseM*baseN) + BT(baseK*baseN) + idx(baseN) + bias(baseN)
    constexpr uint64_t bytesPerElem = 4UL;
    const uint64_t fixedElems = args_.isBTrans ? (runInfo_.baseN * FMA_BSTRIDE + FMA_BASE_K * runInfo_.baseN +
                                                  2UL * runInfo_.baseN) :
                                                 (2UL * FMA_BASE_K * runInfo_.baseN + runInfo_.baseN);
    const uint64_t slopeElems = args_.isBTrans ? (2UL * FMA_BASE_K + 2UL * runInfo_.baseN) :
                                                 (2UL * FMA_BASE_K + 3UL * runInfo_.baseN);
    const uint64_t ubCap = (FMA_UB_BUDGET / bytesPerElem - fixedElems) / slopeElems;
    // 分满核上限: mCore*nCore >= aivNum => baseM <= m / CeilDiv(aivNum, nCore)
    const uint64_t nCore = ops::CeilDiv(n, runInfo_.baseN);
    const uint64_t mCoreMin = std::max(1UL, ops::CeilDiv(compileInfo_.aivNum, nCore));
    const uint64_t fillCap = ops::CeilDiv(m, mCoreMin);
    // 落8网格后下限8: transA的A tile行距(=baseM*4B, CopyInA的dstStride以32B为单位)要求%8(硬),
    // 8同时覆盖MR=4/8的满tile分组对齐(软)
    const uint64_t cap = std::min(ubCap, fillCap);
    // 分波量化makespan感知选型: W(b)=CeilDiv(CeilDiv(m,b)*nCore, aivNum)*b(每tile代价近似∝baseM),
    // 同W取大b(tile数少, B的GM重搬量小)。纯取cap顶格会被波数量化反噬: tile数对核数取整的余波
    // 使大baseM的尾波空转(如m=8000/n=192: b=48三波144行单位 vs b=32四波128, 差12.5%);
    // 同理小m时(tile数<核数)W=b随b单调增, 枚举自动选小b填满核
    uint64_t bestBaseM = FMA_BASE_M_ALIGN;
    uint64_t bestMakespan = UINT64_MAX;
    for (uint64_t b = FMA_BASE_M_ALIGN; b <= cap; b += FMA_BASE_M_ALIGN) {
        const uint64_t tiles = ops::CeilDiv(m, b) * nCore;
        const uint64_t makespan = ops::CeilDiv(tiles, compileInfo_.aivNum) * b;
        if (makespan <= bestMakespan) {
            bestMakespan = makespan;
            bestBaseM = b;
        }
    }
    return bestBaseM;
}

ge::graphStatus MatMulV3FmaTiling::DoOpTiling()
{
    uint64_t m = args_.mValue;
    uint64_t n = args_.nValue;
    // baseN按N选档: 单n-tile装下N的最紧档 min(256, ceil(n/64)*64); n>256多n-tile, 满宽tile恒256,
    // 尾tile由kernel按tailN裁剪NS(tilingdata的ns为档位上限)
    runInfo_.baseN = std::min(FMA_BASE_N_MAX, ops::CeilDiv(n, FMA_SUB_UNIT) * FMA_SUB_UNIT);
    // 计算体模板参数随档产出(tilingdata下发): baseN=64为(MR=8,NS=1), 其余MR=4/NS=baseN/64
    runInfo_.mr = (runInfo_.baseN == FMA_SUB_UNIT) ? FMA_MR_NARROW : FMA_MR_WIDE;
    runInfo_.ns = runInfo_.baseN / FMA_SUB_UNIT;
    runInfo_.baseK = FMA_BASE_K;
    // baseM按剩余UB空间与分满核取小后落8网格
    runInfo_.baseM = CalcBaseM(m, n);
    uint64_t mCore = ops::CeilDiv(m, runInfo_.baseM);
    uint64_t nCore = ops::CeilDiv(n, runInfo_.baseN);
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
    return GetTilingDataImpl<MatMulFmaTilingData>(tiling);
}

ge::graphStatus MatMulV3FmaTiling::GetTilingDataProcess(MatMulFmaTilingData& tilingData) const
{
    // 前7字段复用基类填充, 追加计算体模板参数
    MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    tilingData.mr = runInfo_.mr;
    tilingData.ns = runInfo_.ns;
    return ge::GRAPH_SUCCESS;
}
} // namespace matmul_v3_advanced
} // namespace optiling
