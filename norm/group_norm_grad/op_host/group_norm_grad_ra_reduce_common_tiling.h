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
 * \file group_norm_grad_ra_reduce_common_tiling.h
 * \brief group_norm_grad NC->C RA reduce 公共 tiling（stage4 提取件）
 * 从 GroupNormGradRegBaseMixTiling::Stage2Tiling() 完整复制提取（含 mode1/mode2 两条路径），
 * 仅作为新增件供 split_c_per_g 模板使用，不改变原有模板代码。
 * tilingdata分公共部分与各mode专属部分：ReduceMode由明确条件分界（C偏小N偏大时mode3，
 * 否则mode1不可行时转mode2），非本mode字段一律置0；loop/tail类派生量不下发，kernel init
 * 参考stage2直接计算（mode3的NFactor/主块轮数/cache层数按本核N行kernel侧派生）。
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// stage4（NC reduce成C）tilingdata：公共字段 + mode1/mode2/mode3各自专属字段
// 输入workspace布局为 [N][C] 的 fp32 数据，沿N轴RA reduce得到 [C] 输出
// mode=1：CFactorAlign切C轴 + 核内二分折叠（(N+1)*CFactorAlign 可入允许UB时）
// mode=2：C轴分核 + N轴NFactor分块 + 主块折叠块 + UpdataCache（大N场景，
//         所有核处理同样的N数量，N不分主尾核）
// mode=3：N轴多核切分（C偏小N偏大场景，r轴切多核）：各核对本核N行按mode2逻辑partial
//         reduce（C轴1VL切块）写workspace partial区本核行，SyncAll后第0核取全部核
//         中间结果做一次RA reduce得到[C]输出（lngv3 transpose Stage1/Stage2同构，无transpose）
BEGIN_TILING_DATA_DEF(ra_reduce_common)
TILING_DATA_FIELD_DEF(int32_t, N);            // reduce的N数量（workspace行数）
TILING_DATA_FIELD_DEF(int32_t, C);            // 输出C总长（workspace行宽）
TILING_DATA_FIELD_DEF(int32_t, CPerCore);     // 主核处理的C数量
TILING_DATA_FIELD_DEF(int32_t, CTailCore);    // 尾核处理的C数量
TILING_DATA_FIELD_DEF(int32_t, coreNum);      // 使用的核数
TILING_DATA_FIELD_DEF(int32_t, CFactorAlign); // 单次UB处理的C数量（已按块对齐，各mode共用）
TILING_DATA_FIELD_DEF(int32_t, ReduceMode);   // 模式（1/2/3：mode1不可行转mode2，C偏小N偏大转mode3）
TILING_DATA_FIELD_DEF(int32_t, binaryAddQuotient); // mode1: N>8时二分折叠前半长度
TILING_DATA_FIELD_DEF(int32_t, binaryAddK);        // mode1: N>8时二分折叠层数
TILING_DATA_FIELD_DEF(int32_t, BasicBlock);        // mode2: 主块轮数
TILING_DATA_FIELD_DEF(int32_t, ResultCacheId);     // mode2: cache result索引
TILING_DATA_FIELD_DEF(int32_t, NFactor);           // mode2: 单次N轴切分数量
TILING_DATA_FIELD_DEF(int32_t, cacheBufferCount);  // mode2: UpdataCache层数
TILING_DATA_FIELD_DEF(int32_t, NPerCore);          // mode3: 主核处理的N数量（r轴多核切分）
TILING_DATA_FIELD_DEF(int32_t, NTailCore);         // mode3: 尾核处理的N数量
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ra_reduce_commonOp, ra_reduce_common)

// NCreduceTiling 入参：由调用方（各模板tiling）从公共参数中组装
struct RaReduceCommonParam {
    int64_t c = 0;              // 输出C长度
    int64_t reduceNCnt = 0;     // reduce的N长度（workspace行数）
    uint32_t elemSize = 4;      // 输出dtype字节数(fp32=4, b16=2)
    uint32_t ubAllowedSize = 0; // 本部分被允许使用的UB大小（调用方按预算传入，需块对齐）
    uint32_t coreNum = 0;
    uint32_t blockSize = 0;
    uint32_t vectorLen = 0; // 平台向量长度（fp32元素数），mode3的C轴1VL切块用（0则不进mode3）
};

// NC reduce成C 的公共tiling：ReduceMode按明确条件分界——先判mode3（C偏小N偏大：C轴分核吃不
// 满足核数且N轴能切出更多核时，N轴多核切分走partial+第0核合并）；否则先算mode1可行性
// （单C元素UB占用为输入(N+1)行fp32+输出1行fp32+1行U，N>8时再加折叠临时行；
// CFactorAlign>=1即mode1可行），mode1不可行时转mode2；基于mode给tilingdata赋值，
// 非该mode的tiling字段一律置0，防止垃圾值
inline ge::graphStatus NCreduceTiling(const RaReduceCommonParam& in, ra_reduce_common& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr int64_t RA_BINARY_ADD_THRESHOLD = 8;
    constexpr int64_t BINARY_ADD_COEF = 2;
    constexpr int64_t CONST_ONE = 1;
    constexpr int16_t TILE_NUM_BASE_LEN_B32 = 512;
    constexpr int64_t CONST_ZERO = 0;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_THREE = 3;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_EIGHT = 8;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    constexpr int64_t CONST_SIXTY_FOUR = 64;
    constexpr int64_t RA_MODE3_C_MIN = 8; // mode3要求C不小于一个fp32块（32B），小块走mode1/mode2

    if (in.c <= 0 || in.reduceNCnt <= 0 || in.coreNum == 0 || in.blockSize == 0 || in.ubAllowedSize == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    const int64_t cTotal = in.c;
    const int64_t reduceNCnt = in.reduceNCnt;

    // 先全部置0：非本mode字段保持0
    out.set_N(0);
    out.set_C(0);
    out.set_CPerCore(0);
    out.set_CTailCore(0);
    out.set_coreNum(0);
    out.set_CFactorAlign(0);
    out.set_ReduceMode(0);
    out.set_binaryAddQuotient(0);
    out.set_binaryAddK(0);
    out.set_BasicBlock(0);
    out.set_ResultCacheId(0);
    out.set_NFactor(0);
    out.set_cacheBufferCount(0);
    out.set_NPerCore(0);
    out.set_NTailCore(0);

    // 公共切分：C轴分核（主核CPerCore、尾核CTailCore、核数coreNum；每核至少一个对齐块）
    const int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cPerCore = (cTotal + in.coreNum - 1) / in.coreNum;
    cPerCore = (cPerCore < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    const int64_t coreUsed = (cTotal + cPerCore - 1) / cPerCore;
    const int64_t cTailCore = cTotal - cPerCore * (coreUsed - 1);
    out.set_N(static_cast<int32_t>(reduceNCnt));
    out.set_C(static_cast<int32_t>(cTotal));
    out.set_CPerCore(static_cast<int32_t>(cPerCore));
    out.set_CTailCore(static_cast<int32_t>(cTailCore));
    out.set_coreNum(static_cast<int32_t>(coreUsed));

    // ---------------- mode3分界（C偏小N偏大：N轴多核切分）----------------
    // C轴分核吃不满足核数且N轴能切出更多核（min(coreNum,N)>C分核核数）、C不小于一个fp32块
    // （32B）时走mode3：各核对本核N行按mode2逻辑partial reduce（C轴1VL切块），结果写
    // workspace partial区本核行；SyncAll后第0核取全部核中间结果做一次RA reduce（lngv3
    // transpose Stage1/Stage2同构，无transpose）。合并块[coreNum,VL]需可载允许UB，核数防御性钳制
    if (in.vectorLen > 0 && cTotal >= RA_MODE3_C_MIN) {
        int64_t coreUsedM3 = std::min(static_cast<int64_t>(in.coreNum), reduceNCnt);
        coreUsedM3 = std::min(coreUsedM3, static_cast<int64_t>(in.ubAllowedSize) /
                                              (static_cast<int64_t>(in.vectorLen) * FLOAT_DTYPE_BYTES));
        // 尾核至少1行：nPerCore*(coreUsedM3-1) < N不满足则减核重试（如N=64时核数从56回落到32）
        while (coreUsedM3 > CONST_ONE && (reduceNCnt + coreUsedM3 - 1) / coreUsedM3 * (coreUsedM3 - 1) >= reduceNCnt) {
            coreUsedM3--;
        }
        if (coreUsedM3 > coreUsed) {
            out.set_ReduceMode(3);
            out.set_CPerCore(0);
            out.set_CTailCore(0);
            out.set_coreNum(static_cast<int32_t>(coreUsedM3));
            int64_t nPerCore = (reduceNCnt + coreUsedM3 - 1) / coreUsedM3;
            out.set_NPerCore(static_cast<int32_t>(nPerCore));
            out.set_NTailCore(static_cast<int32_t>(reduceNCnt - nPerCore * (coreUsedM3 - 1)));
            // C轴切块：1VL上限；C不足VL时取不超过C的最大fp32块对齐值（C>=8保证非零）
            int64_t cFactorM3 = (cTotal >= static_cast<int64_t>(in.vectorLen)) ? static_cast<int64_t>(in.vectorLen) :
                                                                                 cTotal / CONST_EIGHT * CONST_EIGHT;
            out.set_CFactorAlign(static_cast<int32_t>(cFactorM3));
            return ge::GRAPH_SUCCESS;
        }
    }

    // ---------------- mode1可行性（明确分界条件）----------------
    // 单C元素UB占用 = 输入(N+1)行fp32 + 输出1行fp32 + 1行U；N>8时再加折叠临时(N+7)/8行fp32
    int64_t ubSizePerC = (reduceNCnt + 1) * FLOAT_DTYPE_BYTES + FLOAT_DTYPE_BYTES + in.elemSize;
    if (reduceNCnt > RA_BINARY_ADD_THRESHOLD) {
        ubSizePerC = ubSizePerC +
                     (reduceNCnt + RA_BINARY_ADD_THRESHOLD - 1) / RA_BINARY_ADD_THRESHOLD * FLOAT_DTYPE_BYTES;
    }
    const int64_t cFactor = static_cast<int64_t>(in.ubAllowedSize) / ubSizePerC;
    // cFactor按elemSize粒度对齐（对齐后<1即mode1不可行，转mode2）
    const int64_t cFactorAlign = ((cFactor * in.elemSize / in.blockSize) * in.blockSize) / in.elemSize;
    if (cFactorAlign >= CONST_ONE) {
        out.set_ReduceMode(1);
        out.set_CFactorAlign(static_cast<int32_t>(cFactorAlign));
        // 二分折叠参数（N<=8时kernel走逐行累加路径，不使用，保持0）
        if (reduceNCnt > RA_BINARY_ADD_THRESHOLD) {
            int64_t binaryAddQuotient = RA_BINARY_ADD_THRESHOLD;
            while (binaryAddQuotient < reduceNCnt) {
                binaryAddQuotient *= BINARY_ADD_COEF;
            }
            binaryAddQuotient /= BINARY_ADD_COEF;
            const int64_t binaryAddNum = binaryAddQuotient / RA_BINARY_ADD_THRESHOLD;
            int64_t binaryAddK = CONST_ZERO;
            int64_t curBinaryAddNum = CONST_ONE;
            while (curBinaryAddNum < binaryAddNum) {
                binaryAddK++;
                curBinaryAddNum *= BINARY_ADD_COEF;
            }
            out.set_binaryAddQuotient(static_cast<int32_t>(binaryAddQuotient));
            out.set_binaryAddK(static_cast<int32_t>(binaryAddK));
        }
        return ge::GRAPH_SUCCESS;
    }

    // ---------------- mode2（mode1不可行时）----------------
    // 复制自 Stage2Mode2Tiling()：N轴NFactor分块 + 主块折叠块 + UpdataCache，
    // 从nTileNum候选表从大到小搜索可行切分（cTileNum按128元素粒度对齐）
    out.set_ReduceMode(2);
    const int64_t cTileNumBase = TILE_NUM_BASE_LEN_B32 / FLOAT_DTYPE_BYTES;
    const int64_t cTileNumAlignBase = (cPerCore < cTileNumBase) ? cPerCore : cTileNumBase;
    int64_t cTileNum = 0;
    int64_t nTileNum = 0;
    int64_t basicBlockLoop = 0;
    int64_t resultCacheID = 0;
    int64_t cacheBufferCount = 0;
    std::vector<int64_t> nTileNumList = {128, 256, 512, 1024, 2048, 4096};
    for (const int64_t& nTileNumPossible : nTileNumList) {
        const int64_t nTileNumCur = nTileNumPossible;
        const int64_t nFullLoop = reduceNCnt / nTileNumCur;
        const int64_t nTotalLoop = (reduceNCnt + nTileNumCur - 1) / nTileNumCur;
        int64_t basicBlockLoopCur = CONST_ZERO;
        if (nTotalLoop > CONST_FOUR) {
            const int64_t num = nTotalLoop - CONST_ONE;
            const int64_t pow = CONST_SIXTY_THREE - static_cast<int64_t>(__builtin_clzl(num));
            basicBlockLoopCur = (CONST_ONE << pow);
        } else if (nTotalLoop > CONST_TWO) {
            basicBlockLoopCur = CONST_TWO;
        } else if (nTotalLoop > CONST_ONE) {
            basicBlockLoopCur = CONST_ONE;
        }
        if (basicBlockLoopCur == 0) {
            break;
        }
        int64_t cacheBufferCountCur = CONST_ONE;
        int64_t resultCacheIDCur = CONST_ZERO;
        if (basicBlockLoopCur != 0) {
            cacheBufferCountCur = CONST_SIXTY_FOUR - static_cast<int64_t>(__builtin_clzl(basicBlockLoopCur));
            resultCacheIDCur = __builtin_popcountll((basicBlockLoopCur - CONST_ONE) ^ basicBlockLoopCur) - CONST_ONE;
        }

        int64_t cTileNumCur = (static_cast<int64_t>(in.ubAllowedSize) - 2 * FLOAT_DTYPE_BYTES) /
                              (CONST_THREE * nTileNumCur + CONST_TWO + cacheBufferCountCur) / FLOAT_DTYPE_BYTES;
        cTileNumCur = cTileNumCur / cTileNumAlignBase * cTileNumAlignBase;

        if ((cTileNumCur < cPerCore && nTileNumCur != nTileNumList[0]) || cTileNumCur <= 0) {
            break;
        }

        cTileNum = cTileNumCur;
        nTileNum = nTileNumCur;
        basicBlockLoop = basicBlockLoopCur;
        resultCacheID = resultCacheIDCur;
        cacheBufferCount = cacheBufferCountCur;
    }
    if (cTileNum <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    out.set_CFactorAlign(static_cast<int32_t>(cTileNum));
    out.set_BasicBlock(static_cast<int32_t>(basicBlockLoop));
    out.set_ResultCacheId(static_cast<int32_t>(resultCacheID));
    out.set_NFactor(static_cast<int32_t>(nTileNum));
    out.set_cacheBufferCount(static_cast<int32_t>(cacheBufferCount));
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
