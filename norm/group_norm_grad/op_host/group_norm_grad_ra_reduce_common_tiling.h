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
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// stage4（NC reduce成C）tilingdata：由原 gNGKernel2Params 字段改名 stage2->stage4 打包而来
// 输入workspace布局为 [reduceNCnt][C] 的 fp32 数据，沿N轴RA reduce得到 [C] 输出
// mode=1：cFactor切C轴 + 核内二分折叠（reduceNCnt较小时 (reduceNCnt+1)*cFactor 可入UB）
// mode=2：C轴分核 + N轴 nFactor 分块 + 主块折叠块 + UpdataCache（大N场景）
BEGIN_TILING_DATA_DEF(ra_reduce_common)
TILING_DATA_FIELD_DEF(uint32_t, stage4_mode);                      // stage4模式（1/2）
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_factor);                  // mode1: 单次UB处理的C数量(已对齐)
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_block_factor);            // mode1: 主核处理的C数量
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_tail_block_factor);       // mode1: 尾核处理的C数量
TILING_DATA_FIELD_DEF(uint32_t, stage4_core_used);                 // stage4使用的核数
TILING_DATA_FIELD_DEF(uint32_t, stage4_binary_add_quotient);       // mode1: N>8时的二分折叠前半长度
TILING_DATA_FIELD_DEF(uint32_t, stage4_binary_add_k);              // mode1: N>8时的二分折叠层数
TILING_DATA_FIELD_DEF(uint32_t, stage4_c_num_mode2_per_core);      // mode2: 预留
TILING_DATA_FIELD_DEF(uint32_t, stage4_tail_c_num_mode2_per_core); // mode2: 预留
TILING_DATA_FIELD_DEF(int32_t, stage4_reduce_n_cnt);               // reduce的N数量(workspace行数)
TILING_DATA_FIELD_DEF(int32_t, stage4_loop_cnt);                   // mode1: 预留
TILING_DATA_FIELD_DEF(int32_t, stage4_factor_n);                   // mode1: 预留
TILING_DATA_FIELD_DEF(int32_t, stage4_c_factor_mode2);             // mode2: 单次UB处理的C数量(cTileNum)
TILING_DATA_FIELD_DEF(int32_t, stage4_c_loop_main_block);          // mode2: 主核C满块数
TILING_DATA_FIELD_DEF(int32_t, stage4_c_tail_main_block);          // mode2: 主核C尾块
TILING_DATA_FIELD_DEF(int32_t, stage4_c_loop_tail_block);          // mode2: 尾核C满块数
TILING_DATA_FIELD_DEF(int32_t, stage4_c_tail_tail_block);          // mode2: 尾核C尾块
TILING_DATA_FIELD_DEF(int32_t, stage4_n_factor_mode2);             // mode2: 单次处理的N数量(nTileNum)
TILING_DATA_FIELD_DEF(int32_t, stage4_n_loop);                     // mode2: 主块轮数(basicBlockLoop)
TILING_DATA_FIELD_DEF(int32_t, stage4_n_main_fold_count);          // mode2: 折叠块数
TILING_DATA_FIELD_DEF(int32_t, stage4_n_tail);                     // mode2: N方向尾块
TILING_DATA_FIELD_DEF(int32_t, stage4_cache_buffer_count);         // mode2: UpdataCache层数
TILING_DATA_FIELD_DEF(int32_t, stage4_result_cache_id);            // mode2: cache result索引
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ra_reduce_commonOp, ra_reduce_common)

// NCreduceTiling 入参：由调用方（各模板tiling）从公共参数中组装
struct RaReduceCommonParam {
    int64_t c = 0;          // 输出C长度
    int64_t reduceNCnt = 0; // reduce的N长度（workspace行数）
    uint32_t elemSize = 4;  // 输出dtype字节数(fp32=4, b16=2)
    uint32_t ubSizePlatForm = 0;
    uint32_t coreNum = 0;
    uint32_t blockSize = 0;
};

// NC reduce成C 的公共tiling：完整复制自 GroupNormGradRegBaseMixTiling::Stage2Tiling()
// （mode1路径）与 Stage2Mode2Tiling()（mode2路径），逻辑保持一致
inline ge::graphStatus NCreduceTiling(const RaReduceCommonParam& in, ra_reduce_common& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr uint32_t SPLIT_COUNT = 2;     // UB预算对半切（与原逻辑一致）
    constexpr uint32_t DOUBLE_BUFFER = 2;   // UB预算再对半切（与原逻辑一致）
    constexpr int64_t SCALE_COEF_EIGHT = 8; // RA二分折叠阈值
    constexpr int64_t RA_BINARY_ADD_THRESHOLD = 8;
    constexpr int64_t BINARY_ADD_COEF = 2;
    constexpr int64_t CONST_FOUR = 4;
    // Stage2Mode2Tiling 常量（与原逻辑一致）
    constexpr int16_t ALIGN_FACTOR_BASE_BYTE_LEN = 128;
    constexpr int16_t TILE_NUM_BASE_LEN_B32 = 512;
    constexpr int64_t CONST_ZERO = 0;
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_THREE = 3;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    constexpr int64_t CONST_SIXTY_FOUR = 64;

    if (in.c <= 0 || in.reduceNCnt <= 0 || in.coreNum == 0 || in.blockSize == 0 || in.ubSizePlatForm == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    int64_t reduceNCnt = in.reduceNCnt;
    int64_t cTotal = in.c;
    int64_t cBlockFactor = 0;
    int64_t coreUsed = 0;
    // UB可用空间：与原Stage2Tiling保持一致的预留比例
    size_t ubCanUseSize = (((in.ubSizePlatForm / SPLIT_COUNT / DOUBLE_BUFFER) / in.blockSize) * in.blockSize);
    // 每个C元素占用UB：输入(reduceNCnt+1)行fp32 + 1行fp32 + 输出elemSize字节
    auto ubSizePerC = (reduceNCnt + 1) * FLOAT_DTYPE_BYTES + FLOAT_DTYPE_BYTES + in.elemSize;
    if (reduceNCnt > SCALE_COEF_EIGHT) {
        ubSizePerC = ubSizePerC + (reduceNCnt + SCALE_COEF_EIGHT - 1) / SCALE_COEF_EIGHT * FLOAT_DTYPE_BYTES;
    }
    if (ubSizePerC <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    int64_t cFactor = static_cast<int64_t>(ubCanUseSize) / ubSizePerC;
    // 与原逻辑一致：cFactor按elemSize粒度对齐，对齐后<1则落mode2
    int64_t cFactorAlign = ((cFactor * in.elemSize / in.blockSize) * in.blockSize) / in.elemSize;
    if (cFactorAlign >= 1) {
        // ---------------- mode1：复制自 Stage2Tiling() mode1 路径 ----------------
        out.set_stage4_mode(1);
        // 核切分：每核至少一个对齐块
        int64_t theLeastAPerCore = in.blockSize / in.elemSize;
        cBlockFactor = (cTotal + in.coreNum - 1) / in.coreNum;
        cBlockFactor = (cBlockFactor < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
        coreUsed = (cTotal + cBlockFactor - 1) / cBlockFactor;
        int64_t cTailBlockFactor = cTotal - cBlockFactor * (coreUsed - 1);
        out.set_stage4_c_factor(static_cast<uint32_t>(cFactorAlign));
        out.set_stage4_c_block_factor(static_cast<uint32_t>(cBlockFactor));
        out.set_stage4_c_tail_block_factor(static_cast<uint32_t>(cTailBlockFactor));
        out.set_stage4_core_used(static_cast<uint32_t>(coreUsed));
        // 二分折叠参数（reduceNCnt<=8时kernel走逐行累加路径，不使用该参数）
        out.set_stage4_binary_add_quotient(0);
        out.set_stage4_binary_add_k(0);
        if (reduceNCnt > RA_BINARY_ADD_THRESHOLD) {
            int64_t binaryAddQuotient = RA_BINARY_ADD_THRESHOLD;
            while (binaryAddQuotient < reduceNCnt) {
                binaryAddQuotient *= BINARY_ADD_COEF;
            }
            binaryAddQuotient /= BINARY_ADD_COEF;
            int64_t binaryAddNum = binaryAddQuotient / RA_BINARY_ADD_THRESHOLD;
            int64_t binaryAddK = 0;
            int64_t curBinaryAddNum = 1;
            while (curBinaryAddNum < binaryAddNum) {
                binaryAddK++;
                curBinaryAddNum *= BINARY_ADD_COEF;
            }
            out.set_stage4_binary_add_quotient(static_cast<uint32_t>(binaryAddQuotient));
            out.set_stage4_binary_add_k(static_cast<uint32_t>(binaryAddK));
        }
        out.set_stage4_reduce_n_cnt(static_cast<int32_t>(reduceNCnt));
        return ge::GRAPH_SUCCESS;
    }
    // ---------------- mode2：完整复制自 Stage2Mode2Tiling() ----------------
    out.set_stage4_mode(2);
    const uint32_t dTypeSize = FLOAT_DTYPE_BYTES;
    int16_t blockLenFp32 = in.blockSize / dTypeSize;
    int64_t cBlockFactorBase = ALIGN_FACTOR_BASE_BYTE_LEN / dTypeSize;
    int64_t cBlockFactorAlignBase = ALIGN_FACTOR_BASE_BYTE_LEN / dTypeSize;
    if (cTotal <= blockLenFp32) {
        cBlockFactorBase = blockLenFp32;
        cBlockFactorAlignBase = blockLenFp32;
    }
    cBlockFactor = (cTotal + in.coreNum - 1) / in.coreNum;
    cBlockFactor = (cBlockFactor + cBlockFactorAlignBase - 1) / cBlockFactorAlignBase * cBlockFactorAlignBase;
    cBlockFactor = std::max(cBlockFactorBase, cBlockFactor);
    coreUsed = (cTotal + cBlockFactor - 1) / cBlockFactor;
    int64_t cTileBlockFactor = cTotal - (coreUsed - 1) * cBlockFactor;
    int64_t cTileNumBase = TILE_NUM_BASE_LEN_B32 / dTypeSize;
    if (cTileNumBase > cBlockFactor) {
        cTileNumBase = cBlockFactor;
    }

    int64_t cTileNum = 0;
    int64_t nTileNum = 0;
    int64_t basicBlockLoop = 0;
    int64_t mainFoldCount = 0;
    int64_t nTail = 0;
    int64_t cacheBufferCount = 1;
    int64_t resultCacheID = 0;
    int64_t cLoopMain = 0;
    int64_t cTailMain = 0;
    int64_t cLoopTail = 0;
    int64_t cTailTail = 0;
    std::vector<int64_t> nTileNumList = {128, 256, 512, 1024, 2048, 4096};
    for (const int64_t& nTileNumPossible : nTileNumList) {
        int64_t nTileNumCur = nTileNumPossible;
        int64_t nLoop = reduceNCnt / nTileNumCur;
        int64_t nTotalLoop = (reduceNCnt + nTileNumCur - 1) / nTileNumCur;
        nTail = reduceNCnt - nLoop * nTileNumCur;
        int64_t basicBlockLoopCur = CONST_ZERO;
        if (nTotalLoop > CONST_FOUR) {
            int64_t num = nTotalLoop - CONST_ONE;
            int64_t pow = CONST_SIXTY_THREE - static_cast<int64_t>(__builtin_clzl(num));
            basicBlockLoopCur = (CONST_ONE << pow);
        } else if (nTotalLoop > CONST_TWO) {
            basicBlockLoopCur = CONST_TWO;
        } else if (nTotalLoop > CONST_ONE) {
            basicBlockLoopCur = CONST_ONE;
        }
        if (basicBlockLoopCur == 0) {
            break;
        }
        int64_t mainFoldCountCur = nLoop - basicBlockLoopCur;
        int64_t cacheBufferCountCur = CONST_ONE;
        int64_t resultCacheIDCur = CONST_ZERO;
        if (basicBlockLoopCur != 0) {
            cacheBufferCountCur = CONST_SIXTY_FOUR - static_cast<int64_t>(__builtin_clzl(basicBlockLoopCur));
            resultCacheIDCur = __builtin_popcountll((basicBlockLoopCur - CONST_ONE) ^ basicBlockLoopCur) - CONST_ONE;
        }

        int64_t cTileNumCur = (in.ubSizePlatForm - 2 * FLOAT_DTYPE_BYTES) /
                              (CONST_THREE * nTileNumCur + CONST_TWO + cacheBufferCountCur) / FLOAT_DTYPE_BYTES;
        cTileNumCur = cTileNumCur / cTileNumBase * cTileNumBase;

        if ((cTileNumCur < cBlockFactor && nTileNumCur != nTileNumList[0]) || cTileNumCur <= 0) {
            break;
        }

        cLoopMain = (cBlockFactor + cTileNumCur - 1) / cTileNumCur;
        cTailMain = cBlockFactor - (cLoopMain - 1) * cTileNumCur;
        cLoopTail = (cTileBlockFactor + cTileNumCur - 1) / cTileNumCur;
        cTailTail = cTileBlockFactor - (cLoopTail - 1) * cTileNumCur;

        cTileNum = cTileNumCur;
        nTileNum = nTileNumCur;
        basicBlockLoop = basicBlockLoopCur;
        mainFoldCount = mainFoldCountCur;
        cacheBufferCount = cacheBufferCountCur;
        resultCacheID = resultCacheIDCur;
    }
    if (cTileNum <= 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    out.set_stage4_mode(2);
    out.set_stage4_c_factor(0);
    out.set_stage4_c_block_factor(static_cast<uint32_t>(cBlockFactor));
    out.set_stage4_c_tail_block_factor(static_cast<uint32_t>(cTileBlockFactor));
    out.set_stage4_core_used(static_cast<uint32_t>(coreUsed));
    out.set_stage4_c_factor_mode2(static_cast<int32_t>(cTileNum));
    out.set_stage4_c_loop_main_block(static_cast<int32_t>(cLoopMain));
    out.set_stage4_c_tail_main_block(static_cast<int32_t>(cTailMain));
    out.set_stage4_c_loop_tail_block(static_cast<int32_t>(cLoopTail));
    out.set_stage4_c_tail_tail_block(static_cast<int32_t>(cTailTail));
    out.set_stage4_n_factor_mode2(static_cast<int32_t>(nTileNum));
    out.set_stage4_n_loop(static_cast<int32_t>(basicBlockLoop));
    out.set_stage4_n_main_fold_count(static_cast<int32_t>(mainFoldCount));
    out.set_stage4_n_tail(static_cast<int32_t>(nTail));
    out.set_stage4_cache_buffer_count(static_cast<int32_t>(cacheBufferCount));
    out.set_stage4_result_cache_id(static_cast<int32_t>(resultCacheID));
    return ge::GRAPH_SUCCESS;
}
// stage4能力判定接口：NC reduce存在可行切分（mode1或mode2任一路径可行）
inline bool NCreduceIsCapable(const RaReduceCommonParam& in)
{
    ra_reduce_common probe;
    return NCreduceTiling(in, probe) == ge::GRAPH_SUCCESS;
}

} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
