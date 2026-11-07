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
 * 从 GroupNormGradRegBaseMixTiling::Stage2Tiling() 完整复制提取（含 mode1/mode2 两条路径）。
 * 用法（计算与tilingdata解耦）：调用方组装RaReduceCommonPrepareParam入参——全量UB/全量核/
 * VL/blockSize与dgamma/dbeta两流require直接传入（与kernel侧NlaseReduce::Init口径对齐），预算按
 * kernel实际InitBuffer逐项算准（含DOUBLE/TRIPLE与cache临时行）、仅留UB_RESERVE_BYTES兜底，
 * 两输出顺序复用同一套buffer；NCreduceTiling把计算结果写入RaReduceCommonComputeParam（13字段与
 * ra_reduce_common一一对应，非本mode字段置0），落盘时由NCreduceSetTilingData一次性写入
 * tilingdata（int64→int32窄化收口于此）——计算阶段不直接使用ra_reduce_common结构体。
 * ReduceMode由明确条件分界（mode1不可行时转mode2）；loop/tail类派生量不下发，
 * kernel init参考stage2直接计算。
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// stage4（NC reduce成C）tilingdata：公共字段 + mode1/mode2各自专属字段
// 输入workspace布局为 [N][C] 的 fp32 数据，沿N轴RA reduce得到 [C] 输出
// mode=1：CFactorAlign切C轴 + 核内二分折叠（(N+1)*CFactorAlign 可入允许UB时）
// mode=2：C轴分核 + N轴NFactor分块 + 主块折叠块 + UpdataCache（大N场景，
//         所有核处理同样的N数量，N不分主尾核）
BEGIN_TILING_DATA_DEF(ra_reduce_common)
TILING_DATA_FIELD_DEF(int64_t, N);                 // reduce的N数量（workspace行数）
TILING_DATA_FIELD_DEF(int64_t, C);                 // 输出C总长（workspace行宽）
TILING_DATA_FIELD_DEF(int32_t, CPerCore);          // 主核处理的C数量
TILING_DATA_FIELD_DEF(int32_t, CTailCore);         // 尾核处理的C数量
TILING_DATA_FIELD_DEF(int32_t, coreNum);           // 使用的核数
TILING_DATA_FIELD_DEF(int32_t, CFactorAlign);      // 单次UB处理的C数量（已按块对齐，两mode共用）
TILING_DATA_FIELD_DEF(int32_t, ReduceMode);        // 模式（1/2：mode1不可行时落mode2）
TILING_DATA_FIELD_DEF(int32_t, binaryAddQuotient); // mode1: N>8时二分折叠前半长度
TILING_DATA_FIELD_DEF(int32_t, binaryAddK);        // mode1: N>8时二分折叠层数
TILING_DATA_FIELD_DEF(int32_t, BasicBlock);        // mode2: 主块轮数
TILING_DATA_FIELD_DEF(int32_t, ResultCacheId);     // mode2: cache result索引
TILING_DATA_FIELD_DEF(int32_t, NFactor);           // mode2: 单次N轴切分数量
TILING_DATA_FIELD_DEF(int32_t, cacheBufferCount);  // mode2: UpdataCache层数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ra_reduce_commonOp, ra_reduce_common)

// UB预算兜底字节：stage4与FuseStage共用同一块UB窗口（物理复用），预算按kernel实际InitBuffer逐项
// 算准后仅需留对齐尾差；余量过大（如按半块算）会让CFactorAlign白缩一半、每核C切块数翻倍
constexpr uint32_t UB_RESERVE_BYTES = 1024;

// NCreduceTiling 入参：由调用方（各模板tiling）从公共参数中组装——全量资源与双流require
// 直接传入（与kernel侧NlaseReduce::Init的全量ubSize+双require口径对齐），流数感知的
// 预算切分收敛在NCreduceTiling内部
struct RaReduceCommonPrepareParam {
    int64_t c = 0;               // 输出C长度
    int64_t reduceNCnt = 0;      // reduce的N长度（workspace行数）
    uint32_t elemSize = 4;       // 输出dtype字节数(fp32=4, b16=2)
    uint32_t ubSize = 0;         // 平台全量可用UB大小（内部按实际buffer逐一计入后留固定兜底）
    uint32_t coreNum = 0;        // 全量可用核数（内部按C轴分核决策实际使用核数）
    uint32_t blockSize = 0;      // UB搬运对齐块大小
    uint32_t vectorLenElems = 0; // 矢量寄存器长度（fp32元素数）
    bool isReqDgamma = false;    // dgamma流require开关
    bool isReqDbeta = false;     // dbeta流require开关
};

// NCreduceTiling 计算结果载体：13字段与ra_reduce_common tilingdata一一对应（计算自然类型
// int64，窄化收口在NCreduceSetTilingData）；字段默认初始化为0且tiling对象每请求新建，
// 非本mode字段保持0无须手动置0
struct RaReduceCommonComputeParam {
    int64_t N = 0;                 // reduce的N数量（workspace行数）
    int64_t C = 0;                 // 输出C总长（workspace行宽）
    int64_t CPerCore = 0;          // 主核处理的C数量
    int64_t CTailCore = 0;         // 尾核处理的C数量
    int64_t coreNum = 0;           // 使用的核数
    int64_t CFactorAlign = 0;      // 单次UB处理的C数量（已按块对齐，两mode共用）
    int64_t ReduceMode = 0;        // 模式（1/2：mode1不可行时落mode2）
    int64_t binaryAddQuotient = 0; // mode1: N>8时二分折叠前半长度
    int64_t binaryAddK = 0;        // mode1: N>8时二分折叠层数
    int64_t BasicBlock = 0;        // mode2: 主块轮数
    int64_t ResultCacheId = 0;     // mode2: cache result索引
    int64_t NFactor = 0;           // mode2: 单次N轴切分数量
    int64_t cacheBufferCount = 0;  // mode2: UpdataCache层数
};

// mode1专属tiling：CFactorAlign切C轴 + 核内二分折叠（(N+1)*CFactorAlign可入预算时）。
// ub预算与C轴分核全部内聚：可行（cFactorAlign>=1）才给out整体赋值并锁定ReduceMode=1，
// 不可行直接返回不赋值（out保持构造态，ReduceMode仍为0，由外层按优先级继续尝试mode2）
inline void RAReduceMode1Tiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr int64_t RA_BINARY_ADD_THRESHOLD = 8;
    constexpr int64_t BINARY_ADD_COEF = 2;
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_ZERO = 0;

    const int64_t cTotal = in.c;
    const int64_t reduceNCnt = in.reduceNCnt;

    // ---------- ub预算：全量UB扣固定兜底后块对齐 ----------
    // stage4与FuseStage共用同一块UB窗口（InitBufPool子池与父池同起点、同maxLen，物理复用而非叠加），
    // 故可用整块ubSize，只留UB_RESERVE_BYTES给对齐尾差；kernel侧dgamma/dbeta顺序复用同一套buffer、
    // 与require无关，预算不再按流数均分。
    const uint32_t ubAllowedSize = static_cast<uint32_t>(
        ((static_cast<int64_t>(in.ubSize) - UB_RESERVE_BYTES) / in.blockSize) * in.blockSize);

    // ---------- 可行性：单C元素UB占用（与kernel InitMode1Buffer逐项对应） ======
    //   inQueueDsDb DOUBLE  : 2*(N+1)行 fp32
    //   outQueueReduce DOUBLE: 2行 U
    //   castTmp（仅b16）      : 1行 fp32
    //   foldTmp（N>8）        : ceil((N+7)/8)行 fp32
    int64_t ubSizePerC = CONST_TWO * (reduceNCnt + CONST_ONE) * FLOAT_DTYPE_BYTES +
                         CONST_TWO * static_cast<int64_t>(in.elemSize);
    if (in.elemSize != FLOAT_DTYPE_BYTES) {
        ubSizePerC += FLOAT_DTYPE_BYTES;
    }
    if (reduceNCnt > RA_BINARY_ADD_THRESHOLD) {
        ubSizePerC = ubSizePerC +
                     (reduceNCnt + RA_BINARY_ADD_THRESHOLD - CONST_ONE) / RA_BINARY_ADD_THRESHOLD * FLOAT_DTYPE_BYTES;
    }
    const int64_t cFactor = static_cast<int64_t>(ubAllowedSize) / ubSizePerC;
    // buffer行宽按32B对齐放大（b16最多多15行），按对齐后的行宽复核总量，超出则回退一个对齐步长
    const int64_t cFactorStep = static_cast<int64_t>(in.blockSize) / static_cast<int64_t>(in.elemSize);
    int64_t cFactorAlign = ((cFactor * in.elemSize / in.blockSize) * in.blockSize) / in.elemSize;
    while (cFactorAlign >= CONST_ONE && cFactorAlign * ubSizePerC > static_cast<int64_t>(ubAllowedSize)) {
        cFactorAlign -= cFactorStep;
    }
    if (cFactorAlign < CONST_ONE) {
        return; // mode1不可行：不赋值，交由外层尝试mode2
    }

    // ---------- 分核：C轴分核（主核CPerCore、尾核CTailCore、核数coreNum；每核至少一个对齐块） ----------
    const int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cPerCore = (cTotal + in.coreNum - 1) / in.coreNum;
    cPerCore = (cPerCore < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    const int64_t coreUsed = (cTotal + cPerCore - 1) / cPerCore;
    const int64_t cTailCore = cTotal - cPerCore * (coreUsed - 1);

    // ---------- 赋值：公共切分 + mode1专属（成功才整体写入，非本mode字段保持构造0） ----------
    out.N = reduceNCnt;
    out.C = cTotal;
    out.CPerCore = cPerCore;
    out.CTailCore = cTailCore;
    out.coreNum = coreUsed;
    out.ReduceMode = 1;
    out.CFactorAlign = cFactorAlign;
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
        out.binaryAddQuotient = binaryAddQuotient;
        out.binaryAddK = binaryAddK;
    }
}

// mode2专属tiling（mode1不可行时的大N方案）：C轴分核 + N轴NFactor分块 + 主块折叠块 +
// UpdataCache，从nTileNum候选表从大到小搜索可行切分（cTileNum按128元素粒度对齐）。
// ub预算与C轴分核全部内聚：搜索可行（cTileNum>0）才给out整体赋值并锁定ReduceMode=2，
// 不可行直接返回不赋值（out保持构造态，ReduceMode仍为0）
inline void RAReduceMode2Tiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr int16_t TILE_NUM_BASE_LEN_B32 = 512;
    constexpr int64_t CONST_ZERO = 0;
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_THREE = 3;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    constexpr int64_t CONST_SIXTY_FOUR = 64;

    const int64_t cTotal = in.c;
    const int64_t reduceNCnt = in.reduceNCnt;

    // ---------- ub预算（与mode1同口径：全量UB扣固定兜底，不按require流数均分） ----------
    const uint32_t ubAllowedSize = static_cast<uint32_t>(
        ((static_cast<int64_t>(in.ubSize) - UB_RESERVE_BYTES) / in.blockSize) * in.blockSize);

    // ---------- 分核（与mode1同款，cTileNum对齐基与可行性比较依赖cPerCore） ----------
    const int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cPerCore = (cTotal + in.coreNum - 1) / in.coreNum;
    cPerCore = (cPerCore < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    const int64_t coreUsed = (cTotal + cPerCore - 1) / cPerCore;
    const int64_t cTailCore = cTotal - cPerCore * (coreUsed - 1);

    // ---------- 候选搜索：从大到小取第一个可行切分 ----------
    // CFactorAlign 必须按 UB 块对齐（与 mode1 同一不变式）：kernel 侧 DataCopyPad 的 UB 行距恒为
    // Align(currentCNum×fp32, 32B)，行宽若不块对齐则行距>行宽、逐行越界写坏后续buffer（实测大N +
    // 非对齐CPerCore 时 VEC_ERROR/NO_OUTPUT）。故对齐基向下取块粒度、至少一块。
    const int64_t cTileNumBase = TILE_NUM_BASE_LEN_B32 / FLOAT_DTYPE_BYTES;
    const int64_t cTileNumAlignGran = static_cast<int64_t>(in.blockSize) / FLOAT_DTYPE_BYTES;
    int64_t cTileNumAlignBase = (cPerCore < cTileNumBase) ? cPerCore : cTileNumBase;
    cTileNumAlignBase = (cTileNumAlignBase / cTileNumAlignGran) * cTileNumAlignGran;
    if (cTileNumAlignBase < cTileNumAlignGran) {
        cTileNumAlignBase = cTileNumAlignGran;
    }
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

        // 单C元素的UB占用（与kernel InitMode2Buffer逐项对应）：
        //   inQueueDsDbM2 TRIPLE : 3*nTileNum 行 fp32
        //   outQueueReduceM2 DOUBLE: 2 行 U
        //   cacheBufM2Dg/Db      : 各 (cacheBufferCount+1) 行 fp32（含ReduceSum临时行）
        const int64_t perCRowBytes = FLOAT_DTYPE_BYTES *
                                         (CONST_THREE * nTileNumCur + CONST_TWO * (cacheBufferCountCur + CONST_ONE)) +
                                     CONST_TWO * static_cast<int64_t>(in.elemSize);
        int64_t cTileNumCur = (static_cast<int64_t>(ubAllowedSize) - CONST_TWO * FLOAT_DTYPE_BYTES) / perCRowBytes;
        cTileNumCur = cTileNumCur / cTileNumAlignBase * cTileNumAlignBase;
        // 对齐后按实际行宽复核总量，超出则回退（对齐基恒为块粒度，回退后仍32B对齐）
        while (cTileNumCur > 0 &&
               cTileNumCur * perCRowBytes + CONST_TWO * FLOAT_DTYPE_BYTES > static_cast<int64_t>(ubAllowedSize)) {
            cTileNumCur -= cTileNumAlignBase;
        }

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
        return; // mode2不可行：不赋值
    }

    // ---------- 赋值：公共切分 + mode2专属（成功才整体写入） ----------
    out.N = reduceNCnt;
    out.C = cTotal;
    out.CPerCore = cPerCore;
    out.CTailCore = cTailCore;
    out.coreNum = coreUsed;
    out.ReduceMode = 2;
    out.CFactorAlign = cTileNum;
    out.BasicBlock = basicBlockLoop;
    out.ResultCacheId = resultCacheID;
    out.NFactor = nTileNum;
    out.cacheBufferCount = cacheBufferCount;
}

// NC reduce成C 的公共tiling（外层编排，按优先级逐mode尝试锁定）：
// ①前处理：入参校验 + 两流全关（dx-only）直接返回全0结构体——ComputeParam默认初始化为0，
//   kernel侧按coreNum=0全核早退（无buffer分配无消费，blockDim由其余stage的核数主导）；
// ②RAReduceMode1Tiling：可行则赋值并锁定ReduceMode=1，不可行不赋值；
// ③RAReduceMode2Tiling同款（外层逐个判ReduceMode==0确认尚未锁定才进入下一mode）；
// ④两mode均未锁定（ReduceMode仍为0）报GRAPH_PARAM_INVALID。mode成功才给结构体赋值、
// 失败不赋值，非本mode字段保持构造0（ComputeParam默认初始化+tiling对象每请求新建保证）
inline ge::graphStatus NCreduceTiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    // ---------- 前处理：入参校验 ----------
    if (in.c <= 0 || in.reduceNCnt <= 0 || in.coreNum == 0 || in.blockSize == 0 || in.ubSize == 0 ||
        in.vectorLenElems == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    // ---------- 前处理：两流全关直接返回全0结构体（kernel按coreNum=0全核早退） ----------
    if (!in.isReqDgamma && !in.isReqDbeta) {
        return ge::GRAPH_SUCCESS;
    }

    // ---------- mode1（优先级高）：可行则赋值锁定ReduceMode=1，不可行不赋值保持0 ----------
    if (out.ReduceMode == 0) {
        RAReduceMode1Tiling(in, out);
    }

    // ---------- mode2：mode未锁定（ReduceMode==0）才进入，同款成功赋值/失败不赋值 ----------
    if (out.ReduceMode == 0) {
        RAReduceMode2Tiling(in, out);
    }

    // ---------- 两mode均未锁定：无可行切分 ----------
    if (out.ReduceMode == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

// 计算结果落盘tilingdata：13字段一一写入（N/C同int64直传，其余int64→int32窄化收口于此；
// 调用方计算阶段不直接触碰ra_reduce_common结构体）
inline void NCreduceSetTilingData(ra_reduce_common& out, const RaReduceCommonComputeParam& in)
{
    out.set_N(in.N);
    out.set_C(in.C);
    out.set_CPerCore(static_cast<int32_t>(in.CPerCore));
    out.set_CTailCore(static_cast<int32_t>(in.CTailCore));
    out.set_coreNum(static_cast<int32_t>(in.coreNum));
    out.set_CFactorAlign(static_cast<int32_t>(in.CFactorAlign));
    out.set_ReduceMode(static_cast<int32_t>(in.ReduceMode));
    out.set_binaryAddQuotient(static_cast<int32_t>(in.binaryAddQuotient));
    out.set_binaryAddK(static_cast<int32_t>(in.binaryAddK));
    out.set_BasicBlock(static_cast<int32_t>(in.BasicBlock));
    out.set_ResultCacheId(static_cast<int32_t>(in.ResultCacheId));
    out.set_NFactor(static_cast<int32_t>(in.NFactor));
    out.set_cacheBufferCount(static_cast<int32_t>(in.cacheBufferCount));
}
} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
