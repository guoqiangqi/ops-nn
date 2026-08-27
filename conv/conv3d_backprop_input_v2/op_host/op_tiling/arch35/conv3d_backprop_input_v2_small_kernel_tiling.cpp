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
 * \file conv3d_backprop_input_v2_small_kernel_tiling.cpp
 * \brief small kernel tiling template: baseM/baseN/baseK physical block, dynamic M/N core split
 */

#include <map>
#include <numeric>
#include <log/log.h>
#include "error_util.h"
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv3d_backprop_input_v2_small_kernel_tiling.h"

namespace {
constexpr uint8_t ENABLE_SMALL_KERNEL = 4;
constexpr uint8_t REVERSE_ONLY = 2;
constexpr uint8_t NO_SPLIT_KERNEL = 0;
constexpr int32_t SMALL_KERNEL_CORE_NUM = 8;
constexpr uint64_t SMALL_KERNEL_COMPUTE_THRESHOLD = 144 * 2048 * 2048;
constexpr uint64_t CORE_SCORE_TAIL_WEIGHT = 1000;
constexpr uint64_t CORE_SCORE_IDLE_WEIGHT = 10;
constexpr uint64_t NDDMA_LOOP_SIZE_LIMIT = 1UL << 20;
constexpr uint64_t NDDMA_SRC_STRIDE_LIMIT = 1UL << 40;
constexpr uint64_t LOAD2D_STEP_LIMIT = 255;
// 当前 full-N Mmad 流水仅在 N 不超过两个分形时支持 K 轴分段累加；
// 更宽的 N tile 必须让完整 K 同时放入 L0A/L0B，避免跨 K 段复用 L0C。
constexpr uint64_t SMALL_KERNEL_SEGMENTED_K_MAX_N_BLOCKS = 2;
constexpr uint64_t GATHER_OFFSET_LIMIT = 1UL << 16;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2SmallKernelTiling::IsCapable()
{
    if (!CheckSmallKernelEnable()) {
        return false;
    }

    // Small-kernel 当前按 8 个 AIC 做负载均衡和基本块选择，需在查询知识库和计算 tiling 前统一核数口径。
    coreNum_ = std::min(coreNum_, SMALL_KERNEL_CORE_NUM);

    uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(tilingRunInfo_.n0));
    if (cinAlign > MAX_BASE_MN) {
        return false;
    }

    // group small-kernel 暂不复用知识库 tiling。
    if (runInfo_.groups == 1 && Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        tilingData_.set_coreNum(std::min(tilingData_.get_coreNum(), static_cast<uint64_t>(coreNum_)));
        isGetTilingFromRepo = true;
    }
    return true;
}

ge::graphStatus Conv3DDXV2SmallKernelTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable small kernel tiling");
    tilingRunInfo_.enableSmallKernel = true;

    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: SmallKernel get tiling from knowledge_tiling success.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    CoreTilingParams coreParams;
    L0TilingParams l0Params;
    SetSmallKernelCoreInfo(coreParams, l0Params);
    if (coreParams.singleCoreM == 0 || coreParams.singleCoreCin == 0 || l0Params.baseM == 0 || l0Params.baseN == 0) {
        OP_LOGD(context_->GetNodeName(), "Small kernel has no valid M/N candidate; continue with another template.");
        return ge::GRAPH_PARAM_INVALID;
    }

    InitBaseMNK(l0Params);

    L1TilingParams l1Params;
    Conv3DDXV2InnerProductTiling::InitL1Params(l1Params, l0Params);

    CalStepK(l1Params, l0Params);

    SetTilingCondition(coreParams, l1Params, l0Params);
    if (!Conv3DDXV2InnerProductTiling::CheckVectorCoreNum()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "check vector coreNum failed.");
        return ge::GRAPH_FAILED;
    }
    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    Conv3DDXV2InnerProductTiling::PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2SmallKernelTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.cl0Pbuffer = DB_OFF;

    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;

    InitSmallKernelL0ABTiling(l0Params, kTotal);
}

void Conv3DDXV2SmallKernelTiling::InitSmallKernelL0ABTiling(L0TilingParams& l0Params, uint64_t kTotal) const
{
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;

    auto calcMaxBaseK = [this, &l0Params, kTotal]() -> uint32_t {
        uint32_t maxBaseKByL0a = static_cast<uint32_t>(platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ /
                                                       l0Params.baseM);
        uint32_t maxBaseKByL0b = static_cast<uint32_t>(platformInfo_.l0_ab_size / l0Params.bl0Pbuffer / dtypeByteL0b_ /
                                                       l0Params.baseN);
        uint32_t maxBaseK = std::min({maxBaseKByL0a, maxBaseKByL0b, static_cast<uint32_t>(kTotal)});
        maxBaseK = std::max(maxBaseK / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0;
        maxBaseK = std::min(maxBaseK, static_cast<uint32_t>(kTotal));
        return maxBaseK == 0 ? tilingRunInfo_.k0 : maxBaseK;
    };

    l0Params.baseK = calcMaxBaseK();

    uint32_t kIter = static_cast<uint32_t>(Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(l0Params.baseK)));
    if (kIter >= TWO_U32) {
        // 开启DB前校验: DB后L0a/L0b至少需容纳k0, 否则calcMaxBaseK内强制对齐k0会导致L0溢出
        uint32_t maxBaseKByL0aDb = static_cast<uint32_t>(platformInfo_.l0_ab_size / DB_ON / dtypeByteL0a_ /
                                                         l0Params.baseM);
        uint32_t maxBaseKByL0bDb = static_cast<uint32_t>(platformInfo_.l0_ab_size / DB_ON / dtypeByteL0b_ /
                                                         l0Params.baseN);
        if (maxBaseKByL0aDb >= tilingRunInfo_.k0 && maxBaseKByL0bDb >= tilingRunInfo_.k0) {
            l0Params.al0Pbuffer = DB_ON;
            l0Params.bl0Pbuffer = DB_ON;
            l0Params.baseK = calcMaxBaseK();
        }
    }
}

void Conv3DDXV2SmallKernelTiling::SetSmallKernelCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    enableA1Db_ = false;
    coreParams.singleCoreDin = ONE_U32;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);

    uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(tilingRunInfo_.n0));
    if (cinAlign == 0) {
        coreParams.singleCoreM = 0;
        l0Params.baseM = 0;
        return;
    }
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d * runInfo_.real_g;
    uint64_t coreNum = static_cast<uint64_t>(coreNum_);
    uint64_t m0 = static_cast<uint64_t>(tilingRunInfo_.m0);
    if (batchDepth == 0 || coreNum == 0 || m0 == 0) {
        coreParams.singleCoreM = 0;
        l0Params.baseM = 0;
        return;
    }

    uint64_t maxM = std::min(hwI, static_cast<uint64_t>(MAX_BASE_MN));
    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;
    // 分段 K 使用 L0A/L0B ping/pong。除容量合法外，限制 M 上界以保证 FP16 等场景的 DB baseK
    // 至少达到常规 Conv tiling 使用的 64B/dtype 基本块，避免 baseM 过大把 baseK 挤压为单个分形。
    uint64_t maxMBySegmentedKL0aDb = UINT64_MAX;
    if (kTotal > tilingRunInfo_.k0) {
        if (dtypeByteL0a_ == 0) {
            maxMBySegmentedKL0aDb = 0;
        } else {
            uint64_t l0aElementsPerDbBuffer = platformInfo_.l0_ab_size / DB_ON / dtypeByteL0a_;
            maxMBySegmentedKL0aDb = Ops::Base::FloorAlign(
                l0aElementsPerDbBuffer / (static_cast<uint64_t>(tilingRunInfo_.k0) + 1), m0);

            if (runInfo_.groups == 1) {
                // 只有空间维已经需要多轮、且 N 维不止一个分形时，才用更小的 M 换取更大的 K。
                // 单 N 分形没有额外的 N 维并行度，缩小 M 会直接增加 Fixpipe 和 M 工作块数量；
                // 此时即使 K 循环减少，实测也可能因块级开销占优而劣化，因此保留较大的 M。
                uint64_t spatialWork = batchDepth != 0 && hwI > UINT64_MAX / batchDepth ? UINT64_MAX : hwI * batchDepth;
                uint64_t spatialWorkPerCore = Ops::Base::CeilDiv(spatialWork, coreNum);
                bool hasMultipleNBlocks = cinAlign > static_cast<uint64_t>(tilingRunInfo_.n0);
                uint64_t preferredKBlockBytes = spatialWorkPerCore > MAX_BASE_MN && hasMultipleNBlocks ?
                                                    BASIC_BLOCK_SIZE_128 :
                                                    BASIC_BLOCK_SIZE_64;
                uint64_t preferredBaseK = std::max(static_cast<uint64_t>(tilingRunInfo_.k0),
                                                   preferredKBlockBytes / std::max(dtypeByteL0b_, ONE_U32));
                if (kTotal > preferredBaseK) {
                    uint64_t maxMByPreferredBaseK = Ops::Base::FloorAlign(l0aElementsPerDbBuffer / preferredBaseK, m0);
                    maxMBySegmentedKL0aDb = std::min(maxMBySegmentedKL0aDb, maxMByPreferredBaseK);
                }
            }
        }
    }
    struct CoreMNCandidate {
        uint64_t singleCoreM = 0;
        uint64_t singleCoreN = 0;
        uint64_t nDim = 0;
        uint64_t activeCoreNum = 0;
        uint64_t l1LoadCost = UINT64_MAX;
        uint64_t totalCnt = UINT64_MAX;
        uint64_t l0cUse = 0;
        uint64_t baseK = 0;
        uint64_t kIter = UINT64_MAX;
        bool enableA1Db = false;
        bool valid = false;
    };

    CoreMNCandidate best;
    auto saturatingMul = [](uint64_t lhs, uint64_t rhs) {
        return lhs == 0 || rhs <= UINT64_MAX / lhs ? lhs * rhs : UINT64_MAX;
    };
    auto saturatingAdd = [](uint64_t lhs, uint64_t rhs) { return rhs <= UINT64_MAX - lhs ? lhs + rhs : UINT64_MAX; };
    auto updateCandidate = [&](uint64_t requestedNDim) {
        uint64_t singleCoreN = Ops::Base::CeilAlign(Ops::Base::CeilDiv(cinAlign, requestedNDim),
                                                    static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t nDim = Ops::Base::CeilDiv(cinAlign, singleCoreN);
        uint64_t maxSingleCoreMByL0C = CalcSmallKernelMaxMByL0C(singleCoreN, l0Params.cl0Pbuffer);
        if (kTotal > tilingRunInfo_.k0) {
            if (dtypeByteL0b_ == 0 ||
                platformInfo_.l0_ab_size / DB_ON / dtypeByteL0b_ / singleCoreN <= tilingRunInfo_.k0) {
                return;
            }
            maxSingleCoreMByL0C = std::min(maxSingleCoreMByL0C, maxMBySegmentedKL0aDb);
        }
        bool requireFullKInL0 = runInfo_.groups == 1 &&
                                singleCoreN > SMALL_KERNEL_SEGMENTED_K_MAX_N_BLOCKS * tilingRunInfo_.n0;
        if (requireFullKInL0) {
            if (kTotal == 0 || dtypeByteL0a_ == 0 || dtypeByteL0b_ == 0) {
                return;
            }
            uint64_t maxNByFullK = platformInfo_.l0_ab_size / kTotal / dtypeByteL0b_;
            if (singleCoreN > maxNByFullK) {
                return;
            }
            uint64_t maxMByFullK = Ops::Base::FloorAlign(platformInfo_.l0_ab_size / kTotal / dtypeByteL0a_,
                                                         static_cast<uint64_t>(tilingRunInfo_.m0));
            maxSingleCoreMByL0C = std::min(maxSingleCoreMByL0C, maxMByFullK);
        }
        uint64_t maxSingleCoreM = std::min(
            {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_OFF), CalcMaxSingleCoreMByL1(maxM, DB_OFF, singleCoreN)});
        if (maxSingleCoreM < m0) {
            return;
        }

        bool candidateEnableA1Db = false;
        uint64_t singleCoreM = SelectSmallKernelCoreMWithBuffering(
            hwI, batchDepth * nDim, coreNum, m0, maxM, maxSingleCoreMByL0C, singleCoreN, candidateEnableA1Db);
        if (singleCoreM < m0) {
            return;
        }

        uint64_t mCnt = Ops::Base::CeilDiv(hwI, singleCoreM);
        uint64_t fCut = batchDepth * mCnt;
        uint64_t totalCnt = fCut * nDim;
        uint64_t activeCoreNum = std::min(coreNum, totalCnt);

        // 搬运估算：A1 每轮计算搬一次；B1 仅在每核首次计算或 basicIdx += usedCoreNum 后 nIdx 改变时重载
        // 相邻轮次相差 activeCoreNum：若其为 nDim 的倍数，每核始终复用同一块 B1；否则每轮 nIdx都变化
        uint64_t bReloadCnt = activeCoreNum % nDim == 0 ? activeCoreNum : totalCnt;
        uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
        uint64_t weightCoeff = kernelHW == ONE_U64 ? ONE_U64 : (kernelHW > 9 ? 6 : 4);
        uint64_t aLoadCost = saturatingMul(CalcSmallKernelA1Size(singleCoreM), totalCnt);
        uint64_t bTileSize = saturatingMul(saturatingMul(kTotal, singleCoreN), dtypeByteL0b_);
        uint64_t bLoadCost = saturatingMul(saturatingMul(bTileSize, weightCoeff), bReloadCnt);
        uint64_t l1LoadCost = saturatingAdd(aLoadCost, bLoadCost);
        uint64_t l0cUse = Ops::Base::CeilAlign(singleCoreM, m0) * singleCoreN * dtypeByteL0c_;

        // 使用与最终 tiling 完全相同的容量计算记录候选 baseK/kIter，便于核对 M/N 选择后的真实 K 分块。
        L0TilingParams candidateL0Params = l0Params;
        candidateL0Params.baseM = static_cast<uint32_t>(Ops::Base::CeilAlign(singleCoreM, m0));
        candidateL0Params.baseN = static_cast<uint32_t>(singleCoreN);
        InitSmallKernelL0ABTiling(candidateL0Params, kTotal);
        uint64_t kIter = Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(candidateL0Params.baseK));

        bool isBetter = !best.valid || activeCoreNum > best.activeCoreNum ||
                        (activeCoreNum == best.activeCoreNum && l1LoadCost < best.l1LoadCost) ||
                        (activeCoreNum == best.activeCoreNum && l1LoadCost == best.l1LoadCost &&
                         totalCnt < best.totalCnt) ||
                        (activeCoreNum == best.activeCoreNum && l1LoadCost == best.l1LoadCost &&
                         totalCnt == best.totalCnt && l0cUse > best.l0cUse) ||
                        (activeCoreNum == best.activeCoreNum && l1LoadCost == best.l1LoadCost &&
                         totalCnt == best.totalCnt && l0cUse == best.l0cUse && singleCoreN > best.singleCoreN);
        if (isBetter) {
            best = {singleCoreM, singleCoreN,
                    nDim,        activeCoreNum,
                    l1LoadCost,  totalCnt,
                    l0cUse,      candidateL0Params.baseK,
                    kIter,       candidateEnableA1Db,
                    true};
        }
    };

    if (runInfo_.groups == 1 && runInfo_.filterFormat != ge::FORMAT_FRACTAL_Z) {
        uint64_t maxNDim = std::min(coreNum, cinAlign / static_cast<uint64_t>(tilingRunInfo_.n0));
        for (uint64_t nDim = ONE_U64; nDim <= maxNDim; ++nDim) {
            updateCandidate(nDim);
        }
    } else {
        // FRACTAL_Z 的 GM->L1 路径当前按完整 B 矩阵连续搬运，只允许 full-N。
        updateCandidate(ONE_U64);
    }

    if (!best.valid) {
        coreParams.singleCoreM = 0;
        coreParams.singleCoreCin = 0;
        l0Params.baseM = 0;
        l0Params.baseN = 0;
        return;
    }

    enableA1Db_ = best.enableA1Db;
    coreParams.singleCoreM = best.singleCoreM;
    coreParams.singleCoreCin = static_cast<uint32_t>(best.singleCoreN);
    l0Params.baseM = static_cast<uint32_t>(Ops::Base::CeilAlign(best.singleCoreM, m0));
    l0Params.baseN = static_cast<uint32_t>(best.singleCoreN);
    OP_LOGD(opName_,
            "Small-kernel selected mDim/nDim through core utilization and L1 load cost: singleCoreM=%lu, "
            "singleCoreN=%lu, baseK=%lu, kIter=%lu, nDim=%lu, activeCoreNum=%lu, l1LoadCost=%lu, l0cUse=%lu.",
            best.singleCoreM, best.singleCoreN, best.baseK, best.kIter, best.nDim, best.activeCoreNum, best.l1LoadCost,
            best.l0cUse);
}

uint64_t Conv3DDXV2SmallKernelTiling::SelectSmallKernelCoreMWithBuffering(uint64_t hwI, uint64_t batchDepth,
                                                                          uint64_t coreNum, uint64_t m0, uint64_t maxM,
                                                                          uint64_t maxSingleCoreMByL0C,
                                                                          uint64_t singleCoreCin,
                                                                          bool& enableA1Db) const
{
    enableA1Db = false;
    uint64_t bestSingleCoreM = SelectSmallKernelCoreM(hwI, batchDepth, coreNum, m0,
                                                      std::min({maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_OFF),
                                                                CalcMaxSingleCoreMByL1(maxM, DB_OFF, singleCoreCin)}));
    if (bestSingleCoreM < m0) {
        return 0;
    }
    bool hasGroupChannelWiseData = runInfo_.groups > 1 &&
                                   (hasBiasFlag_ ||
                                    (hasScaleFlag_ &&
                                     runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)));
    if (hasGroupChannelWiseData) {
        enableA1Db = false;
        return bestSingleCoreM;
    }
    uint64_t baseMCnt = Ops::Base::CeilDiv(hwI, bestSingleCoreM);
    uint64_t baseTotalCnt = batchDepth * baseMCnt;
    uint64_t baseUsedCoreNum = std::min(baseTotalCnt, coreNum);
    uint64_t baseCalRound = baseUsedCoreNum == 0 ? 0 : baseTotalCnt / baseUsedCoreNum;
    uint64_t baseTailCnt = baseUsedCoreNum == 0 ? 0 : baseTotalCnt - baseCalRound * baseUsedCoreNum;
    enableA1Db = baseCalRound > ONE_U64 || baseTailCnt > 0;
    if (!enableA1Db) {
        return bestSingleCoreM;
    }
    uint64_t maxSingleCoreMByDb = std::min(
        {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_ON), CalcMaxSingleCoreMByL1(maxM, DB_ON, singleCoreCin)});
    if (maxSingleCoreMByDb < m0) {
        enableA1Db = false;
        return bestSingleCoreM;
    }
    uint64_t dbSingleCoreM = SelectSmallKernelCoreM(hwI, batchDepth, coreNum, m0, maxSingleCoreMByDb);
    if (dbSingleCoreM < m0) {
        enableA1Db = false;
        return bestSingleCoreM;
    }
    return dbSingleCoreM;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelMaxMByL0C(uint64_t cinAlign, uint32_t cl0Pbuffer) const
{
    const uint64_t m0 = tilingRunInfo_.m0;
    const uint64_t floatSize = ge::GetSizeByDataType(ge::DT_FLOAT);
    if (cinAlign == 0 || m0 == 0 || cl0Pbuffer == 0 || floatSize == 0) {
        return 0;
    }
    uint64_t l0cElementCount = platformInfo_.l0_c_size / cl0Pbuffer / floatSize;
    return (l0cElementCount / cinAlign / m0) * m0;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelMaxMByL0A(uint32_t al0Pbuffer) const
{
    bool isA16W8 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                   static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_INT8);
    if (!isA16W8) {
        return UINT64_MAX;
    }
    const uint64_t k0 = tilingRunInfo_.k0;
    const uint64_t m0 = tilingRunInfo_.m0;
    if (k0 == 0 || m0 == 0 || al0Pbuffer == 0 || dtypeByteL0a_ == 0) {
        return 0;
    }
    uint64_t maxBaseM = platformInfo_.l0_ab_size / (k0 * dtypeByteL0a_ * al0Pbuffer);
    return maxBaseM / m0 * m0;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelCandidateM(uint64_t hwI, uint64_t mCnt, uint64_t maxMByBuffer,
                                                                uint64_t m0) const
{
    if (hwI == 0 || mCnt == 0 || m0 == 0 || runInfo_.dedx_w == 0 || maxMByBuffer < m0) {
        return 0;
    }
    uint64_t candidate = Ops::Base::CeilAlign(Ops::Base::CeilDiv(hwI, mCnt), m0);
    candidate = std::min({candidate, hwI, static_cast<uint64_t>(MAX_BASE_MN), maxMByBuffer});
    if (candidate < m0) {
        return 0;
    }
    uint64_t alignedWi = std::max(candidate / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
    if (alignedWi >= m0 && Ops::Base::CeilDiv(hwI, alignedWi) == Ops::Base::CeilDiv(hwI, candidate)) {
        candidate = alignedWi;
    }
    return Ops::Base::FloorAlign(std::min(candidate, maxMByBuffer), m0);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelCoreScore(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum,
                                                               uint64_t singleCoreM) const
{
    if (singleCoreM == 0 || batchDepth == 0 || coreNum == 0) {
        return UINT64_MAX;
    }
    uint64_t totalCnt = batchDepth * Ops::Base::CeilDiv(hwI, singleCoreM);
    uint64_t usedCoreNum = std::min(totalCnt, coreNum);
    if (usedCoreNum == 0) {
        return UINT64_MAX;
    }
    uint64_t calRound = totalCnt / usedCoreNum;
    uint64_t tailCnt = totalCnt - calRound * usedCoreNum;
    return tailCnt * CORE_SCORE_TAIL_WEIGHT + (coreNum - usedCoreNum) * CORE_SCORE_IDLE_WEIGHT + calRound;
}

uint64_t Conv3DDXV2SmallKernelTiling::SelectSmallKernelCoreM(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum,
                                                             uint64_t m0, uint64_t maxMByBuffer) const
{
    if (hwI == 0 || batchDepth == 0 || coreNum == 0 || m0 == 0 || maxMByBuffer < m0) {
        return 0;
    }
    uint64_t idealMCnt = std::max(coreNum / batchDepth, ONE_U64);
    uint64_t minMCnt = std::max(idealMCnt / 2, ONE_U64);
    uint64_t maxMCnt = std::min(Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(BASIC_BLOCK_SIZE_64)), idealMCnt * 2);
    uint64_t bestSingleCoreM = CalcSmallKernelCandidateM(hwI, idealMCnt, maxMByBuffer, m0);
    uint64_t bestScore = CalcSmallKernelCoreScore(hwI, batchDepth, coreNum, bestSingleCoreM);
    for (uint64_t mCnt = minMCnt; mCnt <= maxMCnt; ++mCnt) {
        uint64_t singleCoreM = CalcSmallKernelCandidateM(hwI, mCnt, maxMByBuffer, m0);
        if (singleCoreM < BASIC_BLOCK_SIZE_64) {
            break;
        }
        uint64_t score = CalcSmallKernelCoreScore(hwI, batchDepth, coreNum, singleCoreM);
        if (score < bestScore) {
            bestScore = score;
            bestSingleCoreM = singleCoreM;
        }
    }
    return bestSingleCoreM;
}

void Conv3DDXV2SmallKernelTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    (void)l0Params;
    l1Params.al1Pbuffer = enableA1Db_ ? DB_ON : DB_OFF;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = ONE_U32;
    l1Params.stepKb = ONE_U32;
}

void Conv3DDXV2SmallKernelTiling::SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                                     const L0TilingParams& l0Params)
{
    loadB1Condition_ = ENABLE_SMALL_KERNEL;
    loadB2Condition_ = (runInfo_.filterFormat == ge::FORMAT_FRACTAL_Z) ? B2_NO_TRANSPOSE_NO_REVERSE : REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = runInfo_.enlarge > 1 ? TILING_GROUP_MODE_ENLARGE : TILING_GROUP_MODE_ORIGIN;
    tilingRunInfo_.enableVecTransFlag = false;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk, uint64_t dilationH,
                                                            uint64_t hoExpand)
{
    uint64_t hiCount = Ops::Base::CeilDiv(maxM + wi - 1, wi);
    uint64_t receptiveHo = hiCount + (hk - 1) * dilationH;
    return std::min(receptiveHo, hoExpand);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelA1Size(uint64_t baseM) const
{
    uint64_t hoExpand = (static_cast<uint64_t>(runInfo_.dedy_h) - 1) * runInfo_.stride_h + 1;
    uint64_t woExpand = (static_cast<uint64_t>(runInfo_.dedy_w) - 1) * runInfo_.stride_w + 1;
    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t localHo = Ops::Base::CeilDiv(baseM + runInfo_.dedx_w - 1, static_cast<uint64_t>(runInfo_.dedx_w)) +
                       (runInfo_.kernel_h - 1) * runInfo_.dilation_h;
    localHo = std::min(localHo, hoExpand);
    return localHo * woExpand * coutAlign * dtypeByteL0a_;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelL1FixedSize(uint64_t singleCoreCin) const
{
    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t cinAlign = Ops::Base::CeilAlign(singleCoreCin, static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t b1Size = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * coutAlign * cinAlign *
                      dtypeByteL0b_;
    uint64_t biasSize = 0;
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT);
        // bias L1 区按 64B 对齐，与 kernel 侧 GetBiasL1SizeBytes 保持一致（scale 起始地址需 64B 对齐，否则 AIC error。
        biasSize = Ops::Base::CeilAlign(cinAlign * dtypeByteBtBuffer, BYTE_64);
    }
    uint64_t scaleSize = 0;
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        scaleSize = cinAlign * ge::GetSizeByDataType(ge::DT_INT64) * vectorScaleCount;
    }
    return b1Size + biasSize + scaleSize;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcMaxSingleCoreMByL1(uint64_t maxM, uint32_t a1Pbuffer,
                                                             uint64_t singleCoreCin) const
{
    const uint64_t m0 = tilingRunInfo_.m0;
    uint64_t l1FixedSize = CalcSmallKernelL1FixedSize(singleCoreCin);
    if (a1Pbuffer == 0 || m0 == 0 || maxM < m0 || platformInfo_.l1_size <= l1FixedSize) {
        return 0;
    }
    const uint64_t a1BankBudget = (platformInfo_.l1_size - l1FixedSize) / a1Pbuffer;
    uint64_t low = 1;
    uint64_t high = maxM / m0;
    uint64_t best = 0;
    while (low <= high) {
        uint64_t mid = low + (high - low) / 2;
        uint64_t candidateM = mid * m0;
        if (CalcSmallKernelA1Size(candidateM) <= a1BankBudget) {
            best = candidateM;
            low = mid + 1;
        } else {
            high = mid - 1;
        }
    }
    return best;
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelDimensions() const
{
    if (runInfo_.kernel_d != 1 || runInfo_.dedx_d != 1 || runInfo_.dedy_d != 1 || runInfo_.groups < 1) {
        return false;
    }
    if (runInfo_.groups == 1) {
        return true;
    }
    return runInfo_.stride_d == 1 && runInfo_.dilation_d == 1 && runInfo_.backprop_pad_h == 0 &&
           runInfo_.backprop_pad_t == 0;
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelFormats() const
{
    return runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW &&
           (runInfo_.filterFormat == ge::FORMAT_NDHWC || runInfo_.filterFormat == ge::FORMAT_FRACTAL_Z);
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelGroupProfile() const
{
    if (runInfo_.groups == 1) {
        return true;
    }
    if (runInfo_.filterFormat != ge::FORMAT_NDHWC) {
        return false;
    }

    bool isFp16 = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                  runInfo_.b_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (isFp16) {
        return true;
    }

    bool isA8W8 = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8) &&
                  runInfo_.b_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8);
    bool isA16W8 = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                   runInfo_.b_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8);
    return runInfo_.enlarge == 1 && (isA8W8 || isA16W8);
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelPadding() const
{
    const int64_t effectiveRightPad = static_cast<int64_t>(runInfo_.dedx_w) -
                                      (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
                                      static_cast<int64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w -
                                      runInfo_.backprop_pad_l;
    return runInfo_.backprop_pad_l >= 0 && effectiveRightPad >= 0 && runInfo_.backprop_pad_u >= 0 &&
           runInfo_.backprop_pad_d >= 0 && runInfo_.backprop_pad_l <= PAD_DIM_UP && effectiveRightPad <= PAD_DIM_UP &&
           runInfo_.backprop_pad_u <= PAD_DIM_UP && runInfo_.backprop_pad_d <= PAD_DIM_UP;
}

bool Conv3DDXV2SmallKernelTiling::HasSmallKernelComputationBudget() const
{
    uint64_t computation = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w * runInfo_.kernel_h *
                           runInfo_.kernel_w * runInfo_.dedy_cout_g * runInfo_.dedx_cin_g;
    bool isFp16Fp16 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                      static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (isFp16Fp16) {
        return computation < SMALL_KERNEL_COMPUTE_THRESHOLD;
    }
    bool isA16W8 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                   static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_INT8);
    if (isA16W8) {
        return computation < SMALL_KERNEL_COMPUTE_THRESHOLD * TWO;
    }
    return true;
}

bool Conv3DDXV2SmallKernelTiling::HasSmallKernelBufferBudget() const
{
    if (tilingRunInfo_.n0 == 0 || tilingRunInfo_.m0 == 0) {
        return false;
    }
    uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t minSingleCoreCin = cinAlign;
    if (runInfo_.groups == 1 && runInfo_.filterFormat != ge::FORMAT_FRACTAL_Z) {
        uint64_t maxNDim = std::min(static_cast<uint64_t>(coreNum_),
                                    cinAlign / static_cast<uint64_t>(tilingRunInfo_.n0));
        if (maxNDim == 0) {
            return false;
        }
        minSingleCoreCin = Ops::Base::CeilAlign(Ops::Base::CeilDiv(cinAlign, maxNDim),
                                                static_cast<uint64_t>(tilingRunInfo_.n0));
        if (minSingleCoreCin > SMALL_KERNEL_SEGMENTED_K_MAX_N_BLOCKS * tilingRunInfo_.n0) {
            uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                      static_cast<uint64_t>(tilingRunInfo_.k0));
            uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;
            if (kTotal == 0 || dtypeByteL0a_ == 0 || dtypeByteL0b_ == 0 ||
                minSingleCoreCin > platformInfo_.l0_ab_size / kTotal / dtypeByteL0b_ ||
                tilingRunInfo_.m0 > platformInfo_.l0_ab_size / kTotal / dtypeByteL0a_) {
                return false;
            }
        }
    }
    uint64_t maxMByL0C = CalcSmallKernelMaxMByL0C(minSingleCoreCin, DB_OFF);
    uint64_t maxMByL0A = CalcSmallKernelMaxMByL0A(DB_OFF);
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t maxSingleCoreM = CalcMaxSingleCoreMByL1(std::min(hwI, static_cast<uint64_t>(MAX_BASE_MN)), DB_OFF,
                                                     minSingleCoreCin);
    uint64_t l1UsedSize = CalcSmallKernelL1FixedSize(minSingleCoreCin) + CalcSmallKernelA1Size(maxSingleCoreM);
    return maxMByL0C >= tilingRunInfo_.m0 && maxMByL0A >= tilingRunInfo_.m0 && maxSingleCoreM >= tilingRunInfo_.m0 &&
           l1UsedSize <= platformInfo_.l1_size && HasSmallKernelGroupUbBudget();
}

bool Conv3DDXV2SmallKernelTiling::HasSmallKernelGroupUbBudget() const
{
    if (runInfo_.groups == 1 || runInfo_.enlarge <= 1) {
        return true;
    }
    const uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.n0));
    const uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                    static_cast<uint64_t>(tilingRunInfo_.k0));
    const uint64_t hkwk = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    const uint64_t b1ElementCount = coutAlign * hkwk * cinAlign;
    const uint64_t b1Bytes = b1ElementCount * ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (platformInfo_.ub_size <= static_cast<uint64_t>(VECTOR_REG_WIDTH)) {
        return false;
    }
    const uint64_t halfUbSize = (platformInfo_.ub_size - VECTOR_REG_WIDTH) / TWO;

    // Gather 偏移为 uint16，LoadData2D 的 m/k step 为 8 bit。
    const bool apiRangeValid = cinAlign * hkwk * tilingRunInfo_.k0 < GATHER_OFFSET_LIMIT &&
                               cinAlign / tilingRunInfo_.n0 <= LOAD2D_STEP_LIMIT && hkwk <= LOAD2D_STEP_LIMIT;

    // 四维 NDDMA 直接读取 NDHWC group filter，须满足硬件范围，相关乘积同时受 UB 容量限制。
    const uint64_t cinPerGroup = static_cast<uint64_t>(runInfo_.dedx_cin) / runInfo_.groups;
    const uint64_t coutPerGroup = static_cast<uint64_t>(runInfo_.dedy_cout) / runInfo_.groups;
    const bool nddmaRangeValid = cinPerGroup < NDDMA_LOOP_SIZE_LIMIT && coutPerGroup < NDDMA_LOOP_SIZE_LIMIT &&
                                 hkwk < NDDMA_LOOP_SIZE_LIMIT && cinPerGroup * hkwk < NDDMA_SRC_STRIDE_LIMIT &&
                                 cinPerGroup * hkwk * coutPerGroup < NDDMA_SRC_STRIDE_LIMIT;
    return b1Bytes <= halfUbSize && b1Bytes * TWO + VECTOR_REG_WIDTH <= platformInfo_.ub_size && apiRangeValid &&
           nddmaRangeValid;
}

bool Conv3DDXV2SmallKernelTiling::Has1CoreKernelSplitAlternative() const
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->core_num != ONE_U32) {
        return false;
    }

    bool isA16W8 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                   static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_INT8);
    if (isA16W8) {
        return false;
    }

    // CheckBasicConstraints: dilation==1, filterFormat∈{NCDHW,NDHWC}, pad 上下左右对称
    if (runInfo_.dilation_h != ONE_U32 || runInfo_.dilation_w != ONE_U32) {
        return false;
    }
    if (runInfo_.pad_u != runInfo_.pad_d || runInfo_.pad_l != runInfo_.pad_r) {
        return false;
    }

    // CheckShapeValue: mValue<256 且 groups==1 时无收益(isA16W8GroupNoEnlarge 在 groups==1 下恒 false)
    uint64_t mValue = static_cast<uint64_t>(runInfo_.dedx_w) * runInfo_.dedx_h;
    if (mValue < BASIC_BLOCK_SIZE_256 && runInfo_.groups == ONE_U32) {
        return false;
    }

    if (runInfo_.offsetX != 0) {
        return false;
    }

    // TryKernelSplitHW 硬准入 + CheckKernelSplitHWEnable 硬子集(不含 IsBaseShapeFitKernelSplitHW L1)
    if (runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW &&
        runInfo_.stride_h == TWO_U32 && runInfo_.stride_w == TWO_U32 && runInfo_.kernel_w == runInfo_.kernel_h &&
        (runInfo_.kernel_w == ONE_U32 || runInfo_.kernel_w == TWO_U32 || runInfo_.kernel_w == THREE_U32 ||
         runInfo_.kernel_w == FOUR_U32)) {
        if (runInfo_.dedx_cin_g == ONE_U32 && runInfo_.dedy_cout_g == ONE_U32 && runInfo_.kernel_w == TWO_U32) {
            return false;
        }
        if (runInfo_.dedx_w % TWO_U32 != 0 && runInfo_.dedx_w > static_cast<int32_t>(BASIC_BLOCK_SIZE_512)) {
            return false;
        }
        return true;
    }

    // TryKernelSplitH 硬准入 + CheckKernelSplitHEnable 硬子集(不含 IsBaseShapeFitKernelSplitH L1)
    // TryKernelSplitH: stride_h>=2 && kernel_h>=2; CheckKernelSplitHEnable: cin>=16 && cout>=16 && dedx_w>=32,
    if (runInfo_.stride_h >= TWO_U32 && runInfo_.kernel_h >= TWO_U32 && runInfo_.dedx_cin_g >= BLOCK_CUBE &&
        runInfo_.dedy_cout_g >= BLOCK_CUBE && runInfo_.dedx_w >= BYTE_BLOCK && runInfo_.kernel_h >= runInfo_.stride_h &&
        runInfo_.kernel_h <= BLOCK_CUBE) {
        return true;
    }

    return false;
}

bool Conv3DDXV2SmallKernelTiling::CheckSmallKernelEnable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return false;
    }
    // group>1 按 FP16、A8W8、A16W8 profile 准入。
    if (!HasSupportedSmallKernelDimensions() || !HasSupportedSmallKernelFormats() ||
        !HasSupportedSmallKernelGroupProfile() || !HasSupportedSmallKernelPadding() ||
        !HasSmallKernelComputationBudget()) {
        return false;
    }
    // 单核场景优化: kernel_split 硬准入可接手时退出, 避免抢占 kernel_split 适用算子
    if (Has1CoreKernelSplitAlternative()) {
        return false;
    }
    return HasSmallKernelBufferBudget();
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallKernelTiling, 96);

} // namespace Conv
} // namespace NN
} // namespace Ops
