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
constexpr uint64_t NDDMA_LOOP_SIZE_LIMIT = 1UL << 20;
constexpr uint64_t NDDMA_SRC_STRIDE_LIMIT = 1UL << 40;
constexpr uint64_t LOAD2D_STEP_LIMIT = 255;
constexpr uint64_t GATHER_OFFSET_LIMIT = 1UL << 16;
// 每个 M/N 基本块除 K 循环外，至少还包含 A1 准备以及 channel-wise/Fixpipe 两段固定链路。
// 按两个 K-stage 等价开销计入评分，避免用大量小 M 块换取单次 full-K 的错误选择。
constexpr uint64_t SMALL_KERNEL_BLOCK_OVERHEAD_K_STAGE = 2;
// group-origin 每个基本块还会重新搬运 B1，固定开销高于 group=1 的 B1 跨 M/batch 复用路径。
constexpr uint64_t SMALL_KERNEL_GROUP_BLOCK_OVERHEAD_K_STAGE = 3;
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
        // 保存知识库原始几何只用于审计。S9 在统一 post-pack 阶段重做 M/core，不能让这里的 8 核
        // clamp 覆盖 raw coreNum，也不能绕开知识库结果重新执行 dynamic P5。
        repoOriginalSingleCoreM_ = tilingData_.get_singleCoreM();
        repoOriginalCoreNum_ = tilingData_.get_coreNum();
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
        if (!ApplySmallKernelMpackPostTiling(SmallKernelMpackOrigin::REPO)) {
            return ge::GRAPH_PARAM_INVALID;
        }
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
    if (!ApplySmallKernelMpackPostTiling(SmallKernelMpackOrigin::COMPUTED)) {
        return ge::GRAPH_PARAM_INVALID;
    }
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
        // Kernel 按 baseK 分段加载 L0A/L0B，首段初始化 L0C，后续段在同一 baseM×baseN
        // 基本块上累加；因此宽 N 不需要额外强制 full-K。这里仅保留 L0A/L0B/L0C/L1
        // 的真实容量上限，让 baseM/baseN/baseK 联合决定合法分块。
        uint64_t maxSingleCoreM = std::min(
            {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_OFF), CalcMaxSingleCoreMByL1(maxM, DB_OFF, singleCoreN)});
        if (maxSingleCoreM < m0) {
            return;
        }

        uint64_t candidateBatchDepth = saturatingMul(batchDepth, nDim);
        if (candidateBatchDepth == UINT64_MAX) {
            return;
        }
        uint64_t singleCoreM = SelectSmallKernelCoreM(hwI, candidateBatchDepth, coreNum, m0, maxSingleCoreM,
                                                      singleCoreN, kTotal, l0Params);
        if (singleCoreM < m0) {
            return;
        }

        uint64_t mCnt = Ops::Base::CeilDiv(hwI, singleCoreM);
        uint64_t fCut = saturatingMul(batchDepth, mCnt);
        uint64_t totalCnt = saturatingMul(fCut, nDim);
        if (totalCnt == 0 || totalCnt == UINT64_MAX) {
            return;
        }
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
            best = {singleCoreM, singleCoreN, nDim,   activeCoreNum,
                    l1LoadCost,  totalCnt,    l0cUse, candidateL0Params.baseK,
                    kIter,       true};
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

Conv3DDXV2SmallKernelTiling::SmallKernelCoreScore Conv3DDXV2SmallKernelTiling::CalcSmallKernelCoreScore(
    uint64_t hwI, uint64_t batchDepth, uint64_t coreNum, uint64_t singleCoreM) const
{
    if (hwI == 0 || singleCoreM == 0 || batchDepth == 0 || coreNum == 0) {
        return {};
    }
    uint64_t mCnt = Ops::Base::CeilDiv(hwI, singleCoreM);
    if (mCnt == 0 || batchDepth > UINT64_MAX / mCnt) {
        return {};
    }
    uint64_t totalCnt = batchDepth * mCnt;
    uint64_t usedCoreNum = std::min(totalCnt, coreNum);
    if (usedCoreNum == 0) {
        return {};
    }
    return {Ops::Base::CeilDiv(totalCnt, usedCoreNum), totalCnt, usedCoreNum, true};
}

uint64_t Conv3DDXV2SmallKernelTiling::SelectSmallKernelCoreM(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum,
                                                             uint64_t m0, uint64_t maxMByBuffer, uint64_t singleCoreN,
                                                             uint64_t kTotal, const L0TilingParams& l0Params) const
{
    if (hwI == 0 || batchDepth == 0 || coreNum == 0 || m0 == 0 || maxMByBuffer < m0 || singleCoreN == 0 ||
        kTotal == 0) {
        return 0;
    }
    uint64_t maxCandidateM = Ops::Base::FloorAlign(std::min({hwI, static_cast<uint64_t>(MAX_BASE_MN), maxMByBuffer}),
                                                   m0);
    if (maxCandidateM < m0) {
        return 0;
    }
    uint64_t minCandidateM = maxCandidateM >= BASIC_BLOCK_SIZE_64 ? BASIC_BLOCK_SIZE_64 : m0;
    uint64_t bestSingleCoreM = 0;
    SmallKernelCoreScore bestScore;
    uint64_t bestCriticalCost = UINT64_MAX;
    uint64_t bestTotalCost = UINT64_MAX;

    for (uint64_t singleCoreM = maxCandidateM;; singleCoreM -= m0) {
        SmallKernelCoreScore score = CalcSmallKernelCoreScore(hwI, batchDepth, coreNum, singleCoreM);
        L0TilingParams candidateL0Params = l0Params;
        candidateL0Params.baseM = static_cast<uint32_t>(singleCoreM);
        candidateL0Params.baseN = static_cast<uint32_t>(singleCoreN);
        InitSmallKernelL0ABTiling(candidateL0Params, kTotal);
        uint64_t kIter = candidateL0Params.baseK == 0 ?
                             UINT64_MAX :
                             Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(candidateL0Params.baseK));
        uint64_t blockOverhead = runInfo_.groups > 1 ? SMALL_KERNEL_GROUP_BLOCK_OVERHEAD_K_STAGE :
                                                       SMALL_KERNEL_BLOCK_OVERHEAD_K_STAGE;
        uint64_t stageWithBlockOverhead = kIter == UINT64_MAX || kIter > UINT64_MAX - blockOverhead ?
                                              UINT64_MAX :
                                              kIter + blockOverhead;
        uint64_t criticalCost = !score.valid || stageWithBlockOverhead > UINT64_MAX / score.maxRounds ?
                                    UINT64_MAX :
                                    stageWithBlockOverhead * score.maxRounds;
        uint64_t totalCost = !score.valid || stageWithBlockOverhead > UINT64_MAX / score.totalCnt ?
                                 UINT64_MAX :
                                 stageWithBlockOverhead * score.totalCnt;
        // M 变大虽然减少基本块轮数，但会挤压 baseK。以最忙核的 K-stage 加一次块级固定开销作为临界路径，
        // 同分时再比较全核总启动量，避免只追求大 M 而把 K 切成过多小段。
        // 完全同分时保留更大 M：A1 窗口字节数不能反映 Cube 对不同 M 形状的执行效率。
        bool isBetter = score.valid &&
                        (!bestScore.valid || score.activeCoreNum > bestScore.activeCoreNum ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost < bestCriticalCost) ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost == bestCriticalCost &&
                          totalCost < bestTotalCost) ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost == bestCriticalCost &&
                          totalCost == bestTotalCost && score.maxRounds < bestScore.maxRounds) ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost == bestCriticalCost &&
                          totalCost == bestTotalCost && score.maxRounds == bestScore.maxRounds &&
                          singleCoreM > bestSingleCoreM));
        if (isBetter) {
            bestScore = score;
            bestSingleCoreM = singleCoreM;
            bestCriticalCost = criticalCost;
            bestTotalCost = totalCost;
        }
        if (singleCoreM <= minCandidateM) {
            break;
        }
    }
    return bestSingleCoreM;
}

void Conv3DDXV2SmallKernelTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    (void)l0Params;
    // 当前 Kernel 在每个基本块开始前同步准备 A1，没有形成跨基本块的真实生产者/消费者重叠；
    // 因此按单缓冲容量下发，避免 tiling 为未生效的双缓冲缩小 baseM/baseK。
    l1Params.al1Pbuffer = DB_OFF;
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

bool Conv3DDXV2SmallKernelTiling::CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0 && rhs > UINT64_MAX / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool Conv3DDXV2SmallKernelTiling::CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (rhs > UINT64_MAX - lhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool Conv3DDXV2SmallKernelTiling::CheckedAlign(uint64_t value, uint64_t align, uint64_t& result)
{
    if (align == 0) {
        return false;
    }
    uint64_t alignedNumerator = 0;
    if (!CheckedAdd(value, align - 1, alignedNumerator)) {
        return false;
    }
    result = alignedNumerator / align * align;
    return true;
}

bool Conv3DDXV2SmallKernelTiling::CalcSmallKernelPackLocalParams(uint64_t mStart, uint64_t curM, uint64_t& localHoStart,
                                                                 uint64_t& localHoSize, uint64_t& localPadUp,
                                                                 uint64_t& localMStart)
{
    const uint64_t wi = tilingData_.get_wi();
    const uint64_t ho = tilingData_.get_ho();
    const uint64_t strideH = tilingData_.get_strideH();
    const uint64_t hk = tilingData_.get_hk();
    const uint64_t dilationH = tilingData_.get_dilationH();
    if (wi == 0 || ho == 0 || strideH == 0 || hk == 0 || dilationH == 0 || curM == 0) {
        return false;
    }

    uint64_t hoExpand = 0;
    uint64_t tmp = 0;
    if (!CheckedMul(ho - 1, strideH, tmp) || !CheckedAdd(tmp, ONE_U64, hoExpand) || hoExpand > INT64_MAX) {
        return false;
    }
    const uint64_t hiStart = mStart / wi;
    localMStart = mStart - hiStart * wi;
    uint64_t localMEnd = 0;
    if (!CheckedAdd(localMStart, curM, localMEnd)) {
        return false;
    }
    const uint64_t hiCount = Ops::Base::CeilDiv(localMEnd, wi);
    if (hiStart > INT64_MAX || hiCount > INT64_MAX) {
        return false;
    }
    uint64_t halo = 0;
    if (!CheckedMul(hk - 1, dilationH, halo) || halo > INT64_MAX) {
        return false;
    }
    const int64_t receptiveStart = static_cast<int64_t>(hiStart) - tilingData_.get_backpropPadUp();
    if (receptiveStart > INT64_MAX - static_cast<int64_t>(hiCount) - static_cast<int64_t>(halo)) {
        return false;
    }
    const int64_t receptiveEnd = receptiveStart + static_cast<int64_t>(hiCount) + static_cast<int64_t>(halo);
    const int64_t hoExpandSigned = static_cast<int64_t>(hoExpand);
    const int64_t validStart = std::min(std::max(receptiveStart, static_cast<int64_t>(0)), hoExpandSigned);
    const int64_t validEnd = std::min(std::max(receptiveEnd, static_cast<int64_t>(0)), hoExpandSigned);
    const bool hasValidDedy = validEnd > validStart;
    localHoStart = hasValidDedy ? static_cast<uint64_t>(validStart) : hoExpand;
    localHoSize = hasValidDedy ? static_cast<uint64_t>(validEnd - validStart) : ONE_U64;
    localPadUp = receptiveStart < 0 ? static_cast<uint64_t>(-receptiveStart) : 0;
    return true;
}

bool Conv3DDXV2SmallKernelTiling::CalcSmallKernelMpackFixedL1Bytes(uint64_t& fixedBytes)
{
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t smallCout = tilingData_.get_oriGroup() > 1 ? tilingData_.get_coutG() : tilingData_.get_cout();
    const uint64_t baseN = tilingData_.get_baseN();
    if (c0 == 0 || smallCout == 0 || baseN == 0 || dtypeByteL0b_ == 0) {
        return false;
    }
    uint64_t coutAlign = 0;
    if (!CheckedAlign(smallCout, c0, coutAlign)) {
        return false;
    }
    uint64_t b1Bytes = 0;
    uint64_t tmp = 0;
    if (!CheckedMul(tilingData_.get_hk(), tilingData_.get_wk(), tmp) || !CheckedMul(tmp, coutAlign, tmp) ||
        !CheckedMul(tmp, baseN, tmp) || !CheckedMul(tmp, dtypeByteL0b_, b1Bytes)) {
        return false;
    }

    uint64_t biasBytes = 0;
    if (hasBiasFlag_) {
        const uint64_t biasTypeBytes = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8) ?
                                           ge::GetSizeByDataType(ge::DT_INT32) :
                                           ge::GetSizeByDataType(ge::DT_FLOAT);
        if (!CheckedMul(baseN, biasTypeBytes, tmp) || !CheckedAlign(tmp, BYTE_64, biasBytes)) {
            return false;
        }
    }

    uint64_t scaleBytes = 0;
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        if (!CheckedMul(baseN, ge::GetSizeByDataType(ge::DT_INT64), tmp) ||
            !CheckedMul(tmp, vectorScaleCount, scaleBytes)) {
            return false;
        }
    }
    return CheckedAdd(b1Bytes, biasBytes, tmp) && CheckedAdd(tmp, scaleBytes, fixedBytes);
}

bool Conv3DDXV2SmallKernelTiling::ValidateSmallKernelMpackSource(SmallKernelMpackOrigin origin, const char*& reason)
{
    const uint64_t normalizedAl1Pbuffer = tilingData_.get_al1Pbuffer() == 0 ? DB_OFF : tilingData_.get_al1Pbuffer();
    auto isValidPbuffer = [](uint64_t pbuffer) { return pbuffer == DB_OFF || pbuffer == DB_ON; };
    if (tilingData_.get_baseM() == 0 || tilingData_.get_baseN() == 0 || tilingData_.get_baseK() == 0 ||
        tilingData_.get_singleCoreCin() == 0 || tilingData_.get_singleCoreM() == 0 || tilingData_.get_coreNum() == 0 ||
        tilingData_.get_batch() == 0 || tilingData_.get_hi() == 0 || tilingData_.get_wi() == 0 ||
        tilingData_.get_ho() == 0 || tilingData_.get_wo() == 0 || tilingData_.get_hk() == 0 ||
        tilingData_.get_wk() == 0 || tilingData_.get_c0() == 0 || tilingData_.get_cin() == 0 ||
        tilingData_.get_cout() == 0) {
        reason = "source_field_zero";
        return false;
    }
    if (!isValidPbuffer(tilingData_.get_al0Pbuffer()) || !isValidPbuffer(tilingData_.get_bl0Pbuffer()) ||
        !isValidPbuffer(tilingData_.get_cl0Pbuffer()) || !isValidPbuffer(tilingData_.get_bl1Pbuffer()) ||
        normalizedAl1Pbuffer != DB_OFF) {
        reason = origin == SmallKernelMpackOrigin::REPO ? "repo_buffer_contract" : "computed_buffer_contract";
        return false;
    }
    if (tilingData_.get_oriGroup() == 0 || tilingData_.get_group() == 0) {
        reason = "source_group_field";
        return false;
    }

    // post-pack 只能扩展 L1 的 M 任务跨度，来源 L0 MNK/buffer 必须先独立满足容量合同。
    uint64_t l0aBytes = 0;
    uint64_t l0bBytes = 0;
    uint64_t l0cBytes = 0;
    uint64_t alignedBaseM = 0;
    uint64_t tmp = 0;
    if (!CheckedMul(tilingData_.get_baseM(), tilingData_.get_baseK(), tmp) || !CheckedMul(tmp, dtypeByteL0a_, tmp) ||
        !CheckedMul(tmp, tilingData_.get_al0Pbuffer(), l0aBytes) ||
        !CheckedMul(tilingData_.get_baseN(), tilingData_.get_baseK(), tmp) || !CheckedMul(tmp, dtypeByteL0b_, tmp) ||
        !CheckedMul(tmp, tilingData_.get_bl0Pbuffer(), l0bBytes) ||
        !CheckedAlign(tilingData_.get_baseM(), static_cast<uint64_t>(tilingRunInfo_.m0), alignedBaseM) ||
        !CheckedMul(alignedBaseM, tilingData_.get_baseN(), tmp) || !CheckedMul(tmp, dtypeByteL0c_, tmp) ||
        !CheckedMul(tmp, tilingData_.get_cl0Pbuffer(), l0cBytes) || l0aBytes > platformInfo_.l0_ab_size ||
        l0bBytes > platformInfo_.l0_ab_size || l0cBytes > platformInfo_.l0_c_size) {
        reason = "source_l0_capacity";
        return false;
    }
    return true;
}

bool Conv3DDXV2SmallKernelTiling::EvaluateSmallKernelMpackCandidate(uint64_t q, SmallKernelMpackScore& score,
                                                                    const char*& reason)
{
    score = {};
    const uint64_t baseM = tilingData_.get_baseM();
    const uint64_t baseN = tilingData_.get_baseN();
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t wi = tilingData_.get_wi();
    const uint64_t hi = tilingData_.get_hi();
    const uint64_t wo = tilingData_.get_wo();
    const uint64_t strideH = tilingData_.get_strideH();
    const uint64_t strideW = tilingData_.get_strideW();
    const uint64_t hk = tilingData_.get_hk();
    const uint64_t dilationH = tilingData_.get_dilationH();
    if (q == 0 || baseM == 0 || baseN == 0 || c0 == 0 || wi == 0 || hi == 0 || wo == 0 || strideH == 0 ||
        strideW == 0 || hk == 0 || dilationH == 0 || dtypeByteL0a_ == 0) {
        reason = "candidate_field_zero";
        return false;
    }

    uint64_t singleCoreM = 0;
    uint64_t hw = 0;
    uint64_t woExpand = 0;
    uint64_t hoExpand = 0;
    uint64_t coutAlign = 0;
    uint64_t tmp = 0;
    if (!CheckedMul(q, baseM, singleCoreM) || singleCoreM > UINT32_MAX || !CheckedMul(hi, wi, hw) ||
        !CheckedMul(wo - 1, strideW, tmp) || !CheckedAdd(tmp, ONE_U64, woExpand) ||
        !CheckedMul(tilingData_.get_ho() - 1, strideH, tmp) || !CheckedAdd(tmp, ONE_U64, hoExpand)) {
        reason = "candidate_geometry_overflow";
        return false;
    }
    const uint64_t smallCout = tilingData_.get_oriGroup() > 1 ? tilingData_.get_coutG() : tilingData_.get_cout();
    if (!CheckedAlign(smallCout, c0, coutAlign)) {
        reason = "candidate_cout_align_overflow";
        return false;
    }

    uint64_t maxLocalMEnd = 0;
    uint64_t maxHiCount = 0;
    uint64_t halo = 0;
    uint64_t maxPackLocalHo = 0;
    uint64_t packPlane = 0;
    uint64_t dn2nzStride = 0;
    if (!CheckedAdd(singleCoreM, wi - 1, maxLocalMEnd) || (maxHiCount = Ops::Base::CeilDiv(maxLocalMEnd, wi)) == 0 ||
        !CheckedMul(hk - 1, dilationH, halo) || !CheckedAdd(maxHiCount, halo, maxPackLocalHo)) {
        reason = "candidate_pack_h_overflow";
        return false;
    }
    maxPackLocalHo = std::min(maxPackLocalHo, hoExpand);
    if (!CheckedMul(maxPackLocalHo, woExpand, packPlane) || !CheckedMul(strideH, woExpand, tmp) ||
        !CheckedMul(tmp, c0, dn2nzStride) || packPlane == 0 || packPlane > 16384 || dn2nzStride > 16384 ||
        maxPackLocalHo > 32767 || woExpand == 0 || woExpand > 32767 || coutAlign == 0 || coutAlign > 65535 ||
        baseM > 65535) {
        reason = "candidate_api_capacity";
        return false;
    }

    uint64_t a1PackBytes = 0;
    uint64_t fixedL1Bytes = 0;
    uint64_t l1Used = 0;
    if (!CheckedMul(packPlane, coutAlign, tmp) || !CheckedMul(tmp, dtypeByteL0a_, a1PackBytes) ||
        !CalcSmallKernelMpackFixedL1Bytes(fixedL1Bytes) || !CheckedAdd(a1PackBytes, fixedL1Bytes, l1Used) ||
        l1Used > platformInfo_.l1_size) {
        reason = "candidate_l1_capacity";
        return false;
    }

    const uint64_t mPackCnt = Ops::Base::CeilDiv(hw, singleCoreM);
    const uint64_t groupCnt = tilingData_.get_oriGroup() > 1 ? tilingData_.get_group() : ONE_U64;
    const uint64_t nCnt = tilingData_.get_oriGroup() > 1 ?
                              ONE_U64 :
                              Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()),
                                                 static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    uint64_t packTaskCount = 0;
    if (mPackCnt == 0 || nCnt == 0 || !CheckedMul(tilingData_.get_batch(), groupCnt, tmp) ||
        !CheckedMul(tmp, mPackCnt, tmp) || !CheckedMul(tmp, nCnt, packTaskCount)) {
        reason = "candidate_task_overflow";
        return false;
    }
    const uint64_t activeCoreNum = std::min(packTaskCount, static_cast<uint64_t>(SMALL_KERNEL_CORE_NUM));
    if (activeCoreNum != SMALL_KERNEL_CORE_NUM) {
        reason = "candidate_not_eight_core";
        return false;
    }

    uint64_t totalA1Bytes = 0;
    uint64_t maxCoreA1Bytes = 0;
    uint64_t maxCoreL0TileCount = 0;
    for (uint64_t coreIdx = 0; coreIdx < SMALL_KERNEL_CORE_NUM; ++coreIdx) {
        uint64_t coreA1Bytes = 0;
        uint64_t coreL0TileCount = 0;
        for (uint64_t basicIdx = coreIdx; basicIdx < packTaskCount; basicIdx += SMALL_KERNEL_CORE_NUM) {
            uint64_t mIdx = 0;
            if (tilingData_.get_oriGroup() > 1) {
                mIdx = basicIdx % mPackCnt;
            } else {
                mIdx = (basicIdx / nCnt) % mPackCnt;
            }
            uint64_t packStart = 0;
            if (!CheckedMul(mIdx, singleCoreM, packStart) || packStart >= hw) {
                reason = "candidate_pack_mapping";
                return false;
            }
            const uint64_t curPackM = std::min(singleCoreM, hw - packStart);
            const uint64_t mL0Cnt = Ops::Base::CeilDiv(curPackM, baseM);
            uint64_t packLocalHoStart = 0;
            uint64_t packLocalHoSize = 0;
            uint64_t packLocalPadUp = 0;
            uint64_t packLocalMStart = 0;
            if (!CalcSmallKernelPackLocalParams(packStart, curPackM, packLocalHoStart, packLocalHoSize, packLocalPadUp,
                                                packLocalMStart)) {
                reason = "candidate_pack_descriptor";
                return false;
            }
            (void)packLocalPadUp;
            uint64_t actualPackPlane = 0;
            uint64_t actualPackBytes = 0;
            if (!CheckedMul(packLocalHoSize, woExpand, actualPackPlane) || actualPackPlane == 0 ||
                actualPackPlane > 16384 || packLocalHoSize > 32767 || !CheckedMul(actualPackPlane, coutAlign, tmp) ||
                !CheckedMul(tmp, dtypeByteL0a_, actualPackBytes) ||
                !CheckedAdd(coreA1Bytes, actualPackBytes, coreA1Bytes) ||
                !CheckedAdd(totalA1Bytes, actualPackBytes, totalA1Bytes) ||
                !CheckedAdd(coreL0TileCount, mL0Cnt, coreL0TileCount)) {
                reason = "candidate_pack_accounting";
                return false;
            }

            for (uint64_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
                uint64_t subOffset = 0;
                uint64_t subStart = 0;
                uint64_t mStartPt = 0;
                uint64_t packLogicalEnd = 0;
                if (!CheckedMul(subIdx, baseM, subOffset) || !CheckedAdd(packStart, subOffset, subStart) ||
                    subStart >= hw || !CheckedAdd(packLocalMStart, subOffset, mStartPt) ||
                    !CheckedAdd(packLocalMStart, curPackM, packLogicalEnd)) {
                    reason = "candidate_sub_mapping";
                    return false;
                }
                const uint64_t curM = std::min(baseM, hw - subStart);
                uint64_t subLogicalEnd = 0;
                if (!CheckedAdd(mStartPt, curM, subLogicalEnd) || packLocalMStart > mStartPt ||
                    subLogicalEnd > packLogicalEnd || mStartPt > 32767 || curM == 0 || curM > 65535) {
                    reason = "candidate_sub_mstart_range";
                    return false;
                }

                uint64_t subLocalHoStart = 0;
                uint64_t subLocalHoSize = 0;
                uint64_t subLocalPadUp = 0;
                uint64_t subLocalMStart = 0;
                if (!CalcSmallKernelPackLocalParams(subStart, curM, subLocalHoStart, subLocalHoSize, subLocalPadUp,
                                                    subLocalMStart)) {
                    reason = "candidate_sub_descriptor";
                    return false;
                }
                (void)subLocalPadUp;
                const uint64_t packHiStart = packStart / wi;
                const uint64_t subHiStart = subStart / wi;
                uint64_t descriptorMStartPt = 0;
                if (!CheckedMul(subHiStart - packHiStart, wi, descriptorMStartPt) ||
                    !CheckedAdd(descriptorMStartPt, subLocalMStart, descriptorMStartPt) ||
                    descriptorMStartPt != mStartPt) {
                    reason = "candidate_sub_coordinate_mismatch";
                    return false;
                }
                const bool subHasValidDedy = subLocalHoStart < hoExpand;
                uint64_t subLocalHoEnd = 0;
                uint64_t packLocalHoEnd = 0;
                if (subHasValidDedy && (!CheckedAdd(subLocalHoStart, subLocalHoSize, subLocalHoEnd) ||
                                        !CheckedAdd(packLocalHoStart, packLocalHoSize, packLocalHoEnd) ||
                                        subLocalHoStart < packLocalHoStart || subLocalHoEnd > packLocalHoEnd)) {
                    reason = "candidate_sub_h_not_in_pack";
                    return false;
                }
                if (subHasValidDedy) {
                    uint64_t logicalRowOffsetElems = 0;
                    uint64_t packPlaneElems = 0;
                    if (!CheckedMul(subLocalHoStart - packLocalHoStart, woExpand, tmp) ||
                        !CheckedMul(tmp, c0, logicalRowOffsetElems) ||
                        !CheckedMul(actualPackPlane, c0, packPlaneElems) || logicalRowOffsetElems >= packPlaneElems) {
                        reason = "candidate_sub_logical_row";
                        return false;
                    }
                }
            }
        }
        maxCoreA1Bytes = std::max(maxCoreA1Bytes, coreA1Bytes);
        maxCoreL0TileCount = std::max(maxCoreL0TileCount, coreL0TileCount);
    }

    score = {
        q,      singleCoreM, mPackCnt, activeCoreNum, maxCoreL0TileCount, maxCoreA1Bytes, totalA1Bytes, packTaskCount,
        l1Used, true};
    return true;
}

bool Conv3DDXV2SmallKernelTiling::IsBetterSmallKernelMpackScore(const SmallKernelMpackScore& lhs,
                                                                const SmallKernelMpackScore& rhs) const
{
    return !rhs.valid || lhs.maxCoreL0TileCount < rhs.maxCoreL0TileCount ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes < rhs.maxCoreA1Bytes) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes < rhs.totalA1Bytes) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes == rhs.totalA1Bytes && lhs.packTaskCount < rhs.packTaskCount) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes == rhs.totalA1Bytes && lhs.packTaskCount == rhs.packTaskCount && lhs.q < rhs.q);
}

bool Conv3DDXV2SmallKernelTiling::EvaluateSmallKernelResidentB0(const SmallKernelMpackScore& mpackScore,
                                                                SmallKernelResidentB0Score& residentScore,
                                                                const char*& reason)
{
    residentScore = {};
    reason = "none";
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t baseM = tilingData_.get_baseM();
    const uint64_t baseN = tilingData_.get_baseN();
    const uint64_t baseK = tilingData_.get_baseK();
    uint64_t coutAlign = 0;
    uint64_t kTotal = 0;
    uint64_t tmp = 0;
    if (!CheckedAlign(tilingData_.get_cout(), c0, coutAlign) || !CheckedMul(coutAlign, tilingData_.get_hk(), tmp) ||
        !CheckedMul(tmp, tilingData_.get_wk(), kTotal) || !CheckedMul(kTotal, baseN, tmp) ||
        !CheckedMul(tmp, dtypeByteL0b_, residentScore.fullB0Bytes)) {
        reason = "resident_full_b0_overflow";
        return false;
    }

    if (tilingData_.get_oriGroup() != ONE_U32) {
        reason = "resident_group_disabled";
        return false;
    }
    if (runInfo_.filterFormat != ge::FORMAT_NDHWC) {
        reason = "resident_filter_format";
        return false;
    }
    if (tilingData_.get_al0Pbuffer() != DB_ON || tilingData_.get_bl0Pbuffer() != DB_ON ||
        tilingData_.get_cl0Pbuffer() != DB_OFF || tilingData_.get_al1Pbuffer() != DB_OFF ||
        tilingData_.get_bl1Pbuffer() != DB_OFF) {
        reason = "resident_source_buffer_contract";
        return false;
    }
    if (residentScore.fullB0Bytes > platformInfo_.l0_ab_size) {
        reason = "resident_full_b0_capacity";
        return false;
    }
    uint64_t residentA0Bytes = 0;
    if (!CheckedMul(baseM, baseK, tmp) || !CheckedMul(tmp, dtypeByteL0a_, tmp) ||
        !CheckedMul(tmp, DB_ON, residentA0Bytes)) {
        reason = "resident_a0_overflow";
        return false;
    }
    if (residentA0Bytes > platformInfo_.l0_ab_size) {
        reason = "resident_a0_capacity";
        return false;
    }

    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()),
                                             static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    const uint64_t kIter = Ops::Base::CeilDiv(kTotal, baseK);
    uint64_t hiWi = 0;
    if (!CheckedMul(tilingData_.get_hi(), tilingData_.get_wi(), hiWi)) {
        reason = "resident_hw_overflow";
        return false;
    }
    if (!mpackScore.valid || mpackScore.activeCoreNum != SMALL_KERNEL_CORE_NUM || mpackScore.mPackCnt == 0 ||
        mpackScore.packTaskCount == 0 || nCnt == 0 || kIter == 0 || hiWi == 0) {
        reason = "resident_task_contract";
        return false;
    }

    residentScore.perCoreRunMinUsers = UINT64_MAX;
    for (uint64_t coreIdx = 0; coreIdx < mpackScore.activeCoreNum; ++coreIdx) {
        uint64_t coreCurrentLoads = 0;
        uint64_t coreResidentLoads = 0;
        uint64_t runUsers = 0;
        uint64_t runKey = UINT64_MAX;
        bool hasRun = false;
        for (uint64_t basicIdx = coreIdx; basicIdx < mpackScore.packTaskCount; basicIdx += mpackScore.activeCoreNum) {
            const uint64_t nIdx = basicIdx % nCnt;
            const uint64_t mIdx = (basicIdx / nCnt) % mpackScore.mPackCnt;
            uint64_t packStart = 0;
            if (!CheckedMul(mIdx, mpackScore.singleCoreM, packStart) || packStart >= hiWi) {
                reason = "resident_pack_mapping";
                return false;
            }
            const uint64_t curPackM = std::min(mpackScore.singleCoreM, hiWi - packStart);
            const uint64_t users = Ops::Base::CeilDiv(curPackM, baseM);
            uint64_t taskLoads = 0;
            if (users == 0 || !CheckedMul(users, kIter, taskLoads) ||
                !CheckedAdd(coreCurrentLoads, taskLoads, coreCurrentLoads)) {
                reason = "resident_current_load_overflow";
                return false;
            }
            if (hasRun && nIdx != runKey) {
                residentScore.perCoreRunMinUsers = std::min(residentScore.perCoreRunMinUsers, runUsers);
                if (!CheckedAdd(coreResidentLoads, kIter, coreResidentLoads)) {
                    reason = "resident_load_overflow";
                    return false;
                }
                runUsers = 0;
            }
            if (!CheckedAdd(runUsers, users, runUsers)) {
                reason = "resident_user_overflow";
                return false;
            }
            runKey = nIdx;
            hasRun = true;
        }
        if (!hasRun) {
            reason = "resident_inactive_core";
            return false;
        }
        residentScore.perCoreRunMinUsers = std::min(residentScore.perCoreRunMinUsers, runUsers);
        if (!CheckedAdd(coreResidentLoads, kIter, coreResidentLoads)) {
            reason = "resident_load_overflow";
            return false;
        }
        residentScore.maxCoreCurrentBLoads = std::max(residentScore.maxCoreCurrentBLoads, coreCurrentLoads);
        residentScore.maxCoreResidentBLoads = std::max(residentScore.maxCoreResidentBLoads, coreResidentLoads);
    }
    if (residentScore.perCoreRunMinUsers < TWO_U32) {
        reason = "resident_run_has_single_user";
        return false;
    }
    if (residentScore.maxCoreResidentBLoads >= residentScore.maxCoreCurrentBLoads) {
        reason = "resident_no_load_reduction";
        return false;
    }
    residentScore.eligible = true;
    return true;
}

void Conv3DDXV2SmallKernelTiling::SetSmallKernelResidentB0Flag(bool enabled)
{
    // smallKernelFlags 的 bit0 描述本轮 resident B0 模式。
    tilingData_.set_smallKernelFlags(enabled ? static_cast<uint8_t>(0x1U) : static_cast<uint8_t>(0U));
}

void Conv3DDXV2SmallKernelTiling::SetSmallKernelB1ResidentFlag(bool enabled)
{
    // smallKernelFlags 的 bit1 描述本轮 B1 L1 驻留模式（叠加在 bit0 之上）。
    uint8_t flags = tilingData_.get_smallKernelFlags();
    flags = enabled ? static_cast<uint8_t>(flags | 0x2U) : static_cast<uint8_t>(flags & ~0x2U);
    tilingData_.set_smallKernelFlags(flags);
}

bool Conv3DDXV2SmallKernelTiling::EvaluateSmallKernelB1Resident(const SmallKernelMpackScore& mpackScore,
                                                                SmallKernelB1ResidentScore& b1ResidentScore,
                                                                const char*& reason)
{
    b1ResidentScore = {};
    if (tilingData_.get_oriGroup() != 1 || tilingData_.get_cin() <= tilingData_.get_singleCoreCin()) {
        reason = "b1_resident_single_window";
        return false;
    }
    const uint64_t singleCoreCin = tilingData_.get_singleCoreCin();
    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()), singleCoreCin);
    if (nCnt == 0 || nCnt > 32) {
        // Kernel 侧驻留位图以 32 窗口为上界。
        reason = "b1_resident_window_overflow";
        return false;
    }

    // 单窗口 B1 大小与 A1 pack 大小复用 Mpack 候选的同一容量口径。
    uint64_t fixedBytes = 0;
    if (!CalcSmallKernelMpackFixedL1Bytes(fixedBytes)) {
        reason = "b1_resident_fixed_l1";
        return false;
    }
    uint64_t b1FullBytes = 0;
    uint64_t tmp = 0;
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t smallCout = tilingData_.get_cout();
    uint64_t coutAlign = 0;
    if (!CheckedAlign(smallCout, c0, coutAlign) || !CheckedMul(tilingData_.get_hk(), tilingData_.get_wk(), tmp) ||
        !CheckedMul(tmp, coutAlign, tmp) || !CheckedMul(tmp, tilingData_.get_baseN(), tmp) ||
        !CheckedMul(tmp, dtypeByteL0b_, tmp) || !CheckedMul(tmp, nCnt, b1FullBytes)) {
        reason = "b1_resident_size_overflow";
        return false;
    }

    // A1 pack 字节数：packPlane * coutAlign * dtype（与 Mpack 候选一致）。
    const uint64_t wi = tilingData_.get_wi();
    const uint64_t hk = tilingData_.get_hk();
    const uint64_t dilationH = tilingData_.get_dilationH();
    const uint64_t singleCoreM = tilingData_.get_singleCoreM();
    const uint64_t strideH = tilingData_.get_strideH();
    const uint64_t strideW = tilingData_.get_strideW();
    if (wi == 0 || hk == 0 || dilationH == 0 || strideH == 0 || strideW == 0) {
        reason = "b1_resident_field_zero";
        return false;
    }
    uint64_t hoExpand = 0;
    uint64_t woExpand = 0;
    if (!CheckedMul(tilingData_.get_ho() - 1, strideH, tmp) || !CheckedAdd(tmp, ONE_U64, hoExpand) ||
        !CheckedMul(tilingData_.get_wo() - 1, strideW, tmp) || !CheckedAdd(tmp, ONE_U64, woExpand)) {
        reason = "b1_resident_geometry_overflow";
        return false;
    }
    const uint64_t a1Pbuffer = tilingData_.get_al1Pbuffer() == 0 ? DB_OFF : tilingData_.get_al1Pbuffer();
    const uint64_t maxHiCount = Ops::Base::CeilDiv(singleCoreM + wi - 1, wi);
    uint64_t halo = 0;
    uint64_t maxPackLocalHo = 0;
    uint64_t packPlane = 0;
    uint64_t a1PackBytes = 0;
    if (!CheckedMul(hk - 1, dilationH, halo) || !CheckedAdd(maxHiCount, halo, maxPackLocalHo)) {
        reason = "b1_resident_pack_h_overflow";
        return false;
    }
    maxPackLocalHo = std::min(maxPackLocalHo, hoExpand);
    if (!CheckedMul(maxPackLocalHo, woExpand, packPlane) || !CheckedMul(packPlane, coutAlign, tmp) ||
        !CheckedMul(tmp, dtypeByteL0a_, a1PackBytes)) {
        reason = "b1_resident_a1_overflow";
        return false;
    }

    // 驻留布局：A1 优先保持 host 下发份数；双缓冲放不下时退化单缓冲；单缓冲也放不下则不开。
    // B1 驻留期间单份布局（覆盖即破坏驻留语义），bias/scale 仍按窗口重装（计入 fixedBytes）。
    b1ResidentScore.nCnt = nCnt;
    b1ResidentScore.b1FullBytes = b1FullBytes;
    b1ResidentScore.a1PackBytes = a1PackBytes;
    if (a1Pbuffer * a1PackBytes + b1FullBytes + fixedBytes <= platformInfo_.l1_size) {
        b1ResidentScore.eligible = true;
        return true;
    }
    if (a1PackBytes + b1FullBytes + fixedBytes <= platformInfo_.l1_size) {
        b1ResidentScore.eligible = true;
        b1ResidentScore.a1Degraded = true;
        return true;
    }
    reason = "b1_resident_l1_capacity";
    return false;
}

void Conv3DDXV2SmallKernelTiling::LogSmallKernelMpackResult(SmallKernelMpackOrigin origin, const char* status,
                                                            const char* reason, const SmallKernelMpackScore& score,
                                                            const SmallKernelResidentB0Score& residentScore)
{
    OP_LOGD(opName_,
            "Small-kernel M-pack: tilingOrigin=%s, repoOriginalSingleCoreM=%lu, repoOriginalCoreNum=%lu, "
            "repoPostpackStatus=%s, reason=%s, baseM=%u, baseN=%u, baseK=%u, singleCoreM=%lu, q=%lu, "
            "mPackCnt=%lu, activeCore=%lu, maxCoreL0Tiles=%lu, maxCoreA1Bytes=%lu, totalA1Bytes=%lu, "
            "packTaskCount=%lu, L1Used=%lu, residentB0=%u, fullB0Bytes=%lu, perCoreRunMinUsers=%lu, "
            "maxCoreCurrentBLoads=%lu, maxCoreResidentBLoads=%lu, pA=%u, pB=%u, pC=%u.",
            origin == SmallKernelMpackOrigin::REPO ? "repo" : "computed", repoOriginalSingleCoreM_,
            repoOriginalCoreNum_, status, reason, tilingData_.get_baseM(), tilingData_.get_baseN(),
            tilingData_.get_baseK(), score.singleCoreM, score.q, score.mPackCnt, score.activeCoreNum,
            score.maxCoreL0TileCount, score.maxCoreA1Bytes, score.totalA1Bytes, score.packTaskCount, score.l1Used,
            static_cast<uint32_t>(residentScore.eligible), residentScore.fullB0Bytes,
            residentScore.perCoreRunMinUsers == UINT64_MAX ? 0 : residentScore.perCoreRunMinUsers,
            residentScore.maxCoreCurrentBLoads, residentScore.maxCoreResidentBLoads,
            static_cast<uint32_t>(tilingData_.get_al0Pbuffer()), static_cast<uint32_t>(tilingData_.get_bl0Pbuffer()),
            static_cast<uint32_t>(tilingData_.get_cl0Pbuffer()));
}

bool Conv3DDXV2SmallKernelTiling::ApplySmallKernelMpackPostTiling(SmallKernelMpackOrigin origin)
{
    const char* reason = "none";
    SmallKernelMpackScore emptyScore;
    SmallKernelResidentB0Score emptyResidentScore;
    if (!ValidateSmallKernelMpackSource(origin, reason)) {
        LogSmallKernelMpackResult(origin, "blocked", reason, emptyScore, emptyResidentScore);
        if (origin == SmallKernelMpackOrigin::REPO) {
            OP_LOGW(opName_, "repo_postpack_block_reason=%s", reason);
        }
        return false;
    }

    // al1Pbuffer=0 是知识库 ABI 的单缓冲哨兵；归一化为 1 后，Kernel 与 computed 路径共享同一合同。
    if (tilingData_.get_al1Pbuffer() == 0) {
        tilingData_.set_al1Pbuffer(DB_OFF);
    }
    // 无论来源是 repo 还是 computed，都先清除本模式位；不满足自然谓词时完整保留来源 buffer。
    SetSmallKernelResidentB0Flag(false);

    SmallKernelMpackScore q1Score;
    if (!EvaluateSmallKernelMpackCandidate(ONE_U64, q1Score, reason)) {
        LogSmallKernelMpackResult(origin, "blocked", reason, q1Score, emptyResidentScore);
        if (origin == SmallKernelMpackOrigin::REPO) {
            OP_LOGW(opName_, "repo_postpack_block_reason=%s", reason);
        }
        return false;
    }

    SmallKernelMpackScore bestScore = q1Score;
    uint64_t hw = 0;
    if (!CheckedMul(tilingData_.get_hi(), tilingData_.get_wi(), hw)) {
        reason = "candidate_hw_overflow";
        LogSmallKernelMpackResult(origin, "blocked", reason, emptyScore, emptyResidentScore);
        return false;
    }
    const uint64_t qMaxByHw = Ops::Base::CeilDiv(hw, static_cast<uint64_t>(tilingData_.get_baseM()));
    const uint64_t qMaxByKernelAbi = UINT32_MAX / static_cast<uint64_t>(tilingData_.get_baseM());
    const uint64_t qMax = std::min(qMaxByHw, qMaxByKernelAbi);
    for (uint64_t q = 2UL; q <= qMax; ++q) {
        const char* candidateReason = "none";
        SmallKernelMpackScore candidate;
        if (!EvaluateSmallKernelMpackCandidate(q, candidate, candidateReason)) {
            continue;
        }
        // q>1 必须同时减少全局 A1 字节与 pack 数，并且不能提高最忙核的 L0 tile 数。
        if (candidate.totalA1Bytes >= q1Score.totalA1Bytes || candidate.packTaskCount >= q1Score.packTaskCount ||
            candidate.maxCoreL0TileCount > q1Score.maxCoreL0TileCount) {
            continue;
        }
        if (IsBetterSmallKernelMpackScore(candidate, bestScore)) {
            bestScore = candidate;
        }
    }

    tilingData_.set_singleCoreM(bestScore.singleCoreM);
    tilingData_.set_coreNum(bestScore.activeCoreNum);
    SmallKernelResidentB0Score residentScore;
    const char* residentReason = "none";
    if (EvaluateSmallKernelResidentB0(bestScore, residentScore, residentReason)) {
        SetSmallKernelResidentB0Flag(true);
        // resident B0 独占一个完整 L0B bank；A0 仍保持两 bank，C0 保持原单缓冲串行合同。
        tilingData_.set_al0Pbuffer(DB_ON);
        tilingData_.set_bl0Pbuffer(DB_OFF);
        tilingData_.set_cl0Pbuffer(DB_OFF);
    }
    // B1 L1 驻留决策：窗口化布局 + 按需装载，容量判据与 A1 缓冲份数在此一次性定死，
    // Kernel 侧只读 smallKernelFlags bit1 与下发后的 al1Pbuffer。
    SmallKernelB1ResidentScore b1ResidentScore;
    const char* b1ResidentReason = "none";
    if (EvaluateSmallKernelB1Resident(bestScore, b1ResidentScore, b1ResidentReason)) {
        SetSmallKernelB1ResidentFlag(true);
        if (b1ResidentScore.a1Degraded) {
            // 全量 B1 挤占了第二个 A1 buffer：A1 退化为单缓冲。
            tilingData_.set_al1Pbuffer(DB_OFF);
        }
    }
    LogSmallKernelMpackResult(origin, "accepted", residentReason, bestScore, residentScore);
    return true;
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
        uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                  static_cast<uint64_t>(tilingRunInfo_.k0));
        uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;
        // K 需要分段时，早期能力检查与最终 tiling 保持同一条件：L0A/L0B 的每个 DB bank
        // 都要能容纳超过一个 k0 的基本块。不再以 N 宽度推导 full-K 容量。
        if (kTotal > tilingRunInfo_.k0 &&
            (dtypeByteL0a_ == 0 || dtypeByteL0b_ == 0 ||
             platformInfo_.l0_ab_size / DB_ON / dtypeByteL0b_ / minSingleCoreCin <= tilingRunInfo_.k0 ||
             platformInfo_.l0_ab_size / DB_ON / dtypeByteL0a_ / tilingRunInfo_.m0 <= tilingRunInfo_.k0)) {
            return false;
        }
    }
    uint64_t maxMByL0C = CalcSmallKernelMaxMByL0C(minSingleCoreCin, DB_OFF);
    uint64_t maxMByL0A = CalcSmallKernelMaxMByL0A(DB_OFF);
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t maxSingleCoreM = CalcMaxSingleCoreMByL1(std::min(hwI, static_cast<uint64_t>(MAX_BASE_MN)), DB_OFF,
                                                     minSingleCoreCin);
    uint64_t l1FixedSize = CalcSmallKernelL1FixedSize(minSingleCoreCin);
    uint64_t a1Size = CalcSmallKernelA1Size(maxSingleCoreM);
    uint64_t l1UsedSize = a1Size <= UINT64_MAX - l1FixedSize ? l1FixedSize + a1Size : UINT64_MAX;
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
