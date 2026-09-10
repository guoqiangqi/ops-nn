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
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

// ==================== 公共路径 ====================
uint32_t Conv3DDXV2SmallKernelTiling::SelectSmallKernelC0Pbuffer(uint64_t maxRounds, uint64_t blocksPerTask,
                                                                 uint64_t bankBytes, uint64_t capacityBytes)
{
    return maxRounds * blocksPerTask > ONE_U64 && DB_ON * bankBytes <= capacityBytes ? DB_ON : DB_OFF;
}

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

ge::graphStatus Conv3DDXV2SmallKernelTiling::GetWorkspaceSize()
{
    // 基础 16M + vecTrans/splitK 由 InnerProduct 基类统一计算。
    return Conv3DDXV2InnerProductTiling::GetWorkspaceSize();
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
        uint64_t criticalCost = UINT64_MAX;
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

        // 搬运估算（纯字节，无经验系数）：A1 每块搬一次；B1 每核首次装载一次，
        // 之后仅当相邻轮（basicIdx += activeCoreNum）nIdx 变化时重装——activeCoreNum 整除
        // nDim 时每核 nIdx 恒定，零重装。
        uint64_t activeRounds = activeCoreNum == 0 ? 0 : Ops::Base::CeilDiv(totalCnt, activeCoreNum);
        uint64_t bReloadCnt = activeCoreNum;
        if (activeCoreNum % nDim != 0 && activeRounds > 1) {
            bReloadCnt = saturatingMul(activeRounds, activeCoreNum);
        }
        uint64_t aLoadCost = saturatingMul(CalcSmallKernelA1Size(singleCoreM), totalCnt);
        uint64_t bTileSize = saturatingMul(saturatingMul(kTotal, singleCoreN), dtypeByteL0b_);
        uint64_t bLoadCost = saturatingMul(bTileSize, bReloadCnt);
        uint64_t loadBytes = saturatingAdd(aLoadCost, bLoadCost);
        uint64_t l0cUse = Ops::Base::CeilAlign(singleCoreM, m0) * singleCoreN * dtypeByteL0c_;

        // 使用与最终 tiling 完全相同的容量计算记录候选 baseK/kIter，便于核对 M/N 选择后的真实 K 分块。
        L0TilingParams candidateL0Params = l0Params;
        candidateL0Params.baseM = static_cast<uint32_t>(Ops::Base::CeilAlign(singleCoreM, m0));
        candidateL0Params.baseN = static_cast<uint32_t>(singleCoreN);
        InitSmallKernelL0ABTiling(candidateL0Params, kTotal);
        uint64_t kIter = Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(candidateL0Params.baseK));
        // 临界路径 = 最忙核的块数 × (K 段数 + 1)。每块除 K 循环外有一条 A1 准备到首段
        // Mmad 的串行链路，至少占据一个 K 段的时隙，计 1 段；不引入随 dtype 漂移的
        // 等价开销系数。
        uint64_t blockStages = kIter > UINT64_MAX - 1 ? UINT64_MAX : kIter + 1;
        uint64_t criticalCost = blockStages > UINT64_MAX / activeRounds ? UINT64_MAX : blockStages * activeRounds;

        // 比较链：满核优先 -> 临界路径 -> 搬运字节 -> L0C 利用 -> 宽 N。
        bool isBetter = !best.valid || activeCoreNum > best.activeCoreNum ||
                        (activeCoreNum == best.activeCoreNum && criticalCost < best.criticalCost) ||
                        (activeCoreNum == best.activeCoreNum && criticalCost == best.criticalCost &&
                         loadBytes < best.l1LoadCost) ||
                        (activeCoreNum == best.activeCoreNum && criticalCost == best.criticalCost &&
                         loadBytes == best.l1LoadCost && l0cUse > best.l0cUse) ||
                        (activeCoreNum == best.activeCoreNum && criticalCost == best.criticalCost &&
                         loadBytes == best.l1LoadCost && l0cUse == best.l0cUse && singleCoreN > best.singleCoreN);
        if (isBetter) {
            best = {singleCoreM, singleCoreN,  nDim,   activeCoreNum,
                    loadBytes,   totalCnt,     l0cUse, candidateL0Params.baseK,
                    kIter,       criticalCost, true};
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
    smallKernelSingleCoreM_ = best.singleCoreM;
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
    // M 搜索下限取 128：64 行的基本块在 cube 上只有 4 个 M 分形，装载/发起开销无法被
    // 计算掩盖（实测 T33 类 case 劣化 30%+）；128 是结构下限而非调参。
    uint64_t minCandidateM = maxCandidateM >= BASIC_BLOCK_SIZE_128 ? BASIC_BLOCK_SIZE_128 : m0;
    uint64_t bestSingleCoreM = 0;
    SmallKernelCoreScore bestScore;
    uint64_t bestCriticalCost = UINT64_MAX;

    for (uint64_t singleCoreM = maxCandidateM;; singleCoreM -= m0) {
        SmallKernelCoreScore score = CalcSmallKernelCoreScore(hwI, batchDepth, coreNum, singleCoreM);
        L0TilingParams candidateL0Params = l0Params;
        candidateL0Params.baseM = static_cast<uint32_t>(singleCoreM);
        candidateL0Params.baseN = static_cast<uint32_t>(singleCoreN);
        InitSmallKernelL0ABTiling(candidateL0Params, kTotal);
        uint64_t kIter = candidateL0Params.baseK == 0 ?
                             UINT64_MAX :
                             Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(candidateL0Params.baseK));
        // 与 N 候选评分同一模型：块数 × (K 段数 + 1)。M 变大减少块数但挤压 baseK，
        // 两个方向的代价在此统一度量；完全同分时保留更大 M（A1 字节数不能反映
        // Cube 对不同 M 形状的执行效率）。
        uint64_t blockStages = kIter == UINT64_MAX || kIter > UINT64_MAX - 1 ? UINT64_MAX : kIter + 1;
        uint64_t criticalCost = !score.valid || blockStages > UINT64_MAX / score.maxRounds ?
                                    UINT64_MAX :
                                    blockStages * score.maxRounds;
        bool isBetter = score.valid &&
                        (!bestScore.valid || score.activeCoreNum > bestScore.activeCoreNum ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost < bestCriticalCost) ||
                         (score.activeCoreNum == bestScore.activeCoreNum && criticalCost == bestCriticalCost &&
                          singleCoreM > bestSingleCoreM));
        if (isBetter) {
            bestScore = score;
            bestSingleCoreM = singleCoreM;
            bestCriticalCost = criticalCost;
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
    // A1 双缓冲判定统一收口到 ApplySmallKernelMpackPostTiling 的 M-pack 汇合重判处：
    // 此刻 tilingData_ 的 baseN 尚未落盘（SetTilingData 在后），B1 容量算不准，
    // 这里只下发单缓冲占位，避免用残留 baseN 误开 DB 导致 L1 越界。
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

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelB1WindowBytes()
{
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t smallCout = tilingData_.get_oriGroup() > 1 ? tilingData_.get_coutG() : tilingData_.get_cout();
    const uint64_t coutAlign = Ops::Base::CeilAlign(smallCout, c0);
    return tilingData_.get_hk() * tilingData_.get_wk() * coutAlign * tilingData_.get_baseN() * dtypeByteL0b_;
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

    const uint64_t hoExpand = (ho - 1) * strideH + 1;
    const uint64_t hiStart = mStart / wi;
    localMStart = mStart - hiStart * wi;
    const uint64_t localMEnd = localMStart + curM;
    const uint64_t hiCount = Ops::Base::CeilDiv(localMEnd, wi);
    const uint64_t halo = (hk - 1) * dilationH;
    const int64_t receptiveStart = static_cast<int64_t>(hiStart) - tilingData_.get_backpropPadUp();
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
    const uint64_t baseN = tilingData_.get_baseN();
    if (baseN == 0) {
        return false;
    }

    uint64_t biasBytes = 0;
    if (hasBiasFlag_) {
        const uint64_t biasTypeBytes = runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8) ?
                                           ge::GetSizeByDataType(ge::DT_INT32) :
                                           ge::GetSizeByDataType(ge::DT_FLOAT);
        biasBytes = Ops::Base::CeilAlign(baseN * biasTypeBytes, BYTE_64);
    }

    uint64_t scaleBytes = 0;
    const uint32_t vectorScaleCount = GetVectorScaleCount();
    if (vectorScaleCount != 0U) {
        scaleBytes = baseN * ge::GetSizeByDataType(ge::DT_INT64) * vectorScaleCount;
    }
    // A1/B1 are selected together in the post-tiling stage.  Keep this value limited to
    // channel-wise/static L1 so a B1 window is never counted twice.
    fixedBytes = biasBytes + scaleBytes;
    return true;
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
        normalizedAl1Pbuffer > DB_ON) {
        reason = origin == SmallKernelMpackOrigin::REPO ? "repo_buffer_contract" : "computed_buffer_contract";
        return false;
    }
    if (tilingData_.get_oriGroup() == 0 || tilingData_.get_group() == 0) {
        reason = "source_group_field";
        return false;
    }

    const uint64_t l0aBytes = tilingData_.get_baseM() * tilingData_.get_baseK() * dtypeByteL0a_ *
                              tilingData_.get_al0Pbuffer();
    const uint64_t l0bBytes = tilingData_.get_baseN() * tilingData_.get_baseK() * dtypeByteL0b_ *
                              tilingData_.get_bl0Pbuffer();
    const uint64_t alignedBaseM = Ops::Base::CeilAlign(static_cast<uint64_t>(tilingData_.get_baseM()),
                                                       static_cast<uint64_t>(tilingRunInfo_.m0));
    const uint64_t l0cBytes = alignedBaseM * tilingData_.get_baseN() * dtypeByteL0c_ * tilingData_.get_cl0Pbuffer();
    if (l0aBytes > platformInfo_.l0_ab_size || l0bBytes > platformInfo_.l0_ab_size ||
        l0cBytes > platformInfo_.l0_c_size) {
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

    const uint64_t singleCoreM = q * baseM;
    const uint64_t hw = hi * wi;
    const uint64_t woExpand = (wo - 1) * strideW + 1;
    const uint64_t hoExpand = (tilingData_.get_ho() - 1) * strideH + 1;
    if (singleCoreM > UINT32_MAX) {
        reason = "candidate_geometry_overflow";
        return false;
    }
    const uint64_t smallCout = tilingData_.get_oriGroup() > 1 ? tilingData_.get_coutG() : tilingData_.get_cout();
    const uint64_t coutAlign = Ops::Base::CeilAlign(smallCout, c0);

    const uint64_t maxLocalMEnd = singleCoreM + wi - 1;
    const uint64_t maxHiCount = Ops::Base::CeilDiv(maxLocalMEnd, wi);
    uint64_t maxPackLocalHo = maxHiCount + (hk - 1) * dilationH;
    maxPackLocalHo = std::min(maxPackLocalHo, hoExpand);
    const uint64_t packPlane = maxPackLocalHo * woExpand;
    const uint64_t dn2nzStride = strideH * woExpand * c0;
    // API 硬上限（load3d/Dn2Nz 的 16bit 域）。
    if (packPlane == 0 || packPlane > 16384 || dn2nzStride > 16384 || maxPackLocalHo > 32767 || woExpand == 0 ||
        woExpand > 32767 || coutAlign == 0 || coutAlign > 65535 || baseM > 65535) {
        reason = "candidate_api_capacity";
        return false;
    }

    uint64_t fixedL1Bytes = 0;
    if (!CalcSmallKernelMpackFixedL1Bytes(fixedL1Bytes)) {
        reason = "candidate_fixed_l1";
        return false;
    }
    const uint64_t a1PackBytes = packPlane * coutAlign * dtypeByteL0a_;
    // A1 双缓冲优先：MTE2 预装下一 pack 与 M 计算重叠，是每轮任务都吃到的收益；
    // 放不下 2 份时回退单缓冲（候选自身仍有效，DB 决策在 CalStepK 统一下发）。
    uint64_t a1PbufferCandidate = DB_ON;
    const uint64_t b1WindowBytes = CalcSmallKernelB1WindowBytes();
    if (DB_ON * a1PackBytes + b1WindowBytes + fixedL1Bytes > platformInfo_.l1_size) {
        a1PbufferCandidate = DB_OFF;
    }
    const uint64_t l1Used = a1PbufferCandidate * a1PackBytes + b1WindowBytes + fixedL1Bytes;
    if (l1Used > platformInfo_.l1_size) {
        reason = "candidate_l1_capacity";
        return false;
    }

    const uint64_t mPackCnt = Ops::Base::CeilDiv(hw, singleCoreM);
    const uint64_t groupCnt = tilingData_.get_oriGroup() > 1 ? tilingData_.get_group() : ONE_U64;
    const uint64_t nCnt = tilingData_.get_oriGroup() > 1 ?
                              ONE_U64 :
                              Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()),
                                                 static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    const uint64_t packTaskCount = tilingData_.get_batch() * groupCnt * mPackCnt * nCnt;
    if (mPackCnt == 0 || nCnt == 0 || packTaskCount == 0) {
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
            const uint64_t packStart = mIdx * singleCoreM;
            if (packStart >= hw) {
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
            const uint64_t actualPackPlane = packLocalHoSize * woExpand;
            const uint64_t actualPackBytes = actualPackPlane * coutAlign * dtypeByteL0a_;
            // load3d/Dn2Nz 的 16bit 域约束（与候选阶段同一锚点）。
            if (actualPackPlane == 0 || actualPackPlane > 16384 || packLocalHoSize > 32767) {
                reason = "candidate_pack_accounting";
                return false;
            }
            coreA1Bytes += actualPackBytes;
            totalA1Bytes += actualPackBytes;
            coreL0TileCount += mL0Cnt;

            for (uint64_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
                const uint64_t subOffset = subIdx * baseM;
                const uint64_t subStart = packStart + subOffset;
                const uint64_t mStartPt = packLocalMStart + subOffset;
                const uint64_t packLogicalEnd = packLocalMStart + curPackM;
                if (subStart >= hw) {
                    reason = "candidate_sub_mapping";
                    return false;
                }
                const uint64_t curM = std::min(baseM, hw - subStart);
                const uint64_t subLogicalEnd = mStartPt + curM;
                if (packLocalMStart > mStartPt || subLogicalEnd > packLogicalEnd || mStartPt > 32767 || curM == 0 ||
                    curM > 65535) {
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
                // pack 坐标系自洽性：子块的 mStartPt 必须等于 pack 内行偏移（kernel 侧 A1 寻址合同）。
                const uint64_t packHiStart = packStart / wi;
                const uint64_t subHiStart = subStart / wi;
                const uint64_t descriptorMStartPt = (subHiStart - packHiStart) * wi + subLocalMStart;
                if (descriptorMStartPt != mStartPt) {
                    reason = "candidate_sub_coordinate_mismatch";
                    return false;
                }
                // 子块感受野必须落在 pack 感受野内（A1 pack 复用的前提）。
                const bool subHasValidDedy = subLocalHoStart < hoExpand;
                if (subHasValidDedy && (subLocalHoStart < packLocalHoStart ||
                                        subLocalHoStart + subLocalHoSize > packLocalHoStart + packLocalHoSize)) {
                    reason = "candidate_sub_h_not_in_pack";
                    return false;
                }
                if (subHasValidDedy) {
                    const uint64_t logicalRowOffsetElems = (subLocalHoStart - packLocalHoStart) * woExpand * c0;
                    if (logicalRowOffsetElems >= actualPackPlane * c0) {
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
    const bool preferSmallerPack = EnableNormalPerfGate() && runInfo_.groups == ONE_U32;
    if (preferSmallerPack && lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.q != rhs.q) {
        return !rhs.valid || lhs.q < rhs.q;
    }
    return !rhs.valid || lhs.maxCoreL0TileCount < rhs.maxCoreL0TileCount ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes < rhs.maxCoreA1Bytes) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes < rhs.totalA1Bytes) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes == rhs.totalA1Bytes && lhs.packTaskCount < rhs.packTaskCount) ||
           (lhs.maxCoreL0TileCount == rhs.maxCoreL0TileCount && lhs.maxCoreA1Bytes == rhs.maxCoreA1Bytes &&
            lhs.totalA1Bytes == rhs.totalA1Bytes && lhs.packTaskCount == rhs.packTaskCount && lhs.q < rhs.q);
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

    const bool prioritizeFullB1 = EnableNormalPerfGate() && runInfo_.groups == ONE_U32;
    const uint64_t b1WindowBytes = CalcSmallKernelB1WindowBytes();
    uint64_t fixedL1Bytes = 0;
    if (b1WindowBytes == 0 || !CalcSmallKernelMpackFixedL1Bytes(fixedL1Bytes)) {
        return false;
    }

    SmallKernelMpackScore bestScore = q1Score;
    SmallKernelMpackScore bestResidentScore;
    SmallKernelMpackScore bestTiledDbScore;
    auto updateModeCandidates = [&](const SmallKernelMpackScore& candidate) {
        if (!prioritizeFullB1) {
            return;
        }
        SmallKernelB1ResidentScore residentCandidate;
        const char* residentCandidateReason = "none";
        if (EvaluateSmallKernelB1Resident(candidate, residentCandidate, residentCandidateReason) &&
            IsBetterSmallKernelMpackScore(candidate, bestResidentScore)) {
            bestResidentScore = candidate;
        }
        const uint64_t candidateRounds = Ops::Base::CeilDiv(candidate.packTaskCount, candidate.activeCoreNum);
        const uint64_t candidateA1Bytes = CalcSmallKernelA1Size(candidate.singleCoreM);
        if (candidateRounds > ONE_U64 &&
            DB_ON * candidateA1Bytes + DB_ON * b1WindowBytes + fixedL1Bytes <= platformInfo_.l1_size &&
            IsBetterSmallKernelMpackScore(candidate, bestTiledDbScore)) {
            bestTiledDbScore = candidate;
        }
    };
    updateModeCandidates(q1Score);
    const uint64_t hw = static_cast<uint64_t>(tilingData_.get_hi()) * tilingData_.get_wi();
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
        updateModeCandidates(candidate);
    }

    const bool useResidentB1 = prioritizeFullB1 && bestResidentScore.valid &&
                               bestResidentScore.maxCoreL0TileCount <= bestScore.maxCoreL0TileCount;
    const bool useTiledB1Db = prioritizeFullB1 && !useResidentB1 && bestTiledDbScore.valid;
    if (useResidentB1) {
        bestScore = bestResidentScore;
    } else if (useTiledB1Db) {
        bestScore = bestTiledDbScore;
    }

    tilingData_.set_singleCoreM(bestScore.singleCoreM);
    tilingData_.set_coreNum(bestScore.activeCoreNum);
    const uint64_t a1PackBytes = CalcSmallKernelA1Size(bestScore.singleCoreM);
    if (a1PackBytes == 0) {
        return false;
    }
    const uint64_t maxRoundsPerCore = Ops::Base::CeilDiv(bestScore.packTaskCount, bestScore.activeCoreNum);
    const bool taskDbEligible = maxRoundsPerCore > ONE_U64;
    const bool a1DbEligible = taskDbEligible &&
                              DB_ON * a1PackBytes + b1WindowBytes + fixedL1Bytes <= platformInfo_.l1_size;
    tilingData_.set_al1Pbuffer((useResidentB1 || useTiledB1Db) ? (taskDbEligible ? DB_ON : DB_OFF) :
                                                                 (a1DbEligible ? DB_ON : DB_OFF));
    tilingData_.set_bl1Pbuffer(useTiledB1Db ? DB_ON : DB_OFF);
    SetSmallKernelB1ResidentFlag(false);

    // K-level DB is independent from L1 residency.  Preserve the selected baseK and enable both
    // L0 banks whenever the two-bank layout is legal and has at least two K blocks.
    const uint64_t smallCout = tilingData_.get_oriGroup() > 1 ? tilingData_.get_coutG() : tilingData_.get_cout();
    const uint64_t kTotal = Ops::Base::CeilAlign(smallCout, static_cast<uint64_t>(tilingData_.get_c0())) *
                            tilingData_.get_hk() * tilingData_.get_wk();
    const uint64_t kIter = Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(tilingData_.get_baseK()));
    const bool l0DbEligible = kIter > ONE_U64 &&
                              DB_ON * static_cast<uint64_t>(tilingData_.get_baseM()) * tilingData_.get_baseK() *
                                      dtypeByteL0a_ <=
                                  platformInfo_.l0_ab_size &&
                              DB_ON * static_cast<uint64_t>(tilingData_.get_baseN()) * tilingData_.get_baseK() *
                                      dtypeByteL0b_ <=
                                  platformInfo_.l0_ab_size;
    if (l0DbEligible) {
        tilingData_.set_al0Pbuffer(DB_ON);
        tilingData_.set_bl0Pbuffer(DB_ON);
    }

    const uint64_t mBlocksPerTask = Ops::Base::CeilDiv(bestScore.singleCoreM,
                                                       static_cast<uint64_t>(tilingData_.get_baseM()));
    const uint64_t c0BankBytes = Ops::Base::CeilAlign(static_cast<uint64_t>(tilingData_.get_baseM()),
                                                      static_cast<uint64_t>(tilingRunInfo_.m0)) *
                                 tilingData_.get_baseN() * dtypeByteL0c_;
    tilingData_.set_cl0Pbuffer(
        SelectSmallKernelC0Pbuffer(maxRoundsPerCore, mBlocksPerTask, c0BankBytes, platformInfo_.l0_c_size));
    SmallKernelResidentB0Score residentScore;
    const char* residentReason = "none";
    if (!l0DbEligible && EvaluateSmallKernelResidentB0(bestScore, residentScore, residentReason)) {
        SetSmallKernelResidentB0Flag(true);
        // resident B0 独占一个完整 L0B bank；A0 仍保持两 bank，C0 保持原单缓冲串行合同。
        tilingData_.set_al0Pbuffer(DB_ON);
        tilingData_.set_bl0Pbuffer(DB_OFF);
        tilingData_.set_cl0Pbuffer(DB_OFF);
    }
    // Normal group=1 has already selected R/T/S across all q candidates. Other paths retain their legacy policy.
    SmallKernelB1ResidentScore b1ResidentScore;
    const char* b1ResidentReason = "none";
    if (tilingData_.get_oriGroup() == 1) {
        const uint64_t aBanks = tilingData_.get_al1Pbuffer();
        if (prioritizeFullB1 && useResidentB1) {
            SetSmallKernelB1ResidentFlag(true);
        } else if (prioritizeFullB1) {
            if (!useTiledB1Db && taskDbEligible && aBanks == DB_ON &&
                aBanks * a1PackBytes + DB_ON * b1WindowBytes + fixedL1Bytes <= platformInfo_.l1_size) {
                tilingData_.set_bl1Pbuffer(DB_ON);
            }
        } else if (EvaluateSmallKernelB1Resident(bestScore, b1ResidentScore, b1ResidentReason)) {
            SetSmallKernelB1ResidentFlag(true);
        } else if (taskDbEligible &&
                   aBanks * a1PackBytes + DB_ON * b1WindowBytes + fixedL1Bytes <= platformInfo_.l1_size) {
            tilingData_.set_bl1Pbuffer(DB_ON);
        }
    } else if (taskDbEligible) {
        // Group A1/B1 ownership is independent: enable every legal second bank without changing baseM/baseN.
        const uint64_t aBanks = tilingData_.get_al1Pbuffer();
        if (aBanks * a1PackBytes + DB_ON * b1WindowBytes + fixedL1Bytes <= platformInfo_.l1_size) {
            tilingData_.set_bl1Pbuffer(DB_ON);
        }
    }
    LogSmallKernelMpackResult(origin, "accepted", residentReason, bestScore, residentScore);
    // key4 模板不携带 split 专属标志；priority 94 的 split 模板独立生成 key5。
    tilingData_.set_smallKernelFlags(static_cast<uint8_t>(tilingData_.get_smallKernelFlags() & ~0x4U));
    loadB1Condition_ = ENABLE_SMALL_KERNEL;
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
        if (EnableNormalPerfGate() && opType_ == optiling::OpTypeV2::kConv3DTransposeV2 && runInfo_.groups == ONE_U32) {
            const uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
            return batchDepth != 0 && computation <= (SMALL_KERNEL_COMPUTE_THRESHOLD - 1) / batchDepth;
        }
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

// ==================== group = 1 ====================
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
    const uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(tilingData_.get_cout()), c0);
    const uint64_t kTotal = coutAlign * tilingData_.get_hk() * tilingData_.get_wk();
    residentScore.fullB0Bytes = kTotal * baseN * dtypeByteL0b_;

    if (tilingData_.get_oriGroup() != ONE_U32) {
        reason = "resident_group_disabled";
        return false;
    }
    if (runInfo_.filterFormat != ge::FORMAT_NDHWC) {
        reason = "resident_filter_format";
        return false;
    }
    if (tilingData_.get_al0Pbuffer() != DB_ON || tilingData_.get_bl0Pbuffer() != DB_ON ||
        tilingData_.get_cl0Pbuffer() != DB_OFF || tilingData_.get_al1Pbuffer() > DB_ON ||
        tilingData_.get_bl1Pbuffer() != DB_OFF) {
        reason = "resident_source_buffer_contract";
        return false;
    }
    if (residentScore.fullB0Bytes > platformInfo_.l0_ab_size) {
        reason = "resident_full_b0_capacity";
        return false;
    }
    const uint64_t residentA0Bytes = baseM * baseK * dtypeByteL0a_ * DB_ON;
    if (residentA0Bytes > platformInfo_.l0_ab_size) {
        reason = "resident_a0_capacity";
        return false;
    }

    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()),
                                             static_cast<uint64_t>(tilingData_.get_singleCoreCin()));
    const uint64_t kIter = Ops::Base::CeilDiv(kTotal, baseK);
    const uint64_t hiWi = static_cast<uint64_t>(tilingData_.get_hi()) * tilingData_.get_wi();
    if (!mpackScore.valid || mpackScore.activeCoreNum != SMALL_KERNEL_CORE_NUM || mpackScore.mPackCnt == 0 ||
        mpackScore.packTaskCount == 0 || nCnt == 0 || kIter == 0 || hiWi == 0) {
        reason = "resident_task_contract";
        return false;
    }

    // 复用性审计：逐核回放任务序列，按 nIdx 连续段（run）统计驻留的装载次数与使用块数。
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
            const uint64_t packStart = mIdx * mpackScore.singleCoreM;
            if (packStart >= hiWi) {
                reason = "resident_pack_mapping";
                return false;
            }
            const uint64_t curPackM = std::min(mpackScore.singleCoreM, hiWi - packStart);
            const uint64_t users = Ops::Base::CeilDiv(curPackM, baseM);
            if (users == 0) {
                reason = "resident_current_load_overflow";
                return false;
            }
            coreCurrentLoads += users * kIter;
            if (hasRun && nIdx != runKey) {
                residentScore.perCoreRunMinUsers = std::min(residentScore.perCoreRunMinUsers, runUsers);
                coreResidentLoads += kIter;
                runUsers = 0;
            }
            runUsers += users;
            runKey = nIdx;
            hasRun = true;
        }
        if (!hasRun) {
            reason = "resident_inactive_core";
            return false;
        }
        residentScore.perCoreRunMinUsers = std::min(residentScore.perCoreRunMinUsers, runUsers);
        coreResidentLoads += kIter;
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

bool Conv3DDXV2SmallKernelTiling::EvaluateSmallKernelB1Resident(const SmallKernelMpackScore& mpackScore,
                                                                SmallKernelB1ResidentScore& b1ResidentScore,
                                                                const char*& reason)
{
    b1ResidentScore = {};
    if (tilingData_.get_oriGroup() != 1) {
        reason = "b1_resident_group";
        return false;
    }
    const bool prioritizeFullB1 = EnableNormalPerfGate() && runInfo_.groups == ONE_U32;
    if (!prioritizeFullB1 && tilingData_.get_cin() <= tilingData_.get_singleCoreCin()) {
        reason = "b1_resident_single_window";
        return false;
    }
    const uint64_t singleCoreCin = tilingData_.get_singleCoreCin();
    const uint64_t nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(tilingData_.get_cin()), singleCoreCin);
    if (nCnt == 0 || (!prioritizeFullB1 && nCnt > 32)) {
        reason = "b1_resident_window_overflow";
        return false;
    }

    // 单窗口 B1 大小与 A1 pack 大小复用 Mpack 候选的同一容量口径。
    uint64_t fixedBytes = 0;
    if (!CalcSmallKernelMpackFixedL1Bytes(fixedBytes)) {
        reason = "b1_resident_fixed_l1";
        return false;
    }
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t smallCout = tilingData_.get_cout();
    const uint64_t coutAlign = Ops::Base::CeilAlign(smallCout, c0);
    const uint64_t b1FullBytes = tilingData_.get_hk() * tilingData_.get_wk() * coutAlign * tilingData_.get_baseN() *
                                 dtypeByteL0b_ * nCnt;

    // A1 pack 字节数：packPlane * coutAlign * dtype（与 Mpack 候选一致）。
    const uint64_t wi = tilingData_.get_wi();
    const uint64_t hk = tilingData_.get_hk();
    const uint64_t dilationH = tilingData_.get_dilationH();
    const uint64_t singleCoreM = mpackScore.singleCoreM;
    const uint64_t strideH = tilingData_.get_strideH();
    const uint64_t strideW = tilingData_.get_strideW();
    if (wi == 0 || hk == 0 || dilationH == 0 || strideH == 0 || strideW == 0) {
        reason = "b1_resident_field_zero";
        return false;
    }
    const uint64_t hoExpand = (tilingData_.get_ho() - 1) * strideH + 1;
    const uint64_t woExpand = (tilingData_.get_wo() - 1) * strideW + 1;
    const uint64_t maxHiCount = Ops::Base::CeilDiv(singleCoreM + wi - 1, wi);
    uint64_t maxPackLocalHo = maxHiCount + (hk - 1) * dilationH;
    maxPackLocalHo = std::min(maxPackLocalHo, hoExpand);
    const uint64_t a1PackBytes = maxPackLocalHo * woExpand * coutAlign * dtypeByteL0a_;

    // Resident candidates reserve every useful A1 bank up front. This makes R/T/S a cross-q selection,
    // instead of deciding residency after a larger A1 pack has already won.
    b1ResidentScore.nCnt = nCnt;
    b1ResidentScore.b1FullBytes = b1FullBytes;
    b1ResidentScore.a1PackBytes = a1PackBytes;
    const uint64_t maxRoundsPerCore = Ops::Base::CeilDiv(mpackScore.packTaskCount, mpackScore.activeCoreNum);
    uint64_t a1Pbuffer = tilingData_.get_al1Pbuffer() == 0 ? DB_OFF : tilingData_.get_al1Pbuffer();
    if (prioritizeFullB1) {
        a1Pbuffer = maxRoundsPerCore > ONE_U64 ? DB_ON : DB_OFF;
    }
    if (a1Pbuffer * a1PackBytes + b1FullBytes + fixedBytes <= platformInfo_.l1_size) {
        b1ResidentScore.eligible = true;
        return true;
    }
    reason = "b1_resident_l1_capacity";
    return false;
}

void Conv3DDXV2SmallKernelTiling::SetSmallKernelB1ResidentFlag(bool enabled)
{
    // smallKernelFlags 的 bit1 描述本轮 B1 L1 驻留模式（叠加在 bit0 之上）。
    uint8_t flags = tilingData_.get_smallKernelFlags();
    flags = enabled ? static_cast<uint8_t>(flags | 0x2U) : static_cast<uint8_t>(flags & ~0x2U);
    tilingData_.set_smallKernelFlags(flags);
}

// ==================== group > 1 ====================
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

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallKernelTiling, 96);

} // namespace Conv
} // namespace NN
} // namespace Ops
