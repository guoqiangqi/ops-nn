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
 * \brief small kernel tiling template: N-axis full load, M-axis split, maximize core utilization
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
constexpr uint64_t SMALL_KERNEL_COMPUTE_THRESHOLD = 144 * 2048 * 2048;
constexpr uint64_t CORE_SCORE_TAIL_WEIGHT = 1000;
constexpr uint64_t CORE_SCORE_IDLE_WEIGHT = 10;
// 以下常量与 kernel 侧保持一致（conv3d_dx_small_kernel.h / Get*L1OffBytes）：
//   SMALL_KERNEL_L1_ALIGN_32B 对应 ONE_BLK_SIZE，SMALL_KERNEL_L1_ALIGN_64B 对应 bias 的
//   SMALL_KERNEL_BIAS_L1_ALIGN_BYTES，SMALL_KERNEL_L1_BANK_CNT 对应 halfL1Size 的 bank 均分。
constexpr uint64_t SMALL_KERNEL_L1_ALIGN_32B = 32;
constexpr uint64_t SMALL_KERNEL_L1_ALIGN_64B = 64;
// L1 bank 分离 bank 数：bank0（A1-ping/B1 区/bias/scale 读工作集）与 bank1（A1-pong 预载写流）
// 各占半容量，与 kernel 侧 halfL1Size（TOTAL_L1_SIZE / SMALL_KERNEL_L1_BANK_CNT）口径一致。
constexpr uint64_t SMALL_KERNEL_L1_BANK_CNT = 2;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2SmallKernelTiling::IsCapable()
{
    if (!CheckSmallKernelEnable()) {
        return false;
    }

    uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                             static_cast<uint64_t>(tilingRunInfo_.n0));
    if (cinAlign > MAX_BASE_MN) {
        return false;
    }

    if (Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }
    return true;
}

ge::graphStatus Conv3DDXV2SmallKernelTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable small kernel tiling");
    tilingRunInfo_.enableSmallKernel = true;

    if (isGetTilingFromRepo && !CheckSmallKernelRepoTilingLayout()) {
        // 旧知识库条目按旧 L1 布局生成，bank 分离布局下贴边的双缓冲计划可越过 L1（对齐差 ≤32B）。
        // 放弃回填计划，走下方就地重规划兜底：布局契约字段（baseM/al1Pbuffer/kValueSegment 等）由
        // 重规划链全部重写；其余残留字段均为 shape/dtype 决定性（kb 匹配键含 shape+pad+dtype）或
        // 小核 kernel 不读，一致性由 kb 键匹配保证。
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: SmallKernel repo tiling violates new L1 layout, re-plan.");
        isGetTilingFromRepo = false;
    }
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: SmallKernel get tiling from knowledge_tiling success.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    CoreTilingParams coreParams;
    L0TilingParams l0Params;
    SetSmallKernelCoreInfo(coreParams, l0Params);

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
    // Tiling 策略：N 轴（cin）不切分（baseN=cinAlign，16 对齐）；baseM 优先保证多核
    // 负载均衡，其上限由 L0C 单缓冲（L0c 不开启 pingpong）÷ baseN 推导并经负载均衡下调
    // （SetSmallKernelCoreInfo）；baseK 尽可能大：由 L0A/L0B 半缓冲（pingpong）÷ baseM/baseN 与
    // kTotal 取小，按类型对齐 k0（fp16/bf16→16，int8→32）。
    // L0A/L0B 恒按 pingpong 预算；半区放不下最小 k0 粒度时回退单缓冲（防 k0 强制对齐溢出）。
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    // cl0Pbuffer 由 SetSmallKernelCoreInfo 预置为 DB_OFF（L0c 不开启 pingpong，整块 L0C 单缓冲预算），
    // 此处不再覆写。

    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;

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

    // 半缓冲下限守卫：L0A/L0B 半区容纳不下最小 k0 粒度时回退单缓冲（等价原 DB trial 失败路径）
    uint32_t maxBaseKByL0aHalf = static_cast<uint32_t>(platformInfo_.l0_ab_size / DB_ON / dtypeByteL0a_ /
                                                       l0Params.baseM);
    uint32_t maxBaseKByL0bHalf = static_cast<uint32_t>(platformInfo_.l0_ab_size / DB_ON / dtypeByteL0b_ /
                                                       l0Params.baseN);
    if (maxBaseKByL0aHalf < tilingRunInfo_.k0 || maxBaseKByL0bHalf < tilingRunInfo_.k0) {
        l0Params.al0Pbuffer = DB_OFF;
        l0Params.bl0Pbuffer = DB_OFF;
    }
    l0Params.baseK = calcMaxBaseK();
    // baseK 规划摘要（L0A/L0B 半缓冲 pingpong 口径；L0B 整装由 kernel 按 kTotal×curNAlign×szB ≤ L0_AB 判定）。
    OP_LOGD(opName_, "SmallKernel baseK plan: kTotal=%llu, baseK=%u, baseM=%u, baseN=%u, al0Pbuffer=%u, bl0Pbuffer=%u.",
            kTotal, l0Params.baseK, l0Params.baseM, l0Params.baseN, l0Params.al0Pbuffer, l0Params.bl0Pbuffer);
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
    coreParams.singleCoreCin = cinAlign;
    l0Params.baseN = static_cast<uint32_t>(cinAlign);

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t coreNum = static_cast<uint64_t>(coreNum_);
    uint64_t m0 = static_cast<uint64_t>(tilingRunInfo_.m0);
    if (batchDepth == 0 || coreNum == 0 || m0 == 0) {
        coreParams.singleCoreM = 0;
        l0Params.baseM = 0;
        return;
    }

    // L0C 不开启 pingpong：按整块 L0C 单缓冲预算 baseM 上限 baseM_max =
    // (l0_c_size/4B) / baseN，16 对齐后经负载均衡下调；cl0Pbuffer 预置 DB_OFF 供此处预算推导及
    // tiling 数据输出使用，kernel 侧 InitL0TBuf 据此将整块 L0C 分配给单缓冲。
    l0Params.cl0Pbuffer = DB_OFF;
    uint64_t maxSingleCoreMByL0C = CalcSmallKernelMaxMByL0C(cinAlign, l0Params.cl0Pbuffer);
    uint64_t maxM = std::min(hwI, static_cast<uint64_t>(MAX_BASE_MN));
    // B1 pingpong 决策（尽可能开启），减少第一次搬运太长导致mac利用率下降：非FZ且分段预算可行（精确落位下
    // 2×最小段 + bias/scale 预留后 A1 仍有可行 M）即开启；单段覆盖全部 K（2×全量 B1 可容）时
    // pingpong 退化为驻留，CalStepK 将 kValueSegment 钳回 0 诚实上报全载。
    // 预算模型（③ 修复）：以 bank 分离布局的逐块落位复刻 kernel（CalcSmallKernelBank0End/PongEnd），
    // 不再用 (L1 - l1Fixed)/a1Pbuffer 粗算；M 选取按最小段预留（b1RegionForM），CalStepK 再精确放大。
    const uint64_t fullRegion = CalcSmallKernelB1Size();
    const uint64_t minSegRegion = DB_ON * CalcSmallKernelMinSegBytes();
    enableB1Seg_ = false;
    uint64_t b1RegionForM = fullRegion;
    if (static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) != ge::FORMAT_FRACTAL_Z) {
        if (CalcMaxSingleCoreMByL1(maxM, DB_OFF, minSegRegion) >= m0) {
            enableB1Seg_ = true;
            b1RegionForM = minSegRegion;
        }
    }
    uint64_t maxSingleCoreM = std::min(
        {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_ON), CalcMaxSingleCoreMByL1(maxM, DB_OFF, b1RegionForM)});
    if (maxSingleCoreM < m0) {
        coreParams.singleCoreM = 0;
        l0Params.baseM = 0;
        return;
    }

    // 基本块分块决策: 负载均衡 > 核利用率 > 单轮核数（baseM 优先保证多核负载均衡）
    // A1 DB 决策: A1 pingpong 尽可能开启——优先按 DB_ON 预算负载均衡选 M，
    // 仅当 DB_ON 下无可行 M（上限 < m0）时回退 A1 DB_OFF
    uint64_t bestSingleCoreM = SelectSmallKernelCoreMWithBuffering(hwI, batchDepth, coreNum, m0, maxM,
                                                                   maxSingleCoreMByL0C, b1RegionForM);

    coreParams.singleCoreM = bestSingleCoreM;
    l0Params.baseM = static_cast<uint32_t>(Ops::Base::CeilAlign(bestSingleCoreM, m0));
}

uint64_t Conv3DDXV2SmallKernelTiling::SelectSmallKernelCoreMWithBuffering(uint64_t hwI, uint64_t batchDepth,
                                                                          uint64_t coreNum, uint64_t m0, uint64_t maxM,
                                                                          uint64_t maxSingleCoreMByL0C,
                                                                          uint64_t b1RegionBytes)
{
    // A1 pingpong 尽可能开启：不以多轮次为开启前提，优先按 A1 DB_ON 预算（L1 A1
    // 双缓冲减半后的可行域）选 M，仅当该可行域为空（上限 < m0）时回退 A1 DB_OFF。两条路径的 baseM
    // 均由 SelectSmallKernelCoreM 按尾核 > 空闲核 > 轮次打分，优先保证多核负载均衡。
    // 预算判定统一走精确落位（b1RegionBytes 与 enableB1Seg_ 预留一致）。
    uint64_t maxSingleCoreMByDb = std::min(
        {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_ON), CalcMaxSingleCoreMByL1(maxM, DB_ON, b1RegionBytes)});
    if (maxSingleCoreMByDb >= m0) {
        enableA1Db_ = true;
        return SelectSmallKernelCoreM(hwI, batchDepth, coreNum, m0, maxSingleCoreMByDb);
    }
    enableA1Db_ = false;
    uint64_t maxSingleCoreM = std::min(
        {maxSingleCoreMByL0C, CalcSmallKernelMaxMByL0A(DB_ON), CalcMaxSingleCoreMByL1(maxM, DB_OFF, b1RegionBytes)});
    return SelectSmallKernelCoreM(hwI, batchDepth, coreNum, m0, maxSingleCoreM);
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
    uint64_t candidate = Ops::Base::CeilAlign(Ops::Base::CeilDiv(hwI, mCnt), m0);
    candidate = std::min({candidate, hwI, static_cast<uint64_t>(MAX_BASE_MN), maxMByBuffer});
    uint64_t alignedWi = std::max(candidate / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
    // wi 对齐不得低于 m0 下限，否则 FloorAlign 会归零导致下游除零。
    if (alignedWi >= m0 && Ops::Base::CeilDiv(hwI, alignedWi) == Ops::Base::CeilDiv(hwI, candidate)) {
        candidate = alignedWi;
    }
    return Ops::Base::FloorAlign(std::min(candidate, maxMByBuffer), m0);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelCoreScore(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum,
                                                               uint64_t singleCoreM) const
{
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
    l1Params.al1Pbuffer = enableA1Db_ ? DB_ON : DB_OFF;
    l1Params.stepKa = ONE_U32;
    l1Params.stepKb = ONE_U32;
    // B1 分段规划：enableB1Seg_ 开启时，在最终选定的 (baseM, a1Pbuffer) 布局下，按 bank 分离布局的
    // 精确落位校验二分出 L1 可容纳的最大 B1 段，写入 kValueSegment，供 kernel 据此做 B1 段流装载。
    // 输出契约：kValueSegment = segD1 × k0 × kernel_h × kernel_w，即单个段覆盖的 K 轴元素个数，
    // 天然为 hkWk×c0 的整数倍；kValueSegment = 0 表示 B1 全载驻留（兼容旧知识库条目的回放）。
    // 必有解保障：SetSmallKernelCoreInfo 选 M 时已按“B1 区只占 DB_ON 个最小段”预留 L1，因此最小段
    // （segD1 = 1）在最终布局下必然可容纳，下方二分不会无解。
    // 退化处理：若最大可行段已覆盖整个 K 轴（DB_ON 个全量段均可容纳，说明全量 B1 本身放得下），
    // 置 kValueSegment = 0 如实退化为全载驻留，不产生无意义的“单段分段”。
    // bl1Pbuffer 与 kValueSegment 联动：分段生效置 DB_ON（段双缓冲），全载置 DB_OFF。
    tilingRunInfo_.kValueSegment = 0;
    if (enableB1Seg_) {
        const uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                        static_cast<uint64_t>(tilingRunInfo_.k0));
        const uint64_t totalD1 = coutAlign / tilingRunInfo_.k0;
        const uint32_t a1Pbuffer = l1Params.al1Pbuffer;
        uint64_t low = 1;
        uint64_t high = totalD1;
        uint64_t bestD1 = 0;
        while (low <= high) {
            uint64_t mid = low + (high - low) / 2;
            if (CheckSmallKernelL1Layout(l0Params.baseM, a1Pbuffer, DB_ON * CalcSmallKernelSegBufBytes(mid))) {
                bestD1 = mid;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        if (bestD1 >= totalD1) {
            // 双段即可容纳全量 B1，说明全量本身必然可容纳：退化全载
            tilingRunInfo_.kValueSegment = 0;
        } else if (bestD1 != 0) {
            tilingRunInfo_.kValueSegment = bestD1 * tilingRunInfo_.k0 * runInfo_.kernel_h * runInfo_.kernel_w;
        } else {
            // 兜底（按设计不可达，仅当上述“必有解保障”失效才会进入）：全量 B1 可容纳则退化
            // 全载，否则钳到最小段并告警。不能无条件回退全载——全量 B1 比双缓冲最小段更大，
            // 若连最小段都放不下，全载只会更超限。
            if (CheckSmallKernelL1Layout(l0Params.baseM, a1Pbuffer, CalcSmallKernelB1Size())) {
                tilingRunInfo_.kValueSegment = 0;
            } else {
                tilingRunInfo_.kValueSegment = tilingRunInfo_.k0 * runInfo_.kernel_h * runInfo_.kernel_w;
            }
            OP_LOGE(opName_, "SmallKernel B1 seg planning invariant broken: baseM=%u, a1Pbuffer=%u.", l0Params.baseM,
                    a1Pbuffer);
        }
    }
    l1Params.bl1Pbuffer = (tilingRunInfo_.kValueSegment != 0) ? DB_ON : DB_OFF;
}

void Conv3DDXV2SmallKernelTiling::SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                                                     const L0TilingParams& l0Params)
{
    loadB1Condition_ = ENABLE_SMALL_KERNEL;
    loadB2Condition_ = (static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_FRACTAL_Z) ?
                           B2_NO_TRANSPOSE_NO_REVERSE :
                           REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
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

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelCinResident() const
{
    // A16W8 fractal_z 全量 Cin 驻留；其余场景按 singleCoreCin（cinAlign）驻留。
    if (IsLoadB1FractalZ()) {
        return static_cast<uint64_t>(runInfo_.dedx_cin);
    }
    return Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(tilingRunInfo_.n0));
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelB1Size() const
{
    // 全载 B1 区大小（kernel b1ElemCount_×sizeof(filterType) 口径）。
    const uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                    static_cast<uint64_t>(tilingRunInfo_.k0));
    const uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.n0));
    const uint64_t gCnt = IsLoadB1FractalZ() ? static_cast<uint64_t>(runInfo_.real_g) : 1;
    return gCnt * runInfo_.kernel_h * runInfo_.kernel_w * coutAlign * cinAlign * dtypeByteL0b_;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelBiasSize() const
{
    if (!hasBiasFlag_) {
        return 0;
    }
    const uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                           ge::GetSizeByDataType(ge::DT_INT32) :
                                           ge::GetSizeByDataType(ge::DT_FLOAT);
    // kernel 侧 GetBiasL1SizeBytes：长度按 64B 向上取整，保证其后 scale 起址 64B 对齐。
    return Ops::Base::CeilAlign(CalcSmallKernelCinResident() * dtypeByteBtBuffer, SMALL_KERNEL_L1_ALIGN_64B);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelScaleBlockSize(uint32_t idx) const
{
    const uint8_t quantMode = (idx == 0U) ? runInfo_.quantMode0 : runInfo_.quantMode1;
    if (quantMode != static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
        return 0;
    }
    return CalcSmallKernelCinResident() * ge::GetSizeByDataType(ge::DT_INT64);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelMinSegBytes() const
{
    // B1 分段最小粒度：一个 cout/c0 块 = c0 通道 x hkWk x cinAlign 元素（k0==c0 恒成立）
    const uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.n0));
    return static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * tilingRunInfo_.k0 * cinAlign * dtypeByteL0b_;
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelSegBufBytes(uint64_t segD1) const
{
    // 单段缓冲字节数（kernel b1SegBufBytes_ 口径）：segD1×hkWk×c0×AlignUp16(singleCoreCin)×szB，
    // 其中 singleCoreCin=cinAlign（16 对齐，k0==c0）。
    const uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.n0));
    return segD1 * static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * tilingRunInfo_.k0 * cinAlign *
           dtypeByteL0b_;
}

// 与 kernel 逐块对齐：A1 | B1 区 | bias(64B 起址) | scale0 | scale1，各块起址按 32B 对齐。
uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelBank0End(uint64_t a1Size, uint64_t b1RegionBytes) const
{
    uint64_t end = Ops::Base::CeilAlign(a1Size, SMALL_KERNEL_L1_ALIGN_32B); // b1OffBytes_
    end += b1RegionBytes;                                                   // GetB1RegionBytes
    end = Ops::Base::CeilAlign(end, SMALL_KERNEL_L1_ALIGN_64B);             // GetBiasL1OffBytes
    end += CalcSmallKernelBiasSize();
    end = Ops::Base::CeilAlign(end, SMALL_KERNEL_L1_ALIGN_32B); // GetScale0L1OffBytes
    end += CalcSmallKernelScaleBlockSize(0);
    end = Ops::Base::CeilAlign(end, SMALL_KERNEL_L1_ALIGN_32B); // GetScale1L1OffBytes
    end += CalcSmallKernelScaleBlockSize(1);
    return Ops::Base::CeilAlign(end, SMALL_KERNEL_L1_ALIGN_32B); // GetBank0EndBytes
}

// kernel：a1PongOff = max(bank0End, L1 半容量)；单缓冲时不使用 pong。
uint64_t Conv3DDXV2SmallKernelTiling::CalcSmallKernelPongEnd(uint64_t a1Size, uint32_t a1Pbuffer,
                                                             uint64_t b1RegionBytes) const
{
    const uint64_t bank0End = CalcSmallKernelBank0End(a1Size, b1RegionBytes);
    if (a1Pbuffer <= DB_OFF) {
        return bank0End;
    }
    const uint64_t pongOff = std::max(bank0End,
                                      static_cast<uint64_t>(platformInfo_.l1_size) / SMALL_KERNEL_L1_BANK_CNT);
    return pongOff + a1Size;
}

bool Conv3DDXV2SmallKernelTiling::CheckSmallKernelL1Layout(uint64_t baseM, uint32_t a1Pbuffer,
                                                           uint64_t b1RegionBytes) const
{
    if (baseM == 0U || a1Pbuffer == 0U) {
        return false;
    }
    return CalcSmallKernelPongEnd(CalcSmallKernelA1Size(baseM), a1Pbuffer, b1RegionBytes) <=
           static_cast<uint64_t>(platformInfo_.l1_size);
}

// 知识库回填复核：仅当回填计划确实按小核执行（loadB1Condition_ 为小核模式）时，按实际回填的
// baseM/al1Pbuffer/kValueSegment 以 bank 分离布局的精确落位公式重验；其它模板的回填计划由对应
// kernel 执行，与小核 L1 布局无关，直接放行。
// 注：tilingData_ 生成的 get_* 接口非 const，故本函数不声明 const。
bool Conv3DDXV2SmallKernelTiling::CheckSmallKernelRepoTilingLayout()
{
    if (loadB1Condition_ != ENABLE_SMALL_KERNEL) {
        return true;
    }
    const uint64_t repoBaseM = tilingData_.get_baseM();
    const uint32_t repoA1Pbuffer = tilingData_.get_al1Pbuffer() == 0U ? DB_OFF : tilingData_.get_al1Pbuffer();
    const uint64_t repoKValueSegment = tilingData_.get_kValueSegment();
    uint64_t b1RegionBytes = CalcSmallKernelB1Size();
    if (static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) != ge::FORMAT_FRACTAL_Z &&
        repoKValueSegment != 0U) {
        // 整除性防御（评审 D-2）：畸形条目（非 hkWk×k0 整数倍）反解会向下取整放大风险，直接拒收。
        const uint64_t blockK = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * tilingRunInfo_.k0;
        if (blockK == 0U || repoKValueSegment % blockK != 0U) {
            return false;
        }
        b1RegionBytes = DB_ON * CalcSmallKernelSegBufBytes(repoKValueSegment / blockK);
    }
    return CheckSmallKernelL1Layout(repoBaseM, repoA1Pbuffer, b1RegionBytes);
}

uint64_t Conv3DDXV2SmallKernelTiling::CalcMaxSingleCoreMByL1(uint64_t maxM, uint32_t a1Pbuffer,
                                                             uint64_t b1RegionBytes) const
{
    const uint64_t m0 = tilingRunInfo_.m0;
    if (a1Pbuffer == 0 || m0 == 0 || maxM < m0) {
        return 0;
    }
    // 二分求最大 baseM，可放行判定只以 CheckSmallKernelL1Layout 的精确落位校验（pongEnd <= L1，
    // 与 kernel Get*L1OffBytes 完全同口径）为准：不再按固定 slack 预扣对齐填充，避免恰好占满 L1
    // 的贴边方案（如单缓冲 A1 + B1 == L1）被预算条件误拒后退出 SmallKernel。
    uint64_t low = 1;
    uint64_t high = maxM / m0;
    uint64_t best = 0;
    while (low <= high) {
        uint64_t mid = low + (high - low) / 2;
        uint64_t candidateM = mid * m0;
        if (CheckSmallKernelL1Layout(candidateM, a1Pbuffer, b1RegionBytes)) {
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
    if (runInfo_.kernel_d != 1 || runInfo_.dedx_d != 1 || runInfo_.dedy_d != 1) {
        return false;
    }

    if (runInfo_.groups == 1) {
        return true;
    }

    return IsLoadB1FractalZ() &&
           static_cast<uint64_t>(runInfo_.dedx_cin) * ge::GetSizeByDataType(ge::DT_INT64) <= 65535U;
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelFormats() const
{
    return runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW &&
           (runInfo_.filterFormat == ge::FORMAT_NDHWC ||
            static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_FRACTAL_Z);
}

bool Conv3DDXV2SmallKernelTiling::HasSupportedSmallKernelPadding() const
{
    return runInfo_.backprop_pad_l >= 0 && runInfo_.backprop_pad_r >= 0 && runInfo_.backprop_pad_u >= 0 &&
           runInfo_.backprop_pad_d >= 0 && runInfo_.backprop_pad_l <= PAD_DIM_UP &&
           runInfo_.backprop_pad_r <= PAD_DIM_UP && runInfo_.backprop_pad_u <= PAD_DIM_UP &&
           runInfo_.backprop_pad_d <= PAD_DIM_UP;
}

bool Conv3DDXV2SmallKernelTiling::HasSmallKernelComputationBudget() const
{
    uint64_t coutCnt = static_cast<uint64_t>(runInfo_.dedy_cout_g);
    uint64_t cinCnt = static_cast<uint64_t>(runInfo_.dedx_cin_g);
    uint64_t gCnt = 1;
    if (IsLoadB1FractalZ()) {
        coutCnt = Ops::Base::CeilAlign(coutCnt, static_cast<uint64_t>(tilingRunInfo_.k0));
        cinCnt = Ops::Base::CeilAlign(cinCnt, static_cast<uint64_t>(tilingRunInfo_.n0));
        gCnt = static_cast<uint64_t>(runInfo_.real_g);
    }
    uint64_t computation = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w * runInfo_.kernel_h *
                           runInfo_.kernel_w * gCnt * coutCnt * cinCnt;
    bool isFp16Fp16 = static_cast<int32_t>(dtypeByteL0a_) == ge::GetSizeByDataType(ge::DT_FLOAT16) &&
                      static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_FLOAT16);
    if (isFp16Fp16) {
        return computation < SMALL_KERNEL_COMPUTE_THRESHOLD;
    }

    return true;
}

bool Conv3DDXV2SmallKernelTiling::HasSmallKernelBufferBudget() const
{
    if (tilingRunInfo_.n0 == 0 || tilingRunInfo_.m0 == 0) {
        return false;
    }
    const uint64_t cinAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.n0));
    // 与规划侧口径一致：L0C 单缓冲全量预算、L0A pingpong 半缓冲预算
    const uint64_t maxMByL0C = CalcSmallKernelMaxMByL0C(cinAlign, DB_OFF);
    const uint64_t maxMByL0A = CalcSmallKernelMaxMByL0A(DB_ON);
    if (maxMByL0C < tilingRunInfo_.m0 || maxMByL0A < tilingRunInfo_.m0) {
        return false;
    }
    const uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    const uint64_t maxMCandidate = std::min(hwI, static_cast<uint64_t>(MAX_BASE_MN));
    // L1 准入改用精确落位（③ 修复）：CalcMaxSingleCoreMByL1 返回值本身已通过 CheckSmallKernelL1Layout
    // （pongEnd <= L1）校验，无需再叠加 l1UsedSize 粗算项。
    if (CalcMaxSingleCoreMByL1(maxMCandidate, DB_OFF, CalcSmallKernelB1Size()) >= tilingRunInfo_.m0) {
        return true; // 全载
    }
    // 分段准入（非 FZ，primary format 谓词）：2×最小段 + bias/scale 预留后 A1 仍有可行 M
    if (static_cast<ge::Format>(ge::GetPrimaryFormat(runInfo_.filterFormat)) == ge::FORMAT_FRACTAL_Z) {
        return false;
    }
    return CalcMaxSingleCoreMByL1(maxMCandidate, DB_OFF, DB_ON * CalcSmallKernelMinSegBytes()) >= tilingRunInfo_.m0;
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

bool Conv3DDXV2SmallKernelTiling::ValidateLoadB1Copy() const
{
    // B1 Fractal_Z 全载 L1，需要校验单块 blockLen 上限
    // 理论配置: blockCount=1 srcStride=0
    const uint64_t coutPhys = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                                   static_cast<uint64_t>(tilingRunInfo_.k0));
    const uint64_t cinPhys = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                                                  static_cast<uint64_t>(tilingRunInfo_.n0));
    const uint64_t blockLen = static_cast<uint64_t>(runInfo_.real_g) * runInfo_.kernel_h * runInfo_.kernel_w *
                              coutPhys * cinPhys * dtypeByteL0b_;
    return blockLen <= MAX_DATA_COPY_BLOCK_LEN;
}

bool Conv3DDXV2SmallKernelTiling::CheckSmallKernelEnable()
{
    if (!IsSocVersionFuse(context_)) {
        return false;
    }

    if (!HasSupportedSmallKernelDimensions() || !HasSupportedSmallKernelFormats() ||
        !HasSupportedSmallKernelPadding() || !HasSmallKernelComputationBudget()) {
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
