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
 * \file conv3d_backprop_input_v2_small_kernel_tiling.h
 * \brief small kernel tiling template: baseM/baseN/baseK physical block, dynamic M/N core split
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_TILING_H

#include <tiling/tiling_api.h>
#include <register/tilingdata_base.h>
#include "op_host/tiling_base.h"
#include "conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv3d_backprop_input_v2_common.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2SmallKernelTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DDXV2SmallKernelTiling(gert::TilingContext* context) : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2SmallKernelTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    void InitBaseMNK(L0TilingParams& l0Params) override;
    void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;
    void SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                            const L0TilingParams& l0Params) override;

private:
    enum class SmallKernelMpackOrigin : uint8_t {
        COMPUTED = 0,
        REPO = 1,
    };

    struct SmallKernelCoreScore {
        uint64_t maxRounds = 0;
        uint64_t totalCnt = 0;
        uint64_t activeCoreNum = 0;
        bool valid = false;
    };

    struct SmallKernelMpackScore {
        uint64_t q = 0;
        uint64_t singleCoreM = 0;
        uint64_t mPackCnt = 0;
        uint64_t activeCoreNum = 0;
        uint64_t maxCoreL0TileCount = 0;
        uint64_t maxCoreMmadStages = 0;
        uint64_t maxCoreA1Bytes = 0;
        uint64_t maxCoreTransferBytes = 0;
        uint64_t totalA1Bytes = 0;
        uint64_t totalTransferBytes = 0;
        uint64_t packTaskCount = 0;
        uint64_t l1Used = 0;
        bool valid = false;
    };

    struct SmallKernelResidentB0Score {
        uint64_t fullB0Bytes = 0;
        uint64_t perCoreRunMinUsers = 0;
        uint64_t maxCoreCurrentBLoads = 0;
        uint64_t maxCoreResidentBLoads = 0;
        bool eligible = false;
    };

    struct SmallKernelB1ResidentScore {
        uint64_t nCnt = 0;
        uint64_t b1FullBytes = 0;
        uint64_t a1PackBytes = 0;
        bool eligible = false;
    };

    // cls2/key5 owns a stricter execution contract than the generic small-kernel path.  Keep the
    // candidate separate until every API range and buffer interval has been checked, so a rejected
    // candidate leaves the key4 tiling byte-for-byte intact.
    struct Cls2TilingCandidate {
        uint64_t rows = 0;
        uint64_t singleCoreM = 0;
        uint64_t coreNum = 0;
        uint64_t workspaceBytes = 0;
        uint64_t taskCount = 0;
        uint64_t activeCoreNum = 0;
        uint64_t maxCoreMmadStages = 0;
        uint64_t maxCoreTransferBytes = 0;
        uint32_t baseM = 0;
        uint32_t baseN = 0;
        uint32_t singleCoreCin = 0;
        uint32_t vecRows = 0;
    };

    struct Cls2FallbackTiling {
        uint64_t coreNum = 0;
        uint64_t singleCoreM = 0;
        uint32_t baseM = 0;
        uint32_t baseN = 0;
        uint32_t singleCoreCin = 0;
        uint8_t al0Pbuffer = 0;
        uint8_t bl0Pbuffer = 0;
        uint8_t cl0Pbuffer = 0;
        uint8_t al1Pbuffer = 0;
        uint8_t bl1Pbuffer = 0;
        uint8_t smallKernelFlags = 0;
        uint8_t loadB1Condition = 0;
        bool valid = false;
    };

    void SetSmallKernelCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params);
    void InitSmallKernelL0ABTiling(L0TilingParams& l0Params, uint64_t kTotal) const;
    uint64_t CalcSmallKernelMaxMByL0C(uint64_t cinAlign, uint32_t cl0Pbuffer) const;
    uint64_t CalcSmallKernelMaxMByL0A(uint32_t al0Pbuffer) const;
    SmallKernelCoreScore CalcSmallKernelCoreScore(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum,
                                                  uint64_t singleCoreM) const;
    uint64_t SelectSmallKernelCoreM(uint64_t hwI, uint64_t batchDepth, uint64_t coreNum, uint64_t m0,
                                    uint64_t maxMByBuffer, uint64_t singleCoreN, uint64_t kTotal,
                                    const L0TilingParams& l0Params) const;
    bool HasSupportedSmallKernelDimensions() const;
    bool HasSupportedSmallKernelFormats() const;
    bool HasSupportedSmallKernelGroupProfile() const;
    bool HasSupportedSmallKernelPadding() const;
    bool HasSmallKernelComputationBudget() const;
    bool HasSmallKernelBufferBudget() const;
    // 单核场景预判 kernel_split(98) 是否能接手: 复现 kernel_split 硬准入(不含 L1 软约束),
    // 命中则让 small_kernel 退出, 避免抢占 kernel_split 适用算子导致劣化。
    bool Has1CoreKernelSplitAlternative() const;
    bool HasSmallKernelGroupUbBudget() const; // for small kernel optimize
    uint64_t CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk, uint64_t dilationH, uint64_t hoExpand);
    uint64_t CalcSmallKernelA1Size(uint64_t baseM) const;
    uint64_t CalcSmallKernelL1FixedSize(uint64_t singleCoreCin) const;
    uint64_t CalcMaxSingleCoreMByL1(uint64_t maxM, uint32_t a1Pbuffer, uint64_t singleCoreCin) const;
    bool CalcSmallKernelPreferredL1Bytes(uint64_t singleCoreM, uint64_t singleCoreCin, uint64_t& usedBytes) const;
    uint64_t CalcMaxSingleCoreMByPreferredL1(uint64_t maxM, uint64_t singleCoreCin) const;
    bool ApplySmallKernelMpackPostTiling(SmallKernelMpackOrigin origin);
    bool ValidateSmallKernelMpackSource(SmallKernelMpackOrigin origin, const char*& reason);
    bool EvaluateSmallKernelMpackCandidate(uint64_t q, SmallKernelMpackScore& score, const char*& reason);
    bool CalcSmallKernelPackLocalParams(uint64_t mStart, uint64_t curM, uint64_t& localHoStart, uint64_t& localHoSize,
                                        uint64_t& localPadUp, uint64_t& localMStart);
    bool CalcSmallKernelMpackFixedL1Bytes(uint64_t& fixedBytes);
    bool IsBetterSmallKernelMpackScore(const SmallKernelMpackScore& lhs, const SmallKernelMpackScore& rhs);
    bool EvaluateSmallKernelResidentB0(const SmallKernelMpackScore& mpackScore,
                                       SmallKernelResidentB0Score& residentScore, const char*& reason);
    bool EvaluateSmallKernelB1Resident(const SmallKernelMpackScore& mpackScore,
                                       SmallKernelB1ResidentScore& b1ResidentScore, const char*& reason);
    void SetSmallKernelResidentB0Flag(bool enabled);
    void SetSmallKernelB1ResidentFlag(bool enabled);
    void SetSmallKernelClassSplit2Flag(bool enabled);
    bool CheckSmallKernelClassSplit2Enable() const;
    bool CheckCls2OutputPadding() const;
    bool BuildCls2TilingCandidate(Cls2TilingCandidate& candidate, const char*& reason);
    bool IsCls2CostBetterThanKey4(const Cls2TilingCandidate& candidate, const SmallKernelMpackScore& key4Score,
                                  bool& preferGeneral) const;
    bool CheckCls2PostTilingContract(const Cls2TilingCandidate& candidate, const char*& reason);
    static bool CalcCls2L0cSlotLayout(uint64_t baseM, uint64_t baseN, uint64_t l0cBytes, uint32_t& slotElems,
                                      uint32_t& slotBytes);
    static bool CalcCls2WorkspaceBytesForShape(uint64_t batch, uint64_t cin, uint64_t ho, uint64_t wo, uint64_t n0,
                                               uint64_t elemBytes, size_t& workspaceBytes);
    bool CalcCls2WorkspaceBytes(size_t& workspaceBytes);
    void SaveCls2FallbackTiling();
    void RestoreCls2FallbackTiling();
    void ApplyCls2TilingCandidate(const Cls2TilingCandidate& candidate);
    void LogSmallKernelMpackResult(SmallKernelMpackOrigin origin, const char* status, const char* reason,
                                   const SmallKernelMpackScore& score, const SmallKernelResidentB0Score& residentScore);
    bool CheckSmallKernelEnable();

    uint64_t repoOriginalSingleCoreM_ = 0;
    // 本轮 small kernel 选定的 singleCoreM：CalStepK 在 SetTilingData 之前执行，
    // 需要从 SetSmallKernelCoreInfo 传递给 A1-DB 容量判定。
    uint64_t smallKernelSingleCoreM_ = 0;
    uint64_t repoOriginalCoreNum_ = 0;
    Cls2FallbackTiling cls2FallbackTiling_;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_TILING_H
