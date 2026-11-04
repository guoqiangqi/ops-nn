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
 * \brief small kernel tiling template: N-axis segmented residency, M-axis split, maximize core utilization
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

// 基本块方案：N 轴段宽 + M 轴单核块大小 + A1 双缓冲开关
struct SmallKernelBlockPlan {
    uint64_t singleCoreCin = 0;
    uint64_t singleCoreM = 0;
    bool enableA1Db = false;
    bool valid = false;
};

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
    void InitBaseMNK(L0TilingParams& l0Params) override;
    void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;
    void SetTilingCondition(const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
                            const L0TilingParams& l0Params) override;

private:
    bool SetSmallKernelCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params);
    // N 轴段宽候选：全量 cin 优先，容量不足时按 n0 步长从大到小回退
    bool BuildSmallKernelBlockPlan(SmallKernelBlockPlan& plan) const;
    bool TrySmallKernelBlockPlan(uint64_t nSeg, SmallKernelBlockPlan& plan) const;
    bool AllowNSegmentSplit() const;
    uint64_t CalcSmallKernelMaxMByL0C(uint64_t cinAlign, uint32_t cl0Pbuffer) const;
    uint64_t CalcSmallKernelMaxMByL0A(uint32_t al0Pbuffer) const;
    uint64_t CalcSmallKernelCandidateM(uint64_t hwI, uint64_t mCnt, uint64_t maxMByBuffer, uint64_t m0) const;
    uint64_t CalcSmallKernelCoreScore(uint64_t hwI, uint64_t batchCnt, uint64_t nCnt, uint64_t coreNum,
                                      uint64_t singleCoreM) const;
    uint64_t SelectSmallKernelCoreM(uint64_t hwI, uint64_t batchCnt, uint64_t nCnt, uint64_t coreNum, uint64_t m0,
                                    uint64_t maxMByBuffer) const;
    SmallKernelBlockPlan SelectSmallKernelBlockWithBuffering(uint64_t hwI, uint64_t batchCnt, uint64_t nCnt,
                                                             uint64_t coreNum, uint64_t m0, uint64_t maxM,
                                                             uint64_t nSeg) const;
    bool HasSupportedSmallKernelDimensions() const;
    bool HasSupportedSmallKernelFormats() const;
    bool HasSupportedSmallKernelPadding() const;
    bool HasSmallKernelComputationBudget() const;
    bool HasSmallKernelBufferBudget() const;
    // 单核场景预判 kernel_split(98) 是否能接手: 复现 kernel_split 硬准入(不含 L1 软约束),
    // 命中则让 small_kernel 退出, 避免抢占 kernel_split 适用算子导致劣化。
    bool Has1CoreKernelSplitAlternative() const;
    // for small kernel optimize
    uint64_t CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk, uint64_t dilationH, uint64_t hoExpand);
    uint64_t CalcSmallKernelA1Size(uint64_t baseM) const;
    // 静态区（B1 + bias + scale）大小，随 N 轴段宽 nSeg 变化
    uint64_t CalcSmallKernelL1FixedSize(uint64_t nSeg) const;
    uint64_t CalcMaxSingleCoreMByL1(uint64_t maxM, uint32_t a1Pbuffer, uint64_t nSeg) const;
    // B1 单块 blockLen / blockCount 上限校验（按当前 N 段驻留口径）
    bool ValidateLoadB1Copy(uint64_t nSeg) const;
    bool CheckSmallKernelEnable();

    bool enableA1Db_ = false;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_SMALL_KERNEL_TILING_H
