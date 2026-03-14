/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h
 * \brief
 */
#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_avg_pool3d_grad_tiling_arch35.h"
#include "../op_kernel/arch35/adaptive_avg_pool3d_grad_struct.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;

constexpr int64_t UB_RESERVED_SIZE = 2048;
constexpr int64_t UB_TEMP_BUFF_SIZE = 256 * 10;
constexpr int64_t WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t ALIGN_NUM = 32;
constexpr int64_t MAX_INT32 = 2147483647;
constexpr int64_t SMALL_KERNEL_SIZE_LIMIT = 256;
constexpr int64_t TRANS_ADDR_LEN = 16;

struct AdaptiveAvgPool3dGradNCDHWSmallBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};

    int64_t inputBytes{0};
    int64_t availableUb{0};

    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};

    int64_t inputNCSize{0};

    int64_t maxDataNumInOneBlockT{0};   // 32B / sizeof(T)
    int64_t maxDataNumInOneBlockF{0};   // 32B / sizeof(float)

    int64_t floatVfLen{0};              // 256B / sizeof(float)
};

struct AdaptiveAvgPool3dGradNCDHWSmallSplitInfo {
    int64_t highAxisInner{0};
    int64_t highAxisTail{0};
    int64_t highAxisOuter{0};

    int64_t dOutputInner{0};
    int64_t dOutputTail{0};
    int64_t dOutputOuter{0};

    int64_t hOutputInner{0};
    int64_t hOutputTail{0};
    int64_t hOutputOuter{0};

    int64_t wOutputInner{0};
    int64_t wOutputTail{0};
    int64_t wOutputOuter{0};

    int64_t normalCoreProcessNum{0};
    int64_t tailCoreProcessNum{0};
    int64_t usedCoreNum{0};
    int64_t totalBaseBlockNum{0};

    int64_t gradBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t avgValueBufferSize{0};
    int64_t totalBufferSize{0};
};

class AdaptiveAvgPool3dGradTilingSmallKernel : public AdaptiveAvgPool3dGradTilingBaseV35 {
public:
    explicit AdaptiveAvgPool3dGradTilingSmallKernel(gert::TilingContext* context)
        : AdaptiveAvgPool3dGradTilingBaseV35(context)
    {}

    ~AdaptiveAvgPool3dGradTilingSmallKernel() override = default;

    AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();

protected:
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;

    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    void InitializationVars();
    void DoBufferCalculate();
    void SearchBestTiling();
    void SearchUbFactorOnDHW();
    void BinarySearchOneFactor(int64_t& factor, char dimTag);
    bool IsMeetUBSize() const;
    void DoUBTiling();
    void DoBlockTiling();
    void SetTilingData();

    int64_t CalInputSpan(int64_t outInner, int64_t inSize, int64_t outSize) const;
    int64_t CalWGradAlignT(int64_t wOutputInner) const;
    int64_t CalWGradAlignF(int64_t wOutputInner) const;
    int64_t CalWOutAlignF(int64_t wOutputInner) const;
    int64_t CalMaxDhwAlign16() const;
    int64_t CalWGradAlignT(int64_t wOutputInner) const;
    int64_t CalWOutAlignT(int64_t wOutputInner) const;

private:
    int64_t gradInputN{0};
    int64_t gradInputC{0};
    int64_t gradInputD{0};
    int64_t gradInputH{0};
    int64_t gradInputW{0};

    int64_t gradOutputN{0};
    int64_t gradOutputC{0};
    int64_t gradOutputD{0};
    int64_t gradOutputH{0};
    int64_t gradOutputW{0};

    int64_t kernelD{0};
    int64_t kernelH{0};
    int64_t kernelW{0};

    AdaptiveAvgPool3dGradNCDHWSmallBaseInfo baseData;
    AdaptiveAvgPool3dGradNCDHWSmallSplitInfo splitData;
};

}  // namespace optiling

#endif  // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_