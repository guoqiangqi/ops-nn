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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_tiling.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_Small_KERNEL_TILING_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_Small_KERNEL_TILING_H_
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_avg_pool3d_grad_tiling_arch35.h"
#include "../op_kernel/arch35/adaptive_avg_pool3d_grad_struct.h"

namespace optiling {

constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;
constexpr int64_t UB_RESVERVED_SIZE = 2048;
constexpr int64_t UB_TEMP_BUFF_SIZE = 256 * 10;
constexpr int64_t T3_INT64 = 10;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t THRESHOLD= 2;
constexpr int64_t WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t ALIGN_NUM = 32;
constexpr int64_t MAX_INT32 = 2147483647;

class AdaptiveAvgPool3dGradTilingSmallKernel : public AdaptiveAvgPool3dGradTilingBaseV35 {
public:
    explicit AdaptiveAvgPool3dGradTilingSmallKernel(gert::TilingContext* context)
        : AdaptiveAvgPool3dGradTilingBaseV35(context)
    {}

    ~AdaptiveAvgPool3dGradTilingSmallKernel() override
    {}
    
    AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();

protected:
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;

    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    bool HasOverlap(int64_t isize, int64_t osize);
    int64_t CalculateUpperBound(int64_t tileLen, int64_t isize, int64_t osize);
    void InitializationVars();
    void DoBufferCalculate();
    bool IsMeetTargetCoreNum();
    bool IsMeetUBSize();
    bool TrySplitNC();
    void SplitUnalignDHW();
    void SearchBestTiling();
    void DoUBTiling();
    void DynamicAdjustmentDWH();
    void SplitAlignDHW();
    void DynamicAdjustmentAlignDWH();
    void DoBlockTiling();
    void SetTilingData();
    void PrintBaseData();
    void PrintSplitData();

public:
    AdaptiveAvgPool3dGradNCDHWBaseInfo baseData;
    AdaptiveAvgPool3dGradNCDHWSplitInfo splitData;
};

} // namespace optiling

#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_ADAPTIVE_AVG_POOL3D_GRAD_H_
