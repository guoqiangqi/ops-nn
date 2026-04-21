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
 * \file adaptive_avg_pool2d_big_kernel_multi_copy_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_AVG_POOL2D_TILING_BIG_KERNEL_MULTI_COPY_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ADAPTIVE_AVG_POOL2D_TILING_BIG_KERNEL_MULTI_COPY_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/arch35/adaptive_avg_pool2d_struct.h"
#include "adaptive_avg_pool2d_base_tiling.h"

using namespace AdaptiveAvgPool2dOp;

namespace optiling {

struct AdaptiveAvgPool2dBigKernelMultiCopyInfo {
    int64_t blockFactor {0};
    int64_t blockTail {0};
    int64_t totalIdx {0};
    int64_t coreNums {0};
    int64_t maxCount {0};
    int64_t kernelMaxHW {0};
    int64_t kernelMaxH {0};
    int64_t kernelMaxW {0};
    int64_t batchCount {1};
    int64_t ncInner {1};
    int64_t ncOuter {1};
    int64_t ncTail {1};
    int64_t hInner {1};
    int64_t hOuter {1};
    int64_t hTail {1};
    int64_t wInner {1};
    int64_t wOuter {1};
    int64_t wTail {1};
    int64_t totalBaseBlockNum {1};
    int64_t normalCoreProcessNum {1};
    int64_t usedCoreNum {1};
    int64_t tailCoreProcessNum {1};
    int64_t searchStage {0};
    int64_t wAlignedBytes {0};
    int64_t inputBufferBytes {0};
    int64_t outputBufferBytes {0};
    int64_t singleMetadataBufferBytes {0};
    int64_t metadataBufferBytes {0};
    int64_t totalBufferBytes {0};
    int64_t availableUbBytes {0};
};

class AdaptiveAvgPool2dBigKernelMultiCopyTiling : public AdaptivePool2dBaseTiling {
public:
    explicit AdaptiveAvgPool2dBigKernelMultiCopyTiling(gert::TilingContext* context) : AdaptivePool2dBaseTiling(context) {}

private:
    ge::graphStatus CheckOutputDtypeInfo();
    int64_t CalKernelSize(int64_t inSize, int64_t outSize);
    void InitLegacyBlockTiling();
    void InitStageOneRuleTile();
    void DoUBTiling();
    void DoBufferCalculate(int64_t ncInner, int64_t hInner, int64_t wInner);
    void DoBlockTiling();
    void SearchBestTiling();
    bool TrySplitNC();
    bool TrySplitH();
    void TrySplitW();
    void ApplyRuleTile(int64_t ncInner, int64_t hInner, int64_t wInner);
    bool IsMeetUBSize() const;
    bool IsMeetTargetCoreNum(int64_t ncInner, int64_t hInner, int64_t wInner) const;
    bool IsCandidateValid(const char* stage, int64_t ncInner, int64_t hInner, int64_t wInner);
    void LogStageCandidate(
        const char* stage, int64_t ncInner, int64_t hInner, int64_t wInner, bool ubOk, bool coreOk) const;
    void SetTilingData();
    void PrintTilingData() const;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

    AdaptiveAvgPool2dBigKernelMultiCopyInfo tilingInfo_;
};
} // namespace optiling

#endif
