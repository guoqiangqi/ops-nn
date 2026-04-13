/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file max_pool_grad_nchw_big_kernel_tiling.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NCHW_BIG_KERNEL_TILING_H_
#define MAX_POOL_GRAD_NCHW_BIG_KERNEL_TILING_H_

#include <cstdint>
#include <sstream>

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_struct_common.h"

namespace optiling {

constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;
constexpr int64_t UB_RESERVED_SIZE = 1024;
constexpr int64_t DOUBLE_BUFFER = 2;

constexpr int64_t MAX_KERNEL_COUNT = 512;
constexpr int64_t MERGE_BUF_ALIGN = 32;

constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK = 201;
constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK = 202;

struct MaxPoolGradNCHWBigBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};
    int64_t inputBytes{0};
    int64_t indexBytes{0};
    int64_t availableUb{0};
    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};
    int64_t maxDataNumInOneBlock{0};
    int64_t proDataNumInOneBeatT2{0};
    int64_t inputNCSize{0};
    int64_t isPad{0};
    int64_t isOverlap{0};
    int64_t hProBatchSize{0};
    int64_t wProBatchSize{0};
};

struct MaxPoolGradNCHWBigSplitInfo {
    // DoUBTiling
    int64_t isCheckRange{0};

    int64_t highAxisInner{1};
    int64_t highAxisTail{1};
    int64_t highAxisOuter{1};

    int64_t hOutputInner{1};
    int64_t hOutputTail{1};
    int64_t hOutputOuter{1};

    int64_t wOutputInner{1};
    int64_t wOutputTail{1};
    int64_t wOutputOuter{1};

    // DoBlockTiling
    int64_t normalCoreProcessNum{1};
    int64_t tailCoreProcessNum{1};
    int64_t usedCoreNum{1};
    int64_t totalBaseBlockNum{1};

    // DoBufferCalculate
    int64_t inputBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t gradBufferSize{0};
    int64_t argmaxBufferSize{0};
    int64_t totalBufferSize{0};
};

class MaxPoolGradNCHWBigTilingCommon {
public:
    MaxPoolGradNCHWBigTilingCommon() = default;
    ~MaxPoolGradNCHWBigTilingCommon() = default;

    bool IsCapable();
    void InitializationVars(gert::TilingContext* context_, MaxPoolGradWithArgmaxHardwareInfo* hardwareData);
    ge::graphStatus DoOpTiling(gert::TilingContext* context, uint64_t key);
    bool CheckUBSize();
    bool IsMeetTargetCoreNum() const;
    void DoBufferCalculate();
    bool IsMeetUBSize();

    bool TrySplitNC();
    bool TrySplitAlignH();
    bool TrySplitAlignW();

    void DynamicAdjustmentWH();
    void SplitUnalignHW();
    void SearchBestTiling();
    uint64_t GetTilingKey() const;

    void DoUBTiling();
    void DoBlockTiling();

    void SetTilingData(gert::TilingContext* context_);
    ge::graphStatus PostTiling(gert::TilingContext* context_);

    void PrintBaseData() const;
    void PrintSplitData() const;

public:
    gert::TilingContext* context_{nullptr};

    struct InputData {
        ge::Format inputFormat{ge::FORMAT_RESERVED};
        ge::DataType inputDtype{ge::DT_UNDEFINED};
        ge::DataType indexDtype{ge::DT_UNDEFINED};

        int64_t nX{0};
        int64_t cX{0};
        int64_t hX{0};
        int64_t wX{0};

        int64_t hGrad{0};
        int64_t wGrad{0};

        int64_t hKernel{0};
        int64_t wKernel{0};

        int64_t hStride{0};
        int64_t wStride{0};

        int64_t hPad{0};
        int64_t wPad{0};

        int64_t hDilation{1};
        int64_t wDilation{1};
    };

    InputData* inputData{nullptr};
    MaxPoolGradNCHWBigBaseInfo baseData;
    MaxPoolGradNCHWBigSplitInfo splitData;
};

} // namespace optiling

#endif // MAX_POOL_GRAD_NCHW_BIG_KERNEL_TILING_H_