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
 * \file max_pool3d_with_argmax_v2_tiling_base_arch35.h
 * \brief Common base class for MaxPool3DWithArgmaxV2 arch35 tiling implementations
 */

#ifndef MAX_POOL3D_WITH_ARGMAX_V2_TILING_BASE_ARCH35_H_
#define MAX_POOL3D_WITH_ARGMAX_V2_TILING_BASE_ARCH35_H_

#include "max_pool3d_with_argmax_v2_tiling_base.h"

namespace optiling
{

// Common constants for arch35 tiling implementations
static constexpr int64_t MP3D_NCDHW_DIMS = 5;
static constexpr int64_t MP3D_KERNEL_POS = 0;
static constexpr int64_t MP3D_STRIDE_POS = 1;
static constexpr int64_t MP3D_PADDING_POS = 2;
static constexpr int64_t MP3D_DILATION_POS = 3;
static constexpr int64_t MP3D_CEIL_POS = 4;
static constexpr int64_t MP3D_FORMAT_POS = 5;
static constexpr int64_t MP3D_DTYPE_POS = 6;
static constexpr int64_t MP3D_INPUT_IDX_X = 0;
static constexpr int64_t MP3D_OUTPUT_IDX_VAL = 0;
static constexpr int64_t MP3D_OUTPUT_IDX_INDICES = 1;

static constexpr int32_t MP3D_DIM_N = 0;
static constexpr int32_t MP3D_DIM_C = 1;
static constexpr int32_t MP3D_DIM_D = 2;
static constexpr int32_t MP3D_DIM_H = 3;
static constexpr int32_t MP3D_DIM_W = 4;

static constexpr int64_t MP3D_TYPE_INT32 = 3;
static constexpr int64_t MP3D_TYPE_INT64 = 9;

class MaxPool3DWithArgmaxV2Arch35BaseTiling : public MaxPool3DWithArgmaxV2BaseTiling {
public:
    explicit MaxPool3DWithArgmaxV2Arch35BaseTiling(gert::TilingContext* context)
        : MaxPool3DWithArgmaxV2BaseTiling(context)
    {}
    ~MaxPool3DWithArgmaxV2Arch35BaseTiling() override {}

protected:
    // Common sub-steps for GetShapeAttrsInfo, can be called individually by subclasses
    ge::graphStatus ValidatePlatformAndInput();
    ge::graphStatus ParseShapeAndFormat();
    ge::graphStatus ValidateOutputShape();
    ge::graphStatus ParseKernelStrideAttrs();
    ge::graphStatus ParsePadDilationAttrs();
    ge::graphStatus ParseCeilModeAndDtype();

    // Unified platform info and shape/attrs parsing
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
};

}  // namespace optiling

#endif  // MAX_POOL3D_WITH_ARGMAX_V2_TILING_BASE_ARCH35_H_