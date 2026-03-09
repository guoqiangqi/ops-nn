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
 * \file index_put_v2_simd_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H

#include <array>
#include <cstdint>
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "util/platform_util.h"

namespace optiling {


const int32_t INDICES_MASK = 2;

struct IndexPutV2SimdCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class IndexPutV2SimdTiling : public Ops::NN::OpTiling::TilingBaseClass {
public:
    explicit IndexPutV2SimdTiling(gert::TilingContext* context)
        : TilingBaseClass(context), opName_(context->GetNodeName())
    {}

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

    ge::graphStatus ComputeCoreNum();
    ge::graphStatus SetTilingData();

private:
    const std::string opName_;
    uint64_t inputLength_ = 0;
    uint64_t outputLength_ = 0;
    uint64_t indexSize_ = 0;
    uint64_t inputDimNum_ = 0;
    uint64_t indexedDimNum_ = 0;
    uint64_t indexedSizesNum_ = 0;
    uint64_t accumulateMode_ = 0;
    uint64_t inputShape_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t isSimd_ = 0;
    int64_t nonIndexedDimSize_{1};


    gert::Shape xShape_;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_INDEX_PUT_V2_SIMD_TILING_H