/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#pragma once
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include <vector>
#include <algorithm>
#include <sstream>
#include "../../op_kernel/arch35/dequantize_tiling_data.h"
#include "../../op_kernel/arch35/dequantize_tiling_key.h"

namespace optiling {

struct DequantizeCompileInfo {
    int64_t coreNum;
    uint64_t ubSize;
};

class DequantizeTiling {
public:
    DequantizeTiling(gert::TilingContext* ctx);
    ge::graphStatus RunTiling();

private:
    ge::graphStatus GetShapeInfo();
    template<int64_t R>
    ge::graphStatus DoTilingAndSet();

    gert::TilingContext* ctx_;
    std::vector<std::vector<int64_t>> raw_input_shapes_;
    std::vector<std::vector<int64_t>> raw_output_shapes_;
    std::vector<int64_t> max_bro_shape_;
    std::vector<std::vector<int64_t>> normal_input_shapes_;
    std::vector<std::vector<int64_t>> normal_output_shapes_;
    int64_t rank_;
    int64_t dtype_size_;
    int32_t mode_;
    ge::DataType x_dtype_;
};

} // namespace optiling
