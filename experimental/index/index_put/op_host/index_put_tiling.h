/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_put_tiling.h
 * \brief IndexPut tiling declarations
 *
 * 说明：TilingData 使用 op_kernel/index_put_tiling_data.h 中与 kernel 共享的手写 struct
 * （对齐 gather_elements_v3 做法，避免宏注册体系与 kernel struct 布局不一致）。
 */
#ifndef INDEX_PUT_TILING_H
#define INDEX_PUT_TILING_H

#include <cstdint>
#include <cstddef>

namespace optiling {

struct IndexPutCompileInfo {
    uint32_t coreNum = 0;
    int64_t ubSize = 0;
    size_t workspaceSize = 0;
};

} // namespace optiling

#endif // INDEX_PUT_TILING_H
