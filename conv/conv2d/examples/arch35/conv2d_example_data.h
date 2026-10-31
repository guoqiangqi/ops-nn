/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_EXAMPLE_DATA_H
#define CONV2D_EXAMPLE_DATA_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace conv2d_example {
inline bool MakeFloat16Twos(const std::vector<int64_t>& shape, std::vector<uint16_t>& data)
{
    size_t count = 1;
    for (const int64_t dim : shape) {
        if (dim < 0 || (dim != 0 && count > data.max_size() / static_cast<size_t>(dim))) {
            return false;
        }
        count *= static_cast<size_t>(dim);
    }
    // IEEE 754 binary16 encoding of 2.0, one 16-bit value per tensor element.
    data.assign(count, uint16_t{0x4000});
    return true;
}
} // namespace conv2d_example
#endif // CONV2D_EXAMPLE_DATA_H
