/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MATMUL_ADD_KERNEL_TILING_H_
#define MATMUL_ADD_KERNEL_TILING_H_

#include <stdint.h>

namespace optiling {

struct MatmulAddTilingData {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    bool has_bias;
};

} // namespace optiling

#endif
