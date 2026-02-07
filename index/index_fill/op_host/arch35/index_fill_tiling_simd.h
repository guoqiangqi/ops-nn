/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file index_fill_tiling_simd.h
 * \brief
 */

#ifndef INDEX_FILL_TILING_SIMD_H_
#define INDEX_FILL_TILING_SIMD_H_

#include "index_fill_tiling_common.h"

namespace optiling
{
class IndexFillSimdTiling : public IndexFillCommonTiling
{
public:
    explicit IndexFillSimtTiling(gert::TilingContext* context) : IndexFillCommonTiling(context)
    {
    }
    ~IndexFillSimtTiling() override
    {
    }
private:
    bool splitQ_ = false;
    int64_t perCorePreBlockNum_;
    int64_t tailBlockNum_;
    int64_t usedCoreNumQ_;
    int64_t maskTileNum_;
    int64_t maskUbFactor_;
    int64_t maskUbTail_;
    int64_t qTileNum_;
    int64_t qUbFactor_;
    int64_t qUbTail_;
};

}  // namespace optiling
#endif  // INDEX_FILL_TILING_COMMON_H_