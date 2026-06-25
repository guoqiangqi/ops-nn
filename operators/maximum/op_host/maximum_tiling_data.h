/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MAXIMUM_TILING_DATA_H_
#define MAXIMUM_TILING_DATA_H_

#include <cstdint>

constexpr int32_t MAX_DIM = 8;
constexpr int64_t NDDMA_DIM = 5;
constexpr int64_t BLOCK_LENGTH = 32;

enum BrcMode { BRC_NONE = 0, BRC_NDDMA = 1, BRC_DATACOPYPAD = 2, BRC_UB = 3 };

struct MaximumTilingData {
    int32_t brcMode[2];
    int32_t shapeLen;
    int32_t ubSplitAxis;
    int32_t ubFormer;
    int32_t ubTail;
    int64_t ubOuter;
    int64_t blockNum;
    int64_t blockFormer;
    int64_t blockTail;
    int64_t dimProductBeforeUbInner;
    int64_t elemNum;

    int32_t dtype;
    int32_t dtypeSize;

    int64_t outputDims[MAX_DIM];
    int64_t outputStrides[MAX_DIM];
    int64_t inputDims[2][MAX_DIM];
    int64_t inputStrides[2][MAX_DIM];
};

#endif  // MAXIMUM_TILING_DATA_H_
