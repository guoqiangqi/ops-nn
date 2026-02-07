/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License";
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

/*!
 * \file index_fill_struct.h
 * \brief tiling base data
 */

#ifndef INDEX_FILL_STRUCT_H
#define INDEX_FILL_STRUCT_H

namespace IndexFill {
class IndexFillSimtTilingData {
public:
    int64_t tilingKey;
    int64_t p;
    int64_t n;
    int64_t q;
    int64_t indicesNum;
    int64_t coreNum;
    int64_t usedCoreNum;
};

class IndexFillSimdTilingData {
public:
    int64_t p;
    int64_t n;
    int64_t q;
    bool splitQ;
    int64_t usedCoreNum;
    int64_t perCorePreBlockNum;
    int64_t tailBlockNum;
    int64_t usedCoreNumQ;
    int64_t maskTileNum;
    int64_t maskUbFactor;
    int64_t maskUbTail;
    int64_t qTileNum;
    int64_t qUbFactor;
    int64_t qUbTail;
};

} // namespace IndexFill

#endif //INDEX_FILL_STRUCT_H