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

public:
    std::string ToString() const {
        std::string result;
        result += "tilingKey: " + std::to_string(tilingKey);
        result += ", p: " + std::to_string(p);
        result += ", n: " + std::to_string(n);
        result += ", q: " + std::to_string(q);
        result += ", indicesNum: " + std::to_string(indicesNum);
        result += ", coreNum: " + std::to_string(coreNum);
        result += ", usedCoreNum: " + std::to_string(usedCoreNum);
        return result;
    }
};

class IndexFillSimdTilingData {
public:
    int64_t p;
    int64_t n;
    int64_t q;
    bool splitQ;
    int64_t usedCoreNum;
    uint64_t perCorePreBlockNum;
    uint64_t tailBlockNum;
    uint64_t usedCoreNumQ;
    uint64_t blockFactorQ;
    uint64_t blockTailQ;
    uint64_t blockFactorUbBufferMask;
    uint64_t blockFactorTileNumQ;
    uint64_t blockFactorUbFactorQ;
    uint64_t blockFactorUbTailQ;
    uint64_t blockTailUbBufferMask;
    uint64_t blockTailTileNumQ;
    uint64_t blockTailUbFactorQ;
    uint64_t blockTailUbTailQ;
};

} // namespace IndexFill

#endif //INDEX_FILL_STRUCT_H
