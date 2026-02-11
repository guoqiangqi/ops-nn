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

#include <string>

namespace IndexFillNS {
class IndexFillTilingData {
public:
    uint32_t coreNum = 0;
    uint64_t N = 0;                          // x在axis上的维度值
    uint64_t indicesNum = 0;                 // 索引tensor长度
    uint64_t indicesProcessMode = 0;         // 索引处理模式
    uint64_t frontCoreNumTaskIndices = 0;
    uint64_t tailCoreNumTaskIndices = 0;
    uint64_t frontCoreDataTaskIndices = 0;
    uint64_t tailCoreDataTaskIndices = 0;
    uint64_t ubSize = 0;
    uint64_t P = 0;
    uint64_t Q = 0;
    uint32_t tilingKey = 0;
};

class IndexFillSimtTilingData {
public:
    int64_t tilingKey;
    int64_t p;
    int64_t n;
    int64_t q;
    int64_t indices_num;
    int64_t core_num;
    int64_t used_core_num;
    int64_t front_core_num;          // 前front_core_num个核每个多处理一个block分片
    int64_t block_size;              // 表示切分的一个block分片中有多少个元素
    int64_t tail_block_size;         // 表示尾块中有多少个元素
    int64_t loops_per_front_core;    // 前front_core_num个核的单核循环次数
    int64_t loops_per_tail_core;     // 尾部这(usedCoreNum-front_core_num)个核的单核循环次数

public:
    std::string ToString() const {
        std::string result;
        result += "tilingKey: " + std::to_string(tilingKey);
        result += ", p: " + std::to_string(p);
        result += ", n: " + std::to_string(n);
        result += ", q: " + std::to_string(q);
        result += ", indices_num: " + std::to_string(indices_num);
        result += ", core_num: " + std::to_string(core_num);
        result += ", used_core_num: " + std::to_string(used_core_num);
        result += ", front_core_num: " + std::to_string(front_core_num);
        result += ", block_size: " + std::to_string(block_size);
        result += ", tail_block_size: " + std::to_string(tail_block_size);
        result += ", loops_per_front_core: " + std::to_string(loops_per_front_core);
        result += ", loops_per_tail_core: " + std::to_string(loops_per_tail_core);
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
