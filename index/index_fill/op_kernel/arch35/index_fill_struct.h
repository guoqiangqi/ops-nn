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
    int64_t tilingKey;
    int64_t p;
    int64_t n;
    int64_t q;
    int64_t indicesNum;
    int64_t coreNum;
    int64_t usedCoreNum;
    int64_t ubSize;
    int64_t frontCoreNumTaskIndices;  // 需要多执行一个任务的core数量（前段core数）
    int64_t tailCoreNumTaskIndices;   // 正常执行较少任务的core数量（后段core数）
    int64_t frontCoreDataTaskIndices; // 前段每个core分配的任务数 dataNums/coreNum + 1
    int64_t tailCoreDataTaskIndices;  // 后段每个core分配的任务数
    
    // 新增
    int64_t xLocalUbSize;      // x每批次占用ub空间大小，单位为元素个数.
    int64_t indiceLocalUbSize; // indexLocal需要占用的ub空间大小，可能是indexLocal全部或者部分加载到ub中, 单位为元素个数.
};

} // namespace AvgPool

#endif //AVG_POOL_STRUCT_H