/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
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

#ifndef SOFTMAX_TILING_DATA_H_
#define SOFTMAX_TILING_DATA_H_

#include <cstdint>

/**
 * @brief Softmax算子的Tiling数据结构
 * 
 * 该结构定义了softmax算子运行时所需的所有Tiling参数，由Host端计算，
 * 通过workspace传递到Device端Kernel。
 * 
 * 计算逻辑:
 * - batch_size = outer_size = product(dims[0:dim]) * product(dims[dim+1:rank])
 * - reduce_size = dims[dim]
 * - inner_size = product(dims[dim+1:rank])
 * - block_dim = min(batch_size, NUM_CORES)
 * - sample_per_core = ceil(batch_size / block_dim)
 */
struct SoftmaxTilingData {
    int64_t batch_size;          // 总样本数（所有非reduce维度的乘积）
    int64_t reduce_size;         // Normalization维度的大小
    int64_t inner_size;          // Inner维度的大小（用于内存布局）
    int32_t block_dim;           // 使用的AICore数量
    int32_t sample_per_core;     // 每核处理的样本数
    int32_t dtype;               // 数据类型 (0=fp32, 1=fp16, 2=bf16)
    int32_t dtype_size;          // 数据类型字节数 (4, 2, 或 2)
};

#endif  // SOFTMAX_TILING_DATA_H_
