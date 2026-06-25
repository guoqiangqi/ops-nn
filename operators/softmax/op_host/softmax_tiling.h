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

#ifndef SOFTMAX_TILING_H_
#define SOFTMAX_TILING_H_

#include "softmax_tiling_data.h"
#include <cstdint>

// 数据类型枚举
enum DataType {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2
};

/**
 * @brief 计算softmax算子的Tiling参数
 * 
 * @param dims 输入张量的维度数组
 * @param rank 输入张量的阶数
 * @param dim 进行softmax归一化的维度（支持负数索引）
 * @param dtype 数据类型
 * @param tiling_data 输出的Tiling数据结构
 * @return 0表示成功，非0表示失败
 */
int32_t SoftmaxTiling(
    const int64_t* dims,
    int32_t rank,
    int64_t dim,
    int32_t dtype,
    SoftmaxTilingData* tiling_data);

/**
 * @brief 计算softmax算子需要的workspace大小
 * 
 * @param tiling_data Tiling数据结构
 * @return workspace大小（字节）
 */
uint64_t GetSoftmaxWorkspaceSize(const SoftmaxTilingData* tiling_data);

#endif  // SOFTMAX_TILING_H_
