/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v3_tiling_key.h
 * \brief LogSoftmaxV3 tiling key definition (dtype dispatch)
 */

#ifndef log_softmax_v3_TILING_KEY_H
#define log_softmax_v3_TILING_KEY_H



#include <cstdint>


#define LOGSOFTMAX_V3_TILING_KEY_FP16 1U
#define LOGSOFTMAX_V3_TILING_KEY_FP32 2U
#define LOGSOFTMAX_V3_TILING_KEY_BF16 3U

/*
 * kernel 侧使用的 tiling key 需要与 host 侧 log_softmax_v3_tiling.cpp 中
 * 设置的数值保持一致：
 *
 *   constexpr uint64_t TILING_KEY_FP16 = 1;
 *   constexpr uint64_t TILING_KEY_FP32 = 2;
 *   constexpr uint64_t TILING_KEY_BF16 = 3;
 *
 * 下面的枚举仅做一个封装，方便在 kernel 中以具名常量的方式使用，
 * 避免直接写裸的 magic number。
 */
struct LogSoftmaxV3TilingKey {
    static constexpr uint64_t TILING_KEY_FP16 = 1;
    static constexpr uint64_t TILING_KEY_FP32 = 2;
    static constexpr uint64_t TILING_KEY_BF16 = 3;
};

#endif // log_softmax_v3_TILING_KEY_H
