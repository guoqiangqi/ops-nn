/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_put_tiling_key.h
 * \brief IndexPut tiling key definitions (dtype dispatch)
 */
#ifndef INDEX_PUT_TILING_KEY_H
#define INDEX_PUT_TILING_KEY_H

// self dtype × indices dtype dispatch keys (aligned with index_put_v2_apt.cpp semantics)
#define INDEX_PUT_INT8_I32  1
#define INDEX_PUT_FP16_I32  2
#define INDEX_PUT_BF16_I32  3
#define INDEX_PUT_FP32_I32  4

#define INDEX_PUT_INT8_I64  101
#define INDEX_PUT_FP16_I64  102
#define INDEX_PUT_BF16_I64  103
#define INDEX_PUT_FP32_I64  104

#endif // INDEX_PUT_TILING_KEY_H
