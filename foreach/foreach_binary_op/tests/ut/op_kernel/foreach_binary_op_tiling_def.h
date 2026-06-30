/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_binary_op_tiling_def.h
 * \brief Force-included (-include) by the op_kernel UT framework for foreach_binary_op.
 *
 * Its presence makes the framework pick this file instead of the shared
 * foreach_abs_tiling_def.h fallback, whose MAX_TENSOR_CONT(192)/MAX_CORE_CONT(64)
 * would clash with foreach_binary_op's own tiling-data constants (256/80).
 * foreach_binary_op's kernel (foreach_binary_op_simt.h) is self-contained and
 * pulls in its own foreach_binary_op_tiling_data.h, so nothing extra is needed here.
 */
#ifndef FOREACH_BINARY_OP_TILING_DEF_H
#define FOREACH_BINARY_OP_TILING_DEF_H
#endif // FOREACH_BINARY_OP_TILING_DEF_H
