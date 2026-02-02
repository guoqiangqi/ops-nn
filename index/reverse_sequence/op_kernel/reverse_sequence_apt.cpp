/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reverse_sequence_apt.cpp
 * \brief
 */

 #include "kernel_operator.h"
 #include "./arch35/reverse_sequence_bsa.h"
 
#define TEST_FIRST_KEY 101
#define REVERSE_SEQUENCE_BSA 200001

using namespace ReverseSequence;

extern "C" __global__ __aicore__ void reverse_sequence(GM_ADDR x, GM_ADDR seq_lengths, GM_ADDR y, GM_ADDR workspace,
                                                       GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ReverseSequenceTilingData);
    TPipe pipe;
    if (TILING_KEY_IS(REVERSE_SEQUENCE_BSA)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 200001", ReverseSequenceBSATilingData);
        GET_TILING_DATA_WITH_STRUCT(ReverseSequenceBSATilingData, tilingData, tiling);
        ReverseSequenceBSA<DTYPE_X, DTYPE_SEQ_LENGTHS> op(&pipe, &tilingData);
        op.Init(x, seq_lengths, y);
        op.Process();
    }

}