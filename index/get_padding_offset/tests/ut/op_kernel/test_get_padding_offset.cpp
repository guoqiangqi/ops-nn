/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_get_padding_offset.cpp
 * \brief
 */
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_get_padding_offset_tiling_def.h"
#include "data_utils.h"

using namespace std;

extern "C" __global__ __aicore__ void get_padding_offset(
    GM_ADDR input_ids, GM_ADDR cum_offsets_now, GM_ADDR token_num, GM_ADDR seq_len, GM_ADDR x_remove_padding,
    GM_ADDR cum_offsets_out, GM_ADDR padding_offset, GM_ADDR workspace, GM_ADDR tiling);

class get_padding_offset_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "get_padding_offset_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "get_padding_offset_test TearDown\n" << endl;
    }
};

TEST_F(get_padding_offset_test, test_case0)
{
    uint32_t input_ids_shape = 3 * 512;
    uint32_t cum_offsets_now_shape = 3 * 1;
    uint32_t token_num_shape = 1 * 1;
    uint32_t seq_len_shape = 3 * 1;
    uint32_t x_remove_padding_shape = 1 * 3 * 512;
    uint32_t cum_offsets_out_shape = 3 * 1;
    uint32_t padding_offset_shape = 1 * 3 * 512;

    size_t input_ids_size = input_ids_shape * sizeof(int64_t);
    size_t cum_offsets_now_size = cum_offsets_now_shape * sizeof(int32_t);
    size_t token_num_size = token_num_shape * sizeof(int64_t);
    size_t seq_len_size = seq_len_shape * sizeof(int32_t);
    size_t x_remove_padding_size = x_remove_padding_shape * sizeof(int64_t);
    size_t cum_offsets_out_size = cum_offsets_out_shape * sizeof(int32_t);
    size_t padding_offset_size = padding_offset_shape * sizeof(int32_t);
    size_t tiling_data_size = sizeof(GetPaddingOffsetTilingDataDef);

    uint8_t* input_ids = (uint8_t*)AscendC::GmAlloc(input_ids_size);
    uint8_t* cum_offsets_now = (uint8_t*)AscendC::GmAlloc(cum_offsets_now_size);
    uint8_t* token_num = (uint8_t*)AscendC::GmAlloc(token_num_size);
    uint8_t* seq_len = (uint8_t*)AscendC::GmAlloc(seq_len_size);
    uint8_t* x_remove_padding = (uint8_t*)AscendC::GmAlloc(x_remove_padding_size);
    uint8_t* cum_offsets_out = (uint8_t*)AscendC::GmAlloc(cum_offsets_out_size);
    uint8_t* padding_offset = (uint8_t*)AscendC::GmAlloc(padding_offset_size);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    GetPaddingOffsetTilingDataDef* tilingDatafromBin = reinterpret_cast<GetPaddingOffsetTilingDataDef*>(tiling);

    tilingDatafromBin->padLength = 512;
    tilingDatafromBin->batch = 3;

    ICPU_RUN_KF(
        get_padding_offset, blockDim, input_ids, cum_offsets_now, token_num, seq_len, x_remove_padding, cum_offsets_out,
        padding_offset, workspace, (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(input_ids);
    AscendC::GmFree(cum_offsets_now);
    AscendC::GmFree(token_num);
    AscendC::GmFree(seq_len);
    AscendC::GmFree(x_remove_padding);
    AscendC::GmFree(cum_offsets_out);
    AscendC::GmFree(padding_offset);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}