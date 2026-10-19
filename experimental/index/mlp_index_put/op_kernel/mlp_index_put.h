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
 * \file mlp_index_put.h
 * \brief MlpIndexPut kernel 实现：将 value 的第 i 行搬运写入 output 的第 indices[i] 行
 */

#ifndef _MLP_INDEX_PUT_H_
#define _MLP_INDEX_PUT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace MlpIndexPut {

constexpr int MAX_UB = 180 * 1024;

template <typename DataType>
class IndexPut {
public:
    __aicore__ IndexPut(const IndexPutTilingData& tiling, GM_ADDR value, GM_ADDR indices, GM_ADDR output,
                        GM_ADDR workspace)
        : tiling_(tiling)
    {
        // Init
        total_rows = tiling.totalRows;
        hidden_state = tiling.hiddenState;
        use_core_num = tiling.usedCoreNum;
        copy_times_per_row = tiling.copyTimesPerRow;

        rows_per_core = (total_rows + use_core_num - 1) / use_core_num;

        // init global tensor
        value_gm.SetGlobalBuffer((__gm__ DataType*)(value));
        indices_gm.SetGlobalBuffer((__gm__ int64_t*)(indices));
        output_gm.SetGlobalBuffer((__gm__ DataType*)(output));

        // init ub
        pipe_.InitBuffer(copy_buf, MAX_UB);
    }

    __aicore__ void ProcessTask(int start_row, int end_row)
    {
        // process [start_row, end_row)
        if (start_row >= end_row) {
            return;
        }

        // printf("block: %d, start_row: %d, end_row: %d, rows_per_core: %d, total_rows: %d.\n",
        //         GetBlockIdx(), start_row, end_row, rows_per_core, total_rows);

        for (int i = start_row; i < end_row; ++i) {
            // step 1、处理当前行
            copy_local = copy_buf.Get<DataType>(MAX_UB / sizeof(DataType));
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            for (int j = 0; j < copy_times_per_row; ++j) {
                // step 1.1、 copy当前行的part到ub
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                size_t copy_bytes_cur_copy = MAX_UB;
                if (copy_bytes_cur_copy > hidden_state) {
                    // 一次便copy完了
                    copy_bytes_cur_copy = hidden_state;
                } else {
                    // 多次copy,考虑尾块搬运,貌似可以合并TODO
                    if (copy_bytes_cur_copy * (j + 1) > hidden_state) {
                        copy_bytes_cur_copy = hidden_state - copy_bytes_cur_copy * j;
                    }
                }
                // printf("\tblock: %d, deal row: %d, times: %d, copy_bytes: %d, write to row: %d.\n",
                //         GetBlockIdx(), i, j, copy_bytes_cur_copy, indices_gm.GetValue(i));

                DataCopyPad(copy_local, value_gm[i * hidden_state + j * MAX_UB],
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(copy_bytes_cur_copy), 0, 0, 0},
                            {false, 0, 0, 0});

                // step 1.1、 从ub搬运到dst上
                SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                int64_t dst_idx = indices_gm.GetValue(i);
                DataCopyPad(output_gm[dst_idx * hidden_state + j * MAX_UB], copy_local,
                            {static_cast<uint16_t>(1), static_cast<uint32_t>(copy_bytes_cur_copy), 0, 0, 0});
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
    }

    __aicore__ void Process()
    {
        if ASCEND_IS_AIV {
            int start_row = GetBlockIdx() * rows_per_core;

            auto end_row = start_row + rows_per_core;
            if (end_row > total_rows) {
                end_row = total_rows;
            }

            ProcessTask(start_row, end_row);
        }
    }

private:
    TPipe pipe_;
    const IndexPutTilingData& tiling_;

    // gm tensor
    GlobalTensor<DataType> value_gm;
    GlobalTensor<int64_t> indices_gm;
    GlobalTensor<DataType> output_gm;

    // ub tensor
    TBuf<> copy_buf;

    // local tensor
    LocalTensor<DataType> copy_local;

    uint32_t total_rows;
    uint32_t hidden_state;
    uint32_t copy_times_per_row;
    uint32_t use_core_num;
    uint32_t rows_per_core;

    // sync events
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_S>());
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_MTE3>());
    event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::S_MTE3>());
    event_t eventIdMte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_S>());
};

} // namespace MlpIndexPut

#endif // _MLP_INDEX_PUT_H_
