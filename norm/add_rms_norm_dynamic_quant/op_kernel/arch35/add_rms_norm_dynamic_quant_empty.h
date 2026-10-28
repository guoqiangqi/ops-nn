/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_EMPTY_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_EMPTY_H_

#include "add_rms_norm_dynamic_quant_tiling_data.h"
#include "kernel_operator.h"

namespace AddRmsNormDynamicQuant {
using namespace AscendC;
template <int32_t BUFFER_NUM = 2>
class KernelAddRmsNormDynamicQuantEmpty {
public:
    __aicore__ inline KernelAddRmsNormDynamicQuantEmpty(TPipe* pipe,
                                                        const AddRmsNormDynamicQuantEmptyTilingData* tiling)
        : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(GM_ADDR y1, GM_ADDR y2, GM_ADDR y3, GM_ADDR y4, GM_ADDR x, GM_ADDR scale1,
                                GM_ADDR scale2)
    {
        GM_ADDR addresses[ADD_RMS_DQ_EMPTY_OUTPUTS] = {y1, y2, y3, y4, x, scale1, scale2};
        for (uint32_t i = 0; i < ADD_RMS_DQ_EMPTY_OUTPUTS; ++i) {
            if (tiling_->outputs[i].elements != 0) {
                outputs_[i].SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addresses[i]));
            }
        }
        pipe_->InitBuffer(queue_, BUFFER_NUM, ADD_RMS_DQ_EMPTY_TILE_BYTES);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < ADD_RMS_DQ_EMPTY_OUTPUTS; ++i) {
            const auto& output = tiling_->outputs[i];
            if (output.elements == 0) {
                continue;
            }
            const uint64_t tileElements = ADD_RMS_DQ_EMPTY_TILE_BYTES / output.elementBytes;
            const uint64_t step = tiling_->usedCoreNum * tileElements;
            for (uint64_t start = GetBlockIdx() * tileElements; start < output.elements; start += step) {
                const uint64_t remaining = output.elements - start;
                const uint32_t count = static_cast<uint32_t>(remaining < tileElements ? remaining : tileElements);
                auto local = queue_.template AllocTensor<uint32_t>();
                Duplicate(local, output.fillValue, ADD_RMS_DQ_EMPTY_TILE_BYTES / sizeof(uint32_t));
                queue_.EnQue(local);
                auto filled = queue_.template DeQue<uint32_t>();
                auto bytes = filled.template ReinterpretCast<uint8_t>();
                if (output.rank == 0) {
                    DataCopyExtParams copy{1, count * output.elementBytes, 0, 0, 0};
                    DataCopyPad(outputs_[i][start * output.elementBytes], bytes, copy);
                } else {
                    // GM_ADDR already includes the caller's view offset.
                    for (uint32_t j = 0; j < count; ++j) {
                        uint64_t index = start + j;
                        uint64_t offset = 0;
                        for (uint32_t d = output.rank; d > 0; --d) {
                            offset += (index % output.dims[d - 1]) * output.strides[d - 1];
                            index /= output.dims[d - 1];
                        }
                        DataCopyExtParams copy{1, output.elementBytes, 0, 0, 0};
                        DataCopyPad(outputs_[i][offset * output.elementBytes], bytes, copy);
                    }
                }
                queue_.FreeTensor(filled);
            }
        }
    }

private:
    TPipe* pipe_;
    const AddRmsNormDynamicQuantEmptyTilingData* tiling_;
    GlobalTensor<uint8_t> outputs_[ADD_RMS_DQ_EMPTY_OUTPUTS];
    TQue<QuePosition::VECOUT, BUFFER_NUM> queue_;
};
} // namespace AddRmsNormDynamicQuant
#endif
