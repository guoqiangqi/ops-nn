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
 * \file gru_grad_tiling.h
 * \brief
 */
#ifndef _GRU_GRAD_TILING_H_
#define _GRU_GRAD_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/gru_grad_tilingdata.h"

namespace optiling {

struct GruGradTilingParams {
    // include 2 matmul tiling
    int64_t tilingKey{0};
    int64_t usedCoreNum{0};

    // rnn input tiling
    int64_t timeStep{0};
    int64_t batch{0};
    int64_t inputSize{0};
    int64_t hiddenSize{0};
    int64_t isBias{0};
    int64_t isInithc{0};
    int64_t isSeqLength{0};

    // rnn attr
    int64_t gateOrder{1};
    int64_t direction{0};
    float cellClip{0.0f};
    float forgetBias{0.0f};

    // tmp
    int64_t ubSize{0};
    int64_t sysAicCoreNum{0};
    int64_t sysAivCoreNum{0};

    // vector block params
    int64_t singleCoreM{0};
    int64_t singleCoreMTail{0};
    int64_t singleCoreN{0};
    int64_t singleCoreNTail{0};
    int64_t baseN{0};
    int64_t baseM{0};
    int64_t mCnt{0};
    int64_t nCnt{0};

    // reduce block params
    int64_t singleCoreReduceN{0};
    int64_t singleCoreReduceNTail{0};
    int64_t baseReduceN{0};
    int64_t nReduceCnt{0};
    int64_t maxReduceNumOnce{0};
    int64_t reduceBlockSize{0};
      
    // aligned params
    int64_t inputSizeAligned{0};
    int64_t hiddenSizeAligned{0};
    int64_t oneLineAligned{0};
};

class GruGradTiling {
public:
    explicit GruGradTiling(gert::TilingContext* context) : context_(context){};
    ge::graphStatus Init();
    ge::graphStatus GetMMTilingDataSplit();
    ge::graphStatus GetMMTilingData();
    void SetTilingData();

    bool CheckParamsDtype();
    bool CheckParamsShape();
    bool CheckAttr();
    ge::graphStatus CheckAttrTiling();
    ge::graphStatus CheckAttrOps();
    void PrintTilingData();
    void LogCutBatchTilingParam(const std::string& paramName, const CutBatchTilingParam& param);
    CutBatchTilingParam CalculateCutBatchTilingParam(int64_t ubParaNum, int64_t alignedSize, int64_t actualSize,
                              int64_t copyMLinesMax, int64_t batch);
    void VectorBlockCalculate();
    void ReduceBlockCalculate();
    void SplitDxhBlockCalculate();
    void ConcatXhBlockCalculate();
    bool ValidateInputShape (int index, const std::vector<int64_t>& expected_dims);
    bool ValidateOutputShape (int index, const std::vector<int64_t>& expected_dims);
private:
    GruGradTilingData tilingData_;
    gert::TilingContext* context_ = nullptr;
    GruGradTilingParams gruParams_;
    const char* nodeName_ = nullptr;
    int64_t alignedPara_ = 8;
    int64_t inputDSize_ = 4;
    int64_t tilingKey_ = 0;
    CutBatchTilingParam dxhInputParam_;
    CutBatchTilingParam dxhHiddenParam_;
    CutBatchTilingParam xhInputParam_;
    CutBatchTilingParam xhHiddenParam_;
};
}
#endif  // _GRU_GRAD_TILING_H_