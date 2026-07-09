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
 * \file gru_grad_tiling.h
 * \brief GRU反向算子Tiling数据结构定义
 */
#ifndef _GRU_GRAD_TILING_H_
#define _GRU_GRAD_TILING_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"

namespace optiling {

enum class GruGate {
    RESET = 0,   // r
    UPDATE = 1,  // z
    NEW = 2      // n
};

// ==== Tiling数据结构定义 ====

// 切batch参数
struct CutBatchTilingParam {
    int64_t taskNum{0};
    int64_t copyMLines{0};
    int64_t copyMLinesTail{0};
    int64_t nLoop{0};
    int64_t copyNLength{0};
    int64_t copyNLengthTail{0};
    int64_t splitTaskPerCore{0};
    int64_t splitPreCore{0};
};

BEGIN_TILING_DATA_DEF(CutBatchTiling)
    TILING_DATA_FIELD_DEF(int64_t, taskNum);
    TILING_DATA_FIELD_DEF(int64_t, copyMLines);
    TILING_DATA_FIELD_DEF(int64_t, copyMLinesTail);
    TILING_DATA_FIELD_DEF(int64_t, nLoop);
    TILING_DATA_FIELD_DEF(int64_t, copyNLength);
    TILING_DATA_FIELD_DEF(int64_t, copyNLengthTail);
    TILING_DATA_FIELD_DEF(int64_t, splitTaskPerCore);
    TILING_DATA_FIELD_DEF(int64_t, splitPreCore);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CutBatchTilingOp, CutBatchTiling)

// GRU Grad 主Tiling数据
BEGIN_TILING_DATA_DEF(GruGradTilingData)
    TILING_DATA_FIELD_DEF(int64_t, ubSize);
    // RNN 输入维度
    TILING_DATA_FIELD_DEF(int64_t, timeStep);
    TILING_DATA_FIELD_DEF(int64_t, batch);
    TILING_DATA_FIELD_DEF(int64_t, inputSize);
    TILING_DATA_FIELD_DEF(int64_t, hiddenSize);
    TILING_DATA_FIELD_DEF(int64_t, isBias);
    TILING_DATA_FIELD_DEF(int64_t, isSeqLength);

    // vector 分块参数
    TILING_DATA_FIELD_DEF(int64_t, singleCoreM);
    TILING_DATA_FIELD_DEF(int64_t, singleCoreMTail);
    TILING_DATA_FIELD_DEF(int64_t, singleCoreN);
    TILING_DATA_FIELD_DEF(int64_t, singleCoreNTail);
    TILING_DATA_FIELD_DEF(int64_t, baseN);
    TILING_DATA_FIELD_DEF(int64_t, baseM);
    TILING_DATA_FIELD_DEF(int64_t, mCnt);
    TILING_DATA_FIELD_DEF(int64_t, nCnt);
    TILING_DATA_FIELD_DEF(int64_t, formerCoreNum);

    // reduce 分块参数
    TILING_DATA_FIELD_DEF(int64_t, singleCoreReduceN);
    TILING_DATA_FIELD_DEF(int64_t, singleCoreReduceNTail);
    TILING_DATA_FIELD_DEF(int64_t, baseReduceN);
    TILING_DATA_FIELD_DEF(int64_t, nReduceCnt);
    TILING_DATA_FIELD_DEF(int64_t, maxReduceNumOnce);
    TILING_DATA_FIELD_DEF(int64_t, reduceBlockSize);

    // RNN 属性
    TILING_DATA_FIELD_DEF(int64_t, direction);

    // split/concat 参数
    TILING_DATA_FIELD_DEF(int64_t, inputSizeAligned);
    TILING_DATA_FIELD_DEF(int64_t, hiddenSizeAligned);
    TILING_DATA_FIELD_DEF(int64_t, oneLineAligned);
    TILING_DATA_FIELD_DEF_STRUCT(CutBatchTiling, dxhInputTiling);
    TILING_DATA_FIELD_DEF_STRUCT(CutBatchTiling, dxhHiddenTiling);
    TILING_DATA_FIELD_DEF_STRUCT(CutBatchTiling, xhInputTiling);
    TILING_DATA_FIELD_DEF_STRUCT(CutBatchTiling, xhHiddenTiling);

    // matmul 参数
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, dwIhMMParam);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, dwHhMMParam);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, dgateMMParam);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, dxMMParam);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GruGrad, GruGradTilingData)

// ==== Tiling中间参数结构 ====
struct GruGradTilingParams {
    int64_t tilingKey{0};
    int64_t usedCoreNum{0};

    int64_t timeStep{0};
    int64_t batch{0};
    int64_t inputSize{0};
    int64_t hiddenSize{0};
    int64_t isBias{1};  // GRU grad 默认有bias
    int64_t isSeqLength{0};

    int64_t direction{0};  // 0: UNIDIRECTIONAL

    int64_t ubSize{0};
    int64_t sysAicCoreNum{0};
    int64_t sysAivCoreNum{0};

    int64_t singleCoreM{0};
    int64_t singleCoreMTail{0};
    int64_t singleCoreN{0};
    int64_t singleCoreNTail{0};
    int64_t baseN{0};
    int64_t baseM{0};
    int64_t mCnt{0};
    int64_t nCnt{0};

    int64_t singleCoreReduceN{0};
    int64_t singleCoreReduceNTail{0};
    int64_t baseReduceN{0};
    int64_t nReduceCnt{0};
    int64_t maxReduceNumOnce{0};
    int64_t reduceBlockSize{0};

    int64_t inputSizeAligned{0};
    int64_t hiddenSizeAligned{0};
    int64_t oneLineAligned{0};
};

// 编译信息
struct GruGradCompileInfo {
    uint32_t aicCoreNum{0};
    uint32_t aivCoreNum{0};
    int64_t sysWorkspaceSize{0};
    int64_t ubSizePlatForm{0};
};

// ==== Tiling类 (继承自 TilingBaseClass) ====
class GruGradTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit GruGradTiling(gert::TilingContext* context)
        : TilingBaseClass(context), context_(context) {}
    ~GruGradTiling() override = default;

    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    [[nodiscard]] uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckParamsDtype();
    bool CheckParamsShape();
    bool CheckAttr();

    void GetMatmulTiling();
    void VectorBlockCalculate();
    void ReduceBlockCalculate();
    void SplitDxhBlockCalculate();
    void ConcatXhBlockCalculate();
    void SetTilingData();

    void LogCutBatchTilingParam(const std::string& paramName, const CutBatchTilingParam& param);
    CutBatchTilingParam CalculateCutBatchTilingParam(int64_t ubParaNum, int64_t alignedSize,
        int64_t actualSize, int64_t copyMLinesMax, int64_t batch);

    bool ValidateInputShape(int index, const std::vector<int64_t>& expected_dims);
    bool ValidateOutputShape(int index, const std::vector<int64_t>& expected_dims);

private:
    GruGradTilingData tilingData_;
    gert::TilingContext* context_ = nullptr;
    const GruGradCompileInfo* compileInfo_ = nullptr;
    GruGradTilingParams params_;
    const char* nodeName_ = nullptr;
    int64_t alignedPara_{0};
    int64_t inputDSize_{0};
    int64_t tilingKey_{0};

    CutBatchTilingParam dxhInputParam_;
    CutBatchTilingParam dxhHiddenParam_;
    CutBatchTilingParam xhInputParam_;
    CutBatchTilingParam xhHiddenParam_;

    int64_t formerCoreNum{0};  // B % aivCoreNum: 前 formerCoreNum 个核多处理一个 B
};

}  // namespace optiling

#endif  // _GRU_GRAD_TILING_H_
