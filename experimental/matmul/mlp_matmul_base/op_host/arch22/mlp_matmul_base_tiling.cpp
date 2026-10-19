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
 * \file mlp_matmul_base_tiling.cpp
 * \brief MlpMatmulBase tiling 实现：y = a @ b（kernel 逻辑与源仓保持一致）
 */
#include "mlp_matmul_base_tiling.h"

#include <algorithm>
#include <cmath>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace ge;

namespace optiling {

template <typename T1, typename T2>
static T1 CeilDiv(const T1 n1, const T2 n2)
{
    if (n1 == 0) {
        return 0;
    }
    return (n2 != 0) ? (((n1 - 1) / n2) + 1) : n1;
}

// some indexs
constexpr uint32_t A_INDEX = 0;
constexpr uint32_t B_INDEX = 1;
constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t TRANS_A_ATTR_INDEX = 0;
constexpr uint32_t TRANS_B_ATTR_INDEX = 1;
constexpr uint32_t AICORE_NUM_ATTR_INDEX = 2;

// some tools
constexpr uint32_t INVERSE_FIFTEEN = ~15;
constexpr uint32_t FP32_DATATYPE_SIZE = 4;
constexpr uint32_t ASCENDC_MAMTUL_MAX_STRIDE = 65535;

// tiling keys
constexpr uint64_t TILING_KEY_FP16_0_0_Y_FP16 = 0;
constexpr uint64_t TILING_KEY_FP16_0_1_Y_FP16 = 1;
constexpr uint64_t TILING_KEY_FP16_1_0_Y_FP16 = 2;
constexpr uint64_t TILING_KEY_FP16_1_1_Y_FP16 = 3;

constexpr uint64_t TILING_KEY_BF16_0_0_Y_BF16 = 4;
constexpr uint64_t TILING_KEY_BF16_0_1_Y_BF16 = 5;
constexpr uint64_t TILING_KEY_BF16_1_0_Y_BF16 = 6;
constexpr uint64_t TILING_KEY_BF16_1_1_Y_BF16 = 7;

constexpr uint64_t TILING_KEY_FP32_0_0_Y_FP32 = 8;
constexpr uint64_t TILING_KEY_FP32_0_1_Y_FP32 = 9;
constexpr uint64_t TILING_KEY_FP32_1_0_Y_FP32 = 10;
constexpr uint64_t TILING_KEY_FP32_1_1_Y_FP32 = 11;

constexpr uint64_t TILING_KEY_BF16_0_0_Y_FP32 = 12;
constexpr uint64_t TILING_KEY_BF16_0_1_Y_FP32 = 13;
constexpr uint64_t TILING_KEY_BF16_1_0_Y_FP32 = 14;
constexpr uint64_t TILING_KEY_BF16_1_1_Y_FP32 = 15;

constexpr uint64_t TILING_KEY_FP16_0_0_Y_FP32 = 16;
constexpr uint64_t TILING_KEY_FP16_0_1_Y_FP32 = 17;
constexpr uint64_t TILING_KEY_FP16_1_0_Y_FP32 = 18;
constexpr uint64_t TILING_KEY_FP16_1_1_Y_FP32 = 19;

inline uint32_t SixteenAlign(uint32_t a)
{
    // 16向下对齐
    return a & INVERSE_FIFTEEN;
}

uint64_t MatmulBaseGetSizePlatForm(const platform_ascendc::CoreMemType memType,
                                   platform_ascendc::PlatformAscendC ascendcPlatform)
{
    uint64_t size;
    ascendcPlatform.GetCoreMemSize(memType, size);
    return size;
}

struct PlatFormMemSize {
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;

    explicit PlatFormMemSize(platform_ascendc::PlatformAscendC ascendcPlatform)
        : ubSize(MatmulBaseGetSizePlatForm(platform_ascendc::CoreMemType::UB, ascendcPlatform)),
          l1Size(MatmulBaseGetSizePlatForm(platform_ascendc::CoreMemType::L1, ascendcPlatform)),
          l0CSize(MatmulBaseGetSizePlatForm(platform_ascendc::CoreMemType::L0_C, ascendcPlatform)),
          l0ASize(MatmulBaseGetSizePlatForm(platform_ascendc::CoreMemType::L0_A, ascendcPlatform)),
          l0BSize(MatmulBaseGetSizePlatForm(platform_ascendc::CoreMemType::L0_B, ascendcPlatform))
    {}
};

class MatmulBaseTiling {
public:
    MatmulBaseTilingData tilingData;
    ge::graphStatus Init(const gert::TilingContext* context);
    ge::graphStatus RunBaseKernelTiling(gert::TilingContext* context);

protected:
    ge::graphStatus CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize);
    ge::graphStatus SetMMTiling(const gert::TilingContext* context, uint64_t l1Size, uint64_t l0CSize,
                                matmul_tiling::DataType matmulDtype);

private:
    int32_t baseM_;
    int32_t baseN_;
    int32_t baseK_;
    uint32_t stepM_;
    uint32_t stepN_;
    int32_t DoubleBufferL0A_;
    int32_t DoubleBufferL0B_;
    int32_t DoubleBufferL0C_;
    uint64_t DoubelBufferStepKa_;
    uint64_t DoubelBufferStepKb_;
    int64_t L1PartA_;
    int64_t L1PartB_;

    int single_m_;
    int single_n_;

    bool transA_;
    bool transB_;
    int32_t inputAicoreNum_;
    int32_t validAicNum_;

    ge::DataType AType_;
    ge::DataType BType_;
    ge::DataType YType_;

    // const values
    const int M_ALIGNMENT = 16;

    uint32_t mmDataTypeSize;
    void MMConfigSet();
};

// for tuning:
// according to
// https://www.hiascend.com/document/detail/zh/canncommercial/800/apiref/ascendcopapi/atlasascendc_api_07_0614.html
void MatmulBaseTiling::MMConfigSet()
{
    L1PartA_ = 128 * 1024;   // L1 cache中A矩阵分块大小
    L1PartB_ = 256 * 1024;   // L1 cache中B矩阵分块大小
    baseN_ = 256;            // mmad N轴大小
    DoubleBufferL0A_ = 2;    // L0A中是否开启double buffer, 1不开启，2开启。
    DoubleBufferL0B_ = 2;    // L0B中是否开启double buffer
    DoubleBufferL0C_ = 1;    // L0C中是否开启double buffer
    DoubelBufferStepKa_ = 2; // L1 stepKa是否开启double buffer
    DoubelBufferStepKb_ = 2; // L1 stepKb是否开启double buffer
    stepM_ = 1;              // L1 stepM的大小
    stepN_ = 1;              // L1 stepN的大小
    single_m_ = 256;         // 单个cube core处理的M切块大小
    single_n_ = 256;         // 单个cube core处理的N切块大小
}

ge::graphStatus MatmulBaseTiling::Init(const gert::TilingContext* context)
{
    const gert::Shape& AShape = context->GetInputShape(A_INDEX)->GetStorageShape();
    const gert::Shape& BShape = context->GetInputShape(B_INDEX)->GetStorageShape();

    transA_ = *(context->GetAttrs()->GetAttrPointer<bool>(TRANS_A_ATTR_INDEX));
    transB_ = *(context->GetAttrs()->GetAttrPointer<bool>(TRANS_B_ATTR_INDEX));
    inputAicoreNum_ = *(context->GetAttrs()->GetAttrPointer<int>(AICORE_NUM_ATTR_INDEX));

    if (AShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "dim of input A is not 2");
        return ge::GRAPH_FAILED;
    }
    if (BShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "dim of input B is not 2");
        return ge::GRAPH_FAILED;
    }

    auto M = transA_ ? AShape.GetDim(1) : AShape.GetDim(0);
    auto Ka = transA_ ? AShape.GetDim(0) : AShape.GetDim(1);
    auto Kb = transB_ ? BShape.GetDim(1) : BShape.GetDim(0);
    auto N = transB_ ? BShape.GetDim(0) : BShape.GetDim(1);
    if (Ka != Kb) {
        OP_LOGE(context->GetNodeName(), "ka not equal to kb.");
        return ge::GRAPH_FAILED;
    }
    if (Ka > ASCENDC_MAMTUL_MAX_STRIDE) {
        OP_LOGE(context->GetNodeName(), "strideA is %d, exceeds max stride value limit: %d.", Ka,
                ASCENDC_MAMTUL_MAX_STRIDE);
        return ge::GRAPH_FAILED;
    }
    AType_ = context->GetInputDesc(A_INDEX)->GetDataType();
    BType_ = context->GetInputDesc(B_INDEX)->GetDataType();
    YType_ = context->GetOutputDesc(Y_INDEX)->GetDataType();
    if (AType_ != BType_) {
        OP_LOGE(context->GetNodeName(), "dtype mismatch between A and B");
        return ge::GRAPH_FAILED;
    }

    mmDataTypeSize = (AType_ == ge::DT_BF16 || AType_ == ge::DT_FLOAT16) ? 2 : 4;

    MMConfigSet();
    if (M > 256 && M <= 1024) { // m较小时，调整single_m为128，切块更小，分核更均匀
        single_m_ = 128;
    }
    auto curMAligned = CeilDiv(M, M_ALIGNMENT) * M_ALIGNMENT;
    auto platformInfo = context->GetPlatformInfo();
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    // handle aicore number
    validAicNum_ = aicNum;
    if (inputAicoreNum_ > 0 && inputAicoreNum_ < aicNum) {
        validAicNum_ = inputAicoreNum_;
    }
    while (true) {
        int mSplit = CeilDiv(curMAligned, single_m_);
        int nSplit = CeilDiv(N, single_n_);
        int remainder = (mSplit * nSplit) % validAicNum_;
        int nextRemainder = (2 * mSplit * nSplit) % validAicNum_;
        if (remainder > nextRemainder || mSplit * nSplit >= validAicNum_)
            break;
        if (single_m_ <= 16 && single_n_ <= 16)
            break;
        if (mSplit * nSplit * 6 <= validAicNum_) {
            single_m_ = std::max(16, single_m_ / 2);
            single_n_ = std::max(16, single_n_ / 2);
            continue;
        }
        int prevSingleM = single_m_;
        int prevSingleN = single_n_;
        if (curMAligned < N) {
            single_n_ = std::max(16, single_n_ / 2);
        } else {
            single_m_ = std::max(16, single_m_ / 2);
        }
        // 首选切分维度已到下限(16)切不动时，改切另一维度以继续逼近核数；
        // 保证循环必然终止，避免死循环。
        if (single_m_ == prevSingleM && single_n_ == prevSingleN) {
            if (single_m_ > 16) {
                single_m_ = std::max(16, single_m_ / 2);
            } else if (single_n_ > 16) {
                single_n_ = std::max(16, single_n_ / 2);
            } else {
                break;
            }
        }
    }
    baseN_ = single_n_;

    tilingData.matmulBaseBaseParams.set_M(M);
    tilingData.matmulBaseBaseParams.set_N(N);
    tilingData.matmulBaseBaseParams.set_K(Ka);
    tilingData.matmulBaseBaseParams.set_singleM(single_m_);
    tilingData.matmulBaseBaseParams.set_singleN(single_n_);
    tilingData.matmulBaseBaseParams.set_transA(transA_);
    tilingData.matmulBaseBaseParams.set_transB(transB_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulBaseTiling::RunBaseKernelTiling(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    static const PlatFormMemSize platFormMemSize(ascendcPlatform);

    if (platFormMemSize.ubSize == 0 || platFormMemSize.l1Size == 0 || platFormMemSize.l0CSize == 0 ||
        platFormMemSize.l0ASize == 0 || platFormMemSize.l0BSize == 0) {
        OP_LOGE(context->GetNodeName(),
                "platform info is invalid, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
                platFormMemSize.ubSize, platFormMemSize.l1Size, platFormMemSize.l0CSize, platFormMemSize.l0ASize,
                platFormMemSize.l0BSize);
        return ge::GRAPH_FAILED;
    }

    uint32_t blockCnt = CeilDiv(tilingData.matmulBaseBaseParams.get_M(), single_m_) *
                        CeilDiv(tilingData.matmulBaseBaseParams.get_N(), single_n_);
    validAicNum_ = validAicNum_ > blockCnt ? blockCnt : validAicNum_;
    context->SetBlockDim(validAicNum_);

    tilingData.matmulBaseBaseParams.set_usedCoreNum(validAicNum_);

    if (CalMMTiling(context, platFormMemSize) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulBase CalMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    if (SetMMTiling(context, platFormMemSize.l1Size, platFormMemSize.l0CSize,
                    static_cast<matmul_tiling::DataType>(AType_)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulBase SetMMTiling failed");
        return ge::GRAPH_FAILED;
    }
    // TCubeTiling的used core num还是设成aicNum
    tilingData.mmTilingData.set_usedCoreNum(validAicNum_);

    // set tilingkey
    if (AType_ == ge::DT_FLOAT16) {
        if (YType_ == AType_) {
            if (transA_ == false && transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_0_0_Y_FP16);
            } else if (transA_ == false && transB_ == true) {
                context->SetTilingKey(TILING_KEY_FP16_0_1_Y_FP16);
            } else if (transA_ == true && transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_1_0_Y_FP16);
            } else if (transA_ == true && transB_ == true) {
                context->SetTilingKey(TILING_KEY_FP16_1_1_Y_FP16);
            }
        } else {
            if (transA_ == false && transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_0_0_Y_FP32);
            } else if (transA_ == false && transB_ == true) {
                context->SetTilingKey(TILING_KEY_FP16_0_1_Y_FP32);
            } else if (transA_ == true && transB_ == false) {
                context->SetTilingKey(TILING_KEY_FP16_1_0_Y_FP32);
            } else if (transA_ == true && transB_ == true) {
                context->SetTilingKey(TILING_KEY_FP16_1_1_Y_FP32);
            }
        }
    } else if (AType_ == ge::DT_BF16) {
        if (YType_ == AType_) {
            if (transA_ == false && transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_0_0_Y_BF16);
            } else if (transA_ == false && transB_ == true) {
                context->SetTilingKey(TILING_KEY_BF16_0_1_Y_BF16);
            } else if (transA_ == true && transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_1_0_Y_BF16);
            } else if (transA_ == true && transB_ == true) {
                context->SetTilingKey(TILING_KEY_BF16_1_1_Y_BF16);
            }
        } else {
            if (transA_ == false && transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_0_0_Y_FP32);
            } else if (transA_ == false && transB_ == true) {
                context->SetTilingKey(TILING_KEY_BF16_0_1_Y_FP32);
            } else if (transA_ == true && transB_ == false) {
                context->SetTilingKey(TILING_KEY_BF16_1_0_Y_FP32);
            } else if (transA_ == true && transB_ == true) {
                context->SetTilingKey(TILING_KEY_BF16_1_1_Y_FP32);
            }
        }

    } else if (AType_ == DT_FLOAT) {
        if (transA_ == false && transB_ == false) {
            context->SetTilingKey(TILING_KEY_FP32_0_0_Y_FP32);
        } else if (transA_ == false && transB_ == true) {
            context->SetTilingKey(TILING_KEY_FP32_0_1_Y_FP32);
        } else if (transA_ == true && transB_ == false) {
            context->SetTilingKey(TILING_KEY_FP32_1_0_Y_FP32);
        } else if (transA_ == true && transB_ == true) {
            context->SetTilingKey(TILING_KEY_FP32_1_1_Y_FP32);
        }
    } else {
        OP_LOGE(context->GetNodeName(), "Only support DT_FLOAT16, DT_BF16 or DT_FLOAT.");
        return ge::GRAPH_FAILED;
    }

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MatmulBaseTiling::SetMMTiling(const gert::TilingContext* context, uint64_t l1Size, uint64_t l0CSize,
                                              matmul_tiling::DataType matmulDtype)
{
    matmul_tiling::MatmulApiTiling mm;
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transA_);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transB_);
    // c type需要使用fp32
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype);

    mm.SetOrgShape(tilingData.matmulBaseBaseParams.get_M(), tilingData.matmulBaseBaseParams.get_N(),
                   tilingData.matmulBaseBaseParams.get_K());
    mm.SetShape(single_m_, single_n_, tilingData.matmulBaseBaseParams.get_K());
    mm.SetFixSplit(baseM_, baseN_, baseK_);
    mm.SetBufferSpace(l1Size, l0CSize, -1);
    if (mm.GetTiling(tilingData.mmTilingData) == -1) {
        OP_LOGE(context->GetNodeName(), "matmul getTiling failed.");
        return ge::GRAPH_FAILED;
    }

    uint32_t mmStepKa = (DoubelBufferStepKa_ == 2 ? L1PartA_ >> 1 : L1PartA_) / (baseM_ * baseK_ * mmDataTypeSize);
    uint32_t mmStepKb = (DoubelBufferStepKb_ == 2 ? L1PartB_ >> 1 : L1PartB_) / (baseN_ * baseK_ * mmDataTypeSize);

    if (mmStepKa > mmStepKb) {
        mmStepKa = mmStepKa / mmStepKb * mmStepKb;
    } else if (mmStepKa < mmStepKb) {
        mmStepKb = mmStepKb / mmStepKa * mmStepKa;
    }

    uint32_t mmDepthA1 = mmStepKa * DoubelBufferStepKa_ * stepM_;
    uint32_t mmDepthB1 = mmStepKb * DoubelBufferStepKb_ * stepN_;

    tilingData.mmTilingData.set_shareMode(0);
    tilingData.mmTilingData.set_shareL1Size(l1Size);
    tilingData.mmTilingData.set_shareL0CSize(l0CSize);
    tilingData.mmTilingData.set_dbL0C(DoubleBufferL0C_);
    tilingData.mmTilingData.set_baseM(baseM_);
    tilingData.mmTilingData.set_baseN(baseN_);
    tilingData.mmTilingData.set_baseK(baseK_);
    tilingData.mmTilingData.set_stepKa(mmStepKa);
    tilingData.mmTilingData.set_depthA1(mmDepthA1);
    tilingData.mmTilingData.set_stepKb(mmStepKb);
    tilingData.mmTilingData.set_depthB1(mmDepthB1);

    tilingData.mmTilingData.set_stepM(stepM_);
    tilingData.mmTilingData.set_stepN(stepN_);
    return ge::GRAPH_SUCCESS;
}

/*
baseM_、baseN_、baseK_ 的处理：
​**baseK_**​ 的计算基于L0B内存的大小，并考虑双缓冲（double buffer）机制。
**baseM_**​ 的计算基于L0A和L0C内存的大小，并考虑双缓冲机制。
 */

ge::graphStatus MatmulBaseTiling::CalMMTiling(const gert::TilingContext* context, PlatFormMemSize platFormMemSize)
{
    // 基于使能double buffer的L0B内存计算baseK
    baseK_ = (platFormMemSize.l0BSize / DoubleBufferL0B_) / (baseN_ * mmDataTypeSize);
    baseK_ = SixteenAlign(baseK_);
    if (baseK_ == 0) {
        OP_LOGE(context->GetNodeName(), "baseK_ canot be 0.");
        return ge::GRAPH_FAILED;
    }
    // 基于使能double buffer的L0A内存和L0C内存计算baseM(cube)
    uint32_t maxBaseM = platFormMemSize.l0CSize / (baseN_ * FP32_DATATYPE_SIZE);
    baseM_ = std::min<uint32_t>((platFormMemSize.l0ASize / DoubleBufferL0A_) / (baseK_ * mmDataTypeSize), maxBaseM);
    baseM_ = SixteenAlign(baseM_);
    baseM_ = std::min(baseM_, single_m_);
    if (baseM_ == 0) {
        OP_LOGE(context->GetNodeName(), "baseM_ canot be 0.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingMatmulBase(gert::TilingContext* context)
{
    MatmulBaseTiling matmulBaseTiling;
    if (matmulBaseTiling.Init(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "MatmulBase tiling init failed.");
        return ge::GRAPH_FAILED;
    }
    return matmulBaseTiling.RunBaseKernelTiling(context);
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) { return TilingMatmulBase(context); }

IMPL_OP_OPTILING(MlpMatmulBase).Tiling(TilingFunc);
} // namespace optiling
