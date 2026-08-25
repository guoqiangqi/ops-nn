/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_BASE_H
#define FLAT_QUANT_TILING_BASE_H

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flat_quant_tiling.h"
#include "flat_quant_tiling_key.h"
#include "platform/soc_spec.h"

namespace optiling {

constexpr uint8_t INPUT_TENSOR_NUM = 3;
constexpr uint8_t INDEX_TWO = 2;
constexpr uint8_t INDEX_ONE = 1;
constexpr uint8_t INDEX_ZERO = 0;
constexpr uint8_t INDEX_THREE = 3;
constexpr uint8_t DIM_THREE = 3;
constexpr uint8_t DIM_TWO = 2;
constexpr uint8_t WORKSPACE_NUM = 1;

constexpr uint8_t BYTE_LEN_2 = 2;
constexpr uint8_t BYTE_LEN_4 = 4;
constexpr uint8_t CEIL_SIZE = 16;
constexpr int32_t MAX_K_SIZE = 262144;
constexpr int32_t MAX_MN_SIZE = 256;
constexpr int32_t FACTOR_TWO = 2;
constexpr int32_t DATA_TYPE_SIZE = 2;
constexpr int32_t K_PER_VEC = 4;
constexpr int32_t BASE_K = 64;
constexpr int32_t BASE_SIZE = 128;
constexpr int32_t L1_SIZE = 512 * 1024;
constexpr int32_t L0_SIZE = 64 * 1024;
constexpr int32_t L0C_SIZE = 256 * 1024;

constexpr float ZERO_FLOAT = 0.0f;
constexpr float ONE_FLOAT = 1.0f;

constexpr uint64_t WORK_SPACE_SIZE = 16 * 1024 * 1024;

class FlatQuantBaseTiling {
public:
    explicit FlatQuantBaseTiling(gert::TilingContext* context) : tilingContext_(context) {}
    virtual ~FlatQuantBaseTiling() = default;

    ge::graphStatus RunBigKernelTiling()
    {
        if (InitializeInputsAndAttributes() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (SetBasicTilingData() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        auto compileInfo = tilingContext_->GetCompileInfo<FlatQuantCompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
        if (GetKernelMode(compileInfo->aivNum) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (NeedHighApi() && GetTCubeTiling() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (NeedIterBatch() && CalculateIterBatch() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return SetTilingContextAndSaveData();
    }

protected:
    // 公共实现（非虚）
    bool CheckShapes() const
    {
        OP_CHECK_IF(xShape_.GetDimNum() != DIM_THREE,
                    OP_LOGE(tilingContext_->GetNodeName(), "x shape dims must be 3, got %zu.", xShape_.GetDimNum()),
                    return false);
        OP_CHECK_IF(p1Shape_.GetDimNum() != DIM_TWO,
                    OP_LOGE(tilingContext_->GetNodeName(), "p1 shape dims must be 2, got %zu.", p1Shape_.GetDimNum()),
                    return false);
        OP_CHECK_IF(hasP2_ && p2Shape_.GetDimNum() != DIM_TWO,
                    OP_LOGE(tilingContext_->GetNodeName(), "p2 shape dims must be 2, got %zu.", p2Shape_.GetDimNum()),
                    return false);

        int64_t K = xShape_.GetDim(INDEX_ZERO);
        int64_t M = xShape_.GetDim(INDEX_ONE);
        int64_t N = xShape_.GetDim(INDEX_TWO);
        OP_CHECK_IF(K <= 0 || M <= 0 || N <= 0,
                    OP_LOGE(tilingContext_->GetNodeName(), "K[%ld]/M[%ld]/N[%ld] must be positive.", K, M, N),
                    return false);
        OP_CHECK_IF(K > MAX_K_SIZE || M > MAX_MN_SIZE || N > MAX_MN_SIZE,
                    OP_LOGE(tilingContext_->GetNodeName(), "K[%ld]/M[%ld]/N[%ld] exceeds limit %d/%d/%d.", K, M, N,
                            MAX_K_SIZE, MAX_MN_SIZE, MAX_MN_SIZE),
                    return false);
        OP_CHECK_IF(p1Shape_.GetDim(INDEX_ZERO) != M || p1Shape_.GetDim(INDEX_ONE) != M,
                    OP_LOGE(tilingContext_->GetNodeName(), "p1 shape must be [%ld,%ld], got [%ld,%ld].", M, M,
                            p1Shape_.GetDim(INDEX_ZERO), p1Shape_.GetDim(INDEX_ONE)),
                    return false);
        bool isP2ZeroShape = (p2Shape_.GetDim(INDEX_ZERO) == 0 && p2Shape_.GetDim(INDEX_ONE) == 0);
        bool isP2NormalShape = (p2Shape_.GetDim(INDEX_ZERO) == N && p2Shape_.GetDim(INDEX_ONE) == N);
        OP_CHECK_IF(!isP2ZeroShape && !isP2NormalShape,
                    OP_LOGE(tilingContext_->GetNodeName(), "p2 shape must be [0,0] or [%ld,%ld], got [%ld,%ld].", N, N,
                            p2Shape_.GetDim(INDEX_ZERO), p2Shape_.GetDim(INDEX_ONE)),
                    return false);
        return true;
    }

    bool CheckClipRatio() const
    {
        OP_CHECK_IF(clipRatio_ == nullptr, OP_LOGE(tilingContext_->GetNodeName(), "clip_ratio attribute is null."),
                    return false);
        OP_CHECK_IF(*clipRatio_ <= ZERO_FLOAT || *clipRatio_ > ONE_FLOAT,
                    OP_LOGE(tilingContext_->GetNodeName(), "clip_ratio must be in (0, 1], got %f.", *clipRatio_),
                    return false);
        return true;
    }

    ge::graphStatus GetTCubeTiling()
    {
        int64_t N = xShape_.GetDim(INDEX_TWO);
        int64_t M = xShape_.GetDim(INDEX_ONE);
        int64_t K = xShape_.GetDim(INDEX_ZERO);
        auto mmDataType = static_cast<matmul_tiling::DataType>(dataType_);

        matmul_tiling::MatmulApiTiling mmTilingR;
        mmTilingR.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        mmTilingR.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        mmTilingR.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        mmTilingR.SetOrgShape(K * M, N, N);
        mmTilingR.SetShape(K_PER_VEC * M, N, N);
        if (hasP2_ && mmTilingR.GetTiling(tilingData_.matmulTilingR) == -1) {
            return ge::GRAPH_FAILED;
        }

        matmul_tiling::MatmulApiTiling mmTilingL;
        mmTilingL.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        mmTilingL.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
        mmTilingL.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                           matmul_tiling::DataType::DT_FLOAT);
        mmTilingL.SetOrgShape(M, N, M);
        mmTilingL.SetShape(M, N, M);
        if (mmTilingL.GetTiling(tilingData_.matmulTilingL) == -1) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus SetTilingContextAndSaveData()
    {
        auto compileInfo = tilingContext_->GetCompileInfo<FlatQuantCompileInfo>();
        tilingContext_->SetBlockDim(compileInfo->aicNum);
        uint64_t key = tilingKey_.GetTilingKey();
        OP_LOGI("FlatQuant", "SetTilingKey=%lu, blockDim=%ld.", key, compileInfo->aicNum);
        tilingContext_->SetTilingKey(key);
        auto rawTilingData = tilingContext_->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);
        errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData_,
                               sizeof(tilingData_));
        OP_CHECK_IF(ret != EOK, OP_LOGE(tilingContext_->GetNodeName(), "memcpy_s failed."), return ge::GRAPH_FAILED);
        rawTilingData->SetDataSize(sizeof(tilingData_));
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetKernelMode(int64_t aivNum)
    {
        auto outDesc = tilingContext_->GetOutputDesc(INDEX_ZERO);
        if (outDesc == nullptr) {
            OP_LOGE(tilingContext_->GetNodeName(), "output desc is nullptr.");
            return ge::GRAPH_FAILED;
        }
        auto outDtype = outDesc->GetDataType();
        DetermineMmMode(outDtype);
        return CalculateWorkspace(aivNum, outDtype);
    }

    void SetDstTypeMax()
    {
        if (dstTypeMax_ != nullptr) {
            tilingData_.dstTypeMax = *dstTypeMax_;
            tilingData_.invDstTypeMax = *dstTypeMax_ != ZERO_FLOAT ? ONE_FLOAT / *dstTypeMax_ : ZERO_FLOAT;
        } else {
            tilingData_.dstTypeMax = ZERO_FLOAT;
            tilingData_.invDstTypeMax = ZERO_FLOAT;
        }
    }

    void CalcAlignMN()
    {
        int64_t M = xShape_.GetDim(INDEX_ONE);
        int64_t N = xShape_.GetDim(INDEX_TWO);
        nAlign_ = CeilA2B(N, CEIL_SIZE) * CEIL_SIZE;
        mAlign_ = CeilA2B(M, CEIL_SIZE) * CEIL_SIZE;
    }

    ge::graphStatus ReadCommonInputsAndAttrs()
    {
        for (uint64_t i = 0; i < INPUT_TENSOR_NUM; i++) {
            auto temp = tilingContext_->GetInputDesc(i);
            OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, temp);
            if (dataType_ == ge::DT_UNDEFINED) {
                dataType_ = temp->GetDataType();
            } else if (dataType_ != temp->GetDataType()) {
                OP_LOGE(tilingContext_->GetNodeName(), "input dtype mismatch.");
                return ge::GRAPH_FAILED;
            }
        }
        auto xShape = tilingContext_->GetInputShape(INDEX_ZERO);
        auto p1Shape = tilingContext_->GetInputShape(INDEX_ONE);
        auto p2Shape = tilingContext_->GetInputShape(INDEX_TWO);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, xShape);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, p1Shape);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, p2Shape);
        xShape_ = xShape->GetOriginShape();
        p1Shape_ = p1Shape->GetOriginShape();
        p2Shape_ = p2Shape->GetOriginShape();
        hasP2_ = (p2Shape_.GetDim(INDEX_ZERO) > 0 && p2Shape_.GetDim(INDEX_ONE) > 0);

        const gert::RuntimeAttrs* attrs = tilingContext_->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);
        clipRatio_ = attrs->GetAttrPointer<float>(INDEX_ZERO);
        dstDtype_ = attrs->GetAttrPointer<int64_t>(INDEX_ONE);
        dstTypeMax_ = attrs->GetAttrPointer<float>(INDEX_TWO);
        groupListType_ = attrs->GetAttrPointer<int64_t>(INDEX_THREE);
        return ge::GRAPH_SUCCESS;
    }

    bool CheckCommonTensorNull()
    {
        auto xTensor = tilingContext_->GetInputTensor(INDEX_ZERO);
        auto p1Tensor = tilingContext_->GetInputTensor(INDEX_ONE);
        auto p2Tensor = tilingContext_->GetInputTensor(INDEX_TWO);
        if (xTensor == nullptr || p1Tensor == nullptr || p2Tensor == nullptr) {
            return false;
        }
        return true;
    }

    // 子类覆盖
    virtual ge::graphStatus InitializeInputsAndAttributes() = 0;
    virtual ge::graphStatus SetBasicTilingData() = 0;
    virtual void DetermineMmMode(ge::DataType outDtype) = 0;
    virtual ge::graphStatus CalculateWorkspace(int64_t aivNum, ge::DataType outDtype) = 0;
    virtual bool ValidateAll() = 0;
    virtual bool NeedHighApi() const { return false; }
    virtual bool NeedIterBatch() const { return false; }
    virtual ge::graphStatus CalculateIterBatch() { return ge::GRAPH_SUCCESS; }

    template <typename T1, typename T2>
    inline auto CeilA2B(T1 a, T2 b) const -> T1
    {
        if (b != 0) {
            return (a + b - 1) / b;
        } else {
            return a;
        }
    }

protected:
    ge::DataType dataType_ = ge::DT_UNDEFINED;
    gert::TilingContext* tilingContext_ = nullptr;
    gert::Shape xShape_;
    gert::Shape p1Shape_;
    gert::Shape p2Shape_;

    uint64_t mAlign_ = 0;
    uint64_t nAlign_ = 0;
    uint64_t iterBatch_ = 0;

    bool hasP2_ = true;

    const float* clipRatio_ = nullptr;
    const int64_t* dstDtype_ = nullptr;
    const float* dstTypeMax_ = nullptr;
    const int64_t* groupListType_ = nullptr;
    FlatQuantTilingData tilingData_;
    FlatQuantTilingKey tilingKey_;
};

} // namespace optiling

#endif // FLAT_QUANT_TILING_BASE_H
