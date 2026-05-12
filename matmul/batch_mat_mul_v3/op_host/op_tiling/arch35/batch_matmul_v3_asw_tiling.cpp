/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_asw_tiling.cc
 * \brief
 */

#include "batch_matmul_v3_asw_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/math_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
using StrideIndexPairs = std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswTiling, DAV_3510, BASE);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswTiling, DAV_RESV, BASE); //supportMmadS8S4平台

// bool BatchMatMulV3AswTiling::IsContiguousStride(StrideIndexPairs& strideIndexPairs) const
// {
//     int64_t expectStride = 1;
//     for (auto it = strideIndexPairs.rbegin(); it != strideIndexPairs.rend(); it++) {
//         if (it->first != expectStride) {
//             return false;
//         }
//         expectStride *= it->second.second;
//     }
//     return true;
// }

ge::graphStatus BatchMatMulV3AswTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    // runInfo_.dbL0C = runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    runInfo_.mixInfo.ubDB = runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 <= compileInfo_.ubSize ? DB_SIZE : 1UL;
    // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
    uint64_t abL1TensorSize = runInfo_.baseK * runInfo_.stepKa * (runInfo_.baseM + runInfo_.baseN) * args_.aDtypeSize;
    if (args_.hasBias) {
        abL1TensorSize +=  runInfo_.baseN * sizeof(args_.biasType);
    }
    if (abL1TensorSize * NUM_FOUR <= compileInfo_.l1Size) {
        runInfo_.l1BufferNum = NUM_FOUR;
    } else {
        runInfo_.l1BufferNum = NUM_TWO;
    }

    // // 特殊处理3D非连续场景
    // if (context_->InputIsView(0) && IsTransposeNonContiguous(0) && context_->InputIsView(1) &&
    //     IsTransposeNonContiguous(1)) {
    //     runInfo_.innerBatch = batchInfo_->batchC;
    // }
    runInfo_.innerBatch = 1;
    // 确认是否切换tensor api
    // CheckTensorApiSupport();
    apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
    return ge::GRAPH_SUCCESS;
}

// void BatchMatMulV3AswTiling::CheckTensorApiSupport()
// {
//     auto selfShape = context_->GetInputShape(0)->GetOriginShape();
//     auto mat2Shape = context_->GetInputShape(1)->GetOriginShape();
//     auto selfStorageShape = context_->GetInputShape(0)->GetStorageShape();
//     size_t selfDimNum = selfShape.GetDimNum();
//     size_t mat2DimNum = mat2Shape.GetDimNum();
//     // Slice非连续校验，根据storageshape 1d和左矩阵3d 右矩阵维度2d判断
//     bool isSlice =
//         context_->InputIsView(0) && (selfStorageShape.GetDimNum() == 1) && (selfDimNum == 3) && mat2DimNum == 2;

//     // FP32切K判断
//     bool isFp32 = (args_.aType == ge::DT_FLOAT && args_.bType == ge::DT_FLOAT);
//     bool isNdFormat = (args_.aFormat == ge::FORMAT_ND && args_.bFormat == ge::FORMAT_ND);
//     uint64_t fp32SplitKThreshold =
//         args_.kValue > FP32_K_SWITCH_THRESHOLD ? FP32_SPLIT_K_THRESHOLD2 : FP32_SPLIT_K_THRESHOLD1;
//     bool isSplitK = false;
//     // 连续且非全载场景才支持切K
//     if (!isSlice && isFp32 && !args_.isHf32 && isNdFormat && args_.kValue > fp32SplitKThreshold &&
//         fullLoad_ == MatMulV3FullLoad::NONE_FULL_LOAD) {
//         isSplitK = true;
//     }
//     // 非切K且连续场景下才允许切换tensor api实现
//     apiLevel_ = (!isSlice && !isSplitK) ? MatMulV3ApiLevel::TENSOR_LEVEL : MatMulV3ApiLevel::BASIC_LEVEL;
// }

// bool BatchMatMulV3AswTiling::IsTransposeNonContiguous(uint64_t idx) const
// {
//     // 获得stride 然后根据stride判断
//     auto viewShape = context_->GetInputShape(idx)->GetOriginShape();
//     auto viewStride = context_->GetInputStride(idx);
//     int64_t dimNum = viewStride->GetDimNum();
//     StrideIndexPairs strideIndexPairs;
//     strideIndexPairs.reserve(dimNum);
//     auto lastStride = INT64_MAX;
//     bool isTranspose = false;
//     for (int64_t i = 0; i < dimNum; i++) {
//         int64_t curStride = viewStride->GetStride(i);
//         if (curStride == 0 || viewShape[i] == 1) {
//             return false;
//         }
//         if (lastStride < curStride) {
//             isTranspose = true;
//         }
//         lastStride = curStride;
//         strideIndexPairs.emplace_back(std::make_pair(curStride, std::make_pair(i, viewShape[i])));
//     }
//     if (!isTranspose) {
//         return false;
//     }
//     // strides顺序排序
//     std::sort(strideIndexPairs.rbegin(), strideIndexPairs.rend());
//     if (!IsContiguousStride(strideIndexPairs)) {
//         return false;
//     }
//     std::vector<int> indexs;
//     for (auto it = strideIndexPairs.begin(); it != strideIndexPairs.end(); it++) {
//         indexs.push_back(it->second.first);
//     }
//     // 3D场景只有下标符合{1 0 2} * {2 0 1}才是满足支持transpose场景，右矩阵转置为{1 0 2}
//     std::set<std::vector<int>> transposeIndexs = {{1, 0, 2}};
//     auto isNoNeedSwap = find(transposeIndexs.begin(), transposeIndexs.end(), indexs);
//     return isNoNeedSwap != transposeIndexs.end();
// }


uint64_t BatchMatMulV3AswTiling::GetTilingKey() const
{
    if (tilingKeyObj != nullptr) {
        tilingKeyObj->SetTrans(args_.isATrans, args_.isBTrans);
        tilingKeyObj->SetModel(MatMulV3Model::BASIC);
        return tilingKeyObj->GetTilingKey();
    }
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

uint64_t BatchMatMulV3AswTiling::GetNumBlocks() const
{
    return compileInfo_.aicNum;
}

ge::graphStatus BatchMatMulV3AswTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<BatchMatMulV3TilingData>(tiling);
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling