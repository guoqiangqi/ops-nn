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
 * \file index_put_v2_simd_tiling.cpp
 * \brief
 */
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "index_put_v2_simd_tiling.h"
#include "../../op_kernel/arch35/index_put_v2_struct.h"

using namespace AscendC; 

namespace optiling {

constexpr size_t VALUE_IDX = 1;
constexpr size_t INDICES_IDX = 4;   // indices_list是第四个输入，从0开始
constexpr size_t DCACHE_SIZE = 32 * 1024; 
constexpr size_t MAX_DIM = 8;
constexpr size_t INDEXED_SIZES_IDX = 2;
static constexpr int64_t BASE_BLOCK_ALIGN = 512;
static constexpr int64_t SINGLE_CORE_THRESHOLD = 4 * 1024;  // 经验值，暂时设定为4k
static constexpr int64_t NUM_FOUR = 4;
static constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;

constexpr uint32_t IDX_TYPE_TILING_KEY_WEIGHT = 100;
constexpr uint32_t SIMD_OFFSET = 3000;
constexpr uint64_t DTYPE_UINT8 = 0;
constexpr uint64_t DTYPE_INT8 = 1;
constexpr uint64_t DTYPE_F16 = 2;
constexpr uint64_t DTYPE_BF16 = 3;
constexpr uint64_t DTYPE_INT32 = 4;
constexpr uint64_t DTYPE_F32 = 5;
constexpr uint64_t DTYPE_INT64 = 6;
constexpr uint64_t DTYPE_BOOL = 7;
static std::map<ge::DataType, uint64_t> typeMap =  {{ge::DT_INT64, DTYPE_INT64}, {ge::DT_INT32, DTYPE_INT32}, 
                                            {ge::DT_FLOAT, DTYPE_F32}, {ge::DT_FLOAT16, DTYPE_F16}, 
                                            {ge::DT_BF16, DTYPE_BF16}, {ge::DT_INT8, DTYPE_INT8},
                                            {ge::DT_BOOL, DTYPE_BOOL}, {ge::DT_UINT8, DTYPE_UINT8}};

bool IndexPutV2SimdTiling::IsCapable()
{
    // bool isContinuous = IsContinuous(indexedSizes_, indexedSizesNum_);   // 为false表明不为[1,1,1,1,0,0]这种场景
    // if (!isContinuous || nonIndexedLength_ < 256) {    // 为[1,1,1,1,0,0]且非索引轴长度小于256B
    //     return false;
    // }
    // if (!CheckInputDtype()) {   // inputDtype类型不在支持的数据类型中
    //     return false;
    // }
    return true;
}

bool IndexPutV2SimdTiling::IsContinuous(int64_t indexedSizes[MAX_DIM], int64_t indexedSizesNum)
{
    size_t firstZeroPos = 0;
    // 找到第一个0值对应的位置
    for (int64_t i = 0; i < indexedSizesNum; i++) {
        if (indexedSizes[i] == 0) {
            firstZeroPos = i;
            break;
        }
    }
    // 检查0值前的值是否都为1
    for (int64_t i = 0; i < firstZeroPos; i++) {
        if (indexedSizes[i] != 1) {
            return false;
        }
    }
    // 检查0值后的值是否都为0
    for (int64_t i = firstZeroPos; i < indexedSizesNum; i++) {
        if (indexedSizes_[i] != 0) {
            return false;
        }
    }
    return true;
}

// SetAtomicAdd有些数据类型不支持，acc为true时需要检查数据类型(map实现，从iscapable里面进)
bool IndexPutV2SimdTiling::CheckInputDtype()
{
    std::set<ge::DataType> supportType = {ge::DT_BOOL, ge::DT_INT8, ge::DT_UINT8, ge::DT_FLOAT16,  
                                          ge::DT_BF16, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT64};
    std::set<ge::DataType> atomicAddSupportType = {ge::DT_INT8, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32, ge::DT_FLOAT};
    auto const attrs = context_->GetAttrs();
    auto* accumulateMode = attrs->GetAttrPointer<bool>(0);
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    auto inputDtype = inputDesc->GetDataType();
    // accu为true，此时要检查数据类型
    if (*accumulateMode) {
        if (atomicAddSupportType.find(inputDtype) == atomicAddSupportType.end()) {  // 累加场景支持五种数据类型
            return false;
        }
    } else {
        if (supportType.find(inputDtype) == supportType.end()) {    // 替换场景支持八种数据类型
            return false;
        }
    }
    return true;
}

ge::graphStatus IndexPutV2SimdTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const IndexPutV2SimdCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
        totalCoreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        totalCoreNum_ = ascendcPlatform.GetCoreNumAiv();    // 总核数

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<uint64_t>(ubSizePlatform);
    }
    ubSize_ = ubSize_ - DCACHE_SIZE;    // 最终可用的ubsize
    OP_CHECK_IF(
        (totalCoreNum_ <= 0 || ubSize_ <= 0),
        OP_LOGE(
            context_, "coreNum and ubSize should not be samller than 0, but got coreNum [%ld] and ubSize [%ld]",
            totalCoreNum_, ubSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::GetShapeAttrsInfo()
{
    OP_LOGD("IndexPutV2", "IndexPutV2SimdTiling is running");

    // 获取输入x的shape及其对应维度
    auto const inputShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    auto const inShapeVal = inputShape->GetStorageShape();
    inputLength_ = inShapeVal.GetShapeSize();           // size
    const size_t inputRank = inShapeVal.GetDimNum();    // 维度数
    inputDimNum_ = inputRank;
    for (size_t i = 0; i < inputRank; ++i) {
        inputShapes_[i] = inShapeVal.GetDim(i);         // 各维度大小
    }
    OP_LOGD("IndexPutV2Simd", "input dim Num: %u", inputDimNum_);

    // 获取输入value的shape
    auto const valueSize = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, valueSize);
    auto const valueShapeVal = valueSize->GetStorageShape();
    valueLength_ = valueShapeVal.GetShapeSize();
    OP_LOGD("IndexPutV2Simd", "valueLength_: %lu", valueLength_);

    // 获取输入indexedSizes的shape，其设置为值依赖，可以获取具体值
    auto const indexedSizes = context_->GetInputShape(INDEXED_SIZES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indexedSizes);
    auto const indexedSizesShape = indexedSizes->GetShape();    // 这里获取的应该是viewshape
    indexedSizesNum_ = indexedSizesShape.GetDim(0);             // indexedSizes就一维，获取该维维度数
    OP_LOGI("IndexPutV2Simd", "input indexed_sizes size: %ld", indexedSizesNum_);

    // 获取索引、索引轴大小
    auto paramIndicesIdx = INDICES_IDX;
    int32_t indicesNum = 0;     // 有效的索引轴数量
    for (size_t i = 0; i < MAX_DIM; ++i) {
        auto curTensor = context_->GetDynamicInputTensor(paramIndicesIdx, i);
        if (curTensor == nullptr) {
            // the num of dims that are indexed
            indicesNum = i;
            break;
        }
    }
    if (context_->GetDynamicInputTensor(paramIndicesIdx, 0) != nullptr && indicesNum == 0) {
        indicesNum = MAX_DIM;
    }

    // 获取索引轴的shape及其索引长度
    auto curIndexShape = context_->GetDynamicInputShape(paramIndicesIdx, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, curIndexShape);
    auto const indexShapeVal = curIndexShape->GetStorageShape();
    uint64_t indexLength = indexShapeVal.GetShapeSize();

    // 获取indexedSize的值
    const gert::Tensor* mask_tensor = context_->GetInputTensor(INDEXED_SIZES_IDX);
    const int64_t* mask_arr = mask_tensor->GetData<int64_t>();
    for (int64_t i = 0; i < indexedSizesNum_; i++) {
        indexedSizes_[i] = mask_arr[i];
    }

    // 计算输入张量各维度步长：stride[k] = inputShape[k+1] * inputShape[k+2] * ... * inputShape[N-1]
    // 例如 shape=[3,4,5,6]，stride=[120, 30, 6, 1]
    indexedStrides_[indexedSizesNum_ - 1] = 1;
    for (int64_t i = static_cast<int64_t>(indexedSizesNum_) - 2; i >= 0; i--) {
        indexedStrides_[i] = inputShapes_[i + 1] * indexedStrides_[i + 1];
    }

    // the length of index tensor since they shoud be the same for every dim
    OP_LOGD("IndexSimd", "indices number: %d, index length: %lu", indicesNum, indexLength);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::SetTilingData()
{
    auto const attrs = context_->GetAttrs();
    auto* accumulateMode = attrs->GetAttrPointer<bool>(0);
    if (*accumulateMode) {
        accumulateMode_ = 1;
    } else {
        accumulateMode_ = 0;
    }

    int64_t inputShapes[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t indexedStrides[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < MAX_DIM; i++) {
        inputShapes[i] = inputShapes_[i];
        indexedStrides[i] = indexedStrides_[i];
    }
    tilingData_.set_inputLength(inputLength_);
    tilingData_.set_valueLength(valueLength_);
    tilingData_.set_inputDimNum(inputDimNum_);
    tilingData_.set_indexedSizesNum(indexedSizesNum_);
    tilingData_.set_indexedDimNum(indexedDimNum_);
    tilingData_.set_indexedDimNum(nonIndexedDimNum_);
    tilingData_.set_accumulateMode(static_cast<int64_t>(accumulateMode_));
    tilingData_.set_indexedLength(indexedLength_);
    tilingData_.set_nonIndexedLength(nonIndexedLength_);
    tilingData_.set_normalCoreRowsNum(normalCoreRowsNum_);
    tilingData_.set_normalCoreColsNum(normalCoreColsNum_);
    tilingData_.set_tailCoreRowsNum(tailCoreRowsNum_);
    tilingData_.set_tailCoreColsNum(tailCoreColsNum_);
    tilingData_.set_blockNumInRow(blockNumInRow_);
    tilingData_.set_blockNumInCol(blockNumInCol_);
    tilingData_.set_rowsFactor(rowsFactor_);
    tilingData_.set_colsFactor(colsFactor_);
    tilingData_.set_coreNum(needCoreNum_);
    tilingData_.set_inputShapes(inputShapes);
    tilingData_.set_indexedStrides(indexedStrides);
    传递 inputShape 和 indexedStrides 数组供 Kernel 做负索引转正、越界判断和索引合一
    return ge::GRAPH_SUCCESS;
}

void IndexPutV2SimdTiling::GenIndexSimdTilingKey() {
    uint64_t simdKey = 0;
    auto firstInput = context_->GetInputDesc(0);
    auto paramsDtype = firstInput->GetDataType();
    if (typeMap.find(paramsDtype) != typeMap.end()) {
        simdKey = typeMap[paramsDtype];
    } else {
        OP_LOGE("IndexPutV2Simd", "input x dtype error!");
    }
    
    auto paramIndicesIdx = INDICES_IDX;
    auto idxInput = context_->GetInputDesc(paramIndicesIdx);
    auto idxDtype = idxInput->GetDataType();
    if (idxDtype == ge::DT_INT64) {
        simdKey += IDX_TYPE_TILING_KEY_WEIGHT; // +100
    }
    tilingKey_ = simdKey + SIMD_OFFSET;
    OP_LOGI("IndexPutV2Simd", "tiling key: %lu", tilingKey_);
}

uint64_t IndexPutV2SimdTiling::GetTilingKey() const {
    return tilingKey_;
}

// 按核数将行列分别分为多少块
std::set<int64_t> IndexPutV2SimdTiling::ListFactors(int64_t usedCoreNum)
{
    std::set<int64_t> result;
    int64_t upbound = std::ceil(std::sqrt(usedCoreNum) + 1);

    for (int64_t blockNumInRow = 1; blockNumInRow < upbound; blockNumInRow++) {
        int64_t blockNumInCol = static_cast<int64_t>(usedCoreNum) / blockNumInRow;
        result.insert(blockNumInRow);
        result.insert(blockNumInCol);
    }
    return result;
}

void IndexPutV2SimdTiling::AutoTilingRowCol(int64_t& blockNumInRow, int64_t& blockNumInCol, int64_t usedCoreNum, int64_t rowTotalNum, int64_t colTotalNum)
{
    int64_t tmpEleNum = BASE_BLOCK_ALIGN / valueTypeSize; // BASE_BLOCK_ALIGN设置为512，减少切N轴的概率
    int64_t colBlockTotalNum = (colTotalNum + tmpEleNum - 1) / tmpEleNum;   // 向上取整
    int64_t maxCoreNum = std::max(int64_t(1), rowTotalNum * colBlockTotalNum * tmpEleNum / (SINGLE_CORE_THRESHOLD));
    usedCoreNum = std::min(usedCoreNum, maxCoreNum);

    std::set<int64_t> cutSet = ListFactors(usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    // 找到最合适的blockNumInRow和blockNumInCol
    for (auto rowBlockNum : cutSet) {
        if (rowBlockNum > rowTotalNum) {
            continue;
        }

        int64_t colBlockNum = usedCoreNum / rowBlockNum;
        colBlockNum = colBlockNum < 1 ? 1 : colBlockNum;
        if (colBlockNum > colBlockTotalNum) {
            continue;
        }

        // 行按照blockNumInRow分块
        int64_t normalCoreRowsNum_ = Ops::Base::CeilDiv(rowTotalNum, rowBlockNum);
        int64_t tailCoreRowsNum_ = rowTotalNum - (rowBlockNum - 1) * normalCoreRowsNum_;

        // 列按照n分块
        int64_t normalCoreColsNum_ = Ops::Base::CeilDiv(colBlockTotalNum, colBlockNum);
        int64_t tailCoreColsNum_ = colBlockTotalNum - (colBlockNum - 1) * normalCoreColsNum_;

        // 同时要求符合要求的m、n，尾块和正常块的大小尽可能接近
        int64_t blockNormal = normalCoreRowsNum_ * normalCoreColsNum_;
        int64_t blockTail = tailCoreRowsNum_ * tailCoreColsNum_;
        int64_t delta = blockNormal - blockTail;
        allTiling.push_back({rowBlockNum, colBlockNum, rowBlockNum * colBlockNum, delta});
    }

    // 按照 1、少切n；2、delta尽可能小的方式排序
    std::sort(allTiling.begin(), allTiling.end(), [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        constexpr int NIndex = 1;
        constexpr int DeltaIndex = 3;
        return std::make_pair(a[NIndex], a[DeltaIndex]) < std::make_pair(b[NIndex], b[DeltaIndex]);
    });

    // 这步暂且不知道什么作用
    while (allTiling.size() > 1 && rowTotalNum / allTiling[0][0] < std::min(NUM_FOUR, rowTotalNum)) {
        allTiling.erase(allTiling.begin());
    }

    // 取切分的m、n
    blockNumInRow = allTiling[0][0];
    blockNumInCol = allTiling[0][1];
}

// 核间切UB
void IndexPutV2SimdTiling::DoUBTiling()
{
    int64_t availableUbsize =  ubSize_;
    int64_t minRows = 8;    // 经验值，后面再定，因为需要确保索引的效率，
    int64_t doubleB = 2;
    int32_t rankDim = 0;    // indices的维度数(包含几个tensor)
    int64_t oneRowBuffer = 0;
    uint64_t ubBlockSize = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context_)); // 32字节对齐
    // valueTypeSize / indicesTypeSize 已在 DoOpTiling 中提前赋值

    for (int64_t i = 0; i < indexedSizesNum_; i++) {
        if (indexedSizes_[i] == 1) {
            rankDim++;
        }
    }

    minRows = std::min(minRows, normalCoreRowsNum_);
    tmp_buf = minRows * Ops::Base::CeilAlign(normalCoreColsNum_ * valueTypeSize, ubBlockSize) * doubleB
              + Ops::Base::CeilAlign(minRows * indicesTypeSize, ubBlockSize) * (rankDim * doubleB + 1);     // 处理minRows行value需要用到的UB空间

    // ub一次能够放下minRows行value以及对应的indices，就不需要切分列
    if (tmp_buf < availableUbsize) {
        colsFactor_ = normalCoreColsNum_;
        // 一行需要的buffer大小(value + indices)，这里加1是为了索引转换完成后存在Linear_index上
        oneRowBuffer = Ops::Base::CeilAlign(normalCoreColsNum_ * valueTypeSize, ubBlockSize) * doubleB
                     + Ops::Base::CeilAlign(indicesTypeSize, ubBlockSize) * (rankDim * doubleB + 1);
        rowsFactor_ = availableUbsize / oneRowBuffer;       // 一次能够处理rowsFactor_行
        rowsFactor_ = std::min(rowsFactor_, normalCoreRowsNum_);
    // 否则对列进行切分，按照128B向下对齐
    } else {
        rowsFactor_ = minRows;
        colsFactor_ = (availableUbsize - Ops::Base::CeilAlign(rowsFactor_ * indicesTypeSize, ubBlockSize) * (rankDim * doubleB + 1)) / rowsFactor_ / doubleB / valueTypeSize;
        colsFactor_ = Ops::Base::FloorAlign(colsFactor_, 128 / static_cast<int64_t>(valueTypeSize));
        colsFactor_ = std::min(colsFactor_, normalCoreColsNum_);
    }
}

// 对value进行切分
ge::graphStatus IndexPutV2SimdTiling::DoOpTiling()
{
    // 提前获取数据类型大小，AutoTilingRowCol 中需要 valueTypeSize 做除法
    valueType = context_->GetInputDesc(VALUE_IDX)->GetDataType();
    indicesType = context_->GetInputDesc(INDICES_IDX)->GetDataType();
    valueTypeSize = ge::GetSizeByDataType(valueType);
    indicesTypeSize = ge::GetSizeByDataType(indicesType);

    // value的n为非索引轴合轴的维度乘积
    for (int i = 0; i < indexedSizesNum_; i++) {
        if (indexedSizes_[i] == 0) {
            nonIndexDims_[nonIndexedDimNum_] = inputShapes_[i];
            nonIndexedDimNum_++;    // 非索引轴个数
            nonIndexedLength_ *= inputShapes_[i]; 
        }
    }
    indexedDimNum_ = indexedSizesNum_ - nonIndexedDimNum_;  // 索引轴个数
    // value的m为indices一个tensor的维度乘积（每个tensor维度乘积均相同）
    auto curIndexShape = context_->GetDynamicInputShape(INDICES_IDX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, curIndexShape);
    auto const indexSizeVal = curIndexShape->GetStorageShape();
    indexedLength_ = indexSizeVal.GetShapeSize();

    // 切分分核
    AutoTilingRowCol(blockNumInRow_, blockNumInCol_, totalCoreNum_, indexedLength_, nonIndexedLength_);

    // 正常核和尾核大小(这里n要是512对齐的话，切分应该也是会出现尾核的吧)
    normalCoreRowsNum_ = Ops::Base::CeilDiv(indexedLength_, blockNumInRow_);
    blockNumInRow_ = Ops::Base::CeilDiv(indexedLength_, normalCoreRowsNum_);
    tailCoreRowsNum_ = indexedLength_ - normalCoreRowsNum_ * (blockNumInRow_ - 1);

    normalCoreColsNum_ = Ops::Base::CeilDiv(nonIndexedLength_, blockNumInCol_);
    blockNumInCol_ = Ops::Base::CeilDiv(nonIndexedLength_, normalCoreColsNum_);
    tailCoreColsNum_ = nonIndexedLength_ - normalCoreColsNum_ * (blockNumInCol_ - 1);

    needCoreNum_ = blockNumInRow_ * blockNumInCol_;

    DoUBTiling();
    GenIndexSimdTilingKey();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::GetWorkspaceSize()
{
    size_t* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = ASCENDC_TOOLS_WORKSPACE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexPutV2SimdTiling::PostTiling()
{
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetBlockDim(needCoreNum_);
    context_->SetLocalMemorySize(DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(IndexPutV2, IndexPutV2SimdTiling, 0);

} // namespace optiling