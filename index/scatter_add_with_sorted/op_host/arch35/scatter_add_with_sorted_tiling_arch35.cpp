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
 * \file scatter_add_with_sorted_tiling_arch35.cpp
 * \brief
 */

#include "scatter_add_with_sorted_tiling_arch35.h"
#include <algorithm> 
#include <cmath>      

using namespace AscendC;
namespace optiling
{
const static uint64_t SIMD_Scatter_Add_With_Sorted_KEY = 20001;

constexpr int64_t VAR_IDX = 0;
constexpr int64_t SORTED_INDEX_IDX = 2;
constexpr int64_t UPDATES_IDX = 1;
constexpr int64_t POS_IDX = 3;
constexpr uint64_t BUFFER_NUM = 2;

static constexpr int64_t BASE_BLOCK_ALIGN = 512;
static constexpr int64_t SINGLE_CORE_THRESHOLD = 4 * 1024;
static constexpr int64_t COL_TILING_THRES = 8 * 1024;
static constexpr int64_t BLOCK_TILING_THRES = 512;
static constexpr int64_t INNER_ADD_NUM = 128;
static constexpr uint64_t NUM_FOUR = 4;

static const std::set<ge::DataType> ScatterAddWithSortedDeterminsiticType = { ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
static const std::set<ge::DataType> INDICES_DTYPE_SET = {ge::DT_INT32};
static const std::set<ge::DataType> VAR_DTYPE_SET = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BF16};

static std::string ToString(std::set<ge::DataType> supportDtypes)
{
    std::stringstream ss;
    for (const auto& element : supportDtypes) {
        ss << element << " ";
    }

    return ss.str();
}

template <typename T>
static std::string ToString(const T* value, size_t size) {
  std::string r = "[";
  for (size_t i = 0; i < size; i++) {
    r = r + std::to_string(value[i]) + ", ";
  }
  r = r + "]";
  return r;
}

ge::graphStatus ScatterAddWithSortedTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(opName, "fail to get platform info"),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((aivNum <= 0), OP_LOGE(opName, "fail to get coreNum."),
                    return ge::GRAPH_FAILED);
    totalCoreNum_ = aivNum;
    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    ubSize_ = ubSizePlatForm;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterAddWithSortedTiling::GetShapeAttrsInfo()
{
    auto var = context_->GetInputShape(VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, var);
    auto varShape = var->GetStorageShape();
    varSize_ = varShape.GetShapeSize();//总元素数
    varShape_[0] = varShape.GetDim(0);//第一维
    if (varSize_ != 0) {
        varShape_[1] = varSize_ / varShape_[0];//剩下维度的乘
    }

    auto indices = context_->GetInputShape(SORTED_INDEX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indices);
    auto indiceShape = indices->GetStorageShape();
    indicesNum_ = indiceShape.GetShapeSize();

    auto updates = context_->GetInputShape(UPDATES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updates);
    auto updateShape = updates->GetStorageShape();
    updatesSize_ = updateShape.GetShapeSize();
    uint64_t updateDims = updateShape.GetDimNum();

    if (updateDims == 0) {
        isUpdateScalar_ = 1;
    } else {
        OP_CHECK_IF(CheckUpdatesShape(varShape, indiceShape, updateShape) != ge::GRAPH_SUCCESS,
                        OP_LOGE(opName, "update shape check failed."), return ge::GRAPH_FAILED);
    }

    auto pos = context_->GetInputShape(POS_IDX);
    if (pos != nullptr) {
        auto posShape = pos->GetStorageShape();
        OP_CHECK_IF(posShape.GetShapeSize() != indicesNum_,
                        OP_LOGE(opName, "pos shape must be equal to indices shape."), return ge::GRAPH_FAILED);
        hasPos = true; 
    }


    OP_CHECK_IF(CheckInputDtype() != ge::GRAPH_SUCCESS,
                    OP_LOGE(opName, "input dtype check failed."), return ge::GRAPH_FAILED);


    if (context_->GetDeterministic() && !isUpdateScalar_ &&
    ScatterAddWithSortedDeterminsiticType.find(varDtype_) != ScatterAddWithSortedDeterminsiticType.end()) {
    isDeterminTemplate_ = 1;
    } 
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus ScatterAddWithSortedTiling::CheckInputDtype()
{
    auto indicesPtr = context_->GetInputDesc(SORTED_INDEX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesPtr);
    indicesDtype_ = indicesPtr->GetDataType();
    OP_CHECK_IF(
        (INDICES_DTYPE_SET.find(indicesDtype_) == INDICES_DTYPE_SET.end()),
        OP_LOGE(opName, "indices data dtype only support %s, currently, please check.",
                                        ToString(INDICES_DTYPE_SET).c_str()),
        return ge::GRAPH_FAILED);
    indicesDtypeSize_ = ge::GetSizeByDataType(indicesDtype_);//每个元素的字节数
    OP_CHECK_IF(indicesDtypeSize_ <= 0, OP_LOGE(opName, "get indicesDtype size fail."),
                    return ge::GRAPH_FAILED);
    auto dataPtr = context_->GetInputDesc(VAR_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataPtr);
    varDtype_ = dataPtr->GetDataType();
    OP_CHECK_IF((VAR_DTYPE_SET.find(varDtype_) == VAR_DTYPE_SET.end()),
                    OP_LOGE(opName, "var data dtype only support %s, please check.",
                                                    ToString(VAR_DTYPE_SET).c_str()),
                    return ge::GRAPH_FAILED);
    varTypeSize_ = ge::GetSizeByDataType(varDtype_);
    OP_CHECK_IF(varTypeSize_ <= 0, OP_LOGE(opName, "get dataType size fail."),
                    return ge::GRAPH_FAILED);
    auto updatePtr = context_->GetInputDesc(UPDATES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, updatePtr);
    auto updatesType = updatePtr->GetDataType();
    OP_CHECK_IF(
        (VAR_DTYPE_SET.find(updatesType) == VAR_DTYPE_SET.end()),
        OP_LOGE(opName, "updates data dtype only support %s currently, please check.",
                                        ToString(VAR_DTYPE_SET).c_str()),
        return ge::GRAPH_FAILED);
    updatesDtypeSize_ = ge::GetSizeByDataType(updatesType);
    OP_CHECK_IF(
        (updatesType != varDtype_),
        OP_LOGE(opName, "expected updates dtype to be equal to var dtype, please check."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterAddWithSortedTiling::CheckUpdatesShape(const gert::Shape& varShape, const gert::Shape& indicesShape,
                                                    const gert::Shape& updatesShape)
{
    uint64_t varDimNum = static_cast<uint64_t>(varShape.GetDimNum());
    uint64_t indicesDimNum = static_cast<uint64_t>(indicesShape.GetDimNum());
    uint64_t updatesDimNum = static_cast<uint64_t>(updatesShape.GetDimNum());
    OP_CHECK_IF(
        (updatesDimNum != indicesDimNum + varDimNum - 1),
        OP_LOGE(
            opName, "updatesDimNum must have the same number of indicesDimNum add varDimNum - 1, please check."),
        return ge::GRAPH_FAILED);
    for (uint64_t i = 0; i < indicesDimNum; i++) {
        OP_CHECK_IF(
            (static_cast<uint32_t>(updatesShape.GetDim(i)) != static_cast<uint32_t>(indicesShape.GetDim(i))),
            OP_LOGE(
                opName, "updatesShape should be equal to the shape of 'indices' concats the shape of 'var' except for the first dimension."),
            return ge::GRAPH_FAILED);
    }

    for (uint64_t i = 1; i < varDimNum; i++) {
        OP_CHECK_IF((static_cast<uint32_t>(updatesShape.GetDim(i + indicesDimNum - 1)) !=
                        static_cast<uint32_t>(varShape.GetDim(i))),
                        OP_LOGE(
                            opName, "updatesShape should be equal to the shape of 'indices' concats the shape of 'var' except for the first dimension."),
                        return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}


std::set<uint64_t> ScatterAddWithSortedTiling::FindUniqueCut(uint64_t usedCoreNum)
{
    std::set<uint64_t> result;
    uint64_t upbound = std::ceil(std::sqrt(usedCoreNum) + 1);

    for (uint64_t m = 1; m < upbound; m++) {
        uint64_t y = usedCoreNum / m;
        result.insert(m);
        result.insert(y);
    }
    return result;
}


//rowTileNum,  输出：行分块数  colTileNum,  输出：列分块数   rowTotalNum,  输入：总行数（outer维度） colTotalNum) 输入：总列数（inner维度）这里在进行分核
void ScatterAddWithSortedTiling::AutoTilingRowCol(int64_t& rowTileNum, int64_t& colTileNum, int64_t usedCoreNum, int64_t rowTotalNum, int64_t colTotalNum)
{
    int64_t tmpEleNum = BASE_BLOCK_ALIGN / updatesDtypeSize_; //tmpEleNum：每个对齐块包含的元素数量
    int64_t colBlockTotalNum = (colTotalNum + tmpEleNum - 1) / tmpEleNum;//列方向包含多少对齐块
    usedCoreNum = std::min(usedCoreNum, std::max(int64_t(1), rowTotalNum * colBlockTotalNum * tmpEleNum / (SINGLE_CORE_THRESHOLD)));//实际使用核心数 = min(初始核心数, 上限)  可用的核心数上限 = max(1, 总数据量 / 单核处理阈值)

    std::set<int64_t> cutSet = FindUniqueCut(usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    for (int64_t m : cutSet) {
        if (m > rowTotalNum) {
            continue;
        }

        int64_t n = usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > colBlockTotalNum) {
            continue;
        }

        int64_t rowNormalBlock = Ops::Base::CeilDiv(rowTotalNum, m);//分核 每个正常核处理的块的行数
        int64_t mReal = Ops::Base::CeilDiv(rowTotalNum, rowNormalBlock); //实际需要的行分块数
        int64_t rowTailBlock = rowTotalNum - (mReal - 1) * rowNormalBlock;//尾部核处理的行数

        int64_t colNormalBlock = Ops::Base::CeilDiv(colBlockTotalNum, n);
        int64_t nReal = Ops::Base::CeilDiv(colBlockTotalNum, colNormalBlock);
        int64_t colTailBlock = colBlockTotalNum - (nReal - 1) * colNormalBlock;

        int64_t blockNormal = rowNormalBlock * colNormalBlock;
        int64_t blockTail = rowTailBlock * colTailBlock;
        int64_t delta = blockNormal - blockTail;//负载差异
        allTiling.push_back({m, n, m * n, delta});
    }

    std::sort(allTiling.begin(), allTiling.end(), [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        constexpr int MIndex = 0;
        constexpr int DeltaIndex = 3;
        return std::make_pair(a[DeltaIndex], a[MIndex]) < std::make_pair(b[DeltaIndex], b[MIndex]);
    });   //第一优先级：delta（负载差异）升序    第二优先级：m（行分块数）升序

    // for (const auto& tile : allTiling) {
    //     std::cout << "m: " << tile[0]
    //                 << ", n: " << tile[1]
    //                 << ", m*n: " << tile[2]
    //                 << ", delta: " << tile[3] << std::endl;
    // }

    while (allTiling.size() > 1 && indicesNum_ / allTiling[0][0] < std::min(NUM_FOUR, indicesNum_)) { //避免过度并行化导致每个核工作量太少
        allTiling.erase(allTiling.begin());
    }

    rowTileNum = static_cast<uint16_t>(allTiling[0][0]);//行方向所分的核数
    colTileNum = static_cast<uint16_t>(allTiling[0][1]);//列方向所分的核数
}


void ScatterAddWithSortedTiling::DoBlockTiling()
{
    //若ub放下一行输入输出之后，留给索引的空间大于等于8k，则将剩余空间分给索引，否则对单行进行切分
    int64_t ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    availableUbsize =  ubSize_;
    availableUbsize = Ops::Base::FloorAlign(availableUbsize/BUFFER_NUM, ubBlock);
    int64_t resUb = static_cast<int64_t>(availableUbsize) - 2 * static_cast<int64_t>(Ops::Base::CeilAlign(varShape_[1] * updatesDtypeSize_, ubBlock));
    if (resUb < 0) {
        resUb = 0;
    }
    

    // 如果resUb大于8k，分核及切UB均不切分列，即不对单行进行切分
    if (resUb >= COL_TILING_THRES) {
        coreNumInCol_ = 1; //列方向分核
        normalCoreColNum_ = varShape_[1];// 每个核处理整个尾轴维度 列方向不分块,每个核处理一整行（所有列）
        tailCoreColNum_ = varShape_[1];//列方向的核  尾核处理的列数
        coreNumInRow_ = std::min(totalCoreNum_, indicesNum_);//行核的个数
        normalCoreRowNum_ = Ops::Base::CeilDiv(static_cast<int64_t>(indicesNum_), coreNumInRow_);
        coreNumInRow_ = Ops::Base::CeilDiv(static_cast<int64_t>(indicesNum_), normalCoreRowNum_);
        tailCoreRowNum_ = indicesNum_ - (coreNumInRow_ - 1) * normalCoreRowNum_;
    } else {
        // 如果resUb小于8k，对单行进行切分，动态分核，使各核负载均衡且分的列数尽可能小
        int64_t rowTileNum = 0;
        int64_t colTileNum = 0;
        AutoTilingRowCol(rowTileNum, colTileNum, totalCoreNum_, indicesNum_, varShape_[1]);

        normalCoreRowNum_ = Ops::Base::CeilDiv(static_cast<int64_t>(indicesNum_), rowTileNum);
        coreNumInRow_ = Ops::Base::CeilDiv(static_cast<int64_t>(indicesNum_), normalCoreRowNum_);
        tailCoreRowNum_ = indicesNum_ - (coreNumInRow_ - 1) * normalCoreRowNum_;

        normalCoreColNum_ = Ops::Base::CeilDiv(static_cast<int64_t>(varShape_[1]), colTileNum);
        coreNumInCol_ = Ops::Base::CeilDiv(static_cast<int64_t>(varShape_[1]), normalCoreColNum_);
        tailCoreColNum_ = varShape_[1] - (coreNumInCol_ - 1) * normalCoreColNum_;
    }
    needCoreNum_ = coreNumInCol_ * coreNumInRow_;
}

//（UB）内存分配
void ScatterAddWithSortedTiling::DoUBTiling()
{
    int64_t ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    availableUbsize =  ubSize_;
    availableUbsize = Ops::Base::FloorAlign(availableUbsize/BUFFER_NUM, ubBlock);
    int64_t resUb = static_cast<int64_t>(availableUbsize) - 2 * static_cast<int64_t>(Ops::Base::CeilAlign(varShape_[1] * updatesDtypeSize_, ubBlock));
    if (resUb < 0) {
        resUb = 0;
    }

    // 如果resUb大于8k，分核及切UB均不切分列，即不对单行进行切分
    if (resUb >= COL_TILING_THRES) {
        int64_t colSizeAlign = Ops::Base::CeilAlign(normalCoreColNum_ * updatesDtypeSize_, ubBlock);//计算对齐后的尾轴大小
        int64_t tmpRowNum = Ops::Base::FloorAlign(resUb / 2, ubBlock) / indicesDtypeSize_;//UB中理论可存放indices或者pos的个数  不能搬多了，所以是向下对齐
        int64_t rowNumInUb = std::min(tmpRowNum, normalCoreRowNum_);//实际UB中存放的indices数,不超过每个核处理的总行数normalCoreOutterNum_，对应每个核的
        rowNumInUb = std::max(1, rowNumInUb);

        updatesBufferSize_ = colSizeAlign;//输入updates缓冲区大小
        outBufferSize_ = colSizeAlign;//储存中间结果的out临时缓冲区
        indicesBufferSize_ = Ops::Base::FloorAlign(rowNumInUb * indicesDtypeSize_, ubBlock);//放索引
        posBufferSize_ = Ops::Base::FloorAlign(rowNumInUb * indicesDtypeSize_, ubBlock);//放pos
       

        normalCoreRowUbLoop_ = Ops::Base::CeilDiv(normalCoreRowNum_, rowNumInUb);//正常核行方向的循环次数
        normalCoreNormalLoopRows_ = Ops::Base::CeilDiv(normalCoreRowNum_, normalCoreRowUbLoop_);//正常循环中每次UB处理的行数
        normalCoreTailLoopRows_ = normalCoreRowNum_ - (normalCoreRowUbLoop_ - 1) * normalCoreNormalLoopRows_;//最后一次循环处理的行数（尾部）
        tailCoreRowUbLoop_ = Ops::Base::CeilDiv(tailCoreRowNum_, rowNumInUb);//尾部核的行循环次数
        tailCoreNormalLoopRows_ = Ops::Base::CeilDiv(tailCoreRowNum_, tailCoreRowUbLoop_);//尾部核正常循环中每次处理的行数
        tailCoreTailLoopRows_ = tailCoreRowNum_ - (tailCoreRowUbLoop_ - 1) * tailCoreNormalLoopRows_;//尾部核最后一次循环处理的行数

        normalCoreColUbLoop_ = 1;//不切分列时的列循环参数设置 
        normalCoreNormalLoopCols_ = normalCoreColNum_;//normalCoreInnerNum_每个核处理的列数
        normalCoreTailLoopCols_ = normalCoreColNum_;

        tailCoreColUbLoop_ = 1;
        tailCoreNormalLoopCols_ = tailCoreColNum_;
        tailCoreTailLoopCols_ = tailCoreColNum_;
    } else {
         // 如果resUb小于8k，对单行进行切分
        isSplitCol_ = true;//设置标志，表示需要在列方向分块  向上对齐是为了保证block对齐  向下对齐是为了保证block的块数不会超过
         int64_t tmpRowNum = COL_TILING_THRES / 2 / indicesDtypeSize_;//tmpRowNum：UB中可存放的行数

        int64_t rowNumInUb = std::min(tmpRowNum, normalCoreRowNum_); 
        int64_t colSizeInUb = Ops::Base::FloorAlign((availableUbsize - COL_TILING_THRES)/2, ubBlock);

        updatesBufferSize_ = colSizeInUb;
        outBufferSize_ = colSizeInUb;
        indicesBufferSize_ = Ops::Base::CeilAlign(rowNumInUb * indicesDtypeSize_, ubBlock);//放索引
        posBufferSize_ = Ops::Base::CeilAlign(rowNumInUb * indicesDtypeSize_, ubBlock);//放pos

        normalCoreRowUbLoop_ = Ops::Base::CeilDiv(normalCoreRowNum_, rowNumInUb);
        normalCoreNormalLoopRows_ = Ops::Base::CeilDiv(normalCoreRowNum_, normalCoreRowUbLoop_);
        normalCoreTailLoopRows_ = normalCoreRowNum_ - (normalCoreRowUbLoop_ - 1) * normalCoreNormalLoopRows_;
        tailCoreRowUbLoop_ = Ops::Base::CeilDiv(tailCoreRowNum_, rowNumInUb);
        tailCoreNormalLoopRows_ = Ops::Base::CeilDiv(tailCoreRowNum_, tailCoreRowUbLoop_);
        tailCoreTailLoopRows_ = tailCoreRowNum_ - (tailCoreRowUbLoop_ - 1) * tailCoreNormalLoopRows_;


        int64_t colNumInUb = colSizeInUb / updatesDtypeSize_;
        colNumInUb = std::max(1, colNumInUb);
        normalCoreColUbLoop_ = Ops::Base::CeilDiv(normalCoreColNum_, colNumInUb);
        normalCoreNormalLoopCols_ = Ops::Base::CeilDiv(normalCoreColNum_, normalCoreColUbLoop_);
        normalCoreTailLoopCols_ = normalCoreColNum_ - (normalCoreColUbLoop_ - 1) * normalCoreNormalLoopCols_;

        tailCoreColUbLoop_ = Ops::Base::CeilDiv(tailCoreColNum_, colNumInUb);
        tailCoreNormalLoopCols_ = Ops::Base::CeilDiv(tailCoreColNum_, tailCoreColUbLoop_);
        tailCoreTailLoopCols_ = tailCoreColNum_ - (tailCoreColUbLoop_ - 1) * tailCoreNormalLoopCols_;
    }
}

void ScatterAddWithSortedTiling::SetTilingData()
{
    tilingData_ = context_->GetTilingData<ScatterAddWithSortedRegBaseTilingData>();
    tilingData_->needCoreNum = needCoreNum_;
    tilingData_->indicesNum = indicesNum_;
    tilingData_->updatesInner = varShape_[1];

    tilingData_->updatesBufferSize = updatesBufferSize_;
    tilingData_->outBufferSize = outBufferSize_;
    tilingData_->indicesBufferSize = indicesBufferSize_;
    tilingData_->posBufferSize = posBufferSize_;

    tilingData_->coreNumInRow = coreNumInRow_;
    tilingData_->coreNumInCol = coreNumInCol_;

    tilingData_->normalCoreColNum = normalCoreColNum_;
    tilingData_->tailCoreColNum = tailCoreColNum_;
    tilingData_->normalCoreRowNum = normalCoreRowNum_;
    tilingData_->tailCoreRowNum = tailCoreRowNum_;

    tilingData_->normalCoreRowUbLoop = normalCoreRowUbLoop_;
    tilingData_->normalCoreNormalLoopRows = normalCoreNormalLoopRows_;
    tilingData_->normalCoreTailLoopRows = normalCoreTailLoopRows_;
    tilingData_->tailCoreRowUbLoop = tailCoreRowUbLoop_;
    tilingData_->tailCoreNormalLoopRows = tailCoreNormalLoopRows_;
    tilingData_->tailCoreTailLoopRows = tailCoreTailLoopRows_;

    tilingData_->normalCoreColUbLoop = normalCoreColUbLoop_;
    tilingData_->normalCoreNormalLoopCols = normalCoreNormalLoopCols_;
    tilingData_->normalCoreTailLoopCols = normalCoreTailLoopCols_;
    tilingData_->tailCoreColUbLoop = tailCoreColUbLoop_;
    tilingData_->tailCoreNormalLoopCols = tailCoreNormalLoopCols_;
    tilingData_->tailCoreTailLoopCols = tailCoreTailLoopCols_;

    return;
}


ge::graphStatus ScatterAddWithSortedTiling::DoOpTiling()
{
    // if (isDeterminTemplate_) {
    // // OP_CHECK_IF(ScatterAddDeterministicTiling() != ge::GRAPH_SUCCESS,
    // //             OP_LOGE(opName, "ScatterAddDeterministicTiling fail."), return ge::GRAPH_FAILED);
    // // // SetTilingData();
    // // return ge::GRAPH_SUCCESS;
    // }

    DoBlockTiling();
    DoUBTiling();

    SetTilingData();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterAddWithSortedTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t ScatterAddWithSortedTiling::GetTilingKey() const
{

    return SIMD_Scatter_Add_With_Sorted_KEY;
}

ge::graphStatus ScatterAddWithSortedTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus ScatterAddWithSortedTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "ScatterAddWithSortedTiling simd PostTiling enter.");
    context_->SetBlockDim(needCoreNum_);
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

void ScatterAddWithSortedTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", UB Size: " << ubSize_;
    info << ", needCoreNum: " << tilingData_->needCoreNum;
    info << ", indicesNum: " << tilingData_->indicesNum;
    info << ", updatesInner: " << tilingData_->updatesInner;

    info << ", updatesBufferSize: " << tilingData_->updatesBufferSize;
    info << ", outBufferSize: " << tilingData_->outBufferSize_;
    info << ", indicesBufferSize: " << tilingData_->indicesBufferSize;
    info << ", posBufferSize: " << tilingData_->posBufferSize;

    info << ", coreNumInRow: " << tilingData_->coreNumInRow;
    info << ", coreNumInCol: " << tilingData_->coreNumInCol;

    info << ", normalCoreColNum: " << tilingData_->normalCoreColNum;
    info << ", tailCoreInnerNum: " << tilingData_->tailCoreInnerNum;
    info << ", normalCoreRowNum: " << tilingData_->normalCoreRowNum;
    info << ", tailCoreRowNum: " << tilingData_->tailCoreRowNum;
    
    info << ", normalCoreRowUbLoop: " << tilingData_->normalCoreRowUbLoop;
    info << ", tailCoreColNum: " << tilingData_->tailCoreColNum;
    info << ", normalCoreTailLoopRows: " << tilingData_->normalCoreTailLoopRows;
    info << ", tailCoreRowUbLoop: " << tilingData_->tailCoreRowUbLoop;
    info << ", tailCoreNormalLoopRows: " << tilingData_->tailCoreNormalLoopRows;
    info << ", tailCoreTailLoopRows: " << tilingData_->tailCoreTailLoopRows;

    info << ", normalCoreColUbLoop: " << tilingData_->normalCoreColUbLoop;
    info << ", normalCoreNormalLoopCols: " << tilingData_->normalCoreNormalLoopCols;
    info << ", normalCoreTailLoopCols: " << tilingData_->normalCoreTailLoopCols;
    info << ", tailCoreColUbLoop: " << tilingData_->tailCoreColUbLoop;
    info << ", tailCoreNormalLoopCols: " << tilingData_->tailCoreNormalLoopCols;
    info << ", tailCoreTailLoopCols: " << tilingData_->tailCoreTailLoopCols;



    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus ScatterAddWithSortedTilingForAscendC(gert::TilingContext* context)
{
    ScatterAddWithSortedTiling tiling(context);
    return tiling.DoTiling();
}

}







