/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file reverse_sequence_a1sba_tiling.cpp
 * \brief
 */

#include "reverse_sequence_a1sba_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "error_util.h"
#include "index/reverse_sequence/op_kernel/arch35/reverse_sequence_struct.h"
#include "index/reverse_sequence/op_kernel/arch35/reverse_sequence_tiling_key.h"

using namespace AscendC;
using namespace ge;

namespace optiling
{
using namespace ReverseSequence;

static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr int64_t SPLIT_DIM_A = 1;
static constexpr int64_t SPLIT_DIM_S = 2;
static constexpr int64_t SPLIT_DIM_B = 3;
static constexpr int64_t SPLIT_DIM_A1 = 4;
static constexpr int64_t SIMT_THRESHOLD = 128;
static constexpr int64_t BLOCK_SPLIT_THREHOLD = 4096;
static constexpr int64_t DIM_A1 = 0;
static constexpr int64_t DIM_S = 1;
static constexpr int64_t DIM_B = 2;
static constexpr int64_t DIM_A = 3;
static constexpr int64_t TEMPLATE_MODE = 4;
static constexpr int64_t SBA_RESVERVED_SIZE = 131072; // 128k
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
static constexpr int64_t TYPE_A1SBA = 9;

bool ReverseSequenceA1SBATiling::IsCapable()
{
    OP_LOGD("ReverseSequenceA1SBATiling::IsCapable begin");
    if (inputData_.comBineType != TYPE_A1SBA) {
        return false;
    }
    InitializationVars();
    if (inputData_.inputDim[DIM_A] * inputData_.xDtypeSize < SIMT_THRESHOLD) {
        // A轴太小的离散场景不处理；SBA能全载的除外
        DoUBTiling();
        if (splitMode_ == SPLIT_DIM_A1) {
            return true;
        }
        return false;
    }
    return true;
}

// todo:调整传入SBA、A1SBA两个模板需要的参数。
void ReverseSequenceA1SBATiling::InitializationVars()
{
    OP_LOGD("ReverseSequenceA1SBATiling::InitializationVars begin");
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputData_.xDtypeSize;
    availableUb_ = ubSize_ / inputData_.xDtypeSize;
    sbaResvervedNum_ = SBA_RESVERVED_SIZE / inputData_.xDtypeSize;
}

void ReverseSequenceA1SBATiling::DoBlockTiling()
{
    OP_LOGD("ReverseSequenceA1SBATiling::DoBlockTiling begin");
    int64_t totalLoop = a1Loop_ * sLoop_ * bLoop_ * aLoop_;
    blockFactor_ = totalLoop / static_cast<int64_t>(coreNum_);
    blockTail_ = totalLoop - blockFactor_ * static_cast<int64_t>(coreNum_);
    usedCoreNum_ = blockFactor_ == 0 ? blockTail_ : static_cast<int64_t>(coreNum_);
    int64_t ubFactorA = splitMode_ == SPLIT_DIM_A || splitMode_ == SPLIT_DIM_A1 ? ubFactorA_ : Ops::Base::CeilAlign(ubFactorA_, oneBlockNum_);
    inUbSize_ = ubFactorA1_ * ubFactorS_ * ubFactorB_ * ubFactorA;
}

// todo：计算每个轴所占用的空间大小
/*
    todo：
    0、需要考虑搬运 seqence的大小
 */
int64_t ReverseSequenceA1SBATiling::CalcBufferSize(int64_t inA1, int64_t inS, int64_t inB, int64_t inA, int64_t splitMode)
{
    OP_LOGD("ReverseSequenceA1SBATiling::CalcBufferSize begin");
    int64_t tmpInDataBufferSize = inA1 * inS * inB * Ops::Base::CeilAlign(inA, oneBlockNum_);
    if (splitMode == SPLIT_DIM_A1) {
        // todo：这个应该是不需要的
        // tmpInDataBufferSize = Ops::Base::CeilAlign(tmpInDataBufferSize, oneBlockNum_);
        tmpInDataBufferSize = inA1 * inS * inB * inA * 2;
    }
    
    tmpInDataBufferSize *= DOUBLE_BUFFER;
    if (splitMode == SPLIT_DIM_A1) {
        tmpInDataBufferSize += sbaResvervedNum_;
    }
    return tmpInDataBufferSize;
}

// todo：
void ReverseSequenceA1SBATiling::CalcSplitDimB()
{
    OP_LOGD("ReverseSequenceA1SBATiling::CalcSplitDimB begin");
    int64_t inDimBLower = 1;
    int64_t inDimBUpper = inputData_.inputDim[DIM_B];
    while (inDimBLower < inDimBUpper) {
        int64_t inDimBMid = (inDimBLower + inDimBUpper + 1) / DIGIT_TWO;
        int64_t midBuffer = CalcBufferSize(1, 1, inDimBMid, inputData_.inputDim[DIM_A], SPLIT_DIM_B);
        if (midBuffer <= availableUb_) {
            inDimBLower = inDimBMid;
        } else {
            inDimBUpper = inDimBMid - 1;
        }
    }
    ubFactorA_ = inputData_.inputDim[DIM_A];
    ubFactorB_ = inDimBLower;
    ubFactorS_ = 1;
    ubFactorA1_ = 1;
    a1Loop_ = inputData_.inputDim[DIM_A1];
    sLoop_ = inputData_.inputDim[DIM_S];
    bLoop_ = (inputData_.inputDim[DIM_B] + ubFactorB_ - 1) / ubFactorB_;
    aLoop_ = 1;
    splitMode_ = SPLIT_DIM_B;
}

// todo：计算A不能全载，A和ub找一个最小值作为每次ub搬运值，A需要多少次搬运，计算s、b的loop
void ReverseSequenceA1SBATiling::CalcSplitDimA()
{
    OP_LOGD("ReverseSequenceA1SBATiling::CalcSplitDimA begin");
    // todo：availableUb_ 进行对齐意义是啥？
    int64_t inDimA = std::min(inputData_.inputDim[DIM_A], (availableUb_ / DIGIT_TWO));
    ubFactorA_ = inDimA;

    if (ubFactorA_ <= 0) {
        OP_LOGE(context_, "ReverseSequence ubFactorA_ is %ld.", ubFactorA_);
        return;
    }
    ubFactorB_ = 1;
    ubFactorS_ = 1;
    ubFactorA1_ = 1;
    a1Loop_ = inputData_.inputDim[DIM_A1];
    sLoop_ = inputData_.inputDim[DIM_S];
    bLoop_ = inputData_.inputDim[DIM_B];
    aLoop_ = (inputData_.inputDim[DIM_A] + ubFactorA_ - 1) / ubFactorA_;
    splitMode_ = SPLIT_DIM_A;
}

// todo：
void ReverseSequenceA1SBATiling::CalcSplitDimS()
{    
    OP_LOGD("ReverseSequenceA1SBATiling::CalcSplitDimS begin");
    int64_t inDimSLower = 1;
    int64_t inDimSUpper = inputData_.inputDim[DIM_S];
    while (inDimSLower < inDimSUpper) {
        int64_t inDimSMid = (inDimSLower + inDimSUpper + 1) / DIGIT_TWO;
        int64_t midBuffer = CalcBufferSize(1, inDimSMid, inputData_.inputDim[DIM_B], inputData_.inputDim[DIM_A], SPLIT_DIM_S);
        if (midBuffer <= availableUb_) {
            inDimSLower = inDimSMid;
        } else {
            inDimSUpper = inDimSMid - 1;
        }
    }
    ubFactorB_ = inputData_.inputDim[DIM_B];
    ubFactorA_ = inputData_.inputDim[DIM_A];
    ubFactorS_ = inDimSLower;
    ubFactorA1_ = 1;
    a1Loop_ = inputData_.inputDim[DIM_A1];
    sLoop_ = (inputData_.inputDim[DIM_S] + ubFactorS_ - 1) / ubFactorS_;
    bLoop_ = 1;
    aLoop_ = 1;
    splitMode_ = SPLIT_DIM_S;
}

// todo:这里的三个方法抽取公共方法，优化代码。想了想其实也不需要优化，因为while循环中最重要的一个方法计算需要传参太多了。
void ReverseSequenceA1SBATiling::CalcSplitDimA1() 
{
    OP_LOGD("ReverseSequenceA1SBATiling::CalcSplitDimA1 begin");
    int64_t inDimA1Lower = 1;
    int64_t inDimA1Upper = inputData_.inputDim[DIM_A1];
    while (inDimA1Lower < inDimA1Upper) {
        int64_t inDimA1Mid = (inDimA1Lower + inDimA1Upper + 1) / DIGIT_TWO;
        int64_t midBuffer = CalcBufferSize(inDimA1Mid, inputData_.inputDim[DIM_S], inputData_.inputDim[DIM_B], inputData_.inputDim[DIM_A], SPLIT_DIM_A1);
        if (midBuffer <= availableUb_) {
            inDimA1Lower = inDimA1Mid;
        } else {
            inDimA1Upper = inDimA1Mid - 1;
        }
    }
    ubFactorB_ = inputData_.inputDim[DIM_B];
    ubFactorA_ = inputData_.inputDim[DIM_A];
    ubFactorS_ = inputData_.inputDim[DIM_S];
    ubFactorA1_ = inDimA1Lower;
    a1Loop_ = (inputData_.inputDim[DIM_A1] + ubFactorA1_ - 1) / ubFactorA1_;
    sLoop_ = 1;
    bLoop_ = 1;
    aLoop_ = 1;
    splitMode_ = SPLIT_DIM_A1;
}

void ReverseSequenceA1SBATiling::DoUBTilingSingle()
{
    OP_LOGD("ReverseSequenceA1SBATiling::DoUBTilingSingle begin");
    int64_t oneSBABuffer = CalcBufferSize(1, inputData_.inputDim[DIM_S], inputData_.inputDim[DIM_B], inputData_.inputDim[DIM_A], SPLIT_DIM_A1);
    int64_t oneSeqBuffer = CalcBufferSize(1, 1,  inputData_.inputDim[DIM_B], inputData_.inputDim[DIM_A], SPLIT_DIM_S);
    int64_t oneBatchBuffer = CalcBufferSize(1, 1, 1, inputData_.inputDim[DIM_A], SPLIT_DIM_B);
    if (oneSBABuffer <= 0 || oneSeqBuffer <= 0 || oneBatchBuffer <= 0) {
        bLoop_ = 0;
        sLoop_ = 0;
        aLoop_ = 0;
        isZero_ = true;
        return;
    }
    // SBA 全载
    if (oneSBABuffer <= availableUb_) {
        CalcSplitDimA1();
        return;
    }
    // BA 全载
    if (oneSeqBuffer <= availableUb_) {
        CalcSplitDimS();
        return;
    }
    // A 全载
    if (oneBatchBuffer <= availableUb_) {
        CalcSplitDimB();
        return;
    }
    // A 不全载
    CalcSplitDimA();
}

void ReverseSequenceA1SBATiling::DoUBTiling()
{
    OP_LOGD("ReverseSequenceA1SBATiling::DoUBTiling begin");
    int64_t ubStep = BLOCK_SPLIT_THREHOLD / inputData_.xDtypeSize;
    do {
        DoUBTilingSingle();
        if (a1Loop_ * sLoop_ * bLoop_ * aLoop_ >= static_cast<int64_t>(coreNum_) || isZero_) {
            break;
        }
        availableUb_ -= ubStep;
    } while (availableUb_ > ubStep); //TODO: ubStep大小调整
}

ge::graphStatus ReverseSequenceA1SBATiling::DoOpTiling()
{
    OP_LOGD("ReverseSequenceA1SBATiling::DoOpTiling begin");
    DoBlockTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReverseSequenceA1SBATiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}


uint64_t ReverseSequenceA1SBATiling::GetTilingKey() const
{
    OP_LOGD("ReverseSequenceA1SBATiling::GetTilingKey begin");
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TEMPLATE_MODE, inputData_.xDtypeSize, addrRange_);
    OP_LOGD(context_->GetNodeName(), "tilingKey is: [%lu]", tilingKey);
    return tilingKey;
}

ge::graphStatus ReverseSequenceA1SBATiling::GetWorkspaceSize()
{
    OP_LOGD("ReverseSequenceA1SBATiling::GetWorkspaceSize begin");
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReverseSequenceA1SBATiling::PostTiling()
{
    OP_LOGD("ReverseSequenceA1SBATiling::PostTiling begin");
    context_->SetBlockDim(usedCoreNum_);
    // todo:这里没有syncall，这个先不需要
    // context_->SetScheduleMode(1);
    if (inputData_.xShapeSize >= INT32_MAX) {
        addrRange_ = 1;
    }
    return ge::GRAPH_SUCCESS;
}

void ReverseSequenceA1SBATiling::SetTilingData()
{
    OP_LOGD("ReverseSequenceA1SBATiling::SetTilingData begin");
    ReverseSequence::ReverseSequenceA1SBATilingData* tilingData =
        context_->GetTilingData<ReverseSequence::ReverseSequenceA1SBATilingData>();

    tilingData->a1Dim = inputData_.inputDim[DIM_A1];
    tilingData->sDim = inputData_.inputDim[DIM_S];
    tilingData->bDim = inputData_.inputDim[DIM_B];
    tilingData->aDim = inputData_.inputDim[DIM_A];
    tilingData->blockFactor = blockFactor_;
    tilingData->blockTail = blockTail_;
    tilingData->ubFactorA1 = ubFactorA1_;
    tilingData->ubFactorS = ubFactorS_;
    tilingData->ubFactorB = ubFactorB_;
    tilingData->ubFactorA = ubFactorA_;
    tilingData->a1Loop = a1Loop_;
    tilingData->sLoop = sLoop_;
    tilingData->bLoop = bLoop_;
    tilingData->aLoop = aLoop_;
    tilingData->inUbSize = inUbSize_;
    tilingData->usedCoreNum = usedCoreNum_;
    tilingData->splitMode = splitMode_;
    tilingData->dtypeSize = inputData_.xDtypeSize;
    tilingData->batchDim = inputData_.batchDim;
    tilingData->seqDim = inputData_.seqDim;
    tilingData->reverseSize = inputData_.reverseSize;
    tilingData->batchSize = inputData_.batchSize;
}

void ReverseSequenceA1SBATiling::DumpTilingInfo()
{
    OP_LOGD("ReverseSequenceA1SBATiling::DumpTilingInfo begin");
    ReverseSequence::ReverseSequenceA1SBATilingData* tilingData =
        context_->GetTilingData<ReverseSequence::ReverseSequenceA1SBATilingData>();
    std::ostringstream str;
    str << " a1Dim:" << tilingData->a1Dim;
    str << " sDim:" << tilingData->sDim;
    str << " bDim:" << tilingData->bDim;
    str << " aDim:" << tilingData->aDim;
    str << " blockFactor:" << tilingData->blockFactor;
    str << " blockTail:" << tilingData->blockTail;
    str << " ubFactorA1:" << tilingData->ubFactorA1;
    str << " ubFactorS:" << tilingData->ubFactorS;
    str << " ubFactorB:" << tilingData->ubFactorB;
    str << " ubFactorA:" << tilingData->ubFactorA;
    str << " a1Loop:" << tilingData->a1Loop;
    str << " sLoop:" << tilingData->sLoop;
    str << " bLoop:" << tilingData->bLoop;
    str << " aLoop:" << tilingData->aLoop;
    str << " inUbSize:" << tilingData->inUbSize;
    str << " usedCoreNum:" << tilingData->usedCoreNum;
    str << " splitMode:" << tilingData->splitMode;
    str << " dtypeSize:" << tilingData->dtypeSize;
    str << " batchDim:" << tilingData->batchDim;
    str << " seqDim:" << tilingData->seqDim;
    str << " reverseSize:" << tilingData->reverseSize;
    str << " batchSize:" << tilingData->batchSize;
    OP_LOGI("SBATiling", "ReverseSequenceSBA tilingInfo is :%s", str.str().c_str());
    printf("sba tiling info is : %s\n", str.str().c_str());
}

// todo：这里 ubSize_需要考虑只有simt场景才需要留下 datacache，其他场景下不需要。
ge::graphStatus ReverseSequenceA1SBATiling::GetPlatformInfo()
{
    OP_LOGD("ReverseSequenceA1SBATiling::GetPlatformInfo begin");
    ge::graphStatus platformStatus = GetReverseSequencePlatformInfo(context_, ubSize_, coreNum_);
    // todo：这个不要写在这里，写在具体使用到的地方，因为只有TYPE_A1SBA需要使用simt进行搬运，这个才需要使用ub的空间
    return platformStatus;
}

ge::graphStatus ReverseSequenceA1SBATiling::GetShapeAttrsInfo()
{
    OP_LOGD("ReverseSequenceA1SBATiling::GetShapeAttrsInfo begin");
    return GetReverseSequenceShapeAttrsInfo(context_, inputData_);
}

REGISTER_TILING_TEMPLATE("ReverseSequence", ReverseSequenceA1SBATiling, 1);

}  // namespace optiling