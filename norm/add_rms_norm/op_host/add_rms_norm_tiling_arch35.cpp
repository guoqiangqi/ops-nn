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
 * \file add_rms_norm_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_ARCH35_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_ARCH35_H_

#include <iostream>
#include "register/op_impl_registry.h"
#include "add_rms_norm_tiling.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling {
namespace addRmsNormRegbase {
constexpr uint32_t ULONG_BIT_LEN = 64;
constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t FLOAT_PER_REAPEAT = 64;
constexpr uint32_t BYTE_SIZE_2_BLOCK_ALIGN_NUM = 16;
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t GAMMA_INDEX = 2;
constexpr uint32_t FLOAT_BYTE_SIZE = 4;
constexpr uint32_t UB_USED = 1024;
constexpr uint32_t UB_RESERVE_FOR_RSTDALIGN = 1024;
constexpr uint32_t MODE_NORMAL = 1000;
constexpr uint32_t MODE_SPLIT_D = 2000;
constexpr uint32_t MODE_SPLIT_AR = 3000;
constexpr uint32_t MODE_TRANSPOSE = 4000;
constexpr int32_t BATCH_INVARIANT_LEVEL = 3;
constexpr uint32_t DATA_BLOCK_COUNT = 16;
constexpr uint32_t MAX_A_LEN = 128;
constexpr uint32_t MIN_A_LEN = 5;
constexpr uint32_t TRANS_MAX_A_LEN = 160;
constexpr uint32_t QUE_NUM = 5;
constexpr uint32_t QUE_MODE_NORMAL_NUM = 4;
constexpr uint64_t ALING_FACTOR_256 = 256;
constexpr uint64_t ALING_FACTOR_512 = 512;
constexpr uint32_t RETAINED_SIZE = 5120; // 256 * 5 * 4;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t MULTI_FACTOR_2 = 2;
constexpr uint32_t NUM_2 = 2;
constexpr uint32_t NDDMA_BETTER_STAGE = 512;

const std::map<ge::DataType, uint32_t> dTypeByteMap = {
    {ge::DT_FLOAT16, 2},
    {ge::DT_FLOAT, 4},
    {ge::DT_BF16, 2},
};

template <typename T>
auto CeilDiv(T x, T y) -> T
{
    return y == 0 ? x : (x + y - 1) / y;
}

void SetByDtype(ge::DataType dataType, uint32_t& dtypeKey, uint32_t& dataPerBlock)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dtypeKey = DTYPE_KEY_FP16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        case ge::DT_BF16:
            dtypeKey = DTYPE_KEY_BF16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        default:
            dtypeKey = DTYPE_KEY_FP32;
            dataPerBlock = FLOAT_BLOCK_ALIGN_NUM;
            break;
    }
}

uint32_t ComputeTotalBufSize(uint32_t bufferNum, ge::DataType dtype, uint32_t dtypeSize, uint32_t length, bool split)
{
    // queBuferSize: 计算搬运需要空间大小
    uint32_t queBufSize = bufferNum * length * dtypeSize * QUE_NUM + FLOAT_PER_REAPEAT * bufferNum * FLOAT_BYTE_SIZE;
    uint32_t tmpBufSzie = 0; // tmpBufSzie: UB内需要临时空间大小
    if (split) {
        // 切分场景下
        tmpBufSzie = (dtype == ge::DT_FLOAT) ? 0 : length * FLOAT_BYTE_SIZE * NUM_2;
    } else {
        // 普通场景下：如果是float16及bfloat16数据类型，需要一块：转FP32
        tmpBufSzie = length * FLOAT_BYTE_SIZE;
    }
    return queBufSize + tmpBufSzie + RETAINED_SIZE;
}

ge::graphStatus TilingSplitD(gert::TilingContext* context, uint64_t numRow, uint64_t numCol, uint32_t numCore,
                             uint64_t ubSize, ge::DataType dataType, uint32_t curElementByte, uint64_t ubBlockSize,
                             float epsilon, float avgFactor)
{
    uint64_t numColAlign = CeilDiv(numCol * curElementByte, ALING_FACTOR_512) * ALING_FACTOR_512 / curElementByte;
    uint64_t rowFactor = FLOAT_PER_REAPEAT;
    uint64_t ubFactor = 1U;
    uint32_t ubLoop{0};
    uint64_t colBuferLength{0};
    uint64_t blockFactor = CeilDiv(numRow, static_cast<uint64_t>(numCore));
    uint32_t useCoreNum = CeilDiv(numRow, blockFactor);
    while (ComputeTotalBufSize(DOUBLE_BUFFER_NUM, dataType, curElementByte, ubFactor * MULTI_FACTOR_2, true) < ubSize) {
        ubFactor *= MULTI_FACTOR_2;
    }
    if (ubFactor > numCol) {
        ubFactor = numCol;
    }
    ubLoop = 1U;
    while (ubLoop * MULTI_FACTOR_2 * ubFactor <= numCol) {
        ubLoop *= MULTI_FACTOR_2;
    }
    colBuferLength = ubFactor;
    uint32_t isNddma = numCol >= NDDMA_BETTER_STAGE ? 0U : 1U;

    AddRMSNormRegbaseTilingData tiling;
    tiling.set_numRow(numRow);
    tiling.set_numCol(numCol);
    tiling.set_numColAlign(numColAlign);
    tiling.set_blockFactor(blockFactor);
    tiling.set_rowFactor(rowFactor);
    tiling.set_ubFactor(ubFactor);
    tiling.set_epsilon(epsilon);
    tiling.set_avgFactor(avgFactor);
    tiling.set_ubLoop(ubLoop);
    tiling.set_colBuferLength(colBuferLength);
    tiling.set_multiNNum(0);
    tiling.set_isNddma(isNddma);
    OP_LOGI(context,
            "TilingData(SplitD) numCore: %u, ubSize: %lu, numRow: %lu, numCol: %lu, numColAlign: %lu, "
            "colBuferLength: %lu, blockFactor: %lu, rowFactor: %lu, ubFactor: %lu, "
            "epsilon: %f, avgFactor: %f, ubLoop: %u, isNddma: %u.",
            numCore, ubSize, tiling.get_numRow(), tiling.get_numCol(), tiling.get_numColAlign(),
            tiling.get_colBuferLength(), tiling.get_blockFactor(), tiling.get_rowFactor(), tiling.get_ubFactor(),
            tiling.get_epsilon(), tiling.get_avgFactor(), tiling.get_ubLoop(), tiling.get_isNddma());

    context->SetBlockDim(useCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->SetTilingKey(MODE_SPLIT_D);
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingSplitAR(gert::TilingContext* context, uint64_t numRow, uint64_t numCol, uint32_t numCore,
                              uint64_t ubSize, ge::DataType dataType, uint32_t curElementByte, uint32_t dataPerBlock,
                              uint64_t ubBlockSize, uint64_t vlfp32, float epsilon, float avgFactor)
{
    // 每行分配的核数
    uint64_t coresPerGroup = static_cast<uint64_t>(numCore) / numRow;
    if (coresPerGroup < 2) {
        return TilingSplitD(context, numRow, numCol, numCore, ubSize, dataType, curElementByte, ubBlockSize, epsilon,
                            avgFactor);
    }
    // R 轴切分
    uint64_t rBlockFactor = CeilDiv(numCol, coresPerGroup);
    rBlockFactor = Ops::Base::CeilAlign(rBlockFactor, static_cast<uint64_t>(dataPerBlock));
    uint64_t rBlockNum = CeilDiv(numCol, rBlockFactor);
    if (rBlockNum > coresPerGroup) {
        rBlockNum = coresPerGroup;
    }
    uint64_t tailR = numCol - (rBlockNum - 1) * rBlockFactor;
    uint64_t useCoreNum = numRow * rBlockNum;

    // workspace: 16MB 系统 + 每核 1 个 float partial sum
    constexpr uint64_t RESERVED_WS = 16UL * 1024UL * 1024UL;
    size_t usrWsSize = static_cast<size_t>(useCoreNum * sizeof(float));
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = RESERVED_WS + usrWsSize;

    AddRMSNormRegbaseSplitARTilingData tiling;
    tiling.set_numRow(numRow);
    tiling.set_numCol(numCol);
    tiling.set_rBlockFactor(rBlockFactor);
    tiling.set_rBlockNum(rBlockNum);
    tiling.set_tailR(tailR);
    tiling.set_epsilon(epsilon);
    tiling.set_avgFactor(avgFactor);
    OP_LOGI(context,
            "TilingData(SplitAR) numCore: %u, numRow: %lu, numCol: %lu, coresPerGroup: %lu, "
            "rBlockFactor: %lu, rBlockNum: %lu, tailR: %lu, useCoreNum: %lu, wsSize: %zu",
            numCore, numRow, numCol, coresPerGroup, rBlockFactor, rBlockNum, tailR, useCoreNum,
            RESERVED_WS + usrWsSize);
    context->SetBlockDim(useCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->SetTilingKey(MODE_SPLIT_AR);
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingAddRmsNormRegbase(gert::TilingContext* context)
{
    OP_LOGD(context, " TilingAddRmsNormRegbase");
    auto ptrCompileInfo = reinterpret_cast<const AddRmsNormCompileInfo*>(context->GetCompileInfo());
    uint32_t numCore;
    uint64_t ubSize;
    if (nullptr == ptrCompileInfo) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        numCore = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    } else {
        numCore = ptrCompileInfo->totalCoreNum;
        ubSize = ptrCompileInfo->totalUbSize;
    }
    const gert::Shape xShape = context->GetInputShape(X_INDEX)->GetStorageShape();

    const gert::Shape gammaShape = context->GetInputShape(GAMMA_INDEX)->GetStorageShape();
    std::string opType(context->GetNodeType());
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsilon = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    OP_CHECK_IF(
        *epsilon < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "epsilon", std::to_string(*epsilon).c_str(),
                                              "epsilon should not be less than zero"),
        return ge::GRAPH_FAILED);
    uint64_t numCol = gammaShape.GetShapeSize();
    float avgFactor = (numCol == 0U) ? 0.0f : 1.0f / static_cast<float>(numCol);
    size_t xDimNum = xShape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();
    uint64_t numRow = 1;
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        numRow *= xShape.GetDim(i);
    }
    for (size_t i = 0; i < xDimNum; i++) {
        OP_LOGD(context, " TilingAddRmsNormRegbase x shape:%ld", xShape.GetDim(i));
    }
    for (size_t i = 0; i < gammaDimNum; i++) {
        OP_LOGD(context, " TilingAddRmsNormRegbase gama shape:%ld", gammaShape.GetDim(i));
    }
    auto dataType = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeKey = DTYPE_KEY_FP16;
    size_t usrSize = 256;
    size_t sysWorkspaceSize = 16UL * 1024UL * 1024UL;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    uint64_t numColAlign = 0;
    uint64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    uint64_t ubfp32 = ubBlockSize / sizeof(float);
    uint64_t vlfp32 = Ops::Base::GetVRegSize(context) / sizeof(float);
    uint64_t binaryAddElemtMaxLen = vlfp32 * vlfp32 * NUM_2 * NUM_2;
    uint64_t blockFactor;
    uint64_t ubFactor;
    uint64_t rowFactor = 0;
    uint32_t ubLoop{0};
    uint64_t colBuferLength{0};
    uint64_t multiNNum{0};

    bool enableBatchInvariant = (context->GetDeterministicLevel() == BATCH_INVARIANT_LEVEL);
    OP_LOGD(context, " TilingAddRmsNormRegbase enableBatchInvariant: %d", enableBatchInvariant);

    ubSize = ubSize - UB_USED;
    uint32_t dataPerBlock;
    SetByDtype(dataType, dtypeKey, dataPerBlock);

    blockFactor = static_cast<uint32_t>(1);
    uint64_t tileNum = CeilDiv(numRow, static_cast<uint64_t>(numCore));
    blockFactor *= tileNum;
    uint32_t useCoreNum = CeilDiv(numRow, blockFactor);
    context->SetBlockDim(useCoreNum);

    auto dtypeByteIterator = dTypeByteMap.find(dataType);
    OP_CHECK_IF(dtypeByteIterator == dTypeByteMap.end(), OP_LOGE(context, "Fail to get dtype factor."),
                return ge::GRAPH_FAILED);
    uint32_t curElementByte = dtypeByteIterator->second;
    numColAlign = CeilDiv(numCol * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;

    // 计算 二分累加 分界点
    uint64_t binAddQuotient = numColAlign == 0 ? 1 : (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(numColAlign)));
    binAddQuotient = (binAddQuotient == numColAlign) ? binAddQuotient / NUM_2 : binAddQuotient;
    uint64_t binAddBufferOneline = Ops::Base::CeilAlign((binAddQuotient + vlfp32 - 1) / vlfp32, ubfp32);

    // 可以全载的行数
    int64_t tmpSize = static_cast<int64_t>(ubSize) - UB_RESERVE_FOR_RSTDALIGN - (numColAlign * curElementByte);
    if (tmpSize > 0 && numColAlign <= binaryAddElemtMaxLen) {
        rowFactor = tmpSize / (numColAlign * curElementByte * DOUBLE_BUFFER_NUM * QUE_MODE_NORMAL_NUM +
                               numColAlign * sizeof(float) + sizeof(float) * (DOUBLE_BUFFER_NUM + 1) +
                               binAddBufferOneline * sizeof(float));
    }
    // 优先判断转置模板（R<=16 且非 batch 一致性）
    // 参考 softmax_v2 ar_small_r：当 numRow >= numCore*MIN_A_LEN 时让位给 R 全载
    bool inFullLoadPreferredRange = (numRow >= static_cast<uint64_t>(numCore) * MIN_A_LEN);
    if (!enableBatchInvariant && numCol <= DATA_BLOCK_COUNT && dataType != ge::DT_FLOAT && !inFullLoadPreferredRange) {
        // 转置模板：R <= 16 且非 batch 一致性（fp32 已被准入条件排除）
        uint64_t rTileBase = DATA_BLOCK_COUNT;
        uint64_t rAligned = CeilDiv(numCol, rTileBase) * rTileBase;
        uint64_t a0TileBase = vlfp32;
        uint64_t rFactor = rAligned * (curElementByte * DOUBLE_BUFFER_NUM + curElementByte * DOUBLE_BUFFER_NUM +
                                       FLOAT_BYTE_SIZE * DOUBLE_BUFFER_NUM);
        int64_t a0TileNumMax = static_cast<int64_t>(ubSize) /
                               static_cast<int64_t>(a0TileBase * (rFactor + FLOAT_BYTE_SIZE));
        if (a0TileNumMax >= 1) {
            uint64_t a0TileNumTmp = CeilDiv(numRow, a0TileBase);
            uint64_t a0TileNum = std::min(static_cast<uint64_t>(a0TileNumMax), a0TileNumTmp);
            a0TileNum = std::min(a0TileNum, static_cast<uint64_t>(MAX_A_LEN / a0TileBase));
            // numCol < 16 时 ReduceSum<RA> 要求 tileA0Len > VL_FP32，强制 a0TileNum >= 2
            if (numCol < DATA_BLOCK_COUNT && a0TileNum < 2 && a0TileNumMax >= 2) {
                a0TileNum = 2;
            }
            uint64_t tileA0Len = a0TileNum * a0TileBase;
            uint64_t a0Outer = CeilDiv(numRow, tileA0Len);
            uint64_t tileA0Tail = numRow - tileA0Len * (a0Outer - 1);
            uint64_t tilesPerCore = CeilDiv(a0Outer, static_cast<uint64_t>(numCore));
            uint32_t usedCoreNum = CeilDiv(a0Outer, tilesPerCore);

            AddRMSNormRegbaseTransTilingData tiling;
            tiling.set_numRow(numRow);
            tiling.set_numCol(numCol);
            tiling.set_rAligned(rAligned);
            tiling.set_rTileBase(rTileBase);
            tiling.set_totalTiles(a0Outer);
            tiling.set_tilesPerCore(tilesPerCore);
            tiling.set_tileA0Len(tileA0Len);
            tiling.set_tileA0Tail(tileA0Tail);
            tiling.set_epsilon(*epsilon);
            tiling.set_avgFactor(avgFactor);
            context->SetBlockDim(usedCoreNum);
            OP_LOGI(context,
                    "TransTiling numCore: %u, numRow: %lu, numCol: %lu, rAligned: %lu, rTileBase: %lu, "
                    "tileA0Len: %lu, tileA0Tail: %lu, totalTiles: %lu, tilesPerCore: %lu, usedCoreNum: %u",
                    numCore, numRow, numCol, rAligned, rTileBase, tileA0Len, tileA0Tail, a0Outer, tilesPerCore,
                    usedCoreNum);
            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
            context->SetTilingKey(MODE_TRANSPOSE);
            context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        } else {
            // UB 不够，fallback 到切 R
            return TilingSplitD(context, numRow, numCol, numCore, ubSize, dataType, curElementByte, ubBlockSize,
                                *epsilon, avgFactor);
        }
    } else if (!enableBatchInvariant && numRow < numCore) {
        // 多核切 reduce 模板：A 全切，剩余切 R
        return TilingSplitAR(context, numRow, numCol, numCore, ubSize, dataType, curElementByte, dataPerBlock,
                             ubBlockSize, vlfp32, *epsilon, avgFactor);
    } else if (rowFactor >= 1) {
        // R能够全载
        rowFactor = std::min(rowFactor, blockFactor); // 实际需要全载的行数
        AddRMSNormRegbaseRFullLoadTilingData tiling;
        tiling.set_numRow(numRow);
        tiling.set_numCol(numCol);
        tiling.set_numColAlign(numColAlign);
        tiling.set_blockFactor(blockFactor);
        tiling.set_rowFactor(rowFactor);
        tiling.set_binAddQuotient(binAddQuotient);
        tiling.set_epsilon(*epsilon);
        tiling.set_avgFactor(avgFactor);
        OP_LOGI(context,
                "TilingData numCore: %u, ubSize: %lu, numRow: %u, numCol: %u, numColAlign: %u, "
                "blockFactor: %u, rowFactor: %u, binAddQuotient: %u, "
                "epsilon: %f, avgFactor: %f",
                numCore, ubSize, tiling.get_numRow(), tiling.get_numCol(), tiling.get_numColAlign(),
                tiling.get_blockFactor(), tiling.get_rowFactor(), tiling.get_binAddQuotient(), tiling.get_epsilon(),
                tiling.get_avgFactor());

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->SetTilingKey(MODE_NORMAL);
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    } else {
        // 切 R fallback
        return TilingSplitD(context, numRow, numCol, numCore, ubSize, dataType, curElementByte, ubBlockSize, *epsilon,
                            avgFactor);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace addRmsNormRegbase
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_ARCH35_H_
