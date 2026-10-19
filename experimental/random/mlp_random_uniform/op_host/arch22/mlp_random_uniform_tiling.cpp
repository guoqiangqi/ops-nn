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
 * \file mlp_random_uniform_tiling.cpp
 * \brief MlpRandomUniform tiling 实现：按块切分到多核，tilingKey 编码 dtype
 */

#include "mlp_random_uniform_tiling.h"
#include "register/op_impl_registry.h"
#include "mlp_random_uniform_common.h"

namespace {
constexpr uint32_t BLOCKSIZE = 256;
constexpr uint32_t BATCHNUMPERHANDLE = 6;
constexpr uint32_t UNROLLFACTOR = 4;
constexpr uint32_t INPUT_SELF_IDX = 0;
constexpr uint32_t OUTPUT_SELF_IDX = 0;
constexpr uint32_t FP32_TYPESIZE = 4;
constexpr uint64_t ATTR_0 = 0;
constexpr uint64_t ATTR_1 = 1;
constexpr uint64_t ATTR_2 = 2;
constexpr uint64_t ATTR_3 = 3;
constexpr uint64_t ATTR_4 = 4;
constexpr uint64_t ATTR_5 = 5;
constexpr uint64_t ATTR_6 = 6;
constexpr uint64_t ATTR_7 = 7;
constexpr uint64_t ATTR_8 = 8;
constexpr int64_t THREAD_PER_PROCESSOR = 2048;
constexpr int64_t STREAM_PROCESSOR_COUNT = 132;
constexpr uint32_t TILING_K_TWO = 2;
constexpr uint32_t TILING_K_THREE = 3;
constexpr uint32_t SHIFT_LEFT_32 = 32;
constexpr size_t LIST_ATTR_MAX_SIZE = 64;
inline int64_t Ceil(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}
} // namespace

namespace optiling {
using namespace std;
void MlpRandomUniformTiling::PrintInfo()
{
    auto nodeName = context;
    OP_LOGD(nodeName, "----------------Start to print MlpRandomUniformTiling tiling data.----------------");
    OP_LOGD(nodeName, "key0 = %u.", tiling.get_key0());
    OP_LOGD(nodeName, "key1 = %u.", tiling.get_key1());
    OP_LOGD(nodeName, "useCoreNum = %u.", tiling.get_useCoreNum());
    OP_LOGD(nodeName, "batchNumPerCore = %u.", tiling.get_batchNumPerCore());
    OP_LOGD(nodeName, "batchNumTailCore = %u.", tiling.get_batchNumTailCore());
    OP_LOGD(nodeName, "batchNumTotal = %u.", tiling.get_batchNumTotal());
    OP_LOGD(nodeName, "numel = %ld.", tiling.get_numel());
    OP_LOGD(nodeName, "stepBlock = %u.", tiling.get_stepBlock());
    OP_LOGD(nodeName, "roundedSizeBlock = %u.", tiling.get_roundedSizeBlock());
    OP_LOGD(nodeName, "range = %f.", tiling.get_range());
    OP_LOGD(nodeName, "handleNumLoop = %u.", tiling.get_handleNumLoop());
    OP_LOGD(nodeName, "handleNumTail = %u.", tiling.get_handleNumTail());
    OP_LOGD(nodeName, "from = %f.", tiling.get_from_val());
    OP_LOGD(nodeName, "to = %f.", tiling.get_to_val());
    OP_LOGD(nodeName, "----------------print MlpRandomUniformTiling tiling data end.----------------");
}

void MlpRandomUniformTiling::SetTilingData()
{
    context->SetBlockDim(useCoreNum);
    tiling.set_key0(key0);
    tiling.set_key1(key1);
    tiling.set_useCoreNum(useCoreNum);
    tiling.set_batchNumPerCore(batchNumPerCore);
    tiling.set_batchNumTailCore(batchNumTailCore);
    tiling.set_batchNumTotal(batchNumTotal);
    tiling.set_numel(numel);
    tiling.set_stepBlock(stepBlock);
    tiling.set_roundedSizeBlock(roundedSizeBlock);
    tiling.set_range(range);
    tiling.set_handleNumLoop(handleNumLoop);
    tiling.set_handleNumTail(handleNumTail);
    tiling.set_from_val(from_val);
    tiling.set_to_val(to_val);
    tiling.set_global_offset(global_offset);
    tiling.set_tensorDims(tensorDims);
    tiling.set_global_shape(global_shape);
    tiling.set_global_strides(global_strides);
    tiling.set_local_shape(local_shape);
    tiling.set_local_offset(local_offset);
    tiling.set_single_thread_n(single_thread_n);
    tiling.set_offset_gen(offset_gen);
}

ge::graphStatus MlpRandomUniformTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    totalCoreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    ubSize = static_cast<int64_t>(ubSizePlatForm);

    return ge::GRAPH_SUCCESS;
}

bool MlpRandomUniformTiling::GetDataTypeKey(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dataSizeType = 1;
            break;
        case ge::DT_BF16:
            dataSizeType = TILING_K_TWO;
            break;
        case ge::DT_FLOAT:
            dataSizeType = TILING_K_THREE;
            break;
        default:
            return false;
    }

    return true;
}

ge::graphStatus MlpRandomUniformTiling::GetInputTensorInfo()
{
    auto nodeName = context->GetNodeName();

    OP_CHECK_IF(count <= 0, OP_LOGE(nodeName, "Count %ld must be greater than 0.", count), return ge::GRAPH_FAILED);
    OP_CHECK_IF(threadPerProcessor <= 0,
                OP_LOGE(nodeName, "ThreadPerProcessor %d must be greater than 0.", threadPerProcessor),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(streamProcessorCount <= 0,
                OP_LOGE(nodeName, "StreamProcessorCount %d must be greater than 0.", streamProcessorCount),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(from_val > to_val, // from/to come from attrs
                OP_LOGE(nodeName, "from %f must be less than or equal to to %f.", from_val, to_val),
                return ge::GRAPH_FAILED);

    // get info of the first input
    auto selfShapePtr = context->GetInputShape(INPUT_SELF_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShapePtr);
    auto selfShape = selfShapePtr->GetStorageShape();

    for (size_t i = 0; i < selfShape.GetDimNum(); ++i) {
        usrWorkspaceSize *= selfShape[i];
    }
    OP_CHECK_IF(usrWorkspaceSize != count,
                OP_LOGE(nodeName, "Count %ld must be equal to the product of the elements in selfShape.", count),
                return ge::GRAPH_FAILED);
    usrWorkspaceSize = Ceil(usrWorkspaceSize, BATCHNUMPERHANDLE * BLOCKSIZE);
    usrWorkspaceSize *= FP32_TYPESIZE;

    auto selfDesc = context->GetInputDesc(INPUT_SELF_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfDesc);
    selfDType = selfDesc->GetDataType();
    GetDataTypeKey(selfDType);
    OP_CHECK_IF(GetDataTypeKey(selfDType) == false,
                OP_LOGE(nodeName, "The dtype of input self must be in [float32, float16, bfloat16]."),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlpRandomUniformTiling::Tiling4Block()
{
    auto nodeName = context->GetNodeName();

    batchNumTotal = (count + BLOCKSIZE - 1) / BLOCKSIZE;
    stepNum = BLOCKSIZE * batchNumTotal * UNROLLFACTOR;
    stepBlock = batchNumTotal; // 1x stride
    roundedSizeBlock = ((numel - 1) / (BLOCKSIZE * batchNumTotal) + 1) * batchNumTotal;
    range = to_val - from_val;

    key0 = static_cast<uint32_t>(seed);
    key1 = static_cast<uint32_t>(seed >> SHIFT_LEFT_32);
    single_thread_n = streamProcessorCount * threadPerProcessor;
    // per-core split
    // useCoreNum = static_cast<int64_t>(Ops::Base::CeilDiv(batchNumTotal, Ops::Base::CeilDiv(batchNumTotal,
    // totalCoreNum))); useCoreNum = static_cast<int64_t>(CeilDiv(batchNumTotal, CeilDiv(batchNumTotal, totalCoreNum)));
    useCoreNum = static_cast<int64_t>(Ceil(batchNumTotal, Ceil(batchNumTotal, totalCoreNum)));
    batchNumPerCore = (batchNumTotal + useCoreNum - 1) / useCoreNum;
    batchNumTailCore = batchNumTotal - (useCoreNum - 1) * batchNumPerCore;
    // per-block split
    handleNumLoop = batchNumPerCore / BATCHNUMPERHANDLE;
    handleNumTail = batchNumPerCore - handleNumLoop * BATCHNUMPERHANDLE;

    OP_CHECK_IF(batchNumPerCore <= 0, OP_LOGE(nodeName, "batchNumPerCore %u must be greater than 0.", batchNumPerCore),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlpRandomUniformTiling::SetAttrParams()
{
    auto nodeName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* countPtr = attrs->GetAttrPointer<int64_t>(ATTR_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, countPtr);
    count = static_cast<int64_t>(*countPtr);
    const int64_t* tensorDimPtr = attrs->GetAttrPointer<int64_t>(ATTR_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensorDimPtr);
    tensorDims = static_cast<uint32_t>(*tensorDimPtr);
    OP_CHECK_IF(tensorDims > LIST_ATTR_MAX_SIZE,
                OP_LOGE(nodeName, "dims %u must be less than or equal to %zu.", tensorDims, LIST_ATTR_MAX_SIZE),
                return ge::GRAPH_FAILED);
    const int64_t* seedPtr = attrs->GetAttrPointer<int64_t>(ATTR_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, seedPtr);
    seed = static_cast<uint64_t>(*seedPtr);
    const int64_t* offset_genPtr = attrs->GetAttrPointer<int64_t>(ATTR_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, offset_genPtr);
    offset_gen = static_cast<uint64_t>(*offset_genPtr);
    const float* fromPtr = attrs->GetAttrPointer<float>(ATTR_4);
    OP_CHECK_NULL_WITH_CONTEXT(context, fromPtr);
    from_val = static_cast<float>(*fromPtr);
    const float* toPtr = attrs->GetAttrPointer<float>(ATTR_5);
    OP_CHECK_NULL_WITH_CONTEXT(context, toPtr);
    to_val = static_cast<float>(*toPtr);
    threadPerProcessor = THREAD_PER_PROCESSOR;
    streamProcessorCount = STREAM_PROCESSOR_COUNT;
    numel = count;
    const gert::ContinuousVector* globalStridePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_6);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalStridePtr);
    const size_t globalStrideSize = globalStridePtr->GetSize();
    OP_CHECK_IF(globalStrideSize != tensorDims || globalStrideSize > LIST_ATTR_MAX_SIZE,
                OP_LOGE(nodeName, "global_stride size %zu must equal dims %u and be <= %zu.", globalStrideSize,
                        tensorDims, LIST_ATTR_MAX_SIZE),
                return ge::GRAPH_FAILED);
    const uint64_t* globalStrideData = static_cast<const uint64_t*>(globalStridePtr->GetData());
    for (size_t i = 0; i < globalStrideSize; ++i) {
        global_strides[i] = globalStrideData[i];
    }
    const gert::ContinuousVector* localShapePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_7);
    OP_CHECK_NULL_WITH_CONTEXT(context, localShapePtr);
    const size_t localShapeSize = localShapePtr->GetSize();
    OP_CHECK_IF(localShapeSize != tensorDims || localShapeSize > LIST_ATTR_MAX_SIZE,
                OP_LOGE(nodeName, "local_shape size %zu must equal dims %u and be <= %zu.", localShapeSize, tensorDims,
                        LIST_ATTR_MAX_SIZE),
                return ge::GRAPH_FAILED);
    const uint64_t* localShapeData = static_cast<const uint64_t*>(localShapePtr->GetData());
    for (size_t i = 0; i < localShapeSize; ++i) {
        local_shape[i] = localShapeData[i];
    }
    const gert::ContinuousVector* localOffsetPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_8);
    OP_CHECK_NULL_WITH_CONTEXT(context, localOffsetPtr);
    const size_t localOffsetSize = localOffsetPtr->GetSize();
    OP_CHECK_IF(localOffsetSize != tensorDims || localOffsetSize > LIST_ATTR_MAX_SIZE,
                OP_LOGE(nodeName, "global_start_offset size %zu must equal dims %u and be <= %zu.", localOffsetSize,
                        tensorDims, LIST_ATTR_MAX_SIZE),
                return ge::GRAPH_FAILED);
    const uint64_t* localOffsetData = static_cast<const uint64_t*>(localOffsetPtr->GetData());
    for (size_t i = 0; i < localOffsetSize; ++i) {
        local_offset[i] = localOffsetData[i];
    }

    return ge::GRAPH_SUCCESS;
}

void MlpRandomUniformTiling::SetTilingKey() { tilingKey_ = dataSizeType; }

uint64_t MlpRandomUniformTiling::GetTilingKey() { return tilingKey_; }

ge::graphStatus MlpRandomUniformTiling::DoTiling()
{
    auto nodeName = context->GetNodeName();

    OP_CHECK_IF(SetAttrParams() != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "SetAttrParams failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetInputTensorInfo() != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "GetInputTensorInfo failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "GetPlatformInfo failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(Tiling4Block() != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "Tiling4Block failed."),
                return ge::GRAPH_FAILED);
    SetTilingData();

    SetTilingKey();
    context->SetTilingKey(GetTilingKey());

    PrintInfo();
    // fixed pattern
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrWorkspaceSize +
                          ascendcPlatform
                              .GetLibApiWorkSpaceSize(); // total workspace size; the framework allocates and manages
                                                         // it. this workspace is used as scratch space for T2-type data

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MlpTiling4RandomUniform(gert::TilingContext* context)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "MlpTiling4RandomUniform running begin.");

    MlpRandomUniformTiling tilingObj(context);

    return tilingObj.DoTiling();
}

ge::graphStatus MlpTilingPrepare4RandomUniform(gert::TilingParseContext* context)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "MlpTilingPrepare4RandomUniform running end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpRandomUniform)
    .Tiling(MlpTiling4RandomUniform)
    .TilingParse<MlpTiling4RandomUniformCompileInfo>(MlpTilingPrepare4RandomUniform);
} // namespace optiling
