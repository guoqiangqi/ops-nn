/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_add_bwd_tiling.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "graph/types.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_info.h"
#include "scatter_add_bwd_tiling.h"

using namespace std;

namespace {
// tiling key：0 -> bf16，1 -> fp16
constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;

// 输入索引：0:y_grad 1:x 2:s 3:indices；输出索引：0:x_grad 1:s_grad
constexpr size_t Y_GRAD_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t S_INDEX = 2;
constexpr size_t INDICES_INDEX = 3;
constexpr size_t X_GRAD_INDEX = 0;
constexpr size_t S_GRAD_INDEX = 1;

constexpr uint32_t MAX_UB = 180 * 1024;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint32_t BYTES_ALIGN = 32;
constexpr size_t EXPECT_DIM_NUM = 6;
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto compile_info = context->GetCompileInfo<ScatterAddBwdCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    uint32_t coreNum = static_cast<uint32_t>(compile_info->totalCoreNum);
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is invalid: 0"), return ge::GRAPH_FAILED);

    const gert::Shape& y_grad_shape = context->GetInputShape(Y_GRAD_INDEX)->GetStorageShape();
    const gert::Shape& x_shape = context->GetInputShape(X_INDEX)->GetStorageShape();
    const gert::Shape& s_shape = context->GetInputShape(S_INDEX)->GetStorageShape();
    const gert::Shape& indices_shape = context->GetInputShape(INDICES_INDEX)->GetStorageShape();
    const gert::Shape& x_grad_shape = context->GetOutputShape(X_GRAD_INDEX)->GetStorageShape();
    const gert::Shape& s_grad_shape = context->GetOutputShape(S_GRAD_INDEX)->GetStorageShape();

    // check dim
    if (y_grad_shape.GetDimNum() != 2 || x_shape.GetDimNum() != 2 || s_shape.GetDimNum() != 1 ||
        indices_shape.GetDimNum() != 1 || x_grad_shape.GetDimNum() != 2 || s_grad_shape.GetDimNum() != 1) {
        OP_LOGE(context,
                "Expected dim of [y_grad,x,s,indices,x_grad,s_grad] should be [2,2,1,1,2,1], but now is "
                "[%zu,%zu,%zu,%zu,%zu,%zu].",
                y_grad_shape.GetDimNum(), x_shape.GetDimNum(), s_shape.GetDimNum(), indices_shape.GetDimNum(),
                x_grad_shape.GetDimNum(), s_grad_shape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // check size
    if (y_grad_shape.GetDim(1) != x_shape.GetDim(1) || y_grad_shape.GetDim(1) != x_grad_shape.GetDim(1)) {
        OP_LOGE(context, "Expect y_grad,x,x_grad's dim[1] to be same, but now is [%ld,%ld,%ld].",
                y_grad_shape.GetDim(1), x_shape.GetDim(1), x_grad_shape.GetDim(1));
        return ge::GRAPH_FAILED;
    }

    if (x_shape.GetDim(0) != s_shape.GetDim(0) || x_shape.GetDim(0) != indices_shape.GetDim(0) ||
        x_shape.GetDim(0) != x_grad_shape.GetDim(0) || x_shape.GetDim(0) != s_grad_shape.GetDim(0)) {
        OP_LOGE(context, "Expect x,s,indices,x_grad,s_grad's dim[0] to be same, but now is [%ld,%ld,%ld,%ld,%ld].",
                x_shape.GetDim(0), s_shape.GetDim(0), indices_shape.GetDim(0), x_grad_shape.GetDim(0),
                s_grad_shape.GetDim(0));
        return ge::GRAPH_FAILED;
    }

    // check dtype
    auto y_grad_dtype = context->GetInputDesc(Y_GRAD_INDEX)->GetDataType();
    auto x_dtype = context->GetInputDesc(X_INDEX)->GetDataType();
    auto s_dtype = context->GetInputDesc(S_INDEX)->GetDataType();
    auto indices_dtype = context->GetInputDesc(INDICES_INDEX)->GetDataType();
    auto x_grad_dtype = context->GetOutputDesc(X_GRAD_INDEX)->GetDataType();
    auto s_grad_dtype = context->GetOutputDesc(S_GRAD_INDEX)->GetDataType();

    if (y_grad_dtype != x_dtype || y_grad_dtype != s_dtype || y_grad_dtype != x_grad_dtype ||
        y_grad_dtype != s_grad_dtype) {
        OP_LOGE(context, "Expect y_grad,x,s,x_grad,s_grad's dtype to be same.");
        return ge::GRAPH_FAILED;
    }
    if (indices_dtype != ge::DT_INT32) {
        OP_LOGE(context, "Expect indices's dtype to be int32, but now is %d.", static_cast<int32_t>(indices_dtype));
        return ge::GRAPH_FAILED;
    }

    // set tiling key
    if (x_dtype == ge::DT_BF16) {
        context->SetTilingKey(TILING_KEY_BF16);
    } else if (x_dtype == ge::DT_FLOAT16) {
        context->SetTilingKey(TILING_KEY_FP16);
    } else {
        OP_LOGE(context, "Dtype of input is not in fp16 / bf16.");
        return ge::GRAPH_FAILED;
    }

    ScatterAddBwdTilingData tiling;
    const int32_t total_rows = static_cast<int32_t>(x_shape.GetDim(0));
    const int32_t hidden_state = static_cast<int32_t>(x_shape.GetDim(1));
    const int32_t rows_per_core = (total_rows + static_cast<int32_t>(coreNum) - 1) / static_cast<int32_t>(coreNum);
    const int32_t bytes_per_ele = ge::GetSizeByDataType(x_dtype);
    const int32_t align_hidden_state = static_cast<int32_t>((hidden_state * bytes_per_ele + BYTES_ALIGN - 1) /
                                                            BYTES_ALIGN * BYTES_ALIGN / bytes_per_ele);

    // Kernel allocates 8 UB buffers: 4 x DataType + 4 x float, each of size
    // align_hidden_state, plus a 32-byte work buffer.
    if (static_cast<uint64_t>(align_hidden_state) * (static_cast<uint64_t>(bytes_per_ele) * 4 + sizeof(float) * 4) +
            BYTES_ALIGN >
        MAX_UB) {
        OP_LOGE(context, "x's dim[1] is too large. Currently not supported.");
        return ge::GRAPH_FAILED;
    }

    tiling.set_rowsPerCore(static_cast<uint32_t>(rows_per_core));
    tiling.set_totalRows(static_cast<uint32_t>(total_rows));
    tiling.set_usedCoreNum(coreNum);
    tiling.set_hiddenState(static_cast<uint32_t>(hidden_state));
    tiling.set_alignHiddenState(static_cast<uint32_t>(align_hidden_state));

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    context->SetBlockDim(coreNum);

    // set workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = SYS_WORKSPACE_SIZE;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForScatterAddBwd(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForScatterAddBwd start.");
    auto compile_info = context->GetCompiledInfo<ScatterAddBwdCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    auto platform_info = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platform_info);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platform_info);
    compile_info->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(compile_info->totalCoreNum <= 0, OP_LOGE(context, "Failed to get core num."), return ge::GRAPH_FAILED);
    uint64_t ub_size_platform = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size_platform);
    compile_info->ubSizePlatForm = ub_size_platform;
    OP_LOGD(context, "TilingPrepareForScatterAddBwd end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterAddBwd).Tiling(TilingFunc).TilingParse<ScatterAddBwdCompileInfo>(TilingPrepareForScatterAddBwd);
} // namespace optiling
