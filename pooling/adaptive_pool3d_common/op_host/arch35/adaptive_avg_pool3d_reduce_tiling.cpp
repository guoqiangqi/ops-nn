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
 * \file adaptive_avg_pool3d_reduce_tiling.cpp
 * \brief Tiling implementation for the adaptive_avg_pool3d reduce template.
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_reduce_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

namespace optiling {

// Reserve 256 bytes for the scalar accumulator buffer in the kernel.
static constexpr int64_t REDUCE_STORE_BUF_BYTES = 256;
// Double-buffer for input queue.
static constexpr int64_t REDUCE_BUFFER_NUM = 2;
static constexpr int64_t FLOAT32_BYTES = 4;
static constexpr int64_t FLOAT16_BYTES = 2;

bool AdaptiveAvgPool3dReduceTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetDataFormatAttrInfo fail."), return false);

    // Only NCDHW format is supported by this template.
    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(),
                "AdaptiveAvgPool3dReduceTiling: skipped (not NCDHW format)");
        return false;
    }

    // This template is applicable when the output W dimension is 1.
    // The three sub-cases (REDUCE_W, REDUCE_HW, REDUCE_DHW) all satisfy wOut==1.
    if (input_.wOut != 1) {
        OP_LOGD(context_->GetNodeName(),
                "AdaptiveAvgPool3dReduceTiling: skipped (wOut=%lu != 1)", input_.wOut);
        return false;
    }

    OP_LOGD(context_->GetNodeName(),
            "AdaptiveAvgPool3dReduceTiling: capable (wOut==1, format=NCDHW)");
    return true;
}

void AdaptiveAvgPool3dReduceTiling::CalBlockTiling()
{
    int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    int64_t dIn = static_cast<int64_t>(input_.dIn);
    int64_t hIn = static_cast<int64_t>(input_.hIn);
    int64_t wIn = static_cast<int64_t>(input_.wIn);

    // Determine reduce sub-mode based on which output dims are 1:
    //   REDUCE_DHW: dOut==1 && hOut==1 && wOut==1
    //   REDUCE_HW:  hOut==1 && wOut==1 (dOut may be >1)
    //   REDUCE_W:   wOut==1 only (hOut, dOut may be >1)
    if (input_.dOut == 1 && input_.hOut == 1) {
        // REDUCE_DHW: each task reduces the entire DHW cube for one (n,c).
        reduceInfo_.dOut = 1;
        reduceInfo_.hOut = 1;
        reduceInfo_.reduceLen = dIn * hIn * wIn;
        reduceInfo_.totalTask = nc;
    } else if (input_.hOut == 1) {
        // REDUCE_HW: each task reduces the H*W plane for one (n,c,d).
        reduceInfo_.dOut = dIn;
        reduceInfo_.hOut = 1;
        reduceInfo_.reduceLen = hIn * wIn;
        reduceInfo_.totalTask = nc * dIn;
    } else {
        // REDUCE_W: each task reduces the W row for one (n,c,d,h).
        reduceInfo_.dOut = dIn;
        reduceInfo_.hOut = hIn;
        reduceInfo_.reduceLen = wIn;
        reduceInfo_.totalTask = nc * dIn * hIn;
    }

    // Compute maxCount: maximum T-type elements loadable per UB slot.
    // Use the same pattern as the big kernel: size in float32 terms, then divide by T dtype size.
    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    int64_t ubAvail = static_cast<int64_t>(input_.ubSize) - REDUCE_STORE_BUF_BYTES;
    int64_t slotBytes = Ops::Base::FloorAlign(ubAvail / REDUCE_BUFFER_NUM, vRegSize);
    int64_t xDtypeBytes = (input_.xDtype == ge::DT_FLOAT) ? FLOAT32_BYTES : FLOAT16_BYTES;
    // maxCount is the number of T-type elements per UB slot.
    reduceInfo_.maxCount = slotBytes / xDtypeBytes;

    // Distribute tasks across cores.
    int64_t coreNum = static_cast<int64_t>(input_.coreNum);
    if (reduceInfo_.totalTask <= 0) {
        reduceInfo_.blockFactor = 1;
        reduceInfo_.useCoreNum = 1;
        reduceInfo_.blockTail = 0;
        return;
    }
    reduceInfo_.blockFactor = Ops::Base::CeilDiv(reduceInfo_.totalTask, coreNum);
    if (reduceInfo_.blockFactor == 0) {
        reduceInfo_.blockFactor = 1;
    }
    reduceInfo_.useCoreNum = Ops::Base::CeilDiv(reduceInfo_.totalTask, reduceInfo_.blockFactor);
    reduceInfo_.blockTail =
        reduceInfo_.totalTask - (reduceInfo_.useCoreNum - 1) * reduceInfo_.blockFactor;
}

void AdaptiveAvgPool3dReduceTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptiveAvgPool3dReduceTilingData* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dReduceTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
                OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    tilingData->dIn = static_cast<int64_t>(input_.dIn);
    tilingData->hIn = static_cast<int64_t>(input_.hIn);
    tilingData->wIn = static_cast<int64_t>(input_.wIn);
    tilingData->dOut = reduceInfo_.dOut;
    tilingData->hOut = reduceInfo_.hOut;
    tilingData->totalTask = reduceInfo_.totalTask;
    tilingData->reduceLen = reduceInfo_.reduceLen;
    tilingData->blockFactor = reduceInfo_.blockFactor;
    tilingData->blockTail = reduceInfo_.blockTail;
    tilingData->useCoreNum = reduceInfo_.useCoreNum;
    tilingData->maxCount = reduceInfo_.maxCount;
}

void AdaptiveAvgPool3dReduceTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "AdaptiveAvgPool3dReduceTiling:";
    info << " nc=" << input_.nIn * input_.cIn;
    info << ", dIn=" << input_.dIn;
    info << ", hIn=" << input_.hIn;
    info << ", wIn=" << input_.wIn;
    info << ", dOut=" << reduceInfo_.dOut;
    info << ", hOut=" << reduceInfo_.hOut;
    info << ", totalTask=" << reduceInfo_.totalTask;
    info << ", reduceLen=" << reduceInfo_.reduceLen;
    info << ", blockFactor=" << reduceInfo_.blockFactor;
    info << ", blockTail=" << reduceInfo_.blockTail;
    info << ", useCoreNum=" << reduceInfo_.useCoreNum;
    info << ", maxCount=" << reduceInfo_.maxCount;
    info << std::endl;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dReduceTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dReduceTiling DoOpTiling start.");
    CalBlockTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dReduceTiling::PostTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dReduceTiling PostTiling start.");
    context_->SetBlockDim(static_cast<uint32_t>(reduceInfo_.useCoreNum));
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dReduceTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_3, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

// priority = -1: Highest priority - tried before Para (0), Big Kernel (1), SIMT (2).
// IsCapable returns true only when NCDHW && wOut==1, so other cases fall through to
// the existing templates.
// REGISTER_OPS_TILING_TEMPLATE cannot handle negative priority values due to token concatenation.
// Equivalent manual registration with priority = -1 (tried before Para=0, BigKernel=1, SIMT=2).
[[maybe_unused]] std::string op_impl_register_template_AdaptiveAvgPool3d_AdaptiveAvgPool3dReduceTilingneg1 =
    std::string("op_impl_register_template_AdaptiveAvgPool3d");
static Ops::NN::Optiling::Register
    __attribute__((unused)) tiling_AdaptiveAvgPool3d_AdaptiveAvgPool3dReduceTiling_neg1_register =
        Ops::NN::Optiling::Register("AdaptiveAvgPool3d").tiling<AdaptiveAvgPool3dReduceTiling>(-1);

} // namespace optiling