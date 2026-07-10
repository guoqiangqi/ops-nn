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
 * \file adaptive_avg_pool3d_large_nc_tiling.cpp
 * \brief Tiling implementation for large-NC small-window adaptive avg pool3d
 */

#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_avg_pool3d_large_nc_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

namespace optiling {

static constexpr int64_t LARGE_NC_THRESHOLD = 5000;
static constexpr int64_t KERNEL_SIZE_LIMIT = 350;
static constexpr int64_t ALIGN_BYTES = 32;
static constexpr int64_t FLOAT32_BYTES = 4;

bool AdaptiveAvgPool3dLargeNcTiling::IsCapable()
{
    OP_TILING_CHECK(
        GetAndCheckDataFormat() != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAndCheckDataFormat fail."), return false);

    if (input_.dataFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "LargeNcTiling only supports NCDHW format");
        return false;
    }

    int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    if (nc < LARGE_NC_THRESHOLD) {
        OP_LOGD(context_->GetNodeName(), "LargeNcTiling: NC=%ld < threshold %ld", nc, LARGE_NC_THRESHOLD);
        return false;
    }

    uint64_t kernelDMax = CalKernelSizeOneDimMax(input_.dIn, input_.dOut);
    uint64_t kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    uint64_t kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);
    uint64_t kernelMaxDHW = kernelDMax * kernelHMax * kernelWMax;
    if (kernelMaxDHW >= KERNEL_SIZE_LIMIT) {
        OP_LOGD(context_->GetNodeName(), "LargeNcTiling: kernelMaxDHW=%lu >= limit, big_kernel handles this", kernelMaxDHW);
        return false;
    }

    int64_t inDHW = static_cast<int64_t>(input_.dIn * input_.hIn * input_.wIn);
    int64_t dtypeSize = ge::GetSizeByDataType(input_.xDtype);
    if (dtypeSize == 0) {
        return false;
    }
    int64_t inputSizePerNc = inDHW * dtypeSize;
    if (inputSizePerNc > static_cast<int64_t>(input_.ubSize) / 4) {
        OP_LOGD(context_->GetNodeName(), "LargeNcTiling: input per NC too large for UB");
        return false;
    }

    int64_t outDHW = static_cast<int64_t>(input_.dOut * input_.hOut * input_.wOut);
    if (nc <= outDHW) {
        OP_LOGD(context_->GetNodeName(), "LargeNcTiling: NC(%ld) <= outDHW(%ld), not beneficial", nc, outDHW);
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "LargeNcTiling IsCapable: true (NC=%ld, inDHW=%ld, outDHW=%ld, kernelMaxDHW=%lu)",
            nc, inDHW, outDHW, kernelMaxDHW);
    return true;
}

void AdaptiveAvgPool3dLargeNcTiling::DoBlockTiling()
{
    int64_t nc = static_cast<int64_t>(input_.nIn * input_.cIn);
    int64_t inDHW = static_cast<int64_t>(input_.dIn * input_.hIn * input_.wIn);
    int64_t outDHW = static_cast<int64_t>(input_.dOut * input_.hOut * input_.wOut);
    int64_t dtypeSize = ge::GetSizeByDataType(input_.xDtype);
    int64_t ubAlignNum = ALIGN_BYTES / dtypeSize;
    int64_t fp32AlignNum = ALIGN_BYTES / FLOAT32_BYTES;

    computeInfo_.nc = nc;
    computeInfo_.inDHW = inDHW;
    computeInfo_.outDHW = outDHW;
    computeInfo_.vfLenFp32 = Ops::Base::GetVRegSize(context_) / FLOAT32_BYTES;
    computeInfo_.alignedInDHW = Ops::Base::CeilAlign(inDHW, static_cast<int64_t>(ubAlignNum));

    // Calculate max batchNc based on actual UB capacity instead of fixed vfLenFp32.
    // UB layout (mirrors kernel Init):
    //   inputQue_:  batchNc * alignedInDHW * dtypeSize
    //   transQue_:  max(batchNc * alignedInDHW * dtypeSize, batchNc * alignedOutDHW * 4)
    //   outQue_:    batchNc * alignedOutDHW * 4
    //   castBuf_:   batchNc * 4
    int64_t alignedOutDHW = Ops::Base::CeilAlign(outDHW, fp32AlignNum);
    int64_t inputPerNc = computeInfo_.alignedInDHW * dtypeSize;
    int64_t transPerNc = std::max(computeInfo_.alignedInDHW * dtypeSize, alignedOutDHW * FLOAT32_BYTES);
    int64_t outPerNc = alignedOutDHW * FLOAT32_BYTES;
    int64_t castPerNc = FLOAT32_BYTES;
    int64_t perNcBytes = inputPerNc + transPerNc + outPerNc + castPerNc;

    // Reserve margin for per-buffer CeilAlign overhead (4 buffers × 32B)
    int64_t ubAvail = static_cast<int64_t>(input_.ubSize) - 4 * ALIGN_BYTES;
    int64_t maxBatchNc = ubAvail / perNcBytes;

    // Must be multiple of 16 (LNC_TRANS_ADDR_LEN) for TransposeB32/B16
    constexpr int64_t TRANS_ALIGN = 16;

    constexpr int64_t MAX_BATCH_NC = 2032;

    if (maxBatchNc >= TRANS_ALIGN) {
        // Full Vector mode: load entire inDHW per NC, Transpose + vectorized NC
        maxBatchNc = (maxBatchNc / TRANS_ALIGN) * TRANS_ALIGN;
        if (maxBatchNc > MAX_BATCH_NC) {
            maxBatchNc = MAX_BATCH_NC;
        }
        computeInfo_.batchNc = maxBatchNc;
        computeInfo_.dSliceLen = static_cast<int64_t>(input_.dIn);
    } else {
        // Full inDHW doesn't fit 16 NCs. Try D-blocked mode:
        // load only maxDLen D-layers per iteration to reduce per-NC UB usage.
        int64_t maxDLen = static_cast<int64_t>(CalKernelSizeOneDimMax(input_.dIn, input_.dOut));
        int64_t subInDHW = maxDLen * static_cast<int64_t>(input_.hIn * input_.wIn);
        int64_t alignedSubInDHW = Ops::Base::CeilAlign(subInDHW, static_cast<int64_t>(ubAlignNum));
        int64_t subOutDHW = static_cast<int64_t>(input_.hOut * input_.wOut);
        int64_t alignedSubOutDHW = Ops::Base::CeilAlign(subOutDHW, static_cast<int64_t>(fp32AlignNum));

        int64_t inputPerNc_sub = alignedSubInDHW * dtypeSize;
        int64_t transPerNc_sub = std::max(alignedSubInDHW * dtypeSize, alignedSubOutDHW * FLOAT32_BYTES);
        int64_t outPerNc_sub = alignedSubOutDHW * FLOAT32_BYTES;
        int64_t perNcBytes_sub = inputPerNc_sub + transPerNc_sub + outPerNc_sub + castPerNc;

        int64_t maxBatchNc_sub = ubAvail / perNcBytes_sub;

        if (maxBatchNc_sub >= TRANS_ALIGN) {
            // D-blocked Vector mode: per-dOut-slice with Transpose vectorization
            maxBatchNc_sub = (maxBatchNc_sub / TRANS_ALIGN) * TRANS_ALIGN;
            if (maxBatchNc_sub > MAX_BATCH_NC) {
                maxBatchNc_sub = MAX_BATCH_NC;
            }
            computeInfo_.batchNc = maxBatchNc_sub;
            computeInfo_.alignedInDHW = alignedSubInDHW;
            computeInfo_.dSliceLen = maxDLen;
        } else {
            // Scalar fallback (should be rare after D-blocking)
            computeInfo_.batchNc = 1;
            computeInfo_.dSliceLen = static_cast<int64_t>(input_.dIn);
        }
    }

    // Core allocation: split NC evenly
    computeInfo_.useCoreNum = std::min(nc, static_cast<int64_t>(input_.coreNum));
    computeInfo_.ncPerCore = nc / computeInfo_.useCoreNum;
    computeInfo_.ncTailCores = nc % computeInfo_.useCoreNum;
}

void AdaptiveAvgPool3dLargeNcTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dLargeNcTilingData* tilingData =
        context_->GetTilingData<AdaptivePool3dLargeNcTilingData>();
    OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context_->GetNodeName(), "tilingData is null"), return);

    tilingData->nc = computeInfo_.nc;
    tilingData->dIn = input_.dIn;
    tilingData->hIn = input_.hIn;
    tilingData->wIn = input_.wIn;
    tilingData->dOut = input_.dOut;
    tilingData->hOut = input_.hOut;
    tilingData->wOut = input_.wOut;
    tilingData->ncPerCore = computeInfo_.ncPerCore;
    tilingData->ncTailCores = computeInfo_.ncTailCores;
    tilingData->useCoreNum = computeInfo_.useCoreNum;
    tilingData->alignedInDHW = computeInfo_.alignedInDHW;
    tilingData->batchNc = computeInfo_.batchNc;
    tilingData->dSliceLen = computeInfo_.dSliceLen;
}

void AdaptiveAvgPool3dLargeNcTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "LargeNc: nc=" << computeInfo_.nc;
    info << ", dIn=" << input_.dIn << ", hIn=" << input_.hIn << ", wIn=" << input_.wIn;
    info << ", dOut=" << input_.dOut << ", hOut=" << input_.hOut << ", wOut=" << input_.wOut;
    info << ", inDHW=" << computeInfo_.inDHW << ", outDHW=" << computeInfo_.outDHW;
    info << ", batchNc=" << computeInfo_.batchNc;
    info << ", dSliceLen=" << computeInfo_.dSliceLen;
    info << ", useCoreNum=" << computeInfo_.useCoreNum;
    info << ", ncPerCore=" << computeInfo_.ncPerCore;
    info << ", ncTailCores=" << computeInfo_.ncTailCores;
    OP_LOGI("AdaptiveAvgPool3dLargeNc", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dLargeNcTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dLargeNcTiling DoOpTiling start.");
    DoBlockTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dLargeNcTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dLargeNcTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_3, TPL_DTYPE_0, TPL_MULTI_MODE_0, TPL_DATA_FORMAT_MODE_0);
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dLargeNcTiling, 2);

} // namespace optiling
