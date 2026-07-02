/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "avg_pool1d_avg_matrix_aicpu.h"

#include <algorithm>
#include <vector>

#include "Eigen/Core"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/kernel_util.h"

namespace {
const char *kAvgPool1DAvgMatrix = "AvgPool1DAvgMatrix";
constexpr int64_t kInputN = 1;
constexpr int64_t kInputC1 = 1;
constexpr int64_t kInputH = 1;
constexpr int64_t kInputC0 = 16;
constexpr int64_t kDimSize = 4;
constexpr int64_t kPadSize = 2;

#define AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DTYPE, TYPE, CTX)                  \
    case (DTYPE): {                                                        \
        uint32_t result = DoCompute<TYPE>(CTX);                            \
        if (result != KERNEL_STATUS_OK) {                                  \
            KERNEL_LOG_ERROR("AvgPool1DAvgMatrix kernel doCompute failed.");\
            return result;                                                 \
        }                                                                  \
        break;                                                             \
    }

static int64_t CalculateWoutput(const int64_t wInInput, const int64_t padL, const int64_t padR, const int64_t kSize,
                                const int64_t strides, const bool ceilMode)
{
    int64_t res = 0;
    if (ceilMode) {
        res = (wInInput + padL + padR - kSize + strides - 1) / strides + 1;
    } else {
        res = ((wInInput + padL + padR) - kSize) / strides + 1;
    }
    if (padL > 0 && ((res - 1) * strides) >= (wInInput + padL)) {
        res--;
    }
    return res;
}
} // namespace

namespace aicpu {
uint32_t AvgPool1DAvgMatrixCpuKernel::CheckParam(CpuKernelContext &ctx)
{
    auto outputDataTemp = ctx.Output(0)->GetData();
    Tensor *inputTensor = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(outputDataTemp, KERNEL_STATUS_PARAM_INVALID, "[%s] get output data failed.",
                         kAvgPool1DAvgMatrix);
    auto inputShape = inputTensor->GetTensorShape();
    std::vector<int64_t> dims = inputShape->GetDimSizes();
    KERNEL_CHECK_FALSE((dims.size() >= kDimSize), KERNEL_STATUS_PARAM_INVALID, "%s dims size [%zu] must >= 4.",
                       kAvgPool1DAvgMatrix, dims.size());
    AttrValue *kSizePtr = ctx.GetAttr("ksize");
    KERNEL_CHECK_NULLPTR(kSizePtr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr ksize fail.", kAvgPool1DAvgMatrix);
    AttrValue *stridesPtr = ctx.GetAttr("strides");
    KERNEL_CHECK_NULLPTR(stridesPtr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr strides fail.", kAvgPool1DAvgMatrix);
    AttrValue *ceilModePtr = ctx.GetAttr("ceil_mode");
    KERNEL_CHECK_NULLPTR(ceilModePtr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr ceil_mode fail.",
                         kAvgPool1DAvgMatrix);
    AttrValue *padsPtr = ctx.GetAttr("pads");
    KERNEL_CHECK_NULLPTR(padsPtr, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr pads fail.", kAvgPool1DAvgMatrix);
    AttrValue *countIncludePadPtr = ctx.GetAttr("count_include_pad");
    KERNEL_CHECK_NULLPTR(countIncludePadPtr, KERNEL_STATUS_PARAM_INVALID,
                         "[%s] get attr count_include_pad fail.", kAvgPool1DAvgMatrix);
    std::vector<int64_t> pads = padsPtr->GetListInt();
    KERNEL_CHECK_FALSE((pads.size() >= kPadSize), KERNEL_STATUS_PARAM_INVALID,
                       "%s pads [%ld] must have at least two elements.", kAvgPool1DAvgMatrix,
                       static_cast<int64_t>(pads.size()));
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t AvgPool1DAvgMatrixCpuKernel::DoCompute(CpuKernelContext &ctx)
{
    auto outputDataTemp = ctx.Output(0)->GetData();
    Tensor *inputTensor = ctx.Input(0);
    auto outputData = reinterpret_cast<T *>(outputDataTemp);
    auto inputShape = inputTensor->GetTensorShape();
    auto inputFormat = inputShape->GetFormat();
    std::vector<int64_t> dims = inputShape->GetDimSizes();
    AttrValue *kSizePtr = ctx.GetAttr("ksize");
    AttrValue *stridesPtr = ctx.GetAttr("strides");
    AttrValue *ceilModePtr = ctx.GetAttr("ceil_mode");
    AttrValue *padsPtr = ctx.GetAttr("pads");
    AttrValue *countIncludePadPtr = ctx.GetAttr("count_include_pad");
    int64_t kSize = kSizePtr->GetInt();
    int64_t strides = stridesPtr->GetInt();
    KERNEL_CHECK_FALSE((strides != 0), KERNEL_STATUS_PARAM_INVALID, "%s strides [%ld] must not be equal to zero.",
                       kAvgPool1DAvgMatrix, strides);
    bool ceilMode = ceilModePtr->GetBool();
    bool countIncludePad = countIncludePadPtr->GetBool();
    std::vector<int64_t> pads = padsPtr->GetListInt();
    int64_t wInInput = 1;
    if ((inputFormat == FORMAT_NCHW) || (inputFormat == FORMAT_NC1HWC0)) {
        wInInput = dims[3];
    } else if (inputFormat == FORMAT_NHWC) {
        wInInput = dims[2];
    } else {
        KERNEL_LOG_ERROR("Format is not in [FORMAT_NHWC or FORMAT_NCHW or FORMAT_NC1HWC0], current input format is [%d].",
                         inputFormat);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    int64_t padL = pads[0];
    int64_t padR = pads[1];
    int64_t wOutput = CalculateWoutput(wInInput, padL, padR, kSize, strides, ceilMode);
    int64_t outPutSize = ctx.Output(0)->NumElements();
    for (int64_t n = 0; n < kInputN; n++) {
        for (int64_t c1 = 0; c1 < kInputC1; c1++) {
            for (int64_t h = 0; h < kInputH; h++) {
                for (int64_t w = 0; w < wOutput; w++) {
                    int64_t start = strides * w;
                    int64_t end = strides * w + kSize;
                    if (!countIncludePad) {
                        start = std::max(start, padL);
                        end = std::min(end, wInInput + padL);
                    } else {
                        end = std::min(end, wInInput + padL + padR);
                    }
                    int64_t dataNum = end - start;
                    KERNEL_CHECK_FALSE((dataNum != 0), KERNEL_STATUS_PARAM_INVALID,
                                       "%s data_num [%ld] must not be equal to zero.", kAvgPool1DAvgMatrix, dataNum);
                    T tmp = static_cast<T>(1.0 / dataNum);
                    for (int64_t c0 = 0; c0 < kInputC0; c0++) {
                        int64_t outOffsetPoint =
                            n * kInputC1 * kInputH * wOutput * kInputC0 + c1 * kInputH * wOutput * kInputC0 +
                            h * wOutput * kInputC0 + w * kInputC0 + c0;
                        KERNEL_CHECK_FALSE((outOffsetPoint < outPutSize), KERNEL_STATUS_PARAM_INVALID,
                                           "%s out_offset_point [%ld] must < out_put_size [%ld].", kAvgPool1DAvgMatrix,
                                           outOffsetPoint, outPutSize);
                        outputData[outOffsetPoint] = tmp;
                    }
                }
            }
        }
    }
    return KERNEL_STATUS_OK;
}

uint32_t AvgPool1DAvgMatrixCpuKernel::Compute(CpuKernelContext &ctx)
{
    Tensor *inputTensor = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(inputTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get input_tensor fail.",
                         kAvgPool1DAvgMatrix);
    Tensor *outputTensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(outputTensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get output_tensor fail.",
                         kAvgPool1DAvgMatrix);
    KERNEL_CHECK_FALSE((CheckParam(ctx) == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "CheckParam failed.");
    DataType dt = static_cast<DataType>(inputTensor->GetDataType());
    switch (dt) {
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_INT8, int8_t, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_INT16, int16_t, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_INT32, int32_t, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_INT64, int64_t, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_FLOAT, float, ctx)
        AVGPOOL1DAVGMATRIX_COMPUTE_CASE(DT_DOUBLE, double, ctx)
        default:
            KERNEL_LOG_WARN("AvgPool1DAvgMatrix kernels does not support this data type [%d].", dt);
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kAvgPool1DAvgMatrix, AvgPool1DAvgMatrixCpuKernel);
} // namespace aicpu
