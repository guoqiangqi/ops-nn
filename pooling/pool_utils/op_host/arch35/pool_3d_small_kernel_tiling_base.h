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
 * \file pool_3d_small_kernel_tiling_base.h
 * \brief Pool3D small kernel (NCDHW / NDHWC) op_host 侧共用的 tiling 基类。
 *        仅收编两种排布完全一致的 UB 切分状态与公共算法:
 *          - CalcDivsiorUbSizeCommon(): AvgPool3D divisor buffer 的 UB 预算;
 *          - CalcSplitMaxBatchCommon(): 输出整块常驻时沿 batch 轴的切分。
 *        排布相关且语义不同的成员(effectiveKsize_ / splitMode_ / divisorMode_ 等)
 *        仍由各自派生类持有, 不在此收编, 避免改变 IsCapable 与 tiling 结果。
 */

#ifndef POOL_UTILS_POOL_3D_SMALL_KERNEL_TILING_BASE_H_
#define POOL_UTILS_POOL_3D_SMALL_KERNEL_TILING_BASE_H_

#include <algorithm>
#include <cstdint>

#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_base.h"
#include "util/math_util.h"

#include "pool_3d_tiling_defs.h"

namespace optiling {

// AvgPool3D divisor buffer 的 UB 预算上下界, NCDHW / NDHWC 取值一致
constexpr int64_t POOL_3D_MIN_DIVISOR_UB = 1024;
constexpr int64_t POOL_3D_MAX_DIVISOR_UB = 64 * 1024L;

class Pool3DSmallKernelTilingBase : public TilingBaseClass {
public:
    explicit Pool3DSmallKernelTilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}

    ~Pool3DSmallKernelTilingBase() override {}

    Pool3DInputInfo inputData_;

protected:
    /*!
     * \brief 计算 AvgPool3D divisor buffer 所需的 UB 大小。
     *        窗口完全落在 pad 内且 countIncludePad 为真时无需 divisor buffer;
     *        单 batch 预算超过上界时置 needCalcDivisorBuffer_, 由 UB 切分阶段再行计算。
     * \param isPad          是否存在 padding
     * \param effectiveKsize 已计入 dilation 的有效 kernel, 按 D/H/W 排布
     */
    void CalcDivsiorUbSizeCommon(bool isPad, const int64_t* effectiveKsize)
    {
        bool needColInPad = (inputData_.outShape[W_DIM] - 1) * inputData_.stride[W_DIM] + effectiveKsize[W_DIM] <=
                            inputData_.inputShape[W_DIM] + inputData_.pad[LEFT_PAD_INDEX] +
                                inputData_.pad[RIGHT_PAD_INDEX];
        bool needRowInPad = (inputData_.outShape[H_DIM] - 1) * inputData_.stride[H_DIM] + effectiveKsize[H_DIM] <=
                            inputData_.inputShape[H_DIM] + inputData_.pad[TOP_PAD_INDEX] +
                                inputData_.pad[BOTTOM_PAD_INDEX];
        bool needDepthInPad = (inputData_.outShape[D_DIM] - 1) * inputData_.stride[D_DIM] + effectiveKsize[D_DIM] <=
                              inputData_.inputShape[D_DIM] + inputData_.pad[FRONT_PAD_INDEX] +
                                  inputData_.pad[BACKEND_PAD_INDEX];
        allNeedInPad_ = needColInPad && needRowInPad && needDepthInPad;
        if (inputData_.poolMode != OP_TYPE_AVG_POOL_3D || (!isPad) || (allNeedInPad_ && inputData_.countIncludePad)) {
            divisorUbSize_ = 0;
            return;
        }
        int64_t oneBatchOutNum = inputData_.outShape[W_DIM] * inputData_.outShape[H_DIM] * inputData_.outShape[D_DIM];
        int64_t oneBatchDivisorBuffer = Ops::Base::CeilAlign(
            oneBatchOutNum * sizeof(float), static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context_)));
        if (oneBatchDivisorBuffer <= POOL_3D_MIN_DIVISOR_UB) {
            divisorUbSize_ = POOL_3D_MIN_DIVISOR_UB;
        } else if (oneBatchDivisorBuffer <= POOL_3D_MAX_DIVISOR_UB) {
            divisorUbSize_ = oneBatchDivisorBuffer;
        } else {
            divisorUbSize_ = 0;
            needCalcDivisorBuffer_ = true;
        }
    }

    /*!
     * \brief 输出整块常驻 UB 时, 沿 batch 轴计算 UB 切分因子与各轴循环次数。
     * \return true  切分成立, 调用方据此置本算子的 splitMode_;
     *         false 入参非法的退化分支, 仅回退循环次数, 调用方自行打印日志并返回。
     */
    bool CalcSplitMaxBatchCommon(int64_t oneBacthBuffer, int64_t oneBatchInputSize, int64_t maxInputElements)
    {
        if (oneBatchInputSize <= 0 || oneBacthBuffer <= 0) {
            nLoop_ = ubFactorN_;
            dLoop_ = 1;
            hLoop_ = 1;
            wLoop_ = 1;
            return false;
        }
        outUbFactorD_ = inputData_.outShape[D_DIM];
        outUbFactorH_ = inputData_.outShape[H_DIM];
        outUbFactorW_ = inputData_.outShape[W_DIM];
        ubFactorN_ = std::min(inputData_.batches, availableUb_ / oneBacthBuffer);
        int64_t inputBufferSize = ubFactorN_ * oneBatchInputSize;
        if (inputBufferSize > maxInputElements) {
            ubFactorN_ = maxInputElements / oneBatchInputSize;
        }
        nLoop_ = (inputData_.batches + ubFactorN_ - 1) / ubFactorN_;
        dLoop_ = 1;
        hLoop_ = 1;
        wLoop_ = 1;
        return true;
    }

    int64_t ubFactorN_{0};
    int64_t outUbFactorD_{0};
    int64_t outUbFactorH_{0};
    int64_t outUbFactorW_{0};
    int64_t nLoop_{0};
    int64_t dLoop_{0};
    int64_t hLoop_{0};
    int64_t wLoop_{0};
    int64_t availableUb_{0};
    int64_t divisorUbSize_{0};
    bool allNeedInPad_ = false;
    bool needCalcDivisorBuffer_ = false;
};

} // namespace optiling

#endif // POOL_UTILS_POOL_3D_SMALL_KERNEL_TILING_BASE_H_
