/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dw_v2_basic_block_small_shape_streamk_arch35.h
 * \brief conv3d dw 小shape核间切K泛化模板 kernel 入口（TPL_SMALL_SHAPE_STREAMK_DET）：
 *        tiling→config装配 + AIC/AIV分发（cube小shape精简计算 + AIV确定性归约，
 *        串联类见 ../conv3d_backprop/small_shape/conv_bp_small_shape_streamk.h）。
 *        实现不依赖dw_通用模板链；模板参 SrcT 仅为输入类型（fp16/bf16），y恒fp32、
 *        布局恒NCDHW（host准入保证）；需workspace（host按2*coreNum*l0c_size下发）。
 */

#ifndef CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H
#define CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H

#include "conv3d_backprop_filter_v2_tiling_data.h"
#include "../conv3d_backprop/small_shape/conv_bp_small_shape_streamk.h"

using namespace AscendC;

template <typename SrcT>
class Conv3dDwBasicBlockSmallShapeStreamK {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData* tilingData)
    {
        // dwTiling即用即读；形状/块档直传（singleCoreM/N==baseM/baseN、splitWo=wo、
        // 切K参数singleCoreK/singleCoreBatchDout/streamkType由DoStreamKTiling产出并经
        // tilingData下发，kernel侧由其推导coreStreamK）
        const conv_bp_v2_kernel::TConv3DDwTiling& dw = tilingData->dwTiling;
        config_.batch = dw.batch;
        config_.cout = dw.cout;
        config_.cin = dw.cin;
        config_.dout = dw.dout;
        config_.ho = dw.ho;
        config_.wo = dw.wo;
        config_.di = dw.di;
        config_.hi = dw.hi;
        config_.wi = dw.wi;
        config_.dk = dw.dk;
        config_.hk = dw.hk;
        config_.wk = dw.wk;
        config_.strideH = dw.strideH;
        config_.strideW = dw.strideW;
        config_.padU = dw.padUp;
        config_.padL = dw.padLeft;
        config_.padR = dw.padRight;
        config_.baseM = dw.baseM;
        config_.baseK = dw.baseK;
        config_.baseN = dw.baseN;
        config_.coreNum = dw.coreNum;
        config_.stepKa = dw.stepKa;
        config_.stepKb = dw.stepKb;
        config_.streamkType = dw.streamkType;
        config_.singleCoreBatchDout = static_cast<uint32_t>(dw.singleCoreBatchDout);
        config_.singleCoreK = dw.singleCoreK;
        config_.al1Pbuffer = dw.al1Pbuffer;
        config_.bl1Pbuffer = dw.bl1Pbuffer;
        config_.cl0Pbuffer = dw.cl0Pbuffer;
        config_.al0Pbuffer = dw.al0Pbuffer;
        config_.bl0Pbuffer = dw.bl0Pbuffer;
        op_.Init(config_, x, dedy, y, workSpace, &tilingData->dwTiling);
    }

    __aicore__ inline void Process()
    {
        // AIC走小shape精简cube计算（块尾顺序写workspace独占段）；
        // AIV组合dw_引擎做确定性归约（对照TPL_SMALL_SHAPE的AIV直接跳出——本模板AIV必须参与）
        op_.Process();
    }

private:
    BpSmallShape::ConvBackpropFilterSmallShapeStreamK<SrcT> op_;
    BpSmallShape::SmallShapeConfig config_ = {};
};

#endif // CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H
