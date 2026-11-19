/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_small_shape_tiling.cpp
 * \brief 小shape模板tiling实现
 */
#include "conv3d_backprop_filter_v2_small_shape_tiling.h"

#include <map>
#include <numeric>
#include <util/math_util.h>
#include <log/log.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "error_util.h"
#include "conv/conv3d_backprop_filter_v2/op_kernel/arch35/conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_key.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace {
constexpr uint64_t SMALL_SHAPE_ADD_THRESHOLD = 65536; // 与kernel侧SINGLE_BLOCK_ADD_THRESHOLD保持一致
constexpr uint32_t NO_STREAMK_CALC = 0;
constexpr uint32_t L0C_DTYPE_BYTE = 4; // L0C上C矩阵fp32
} // namespace

bool Conv3DBackpropFilterV2SmallShapeTiling::CheckSmallShapeAttrs() const
{
    if (runInfo_.groups != 1) {
        return false;
    }
    // D向（2D场景）：stride_d=1且无pad，fmap平面号din=oIdx+dkIdx∈[0,di)恒成立，
    // kernel无D向pad平面跳过；其余回退streamk（通用路径支持任意stride/pad）
    if (runInfo_.stride_d != 1 || runInfo_.pad_f != 0 || runInfo_.pad_b != 0) {
        return false;
    }
    // H/W向pad支持0/1：kernel侧B侧load3d fmatrix填pad（padList={l,r,批首上方越界行,255}）；
    // >1或负值回退streamk
    if (runInfo_.pad_u < 0 || runInfo_.pad_u > 1 || runInfo_.pad_d < 0 || runInfo_.pad_d > 1 ||
        runInfo_.pad_l < 0 || runInfo_.pad_l > 1 || runInfo_.pad_r < 0 || runInfo_.pad_r > 1) {
        return false;
    }
    // H/W向stride支持1/2：透传load3d strideH/W按窗提取（fmap行跨度随stride增大，L1预算由
    // CalBL1Bound的hiCal同为stride感知式保证）；>2回退streamk
    if ((runInfo_.stride_h != 1 && runInfo_.stride_h != 2) ||
        (runInfo_.stride_w != 1 && runInfo_.stride_w != 2)) {
        return false;
    }
    if (runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1) {
        return false;
    }
    // 核内batchdout/hoOffset各只循环1次（无GM累加）且L0C累加精度在阈值内的充分条件
    uint64_t addAxisSize = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * runInfo_.ho * runInfo_.wo;
    if (addAxisSize > SMALL_SHAPE_ADD_THRESHOLD) {
        return false;
    }
    // 不触发splitW多轮搬入
    if (runInfo_.wo > SPLIT_WO_THRESHOLD) {
        return false;
    }
    // kernel精简实现仅覆盖fp16/bf16与NCDHW（fp32/NDHWC/DHWCN回退streamk）
    if (dtypeByte_ != ge::GetSizeByDataType(ge::DT_BF16) && dtypeByte_ != ge::GetSizeByDataType(ge::DT_FLOAT16)) {
        return false;
    }
    if (format_.fmapFormat != ge::FORMAT_NCDHW || format_.dedyFormat != ge::FORMAT_NCDHW ||
        format_.filterFormat != ge::FORMAT_NCDHW) {
        return false;
    }
    return true;
}

bool Conv3DBackpropFilterV2SmallShapeTiling::CheckSmallShapeSize() const
{
    // 粗估：以基本块MN上限(256)计算的最小基本块数不超过核数，保证calRound_=1可达；精确校验在DoOpTiling
    uint64_t totalCntMin = Ops::Base::CeilDiv(mmInfo_.mValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) *
                           Ops::Base::CeilDiv(mmInfo_.nValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256)) *
                           runInfo_.kd * runInfo_.real_g;
    return totalCntMin <= platformInfo_.core_num;
}

bool Conv3DBackpropFilterV2SmallShapeTiling::IsCapable()
{
    if (!IsArchAfter35()) {
        return false;
    }
    if (!CheckSmallShapeAttrs()) {
        return false;
    }
    return CheckSmallShapeSize();
}

uint64_t Conv3DBackpropFilterV2SmallShapeTiling::CalTotalCnt() const
{
    uint64_t mCnt = Ops::Base::CeilDiv(mmInfo_.mValue, blockTiling_.singleCoreM);
    uint64_t nCnt = Ops::Base::CeilDiv(mmInfo_.nValue, blockTiling_.singleCoreN);
    return mCnt * nCnt * runInfo_.kd * runInfo_.real_g;
}

// void Conv3DBackpropFilterV2SmallShapeTiling::InitSingleWoSplit()
// {
//     blockTiling_.splitWo = runInfo_.wo;
//     blockTiling_.splitWi = runInfo_.wi;
//     blockTiling_.tailWo = 0;
//     blockTiling_.tailWi = 0;
// }

// void Conv3DBackpropFilterV2SmallShapeTiling::AdjustBaseBlock4FillCore()
// {
//     if (blockTiling_.groupEnlarge) {
//         return;
//     }
//     if (CalTotalCnt() >= platformInfo_.core_num) {
//         return;
//     }

//     BasicBlockTilingParamsArch35 originConfig = blockTiling_;
//     BasicBlockTilingParamsArch35 bestConfig = blockTiling_;
//     uint64_t bestTotalCnt = CalTotalCnt();
//     uint64_t bestBlockArea = blockTiling_.singleCoreM * blockTiling_.singleCoreN;

//     // M候选：16对齐、不超过mValue与基本块上限；N候选：kh*kw*16对齐（保证核内nIter_=1）、不超过nValue与基本块上限
//     uint64_t alignedHkWk16 = static_cast<uint64_t>(runInfo_.kh) * runInfo_.kw * BLOCK_CUBE;
//     uint64_t maxCandM = std::min(Ops::Base::CeilAlign(mmInfo_.mValue, static_cast<uint64_t>(BLOCK_CUBE)),
//                                  static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
//     uint64_t maxCandN = std::min(mmInfo_.nValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
//     maxCandN = std::max(maxCandN / alignedHkWk16 * alignedHkWk16, alignedHkWk16);

//     for (uint64_t candM = maxCandM; candM >= BLOCK_CUBE; candM -= BLOCK_CUBE) {
//         for (uint64_t candN = maxCandN; candN >= alignedHkWk16; candN -= alignedHkWk16) {
//             if (candM * candN * L0C_DTYPE_BYTE > platformInfo_.l0c_size) {
//                 continue;
//             }
//             blockTiling_ = originConfig;
//             blockTiling_.blockBaseM = static_cast<uint32_t>(candM);
//             blockTiling_.blockBaseN = static_cast<uint32_t>(candN);
//             blockTiling_.blockBaseK = static_cast<uint32_t>(GetBaseK(candM, candN));
//             blockTiling_.dbL0C = (candM * candN * L0C_DTYPE_BYTE * DB_ON <= platformInfo_.l0c_size) ? DB_ON : DB_OFF;
//             SetStepK4SplitMN();
//             if (IsCurBlockL1Invalid()) {
//                 continue;
//             }
//             uint64_t totalCnt = CalTotalCnt();
//             if (totalCnt > platformInfo_.core_num) {
//                 continue;
//             }
//             uint64_t blockArea = blockTiling_.singleCoreM * blockTiling_.singleCoreN;
//             if (totalCnt > bestTotalCnt || (totalCnt == bestTotalCnt && blockArea > bestBlockArea)) {
//                 bestTotalCnt = totalCnt;
//                 bestBlockArea = blockArea;
//                 bestConfig = blockTiling_;
//             }
//         }
//     }
//     blockTiling_ = bestConfig;
// }

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::DoOpTiling()
{
    // 单轮W搬入：splitWo=wo，CalAL1Bound对splitWo==wo走不切分支
    // InitSingleWoSplit();

    // if (!MultiCoreSplitMN()) {
    //     return ge::GRAPH_PARAM_INVALID;
    // }

    // 按stream_k的tiling方式计算tilingdata，然后进一步限制small_shape准入
    InitSplitWOI();
    if (!MultiCoreSplitMN()) {
        return ge::GRAPH_PARAM_INVALID;
    }

    AdjustSmallCaseBaseBlock();
    DoStreamKTiling();

    // 1、通用tiling为满足L1/LOAD3D限制可能切kernel或切W，均破坏“每核单轮搬入”，回退streamk
    if (blockTiling_.isSplitKernelHW || blockTiling_.splitWo != runInfo_.wo) {
        OP_LOGD(opName_,
                "The split kernel[%u] or splitWo[%u] != wo[%u] scenario cannot be admitted small shape tiling.",
                blockTiling_.isSplitKernelHW, blockTiling_.splitWo, runInfo_.wo);
        return ge::GRAPH_PARAM_INVALID;
    }

    // AdjustBaseBlock4FillCore();

    uint64_t totalCnt = CalTotalCnt();
    if (totalCnt > platformInfo_.core_num) {
        OP_LOGD(opName_, "The totalCnt[%u] > core_num[%u] scenario cannot be admitted small shape tiling.", totalCnt,
                platformInfo_.core_num);
        return ge::GRAPH_PARAM_INVALID;
    }

    // kernel精简实现要求singleCoreN==baseN（核内无n子块迭代、fixpipe走Normal单路径）：
    // baseN须为hk*wk*16整倍，否则回退streamk
    if (blockTiling_.blockBaseN % (runInfo_.kh * runInfo_.kw * BLOCK_CUBE) != 0) {
        OP_LOGD(opName_, "The baseN[%u] '%' 16khkw != 0 scenario cannot be admitted small shape tiling.",
                blockTiling_.blockBaseN);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 多块驻留批装载的B侧行对齐前置：wo|baseK保证批首恒行对齐（批内mStartPt=子块j*baseK无漂移、
    // 批窗口patch行数精确）；单块覆盖（kIter==1即baseK>=ho*wo）豁免（mStartPt恒0）。
    // 不满足时回退streamk（通用路径mStartPt=批首%wo+kbIdx*baseK公式含完整漂移处理）
    if (blockTiling_.blockBaseK % runInfo_.wo != 0 &&
        static_cast<uint64_t>(runInfo_.ho) * runInfo_.wo > blockTiling_.blockBaseK) {
        OP_LOGD(opName_,
                "The baseK[%u] '%%' wo[%u] != 0 and multi-chunk scenario cannot be admitted small shape tiling.",
                blockTiling_.blockBaseK, runInfo_.wo);
        return ge::GRAPH_PARAM_INVALID;
    }

    // 小shape专属取值：每核恰好一个基本块、核内batchdout全量。
    // 核间切K：复用DoStreamKTiling的分核结果——streamkType=STREAMK_BATCHDOUT/STREAMK_HWOUT且
    // coreStreamK=2时准入（coreStreamK=core_num/totalCnt=2蕴含totalCnt<=core_num/2，
    // blockDim=usedCoreNum=coreStreamK*totalCnt=2*totalCnt已由其CalcUsedCoreNum算出）。
    // 2个cube核按BATCHDOUT/HWOUT策略各算同一tile的一部分（切分参数singleCoreBatchDout/singleCoreK
    // 已由DoStreamkByBatchDout/DoStreamkByHWout写入tilingData），块尾直接fixpipe到GM随路(atomic)
    // 累加，kernel无vector核间累加；其余场景核间不切K（blockDim=totalCnt）
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK == 2) {
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE_STREAMK;
        OP_LOGD(opName_,
                "SmallShape streamk tiling: streamkType[%u], coreStreamK[%u], singleCoreK[%lu], "
                "singleCoreBatchDout[%lu].",
                blockTiling_.streamkType, blockTiling_.coreStreamK, blockTiling_.singleCoreK,
                blockTiling_.singleCoreBatchDout);
    } else {
        if (blockTiling_.streamkType != NO_STREAMK_CALC) {
            OP_LOGD(opName_, "StreamkType is not NO_STREAMK_CALC scenario cannot be admitted small shape tiling.");
            return ge::GRAPH_PARAM_INVALID;
        }
        blockTiling_.coreBindDirection = TPL_SMALL_SHAPE;
    }
    OP_LOGD(opName_,
            "SmallShape tiling: totalCnt[%lu], usedCoreNum[%u], singleCoreM[%lu], singleCoreN[%lu], "
            "singleCoreK[%lu], singleCoreBatchDout[%lu].",
            totalCnt, blockTiling_.usedCoreNum, blockTiling_.singleCoreM, blockTiling_.singleCoreN,
            blockTiling_.singleCoreK, blockTiling_.singleCoreBatchDout);
    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DBackpropFilterV2SmallShapeTiling::GetTilingKey() const
{
    // DoOpTiling已按DoStreamKTiling结果选模式（TPL_SMALL_SHAPE核间不切K /
    // TPL_SMALL_SHAPE_STREAMK核间切K），GetTilingKey晚于DoOpTiling执行，
    // 直接读coreBindDirection下发对应kernel模板
    const uint64_t tilingKey = GET_TPL_TILING_KEY(blockTiling_.coreBindDirection, 0, 0, TPL_WINOGRAD_DISABLE, 0);
    OP_LOGD(context_->GetNodeName(), "tilingKey is: [%lu] , use small shape tiling", tilingKey);
    return tilingKey;
}

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::GetWorkspaceSize()
{
    // 无streamk尾轮/无确定性计算/无libapi预转置，workspace为0
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = 0;
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2SmallShapeTiling, 7);

} // namespace Conv
} // namespace NN
} // namespace Ops
