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
constexpr uint64_t WORKSPACE_PIECE_NUM = 2; // N>2切K确定性归约的workspace份数（对齐stream_k模板口径）
constexpr uint32_t STREAMK_BATCHDOUT = 1; // 与stream_k模板同名口径（KB条目streamkType判别）
constexpr uint32_t STREAMK_HWOUT = 2;
} // namespace

bool Conv3DBackpropFilterV2SmallShapeTiling::CheckSmallShapeAttrs() const
{
    if (runInfo_.groups != 1) {
        return false;
    }
    // H/W向pad准入放宽至≤1：kernel B侧经load3d padList虚拟零行（左右=padL/padR、顶部按批钳位、
    // 底部=255兼容值）+ 钳位装载支持；D向pad保持为0（dinIdx=oIdx+dkIdx恒有效，无须跳过逻辑）
    if (runInfo_.pad_f != 0 || runInfo_.pad_b != 0 || runInfo_.pad_u > 1 || runInfo_.pad_d > 1 || runInfo_.pad_l > 1 ||
        runInfo_.pad_r > 1) {
        return false;
    }
    // H/W向stride准入放宽至≤2：kernel经load3d strideH/W硬件strided walk（与通用路径同机制），
    // B侧行跨度按stride折算（GetHiCal预算公式stride感知，L1校验自动成立）；D向stride保持为1
    if (runInfo_.stride_d != 1 || runInfo_.stride_h > 2 || runInfo_.stride_w > 2) {
        return false;
    }
    if (runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1) {
        return false;
    }
    // H向窗口整行退化排除：kh==1且有H向pad时首/末批窗口全落padding（实装行数为0），无法装载
    if (runInfo_.kh == 1 && (runInfo_.pad_u != 0 || runInfo_.pad_d != 0)) {
        return false;
    }
    // 核内无GM累加，L0C累加精度门控按“每核累加量<=阈值”精确校验（DoOpTiling在DoStreamKTiling
    // 切分后执行）；此处仅按最优切分N=core_num做粗过滤，大K（如bd*howo=262144切N=64每核4096）
    // 不再整体拦截，由切K模板分满核承接
    uint64_t addAxisSize = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * runInfo_.ho * runInfo_.wo;
    if (addAxisSize > static_cast<uint64_t>(platformInfo_.core_num) * SMALL_SHAPE_ADD_THRESHOLD) {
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
    // 知识库优先（与stream_k模板一致）：命中后直接下发KB条目的tiling与kernel模板（coreBindDirection），
    // 避免小shape准入抢占后丢失知识库调优结果
    if (Conv3DDWV2BasicBlockTilingArch35::GetTilingFromRepo()) {
        OP_LOGD(opName_, "Conv3DBackpropFilterV2 AscendC: get tiling from knowledge_tiling success.");
        blockTiling_.coreNum = platformInfo_.core_num;
        // KB回填usedCoreNum（host用于SetBlockDim）：小shape模板blockDim必须等于
        // totalCnt(不切K)或N*totalCnt(切K，N=条目切分参数推导的有效分核数)，缺省0会回退
        // coreNum=64，多出的无活核导致新模板kernel越界/同步失败；老条目(cbd=STREAM_K)不受
        // 影响，保持coreNum回退。translate只回填dwt.*，blockTiling_.singleCoreM/N需先同步，
        // CalTotalCnt才正确。N推导与kernel侧CalStreamkCoreNum同一口径：
        //   BATCHDOUT: Ceil(batch*dout/singleCoreBatchDout)；HWOUT: Ceil(ho*wo/singleCoreK)
        blockTiling_.singleCoreM = tilingData_.dwTiling.singleCoreM;
        blockTiling_.singleCoreN = tilingData_.dwTiling.singleCoreN;
        if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE_STREAMK) {
            uint64_t streamkCoreNum = 2; // 老cbd=5条目（N=2）/切分参数异常时的兼容缺省
            if (tilingData_.dwTiling.streamkType == STREAMK_HWOUT && tilingData_.dwTiling.singleCoreK != 0) {
                streamkCoreNum = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.ho) * runInfo_.wo,
                                                    static_cast<uint64_t>(tilingData_.dwTiling.singleCoreK));
            } else if (tilingData_.dwTiling.streamkType == STREAMK_BATCHDOUT &&
                       tilingData_.dwTiling.singleCoreBatchDout != 0) {
                streamkCoreNum = Ops::Base::CeilDiv(static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout,
                                                    static_cast<uint64_t>(tilingData_.dwTiling.singleCoreBatchDout));
            }
            blockTiling_.usedCoreNum = static_cast<uint32_t>(streamkCoreNum * CalTotalCnt());
        } else if (blockTiling_.coreBindDirection == TPL_SMALL_SHAPE) {
            blockTiling_.usedCoreNum = static_cast<uint32_t>(CalTotalCnt());
        }
        OP_LOGD(opName_, "KB restore usedCoreNum[%u], singleCoreM[%u], singleCoreN[%u], cbd[%u].",
                blockTiling_.usedCoreNum, blockTiling_.singleCoreM, blockTiling_.singleCoreN,
                blockTiling_.coreBindDirection);
        PrintBasickBlockTilingData();
        isGetTilingFromRepo = true;
        return ge::GRAPH_SUCCESS;
    }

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

    // wo|baseK准入已放开：kernel侧驻留批按LCM(wo,16)向下钳位（批首恒wo对齐且16对齐），
    // span<LCM的角落场景批长按行尾钳位，walk起点/批行数公式含漂移项（见small_shape模块）

    // 小shape专属取值：每核恰好一个基本块、核内batchdout全量。
    // 核间切K：复用DoStreamKTiling的分核结果——streamkType=STREAMK_BATCHDOUT/STREAMK_HWOUT且
    // coreStreamK>=2时准入（DoStreamkBy*已将coreStreamK收敛为有效分核数N=Ceil(bd/sCBD)或
    // Ceil(ho/N')*wo对应的K段数，且N=floor(core_num/totalCnt)蕴含blockDim=usedCoreNum=
    // N*totalCnt<=core_num，已由其CalcUsedCoreNum算出）。N个cube核按BATCHDOUT/HWOUT策略各算
    // 同一tile的一部分（切分参数singleCoreBatchDout/singleCoreK已由DoStreamkByBatchDout/
    // DoStreamkByHWout写入tilingData）：
    //   N<=2：块尾直接fixpipe到GM随路(atomic)累加（N=2两加数对零基可交换，逐位确定），无workspace；
    //   N>=3：各核落盘workspace本核slot，AIV按固定slot顺序归约出y（确定性，见small_shape模块），
    //         GetWorkspaceSize按N>2分配
    // 其余场景核间不切K（blockDim=totalCnt）
    // L0C累加精度精确门控（每核累加量<=阈值，粗过滤见CheckSmallShapeAttrs）：切K时每核只累加
    // 本核切分轴份额（HWOUT=bd*singleCoreK、BATCHDOUT=singleCoreBatchDout*ho*wo），大K切N分
    // 满核后每核份额<<全量（如262144切N=64每核4096）不再拦截；不切K/切分份额超阈值回退stream_k
    const uint64_t howo = static_cast<uint64_t>(runInfo_.ho) * runInfo_.wo;
    uint64_t perCoreAddAxis = static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * howo;
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK >= 2) {
        perCoreAddAxis = (blockTiling_.streamkType == STREAMK_HWOUT)
                             ? static_cast<uint64_t>(runInfo_.batch) * runInfo_.dout * blockTiling_.singleCoreK
                             : blockTiling_.singleCoreBatchDout * howo;
    }
    if (perCoreAddAxis > SMALL_SHAPE_ADD_THRESHOLD) {
        OP_LOGD(opName_, "The perCoreAddAxis[%lu] > threshold[%lu] scenario cannot be admitted small shape tiling.",
                perCoreAddAxis, SMALL_SHAPE_ADD_THRESHOLD);
        return ge::GRAPH_PARAM_INVALID;
    }
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK >= 2) {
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
    // 知识库命中时tiling参数与kernel模板完全由KB条目决定，key编码与stream_k模板一致
    //（isSplitKernelHW/groupEnlarge取KB条目实际值，不恒为0）
    if (isGetTilingFromRepo) {
        return Conv3DDWV2BasicBlockTilingArch35::GetTilingKey();
    }
    // DoOpTiling已按DoStreamKTiling结果选模式（TPL_SMALL_SHAPE核间不切K /
    // TPL_SMALL_SHAPE_STREAMK核间切K），GetTilingKey晚于DoOpTiling执行，
    // 直接读coreBindDirection下发对应kernel模板
    const uint64_t tilingKey = GET_TPL_TILING_KEY(blockTiling_.coreBindDirection, 0, 0, TPL_WINOGRAD_DISABLE, 0);
    OP_LOGD(context_->GetNodeName(), "tilingKey is: [%lu] , use small shape tiling", tilingKey);
    return tilingKey;
}

ge::graphStatus Conv3DBackpropFilterV2SmallShapeTiling::GetWorkspaceSize()
{
    // 知识库命中时KB条目可能走streamk核间累加路径，workspace对齐stream_k模板
    if (isGetTilingFromRepo) {
        return Conv3DBackpropFilterV2StreamKTiling::GetWorkspaceSize();
    }
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = 0;
    // N>2切K：各核部分和落盘workspace+AIV固定顺序归约（逐位确定），对齐stream_k模板口径
    // （2*coreNum*l0c；实际kernel侧仅用blockDim个L0C/4大小的slot，余量为口径冗余）
    if (blockTiling_.streamkType != NO_STREAMK_CALC && blockTiling_.coreStreamK > 2) {
        workspaces[0] += WORKSPACE_PIECE_NUM * blockTiling_.coreNum * platformInfo_.l0c_size;
    }
    if (IsSocVersion960()) {
        workspaces[0] += WORKSIZE;
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropFilterV2", Conv3DBackpropFilterV2SmallShapeTiling, 7);

} // namespace Conv
} // namespace NN
} // namespace Ops
