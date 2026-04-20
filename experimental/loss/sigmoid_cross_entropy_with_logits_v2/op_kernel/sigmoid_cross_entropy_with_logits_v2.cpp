/**
 * CANN Open Software License Agreement Version 2.0

 * This CANN Open Software License Agreement Version 2.0 (hereinafter referred to as this "Agreement") is a legal
 agreement between you and Huawei, and it governs your use, modification, or distribution of CANN Open Software
 (hereinafter referred to as "Software"). Please read this Agreement carefully.

 * If you are entering into this Agreement on behalf of a company or other legal entity, you represent that you have the
 legal authority to bind that entity to this Agreement, in which case "you" will mean the entity you represent.

 * BY DOWNLOADING, INSTALLING, OR USING THE SOFTWARE, YOU AGREE YOU HAVE FULLY UNDERSTOOD AND ACCEPTED THE TERMS
 CONTAINED HEREIN. IF YOU DO NOT AGREE TO ANY OF THE TERMS OF THIS AGREEMENT, OR IF YOU DO NOT QUALIFY FOR AGREEING TO
 THIS AGREEMENT, YOU ARE NOT AUTHORIZED TO AND SHALL NOT DOWNLOAD, INSTALL, OR MAKE ANY USE OF THE SOFTWARE.

 * 1. Definition

 * 1.1   Software means the APIs, source code files, binaries, and related documents of Compute Architecture for Neural
 Networks("CANN") that are licensable by Huawei, and provided and licensed under this Agreement.

 * 1.2   Huawei AI Processors mean AI chipsets (i) branded with "Ascend", "Kirin"," Yueying" or other brands owned or
 controlled by Huawei; or (ii) manufactured (including have manufactured), supplied (including have supplied) or
 designed (including have designed) by Huawei.

 * 2.  Grant of Intellectual Property Rights
 * 2.1 Subject to the terms and conditions of this Agreement, including your full compliance thereof, Huawei hereby
 grants you a limited, worldwide, royalty-free, non-transferable, non-sublicensable, and revocable license for you to
 (i) download, use, modify, integrate, and distribute the Software or its derivative works for the purpose of developing
 software solely for use in systems with Huawei AI Processors and/or Software, and (ii) distribute any software
 developed based upon Software and/or its derivative works solely for use in systems with Huawei AI Processors and/or
 Software.

 * 3.  Restrictions
 * 3.1 You are not authorized to, and shall not use, modify, or distribute this Software or its derivative works for any
 other purposes than those expressly permitted by this Agreement. You shall not make any use of the Software or its
 derivative works to develop or distribute any software for use in systems with processors other than Huawei AI
 Processors. All rights not expressly granted herein are expressly reserved by Huawei.

 * 3.2 You are not authorized to, and shall not remove, obscure, or alter any copyright or other notices in this
 Software or any part of it.

 * 3.3 Distribution Restrictions
 * You may distribute the Software or its derivative works in any medium, whether in source or executable forms, for the
 purpose stipulated in Section 2; provided that you provide recipients with a copy of this Agreement, and retain all
 notices in the Software.

 * 4. Disclaimer of Warranty and Limitation of Liability
 * THE SOFTWARE IS PROVIDED WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED. IN NO EVENT SHALL HUAWEI OR ANY
 OTHER COPYRIGHT HOLDER BE LIABLE TO YOU FOR ANY DAMAGES, INCLUDING, BUT NOT LIMITED TO ANY DIRECT, OR INDIRECT, SPECIAL
 OR CONSEQUENTIAL DAMAGES ARISING FROM YOUR USE OR INABILITY TO USE THE SOFTWARE, IN WHOLE OR IN PART, NO MATTER HOW IT
 IS CAUSED OR THE LEGAL THEORY IT IS BASED ON, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

 * 5. Termination
 * 5.1 This Agreement will continue to apply until terminated by either you or Huawei as described below:
 * a．You may terminate this Agreement by ceasing your use of the Software;
 * b.  Huawei may at any time, terminate this Agreement if: (i) you fail to comply with any term of this Agreement; or
 (ii) you directly or indirectly initiate any legal proceeding against any individual or entity by alleging that the
 Software or any part of it infringes your intellectual property rights.
 * 5.2 By termination, all the rights granted to you under this Agreement are terminated, and you shall cease to use and
 delete this Software or any derivative works immediately.All rights granted to you under this Agreement shall hereby be
 void ab initio in the event of termination in accordance with Section 5.1. b above. Huawei reserves the right to pursue
 any and all legal remedies available to enforce the terms and conditions of this Agreement or to protect Huawei’s
 intellectual property rights for such breach or violation. All provisions shall survive the termination of this
 Agreement except for Section 2 and Section 3.3.

 * 6. MISCELLANEOUS
 * If the application of any provision of this Agreement to any particular facts or circumstances is held to be invalid
 or unenforceable by a court of competent jurisdiction, then (a) the validity and enforceability of such provision as
 applied to any other particular facts or circumstances and the validity of other provisions of this Agreement shall not
 in any way be affected or impaired thereby and (b) such provision shall be enforced to the maximum extent possible so
 as to affect the intent of the you and Huawei and reformed without further action by you and Huawei to the extent
 necessary to make such provision valid and enforceable.

 * END OF THE TERMS AND CONDITIONS
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_v2.cpp
 * \brief
 */

#include "sigmoid_cross_entropy_with_logits_v2.h"
#include "sigmoid_cross_entropy_with_logits_v2_tiling_key.h"
#include <type_traits>

using namespace AscendC;

// -------------------------------------------------------------------------
// 类成员函数实现
// -------------------------------------------------------------------------

template <typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsV2<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR weight, GM_ADDR posWeight, GM_ADDR loss,
    SigmoidCrossEntropyWithLogitsV2TilingData tiling)
{
    this->tiling = tiling;
    coreOffset = tiling.tileNum * tiling.tileLength * GetBlockIdx();
    uint32_t coreCapacity = tiling.tileNum * tiling.tileLength;
    if (coreOffset >= tiling.totalLength) {
        coreLength = 0;
    } else {
        uint32_t remaining = tiling.totalLength - coreOffset;
        coreLength = (remaining < coreCapacity) ? remaining : coreCapacity;
    }

    predictGm.SetGlobalBuffer((__gm__ T*)predict + coreOffset, coreLength);
    targetGm.SetGlobalBuffer((__gm__ T*)target + coreOffset, coreLength);
    lossGm.SetGlobalBuffer((__gm__ float*)loss + coreOffset, coreLength);

    if (tiling.has_weight) {
        weightGm.SetGlobalBuffer((__gm__ T*)weight + coreOffset, coreLength);
    }

    if (tiling.has_pos_weight) {
        posWeightGm.SetGlobalBuffer((__gm__ T*)posWeight + coreOffset, coreLength);
    }

    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tiling.tileLength * sizeof(T));
    if (tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    if (tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    pipe.InitBuffer(outQueueLoss, BUFFER_NUM, tiling.tileLength * sizeof(float));

    pipe.InitBuffer(calcBuf, FP32_BUF_NUM * tiling.tileLength * sizeof(float));
}

template <typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsV2<T>::Process()
{
    if (coreLength == 0) {
        return;
    }
    for (int32_t i = 0; i < static_cast<int32_t>(tiling.tileNum); i++) {
        uint32_t curLen = GetCurTileLength(i);
        if (curLen == 0) {
            break;
        }
        CopyIn(i, curLen);
        Compute(i, curLen);
        CopyOut(i, curLen);
    }
}

template <typename T>
__aicore__ inline uint32_t KernelSigmoidCrossEntropyWithLogitsV2<T>::GetCurTileLength(int32_t index) const
{
    uint32_t offset = static_cast<uint32_t>(index) * tiling.tileLength;
    if (offset >= coreLength) {
        return 0;
    }
    uint32_t remain = coreLength - offset;
    return (remain < tiling.tileLength) ? remain : tiling.tileLength;
}

template <typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsV2<T>::CopyIn(int32_t index, uint32_t curLen)
{
    bool fullTile = (curLen == tiling.tileLength);
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    LocalTensor<T> predictLocal = inQueuePredict.AllocTensor<T>();
    if (fullTile) {
        DataCopy(predictLocal, predictGm[index * tiling.tileLength], curLen);
    } else {
        DataCopyPad(predictLocal, predictGm[index * tiling.tileLength], copyParams, padParams);
    }
    inQueuePredict.EnQue(predictLocal);

    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();
    if (fullTile) {
        DataCopy(targetLocal, targetGm[index * tiling.tileLength], curLen);
    } else {
        DataCopyPad(targetLocal, targetGm[index * tiling.tileLength], copyParams, padParams);
    }
    inQueueTarget.EnQue(targetLocal);

    if (tiling.has_weight) {
        LocalTensor<T> weightLocal = inQueueWeight.AllocTensor<T>();
        if (fullTile) {
            DataCopy(weightLocal, weightGm[index * tiling.tileLength], curLen);
        } else {
            DataCopyPad(weightLocal, weightGm[index * tiling.tileLength], copyParams, padParams);
        }
        inQueueWeight.EnQue(weightLocal);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> posWLocal = inQueuePosWeight.AllocTensor<T>();
        if (fullTile) {
            DataCopy(posWLocal, posWeightGm[index * tiling.tileLength], curLen);
        } else {
            DataCopyPad(posWLocal, posWeightGm[index * tiling.tileLength], copyParams, padParams);
        }
        inQueuePosWeight.EnQue(posWLocal);
    }
}

template <typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsV2<T>::Compute(int32_t index, uint32_t curLen)
{
    uint32_t procLen = (curLen + 15U) & (~15U);
    if (procLen > tiling.tileLength) {
        procLen = tiling.tileLength;
    }
    if (procLen == 0) {
        return;
    }

    LocalTensor<T> predictLocal = inQueuePredict.DeQue<T>();
    LocalTensor<T> targetLocal = inQueueTarget.DeQue<T>();

    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32 = calc_fp32;
    LocalTensor<float> y_fp32 = calc_fp32[tiling.tileLength];
    LocalTensor<float> tmp1 = calc_fp32[2 * tiling.tileLength];
    LocalTensor<float> tmp2 = calc_fp32[3 * tiling.tileLength];
    LocalTensor<float> tmp3 = calc_fp32[4 * tiling.tileLength];
    LocalTensor<float> tmp4 = calc_fp32[5 * tiling.tileLength];

    if constexpr (std::is_same<T, float>::value) {
        DataCopy(x_fp32, predictLocal, procLen);
        DataCopy(y_fp32, targetLocal, procLen);
    } else {
        Cast(x_fp32, predictLocal, RoundMode::CAST_NONE, procLen);
        Cast(y_fp32, targetLocal, RoundMode::CAST_NONE, procLen);
    }

    // max_val = max(-predict, 0)
    Muls(tmp1, x_fp32, -1.0f, procLen);
    Maxs(tmp2, tmp1, 0.0f, procLen);

    // max_val + ln(exp(-max_val) + exp(-predict - max_val))
    Muls(tmp3, tmp2, -1.0f, procLen);
    Exp(tmp4, tmp3, procLen);
    Sub(tmp3, tmp3, x_fp32, procLen);
    Exp(tmp3, tmp3, procLen);
    Add(tmp4, tmp4, tmp3, procLen);
    Ln(tmp4, tmp4, procLen);
    Add(tmp4, tmp4, tmp2, procLen);

    // (1 - target) * predict
    Muls(tmp1, y_fp32, -1.0f, procLen);
    Adds(tmp1, tmp1, 1.0f, procLen);
    Mul(tmp1, tmp1, x_fp32, procLen);

    LocalTensor<T> posWLocal;
    bool hasPosWeight = (tiling.has_pos_weight != 0);
    if (hasPosWeight) {
        posWLocal = inQueuePosWeight.DeQue<T>();
        LocalTensor<float> pos_w_vec_fp32 = tmp3;
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(pos_w_vec_fp32, posWLocal, procLen);
        } else {
            Cast(pos_w_vec_fp32, posWLocal, RoundMode::CAST_NONE, procLen);
        }
        // Keep arithmetic order consistent with golden:
        // (pos_w * target + (1 - target)) * log_term
        Mul(pos_w_vec_fp32, pos_w_vec_fp32, y_fp32, procLen);
        Muls(tmp2, y_fp32, -1.0f, procLen);
        Adds(tmp2, tmp2, 1.0f, procLen);
        Add(pos_w_vec_fp32, pos_w_vec_fp32, tmp2, procLen);
        Mul(pos_w_vec_fp32, pos_w_vec_fp32, tmp4, procLen);
        Add(tmp1, tmp1, pos_w_vec_fp32, procLen);
    } else {
        Add(tmp1, tmp1, tmp4, procLen);
    }

    LocalTensor<T> wLocal;
    bool hasWeight = (tiling.has_weight != 0);
    if (hasWeight) {
        wLocal = inQueueWeight.DeQue<T>();
        LocalTensor<float> w_vec_fp32 = tmp2;
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(w_vec_fp32, wLocal, procLen);
        } else {
            Cast(w_vec_fp32, wLocal, RoundMode::CAST_NONE, procLen);
        }
        Mul(tmp1, tmp1, w_vec_fp32, procLen);
    }

    LocalTensor<float> outLocal = outQueueLoss.AllocTensor<float>();
    DataCopy(outLocal, tmp1, procLen);
    outQueueLoss.EnQue(outLocal);

    if (hasPosWeight) {
        inQueuePosWeight.FreeTensor(posWLocal);
    }
    if (hasWeight) {
        inQueueWeight.FreeTensor(wLocal);
    }

    inQueuePredict.FreeTensor(predictLocal);
    inQueueTarget.FreeTensor(targetLocal);
}

template <typename T>
__aicore__ inline void KernelSigmoidCrossEntropyWithLogitsV2<T>::CopyOut(int32_t index, uint32_t curLen)
{
    LocalTensor<float> outLocal = outQueueLoss.DeQue<float>();
    if (curLen == tiling.tileLength) {
        DataCopy(lossGm[index * tiling.tileLength], outLocal, curLen);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(float)), 0, 0, 0};
        DataCopyPad(lossGm[index * tiling.tileLength], outLocal, copyParams);
    }
    outQueueLoss.FreeTensor(outLocal);
}

// -------------------------------------------------------------------------
// 入口函数：使用 TilingKey 进行分发
// -------------------------------------------------------------------------
extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR weight, GM_ADDR posWeight, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    if (tiling_data.dtype_enum == TILING_KEY_FLOAT) {
        KernelSigmoidCrossEntropyWithLogitsV2<float> op;
        op.Init(predict, target, weight, posWeight, loss, tiling_data);
        op.Process();
    } else if (tiling_data.dtype_enum == TILING_KEY_BFLOAT16) {
        KernelSigmoidCrossEntropyWithLogitsV2<bfloat16_t> op;
        op.Init(predict, target, weight, posWeight, loss, tiling_data);
        op.Process();
    } else {
        KernelSigmoidCrossEntropyWithLogitsV2<half> op;
        op.Init(predict, target, weight, posWeight, loss, tiling_data);
        op.Process();
    }
}
