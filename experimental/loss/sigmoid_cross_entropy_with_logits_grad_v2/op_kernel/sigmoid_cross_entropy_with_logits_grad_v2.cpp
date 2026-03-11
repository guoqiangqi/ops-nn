#include "sigmoid_cross_entropy_with_logits_grad_v2.h"
#include "sigmoid_cross_entropy_with_logits_grad_v2_tiling_key.h"
#include "adv_api/pad/broadcast.h"
#include <type_traits>

using namespace AscendC;

// -------------------------------------------------------------------------
// 类成员函数实现
// -------------------------------------------------------------------------

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyGrad<T>::Init(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout, 
    GM_ADDR gradient, GM_ADDR weight, GM_ADDR posWeight, 
    SigmoidGradTilingData tiling)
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

    // 1. GM 初始化
    predictGm.SetGlobalBuffer((__gm__ T*)predict + coreOffset, coreLength);
    targetGm.SetGlobalBuffer((__gm__ T*)target + coreOffset, coreLength);
    doutGm.SetGlobalBuffer((__gm__ T*)dout + coreOffset, coreLength);
    gradGm.SetGlobalBuffer((__gm__ T*)gradient + coreOffset, coreLength);

    if (tiling.has_weight) {
        uint32_t weightGmLen = coreLength;
        __gm__ T* weightBase = (__gm__ T*)weight;
        if (tiling.bcast_mode_weight == 1) {
            weightGmLen = 1;
        } else if (tiling.bcast_mode_weight == 2) {
            weightGmLen = tiling.bcast_vec_len_weight;
        } else {
            weightBase = (__gm__ T*)weight + coreOffset;
        }
        weightGm.SetGlobalBuffer(weightBase, weightGmLen);
    }
    if (tiling.has_pos_weight) {
        uint32_t posWeightGmLen = coreLength;
        __gm__ T* posWeightBase = (__gm__ T*)posWeight;
        if (tiling.bcast_mode_pos == 1) {
            posWeightGmLen = 1;
        } else if (tiling.bcast_mode_pos == 2) {
            posWeightGmLen = tiling.bcast_vec_len_pos;
        } else {
            posWeightBase = (__gm__ T*)posWeight + coreOffset;
        }
        posWeightGm.SetGlobalBuffer(posWeightBase, posWeightGmLen);
    }

    // 2. Queue 初始化
    pipe.InitBuffer(inQueuePredict, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueTarget, BUFFER_NUM, tiling.tileLength * sizeof(T));
    pipe.InitBuffer(inQueueDout, BUFFER_NUM, tiling.tileLength * sizeof(T));

    if (tiling.has_weight) {
        pipe.InitBuffer(inQueueWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }
    if (tiling.has_pos_weight) {
        pipe.InitBuffer(inQueuePosWeight, BUFFER_NUM, tiling.tileLength * sizeof(T));
    }

    pipe.InitBuffer(outQueueGrad, BUFFER_NUM, tiling.tileLength * sizeof(T));
    
    // FP32 缓冲
    pipe.InitBuffer(calcBuf, FP32_BUF_NUM * tiling.tileLength * sizeof(float));
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyGrad<T>::Process()
{
    if (coreLength == 0) {
        return;
    }
    for (int32_t i = 0; i < tiling.tileNum; i++) {
        uint32_t curLen = GetCurTileLength(i);
        if (curLen == 0) {
            break;
        }
        CopyIn(i, curLen);
        Compute(i, curLen);
        CopyOut(i, curLen);
    }
}

template<typename T>
__aicore__ inline uint32_t KernelSigmoidCrossEntropyGrad<T>::GetCurTileLength(int32_t index) const
{
    uint32_t offset = static_cast<uint32_t>(index) * tiling.tileLength;
    if (offset >= coreLength) {
        return 0;
    }
    uint32_t remain = coreLength - offset;
    return (remain < tiling.tileLength) ? remain : tiling.tileLength;
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyGrad<T>::CopyIn(int32_t index, uint32_t curLen)
{
    LocalTensor<T> predictLocal = inQueuePredict.AllocTensor<T>();
    DataCopy(predictLocal, predictGm[index * tiling.tileLength], curLen);
    inQueuePredict.EnQue(predictLocal);

    LocalTensor<T> targetLocal = inQueueTarget.AllocTensor<T>();
    DataCopy(targetLocal, targetGm[index * tiling.tileLength], curLen);
    inQueueTarget.EnQue(targetLocal);

    LocalTensor<T> doutLocal = inQueueDout.AllocTensor<T>();
    DataCopy(doutLocal, doutGm[index * tiling.tileLength], curLen);
    inQueueDout.EnQue(doutLocal);

    if (tiling.has_weight) {
        LocalTensor<T> weightLocal = inQueueWeight.AllocTensor<T>();
        if (tiling.bcast_mode_weight == 0) {
            DataCopy(weightLocal, weightGm[index * tiling.tileLength], curLen);
        } else {
            uint32_t vecLen = tiling.bcast_vec_len_weight;
            uint32_t tileStart = coreOffset + static_cast<uint32_t>(index) * tiling.tileLength;
            uint32_t vecOffset = (vecLen == 0) ? 0 : (tileStart % vecLen);
            uint32_t remaining = curLen;
            uint32_t dstOffset = 0;
            uint32_t srcOffset = vecOffset;
            while (remaining > 0) {
                uint32_t chunk = (vecLen == 0) ? 0 : (vecLen - srcOffset);
                if (chunk > remaining) {
                    chunk = remaining;
                }
                if (chunk > 0) {
                    DataCopy(weightLocal[dstOffset], weightGm[srcOffset], chunk);
                }
                remaining -= chunk;
                dstOffset += chunk;
                srcOffset = 0;
                if (vecLen == 0) {
                    break;
                }
            }
        }
        inQueueWeight.EnQue(weightLocal);
    }

    if (tiling.has_pos_weight) {
        LocalTensor<T> posWLocal = inQueuePosWeight.AllocTensor<T>();
        if (tiling.bcast_mode_pos == 0) {
            DataCopy(posWLocal, posWeightGm[index * tiling.tileLength], curLen);
        } else if (tiling.bcast_mode_pos == 1) {
            // scalar: only copy 1 element, broadcast later in Compute
            DataCopyParams copyParams{1, static_cast<uint16_t>(sizeof(T)), 0, 0};
            DataCopyPadParams padParams{true, 0, 0, 0};
            DataCopyPad(posWLocal, posWeightGm[0], copyParams, padParams);
        } else {
            uint32_t vecLen = tiling.bcast_vec_len_pos;
            uint32_t tileStart = coreOffset + static_cast<uint32_t>(index) * tiling.tileLength;
            uint32_t vecOffset = (vecLen == 0) ? 0 : (tileStart % vecLen);
            uint32_t remaining = curLen;
            uint32_t dstOffset = 0;
            uint32_t srcOffset = vecOffset;
            while (remaining > 0) {
                uint32_t chunk = (vecLen == 0) ? 0 : (vecLen - srcOffset);
                if (chunk > remaining) {
                    chunk = remaining;
                }
                if (chunk > 0) {
                    DataCopy(posWLocal[dstOffset], posWeightGm[srcOffset], chunk);
                }
                remaining -= chunk;
                dstOffset += chunk;
                srcOffset = 0;
                if (vecLen == 0) {
                    break;
                }
            }
        }
        inQueuePosWeight.EnQue(posWLocal);
    }
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyGrad<T>::Compute(int32_t index, uint32_t curLen)
{
    LocalTensor<T> xLocal = inQueuePredict.DeQue<T>();
    LocalTensor<T> zLocal = inQueueTarget.DeQue<T>();
    LocalTensor<T> doutLocal = inQueueDout.DeQue<T>();


    LocalTensor<float> calc_fp32 = calcBuf.Get<float>();
    LocalTensor<float> x_fp32 = calc_fp32;
    LocalTensor<float> z_fp32 = calc_fp32[tiling.tileLength];
    LocalTensor<float> tmp_fp32 = calc_fp32[2 * tiling.tileLength];
    LocalTensor<float> tmp2_fp32 = calc_fp32[3 * tiling.tileLength];
    LocalTensor<float> tmp3_fp32 = calc_fp32[4 * tiling.tileLength];
    LocalTensor<float> tmp4_fp32 = calc_fp32[5 * tiling.tileLength];

    // 精度转换
    if constexpr (std::is_same<T, float>::value) {
        DataCopy(x_fp32, xLocal, curLen);
        DataCopy(z_fp32, zLocal, curLen);
    } else {
        Cast(x_fp32, xLocal, RoundMode::CAST_NONE, curLen);
        Cast(z_fp32, zLocal, RoundMode::CAST_NONE, curLen);
    }

    // Sigmoid: y = 1 / (1 + exp(-x))
    Muls(tmp_fp32, x_fp32, -1.0f, curLen);
    Exp(tmp_fp32, tmp_fp32, curLen);
    Adds(tmp_fp32, tmp_fp32, 1.0f, curLen);
    Muls(tmp3_fp32, tmp_fp32, 0.0f, curLen);
    Adds(tmp3_fp32, tmp3_fp32, 1.0f, curLen);
    Div(x_fp32, tmp3_fp32, tmp_fp32, curLen);

    // 梯度计算
    if (tiling.has_pos_weight) {
        if (tiling.bcast_mode_pos == 1) {
            // scalar pos_weight: use local scalar to avoid broadcast crash
            LocalTensor<T> posWLocal = inQueuePosWeight.DeQue<T>();
            float pos_scalar = 0.0f;
            if constexpr (std::is_same<T, float>::value) {
                pos_scalar = posWLocal.GetValue(0);
            } else {
                LocalTensor<float> pos_w_vec_fp32 = tmp2_fp32;
                Cast(pos_w_vec_fp32, posWLocal, RoundMode::CAST_NONE, 1);
                pos_scalar = pos_w_vec_fp32.GetValue(0);
            }
            inQueuePosWeight.FreeTensor(posWLocal);

            Muls(tmp_fp32, z_fp32, pos_scalar, curLen); // tmp = w*z
            Sub(z_fp32, tmp_fp32, z_fp32, curLen);      // z = w*z - z
            Adds(z_fp32, z_fp32, 1.0f, curLen);         // z = w*z - z + 1
            Mul(x_fp32, z_fp32, x_fp32, curLen);        // x = (...) * sigmoid
            Sub(x_fp32, x_fp32, tmp_fp32, curLen);      // x = ... - w*z
        } else {
            LocalTensor<T> posWLocal = inQueuePosWeight.DeQue<T>();
            LocalTensor<float> pos_w_vec_fp32 = tmp2_fp32;
            bool posNeedBroadcast = (tiling.bcast_mode_pos != 0) && (tiling.bcast_vec_len_pos < curLen);
            uint32_t posVecLen = posNeedBroadcast ? tiling.bcast_vec_len_pos : curLen;
            if (tiling.bcast_mode_pos == 2) {
                // pos_weight 已在 CopyIn 中展开到完整长度
                posNeedBroadcast = false;
                posVecLen = curLen;
            }
            if constexpr (std::is_same<T, float>::value) {
                DataCopy(pos_w_vec_fp32, posWLocal, posVecLen);
            } else {
                Cast(pos_w_vec_fp32, posWLocal, RoundMode::CAST_NONE, posVecLen);
            }

            if (!posNeedBroadcast) {
                // grad = ((pos_weight * z - z + 1) * sigmoid - pos_weight * z)
                Mul(tmp_fp32, pos_w_vec_fp32, z_fp32, curLen); // tmp = w*z
            } else {
                if (curLen % posVecLen == 0) {
                    uint32_t repeat = curLen / posVecLen;
                    uint32_t dstShape[2] = {repeat, posVecLen};
                    uint32_t srcShape[2] = {1, posVecLen};
                    Broadcast<float, 2, 0>(tmp_fp32, pos_w_vec_fp32, dstShape, srcShape);
                } else {
                    uint32_t dstShape[1] = {curLen};
                    uint32_t srcShape[1] = {posVecLen};
                    Broadcast<float, 1, 0>(tmp_fp32, pos_w_vec_fp32, dstShape, srcShape);
                }
                Mul(tmp_fp32, tmp_fp32, z_fp32, curLen); // tmp = w*z
            }

            Sub(z_fp32, tmp_fp32, z_fp32, curLen);     // z = w*z - z
            Adds(z_fp32, z_fp32, 1.0f, curLen);        // z = w*z - z + 1
            Mul(x_fp32, z_fp32, x_fp32, curLen);       // x = (...) * sigmoid
            Sub(x_fp32, x_fp32, tmp_fp32, curLen);     // x = ... - w*z

            inQueuePosWeight.FreeTensor(posWLocal);
        }
    } else {
        // grad = sigmoid - z
        Sub(x_fp32, x_fp32, z_fp32, curLen);
    }

    // 乘 Dout
    if constexpr (std::is_same<T, float>::value) {
        DataCopy(z_fp32, doutLocal, curLen);
    } else {
        Cast(z_fp32, doutLocal, RoundMode::CAST_NONE, curLen);
    }
    Mul(x_fp32, x_fp32, z_fp32, curLen);

    // 乘 Weight
    if (tiling.has_weight) {
        LocalTensor<T> wLocal = inQueueWeight.DeQue<T>();
        LocalTensor<float> w_vec_fp32 = tmp2_fp32;
        bool wNeedBroadcast = (tiling.bcast_mode_weight != 0) && (tiling.bcast_vec_len_weight < curLen);
        uint32_t wVecLen = wNeedBroadcast ? tiling.bcast_vec_len_weight : curLen;
        if (tiling.bcast_mode_weight != 0) {
            // weight 已在 CopyIn 中展开到完整长度，计算阶段不再使用 Broadcast
            wNeedBroadcast = false;
            wVecLen = curLen;
        }
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(w_vec_fp32, wLocal, wVecLen);
        } else {
            Cast(w_vec_fp32, wLocal, RoundMode::CAST_NONE, wVecLen);
        }
        if (!wNeedBroadcast) {
            Mul(x_fp32, x_fp32, w_vec_fp32, curLen);
        } else {
            if (wVecLen == 1) {
                uint32_t dstShape[1] = {curLen};
                uint32_t srcShape[1] = {1};
                Broadcast<float, 1, 0>(z_fp32, w_vec_fp32, dstShape, srcShape);
            } else if (curLen % wVecLen == 0) {
                uint32_t repeat = curLen / wVecLen;
                uint32_t dstShape[2] = {repeat, wVecLen};
                uint32_t srcShape[2] = {1, wVecLen};
                Broadcast<float, 2, 0>(z_fp32, w_vec_fp32, dstShape, srcShape);
            } else {
                uint32_t dstShape[1] = {curLen};
                uint32_t srcShape[1] = {wVecLen};
                Broadcast<float, 1, 0>(z_fp32, w_vec_fp32, dstShape, srcShape);
            }
            Mul(x_fp32, x_fp32, z_fp32, curLen);
        }
        inQueueWeight.FreeTensor(wLocal);
    }

    // Reduction
    if (tiling.globalScale != 1.0f) {
        Muls(x_fp32, x_fp32, tiling.globalScale, curLen);
    }

    // 输出
    LocalTensor<T> outLocal = outQueueGrad.AllocTensor<T>();
    if constexpr (std::is_same<T, float>::value) {
        DataCopy(outLocal, x_fp32, curLen);
    } else {
        Cast(outLocal, x_fp32, RoundMode::CAST_NONE, curLen);
    }
    outQueueGrad.EnQue(outLocal);

    inQueuePredict.FreeTensor(xLocal);
    inQueueTarget.FreeTensor(zLocal);
    inQueueDout.FreeTensor(doutLocal);
    (void)tmp2_fp32;
    (void)tmp3_fp32;
    (void)tmp4_fp32;
}

template<typename T>
__aicore__ inline void KernelSigmoidCrossEntropyGrad<T>::CopyOut(int32_t index, uint32_t curLen)
{
    LocalTensor<T> outLocal = outQueueGrad.DeQue<T>();
    DataCopy(gradGm[index * tiling.tileLength], outLocal, curLen);
    outQueueGrad.FreeTensor(outLocal);
}

// -------------------------------------------------------------------------
// 入口函数：使用 TilingKey 进行分发
// -------------------------------------------------------------------------
extern "C" __global__ __aicore__ void sigmoid_cross_entropy_with_logits_grad_v2(
    GM_ADDR predict, GM_ADDR target, GM_ADDR dout, 
    GM_ADDR weight, GM_ADDR posWeight, GM_ADDR gradient, 
    GM_ADDR workspace, GM_ADDR tiling) 
{
    GET_TILING_DATA(tiling_data, tiling);


    // 使用 tiling_key.h 中定义的宏替代硬编码的数字
    if (tiling_data.dtype_enum == TILING_KEY_FLOAT) {
        KernelSigmoidCrossEntropyGrad<float> op;
        op.Init(predict, target, dout, gradient, weight, posWeight, tiling_data);
        op.Process();
    } else if (tiling_data.dtype_enum == TILING_KEY_BFLOAT16) {
        KernelSigmoidCrossEntropyGrad<bfloat16_t> op;
        op.Init(predict, target, dout, gradient, weight, posWeight, tiling_data);
        op.Process();
    } else {
        // 默认为 TILING_KEY_HALF
        KernelSigmoidCrossEntropyGrad<half> op;
        op.Init(predict, target, dout, gradient, weight, posWeight, tiling_data);
        op.Process();
    }
}