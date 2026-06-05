/**
 * @file softmax_cross_entropy_with_logits.cpp
 * @brief Kernel implementation
 * @copyright Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
 /**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t UB_BUF_SIZE = 224 * 1024;

struct SoftmaxCrossEntropyWithLogitsTilingData {
    uint32_t batchSize;
    uint32_t numClasses;
    uint32_t blockBatchLen;
    uint32_t dtypeSize;
    uint32_t tileLen;
    uint32_t needTile;
    uint32_t isNCHW;
};

extern "C" __global__ __aicore__ void softmax_cross_entropy_with_logits(
    GM_ADDR input_features,
    GM_ADDR input_labels,
    GM_ADDR loss,
    SoftmaxCrossEntropyWithLogitsTilingData tiling)
{
    const int32_t blockIdx = GetBlockIdx();
    const int32_t batchSize = static_cast<int32_t>(tiling.batchSize);
    const int32_t numClasses = static_cast<int32_t>(tiling.numClasses);
    const int32_t blockBatchLen = static_cast<int32_t>(tiling.blockBatchLen);
    const int32_t tileLen = static_cast<int32_t>(tiling.tileLen);
    const int32_t needTile = static_cast<int32_t>(tiling.needTile);
    const int32_t dtypeSize = static_cast<int32_t>(tiling.dtypeSize);

    const int32_t batchStart = blockIdx * blockBatchLen;
    int32_t batchEnd = batchStart + blockBatchLen;
    if (batchEnd > batchSize) batchEnd = batchSize;
    if (batchStart >= batchSize) return;

    TPipe pipe;
    TBuf<QuePosition::VECCALC> calcBuf;
    pipe.InitBuffer(calcBuf, UB_BUF_SIZE);
    LocalTensor<half> ubBuf = calcBuf.Get<half>(UB_BUF_SIZE / sizeof(half));

    const int32_t vecAlign = 16;
    const int32_t singleTileHalf = tileLen;
    int32_t featBufOff = 0;
    int32_t labelsBufOff = featBufOff + singleTileHalf + vecAlign;

    for (int32_t b = batchStart; b < batchEnd; ++b) {
        const int64_t sampleOffset = static_cast<int64_t>(b) * numClasses * dtypeSize;

        float xMax = -3.402823e+38f;
        float sumExp = 0.0f;

        if (needTile == 0) {
            if (dtypeSize == 2) {
                LocalTensor<half> featBuf = ubBuf[featBufOff];
                DataCopy(featBuf, reinterpret_cast<__gm__ half*>(input_features + sampleOffset), numClasses);
                for (int32_t i = 0; i < numClasses; ++i) {
                    float val = static_cast<float>(featBuf.GetValue(i));
                    if (val > xMax) xMax = val;
                }
                for (int32_t i = 0; i < numClasses; ++i) {
                    float val = static_cast<float>(featBuf.GetValue(i)) - xMax;
                    sumExp += Exp(val);
                }
            } else {
                LocalTensor<float> featBuf = ubBuf.ReinterpretCast<float>()[featBufOff];
                DataCopy(featBuf, reinterpret_cast<__gm__ float*>(input_features + sampleOffset), numClasses);
                for (int32_t i = 0; i < numClasses; ++i) {
                    float val = featBuf.GetValue(i);
                    if (val > xMax) xMax = val;
                }
                for (int32_t i = 0; i < numClasses; ++i) {
                    float val = featBuf.GetValue(i) - xMax;
                    sumExp += Exp(val);
                }
            }
        } else {
            for (int32_t t = 0; t < numClasses; t += tileLen) {
                int32_t curLen = (t + tileLen > numClasses) ? (numClasses - t) : tileLen;
                const int64_t curOffset = sampleOffset + static_cast<int64_t>(t) * dtypeSize;
                if (dtypeSize == 2) {
                    LocalTensor<half> featBuf = ubBuf[featBufOff];
                    DataCopy(featBuf, reinterpret_cast<__gm__ half*>(input_features + curOffset), curLen);
                    for (int32_t i = 0; i < curLen; ++i) {
                        float val = static_cast<float>(featBuf.GetValue(i));
                        if (val > xMax) xMax = val;
                    }
                    for (int32_t i = 0; i < curLen; ++i) {
                        float val = static_cast<float>(featBuf.GetValue(i)) - xMax;
                        sumExp += Exp(val);
                    }
                } else {
                    LocalTensor<float> featBuf = ubBuf.ReinterpretCast<float>()[featBufOff];
                    DataCopy(featBuf, reinterpret_cast<__gm__ float*>(input_features + curOffset), curLen);
                    for (int32_t i = 0; i < curLen; ++i) {
                        float val = featBuf.GetValue(i);
                        if (val > xMax) xMax = val;
                    }
                    for (int32_t i = 0; i < curLen; ++i) {
                        float val = featBuf.GetValue(i) - xMax;
                        sumExp += Exp(val);
                    }
                }
            }
        }

        float logSumExp = Ln(sumExp) + xMax;
        float sampleLoss = 0.0f;

        if (needTile == 0) {
            if (dtypeSize == 2) {
                LocalTensor<half> featBuf = ubBuf[featBufOff];
                LocalTensor<half> labelsBuf = ubBuf[labelsBufOff];
                DataCopy(labelsBuf, reinterpret_cast<__gm__ half*>(input_labels + sampleOffset), numClasses);
                for (int32_t i = 0; i < numClasses; ++i) {
                    float feat = static_cast<float>(featBuf.GetValue(i));
                    float label = static_cast<float>(labelsBuf.GetValue(i));
                    sampleLoss += label * (feat - logSumExp);
                }
            } else {
                LocalTensor<float> featBuf = ubBuf.ReinterpretCast<float>()[featBufOff];
                LocalTensor<float> labelsBuf = ubBuf.ReinterpretCast<float>()[labelsBufOff];
                DataCopy(labelsBuf, reinterpret_cast<__gm__ float*>(input_labels + sampleOffset), numClasses);
                for (int32_t i = 0; i < numClasses; ++i) {
                    float feat = featBuf.GetValue(i);
                    float label = labelsBuf.GetValue(i);
                    sampleLoss += label * (feat - logSumExp);
                }
            }
        } else {
            for (int32_t t = 0; t < numClasses; t += tileLen) {
                int32_t curLen = (t + tileLen > numClasses) ? (numClasses - t) : tileLen;
                const int64_t curOffset = sampleOffset + static_cast<int64_t>(t) * dtypeSize;
                if (dtypeSize == 2) {
                    LocalTensor<half> featBuf = ubBuf[featBufOff];
                    LocalTensor<half> labelsBuf = ubBuf[labelsBufOff];
                    DataCopy(featBuf, reinterpret_cast<__gm__ half*>(input_features + curOffset), curLen);
                    DataCopy(labelsBuf, reinterpret_cast<__gm__ half*>(input_labels + curOffset), curLen);
                    for (int32_t i = 0; i < curLen; ++i) {
                        float feat = static_cast<float>(featBuf.GetValue(i));
                        float label = static_cast<float>(labelsBuf.GetValue(i));
                        sampleLoss += label * (feat - logSumExp);
                    }
                } else {
                    LocalTensor<float> featBuf = ubBuf.ReinterpretCast<float>()[featBufOff];
                    LocalTensor<float> labelsBuf = ubBuf.ReinterpretCast<float>()[labelsBufOff];
                    DataCopy(featBuf, reinterpret_cast<__gm__ float*>(input_features + curOffset), curLen);
                    DataCopy(labelsBuf, reinterpret_cast<__gm__ float*>(input_labels + curOffset), curLen);
                    for (int32_t i = 0; i < curLen; ++i) {
                        float feat = featBuf.GetValue(i);
                        float label = labelsBuf.GetValue(i);
                        sampleLoss += label * (feat - logSumExp);
                    }
                }
            }
        }

        sampleLoss = -sampleLoss;

        const int64_t lossOffset = static_cast<int64_t>(b) * dtypeSize;
        if (dtypeSize == 2) {
            reinterpret_cast<__gm__ half*>(loss)[lossOffset / sizeof(half)] = static_cast<half>(sampleLoss);
        } else {
            reinterpret_cast<__gm__ float*>(loss)[lossOffset / sizeof(float)] = sampleLoss;
        }
    }
}
