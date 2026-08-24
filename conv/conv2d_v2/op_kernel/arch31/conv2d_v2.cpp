/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "conv2d_v2_tiling_data.h"
#include <stddef.h>

using namespace AscendC;
using namespace conv2d_v2_tiling;

namespace {
constexpr uint16_t TILE = 16;
constexpr uint16_t M_BLOCK = 128;
constexpr uint16_t PATCH_K_BLOCK = 128;
constexpr uint16_t PATCH_ROW_CHUNK = 4;
constexpr uint32_t TILE_ELEMS = TILE * TILE;
constexpr uint32_t TILE_BYTES = TILE_ELEMS * sizeof(half);
constexpr uint32_t OUTPUT_BLOCK_ELEMS = M_BLOCK * TILE;
constexpr uint32_t OUTPUT_BLOCK_BYTES = OUTPUT_BLOCK_ELEMS * sizeof(half);
constexpr uint32_t L1_BYTES = 512U * 1024U;
constexpr uint32_t UB_BYTES = 120U * 1024U;
constexpr uint32_t ALIGNED_NCHW_F16_PROFILE = 1U;
constexpr uint32_t GROUPED_CTAIL_BIAS_NCHW_F16_PROFILE = 2U;
constexpr uint32_t ALIGNED_NHWC_HWCN_F16_PROFILE = 3U;
constexpr uint32_t DEPTHWISE_BIAS_NCHW_F16_PROFILE = 4U;
constexpr uint32_t KSPLIT_NCHW_F16_PROFILE = 5U;
constexpr uint32_t PATCH_PROJECTION_NCHW_F16_PROFILE = 6U;
constexpr uint32_t BIAS_TRANSFER_ELEMS = 32U;
constexpr uint32_t OFFSET_X_HALF =
    offsetof(Conv2DV2TilingDataPod, offsetX) / sizeof(half);
constexpr uint32_t TILING_POD_HALFS =
    sizeof(Conv2DV2TilingDataPod) / sizeof(half);
constexpr IsResetLoad3dConfig LOAD3D_PROFILE_CONFIG = {true, true};
}

template <bool LARGE_SPATIAL, bool NHWC = false,
          bool OUTPUT_M_TAIL = false, bool INPUT_SPATIAL_TAIL = false,
          bool HAS_BIAS = false>
class KernelConv2DV2AlignedNchw {
public:
    __aicore__ inline KernelConv2DV2AlignedNchw() {}

    __aicore__ inline bool Init(
        GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR output,
        const Conv2DV2TilingDataPod& tiling)
    {
        tiling_ = tiling;
        if (!ValidateTiling()) {
            return false;
        }

        inputSpatial_ = tiling_.inputH * tiling_.inputW;
        outputM_ = tiling_.outputH * tiling_.outputW;
        kernelSpatial_ = tiling_.kernelH * tiling_.kernelW;
        kSize_ = tiling_.inChannels * kernelSpatial_;
        kTiles_ = kSize_ / TILE;
        if constexpr (OUTPUT_M_TAIL) {
            mTiles_ = (outputM_ + TILE - 1U) / TILE;
        } else {
            mTiles_ = outputM_ / TILE;
        }
        nTiles_ = tiling_.outChannels / TILE;
        inputBatchElems_ = tiling_.inChannels * inputSpatial_;
        filterElems_ = tiling_.outChannels * kSize_;
        outputBatchElems_ = tiling_.outChannels * outputM_;

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x), tiling_.batch * inputBatchElems_);
        filterGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(filter), filterElems_);
        if constexpr (HAS_BIAS) {
            biasGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(bias), tiling_.outChannels);
        }
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(output), tiling_.batch * outputBatchElems_);

        pipe_.InitBuffer(xTileBuf_, TILE_BYTES);
        pipe_.InitBuffer(transposedXTileBuf_, TILE_BYTES);
        pipe_.InitBuffer(alignedWeightBuf_, TILE_BYTES);
        pipe_.InitBuffer(weightScratchBuf_, TILE_BYTES);
        pipe_.InitBuffer(packedWeightBuf_, kSize_ * TILE * sizeof(half));
        pipe_.InitBuffer(outputTileBuf_, OUTPUT_BLOCK_BYTES);
        pipe_.InitBuffer(transposedOutputBuf_, TILE_BYTES);
        pipe_.InitBuffer(a1Buf_, inputBatchElems_ * sizeof(half));
        pipe_.InitBuffer(b1Buf_, filterElems_ * sizeof(half));
        pipe_.InitBuffer(a2Queue_, 1, M_BLOCK * TILE * sizeof(half));
        pipe_.InitBuffer(b2Queue_, 1, TILE_BYTES);
        pipe_.InitBuffer(c1Queue_, 1, OUTPUT_BLOCK_BYTES);
        if constexpr (!NHWC) {
            pipe_.InitBuffer(mobileOutputL1Buf_, OUTPUT_BLOCK_BYTES);
        }
        if constexpr (HAS_BIAS) {
            pipe_.InitBuffer(biasTileBuf_, BIAS_TRANSFER_ELEMS * sizeof(half));
            pipe_.InitBuffer(biasL1Buf_, BIAS_TRANSFER_ELEMS * sizeof(half));
            pipe_.InitBuffer(
                biasBtQueue_, 1, BIAS_TRANSFER_ELEMS * sizeof(half));
        }
        return true;
    }

    __aicore__ inline void Process()
    {
        LocalTensor<half> a1 = a1Buf_.Get<half>();
        LocalTensor<half> b1 = b1Buf_.Get<half>();
        PrepareAllWeights(b1);


        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        for (uint32_t batch = 0; batch < tiling_.batch; ++batch) {
            PrepareFeatureBatch(a1, batch);
            for (uint32_t nTile = blockIdx;
                 nTile < nTiles_; nTile += blockNum) {
                if constexpr (HAS_BIAS) {
                    LocalTensor<half> biasBt = PrepareBiasTile(nTile * TILE);
                    if constexpr (OUTPUT_M_TAIL) {
                        ComputeOutputBlockTail(
                            a1, b1, biasBt, batch, nTile);
                    } else {
                        ComputeOutputBlock(a1, b1, biasBt, batch, nTile);
                    }
                    biasBtQueue_.FreeTensor(biasBt);
                } else {
                    LocalTensor<half> noBias;
                    if constexpr (OUTPUT_M_TAIL) {
                        ComputeOutputBlockTail(
                            a1, b1, noBias, batch, nTile);
                    } else {
                        ComputeOutputBlock(a1, b1, noBias, batch, nTile);
                    }
                }
            }
        }
    }

private:
    __aicore__ inline bool ValidateTiling() const
    {
        const uint32_t expectedProfile = NHWC
            ? ALIGNED_NHWC_HWCN_F16_PROFILE
            : ALIGNED_NCHW_F16_PROFILE;
        if (tiling_.version != 2U ||
            tiling_.profile != expectedProfile ||
            tiling_.batch == 0U || tiling_.inChannels == 0U ||
            tiling_.inputH == 0U || tiling_.inputW == 0U ||
            tiling_.outChannels == 0U || tiling_.outputH == 0U ||
            tiling_.outputW == 0U || tiling_.kernelH == 0U ||
            tiling_.kernelW == 0U || tiling_.strideH == 0U ||
            tiling_.strideW == 0U || tiling_.dilationH == 0U ||
            tiling_.dilationW == 0U || tiling_.groups != 1U ||
            tiling_.hasBias != static_cast<uint32_t>(HAS_BIAS) ||
            tiling_.offsetX != 0) {
            return false;
        }

        const uint64_t inputSpatial =
            static_cast<uint64_t>(tiling_.inputH) * tiling_.inputW;
        const uint64_t outputM =
            static_cast<uint64_t>(tiling_.outputH) * tiling_.outputW;
        const uint64_t kernelSpatial =
            static_cast<uint64_t>(tiling_.kernelH) * tiling_.kernelW;
        const uint64_t kSize =
            static_cast<uint64_t>(tiling_.inChannels) * kernelSpatial;
        if (tiling_.inChannels % TILE != 0U ||
            tiling_.outChannels % TILE != 0U ||
            kSize % TILE != 0U) {
            return false;
        }
        if constexpr (INPUT_SPATIAL_TAIL) {
            if (inputSpatial % TILE == 0U) {
                return false;
            }
        } else {
            if (inputSpatial % TILE != 0U) {
                return false;
            }
        }
        if constexpr (OUTPUT_M_TAIL) {
            if (outputM % TILE == 0U) {
                return false;
            }
        } else {
            if (outputM % TILE != 0U) {
                return false;
            }
        }
        if constexpr (NHWC && LARGE_SPATIAL) {
            return false;
        } else if constexpr (LARGE_SPATIAL) {
            if (kernelSpatial <= TILE) {
                return false;
            }
        } else {
            if (kernelSpatial > TILE) {
                return false;
            }
        }

        const uint64_t effectiveH =
            (tiling_.kernelH - 1U) * tiling_.dilationH + 1U;
        const uint64_t effectiveW =
            (tiling_.kernelW - 1U) * tiling_.dilationW + 1U;
        const uint64_t paddedH = static_cast<uint64_t>(tiling_.inputH) +
            tiling_.padTop + tiling_.padBottom;
        const uint64_t paddedW = static_cast<uint64_t>(tiling_.inputW) +
            tiling_.padLeft + tiling_.padRight;
        if (paddedH < effectiveH || paddedW < effectiveW ||
            (paddedH - effectiveH) / tiling_.strideH + 1U != tiling_.outputH ||
            (paddedW - effectiveW) / tiling_.strideW + 1U != tiling_.outputW ||
            tiling_.padTop > 255U || tiling_.padBottom > 255U ||
            tiling_.padLeft > 255U || tiling_.padRight > 255U ||
            tiling_.strideH > 255U || tiling_.strideW > 255U ||
            tiling_.dilationH > 255U || tiling_.dilationW > 255U) {
            return false;
        }

        uint64_t l1Usage =
            (static_cast<uint64_t>(tiling_.inChannels) * inputSpatial +
             static_cast<uint64_t>(tiling_.outChannels) * kSize) * sizeof(half);
        if constexpr (!NHWC) {
            l1Usage += OUTPUT_BLOCK_BYTES;
        }
        const uint64_t ubUsage = 5U * TILE_BYTES + OUTPUT_BLOCK_BYTES +
            kSize * TILE * sizeof(half);
        if (l1Usage > L1_BYTES || ubUsage > UB_BYTES ||
            inputSpatial / TILE > 65536U || outputM / TILE > 65536U ||
            kSize / TILE > 65536U || outputM > 65535U || kSize > 65535U ||
            tiling_.inputH > 65535U || tiling_.inputW > 65535U ||
            tiling_.inChannels > 65535U) {
            return false;
        }
        return true;
    }

    __aicore__ inline void PrepareFeatureBatch(
        const LocalTensor<half>& a1, uint32_t batch)
    {
        if constexpr (NHWC) {
            Nd2NzParams copy;
            copy.ndNum = 1;
            copy.nValue = static_cast<uint16_t>(inputSpatial_);
            copy.dValue = tiling_.inChannels;
            copy.srcNdMatrixStride = 0;
            copy.srcDValue = tiling_.inChannels;
            copy.dstNzC0Stride = static_cast<uint16_t>(inputSpatial_);
            copy.dstNzNStride = 1;
            copy.dstNzMatrixStride = 0;
            DataCopy(a1, xGm_[batch * inputBatchElems_], copy);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        if constexpr (INPUT_SPATIAL_TAIL) {
            PrepareFeatureBatchTail(a1, batch);
            return;
        }

        LocalTensor<half> sourceTile = xTileBuf_.Get<half>();
        LocalTensor<half> transposedTile = transposedXTileBuf_.Get<half>();
        const DataCopyParams gmGather(
            TILE, 1, static_cast<uint16_t>(inputSpatial_ / TILE - 1U), 0);
        const uint32_t batchOffset = batch * inputBatchElems_;

        for (uint32_t spatialBlock = 0;
             spatialBlock < inputSpatial_ / TILE; ++spatialBlock) {
            for (uint32_t channelBlock = 0;
                 channelBlock < tiling_.inChannels / TILE; ++channelBlock) {
                const uint32_t gmOffset = batchOffset +
                    channelBlock * TILE * inputSpatial_ + spatialBlock * TILE;
                DataCopy(sourceTile, xGm_[gmOffset], gmGather);
                PipeBarrier<PIPE_ALL>();

                uint64_t srcList[TILE];
                uint64_t dstList[TILE];
                for (uint16_t lane = 0; lane < TILE; ++lane) {
                    srcList[lane] = reinterpret_cast<uint64_t>(
                        sourceTile[lane * TILE].GetPhyAddr());
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        transposedTile[lane * TILE].GetPhyAddr());
                }
                TransDataTo5HDParams trans(false, false, 1, 0, 0);
                TransDataTo5HD<half>(dstList, srcList, trans);
                PipeBarrier<PIPE_ALL>();

                const uint32_t l1Offset = channelBlock * inputSpatial_ * TILE +
                    spatialBlock * TILE_ELEMS;
                DataCopy(a1[l1Offset], transposedTile, TILE_ELEMS);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    __aicore__ inline void PrepareFeatureBatchTail(
        const LocalTensor<half>& a1, uint32_t batch)
    {
        LocalTensor<half> sourceTile = xTileBuf_.Get<half>();
        LocalTensor<half> transposedTile = transposedXTileBuf_.Get<half>();
        const uint32_t batchOffset = batch * inputBatchElems_;
        const uint32_t spatialBlocks =
            (inputSpatial_ + TILE - 1U) / TILE;
        for (uint32_t spatialBlock = 0;
             spatialBlock < spatialBlocks; ++spatialBlock) {
            const uint32_t spatialStart = spatialBlock * TILE;
            const uint16_t validSpatial = static_cast<uint16_t>(
                inputSpatial_ - spatialStart >= TILE
                    ? TILE
                    : inputSpatial_ - spatialStart);
            const DataCopyExtParams tailGather(
                TILE, validSpatial * sizeof(half),
                (inputSpatial_ - validSpatial) * sizeof(half), 0, 0);
            const DataCopyPadExtParams<half> tailPad(
                true, 0, TILE - validSpatial,
                static_cast<half>(0.0f));
            for (uint32_t channelBlock = 0;
                 channelBlock < tiling_.inChannels / TILE; ++channelBlock) {
                const uint32_t gmOffset = batchOffset +
                    channelBlock * TILE * inputSpatial_ + spatialStart;
                DataCopyPad(
                    sourceTile, xGm_[gmOffset], tailGather, tailPad);
                PipeBarrier<PIPE_ALL>();

                uint64_t srcList[TILE];
                uint64_t dstList[TILE];
                for (uint16_t lane = 0; lane < TILE; ++lane) {
                    srcList[lane] = reinterpret_cast<uint64_t>(
                        sourceTile[lane * TILE].GetPhyAddr());
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        transposedTile[lane * TILE].GetPhyAddr());
                }
                TransDataTo5HDParams trans(false, false, 1, 0, 0);
                TransDataTo5HD<half>(dstList, srcList, trans);
                PipeBarrier<PIPE_ALL>();

                const uint32_t l1Offset = channelBlock * inputSpatial_ * TILE +
                    spatialStart * TILE;
                DataCopy(
                    a1[l1Offset], transposedTile,
                    validSpatial * TILE);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    __aicore__ inline void PrepareAllWeights(const LocalTensor<half>& b1)
    {
        if constexpr (NHWC) {
            const uint32_t channelBlocks = tiling_.inChannels / TILE;
            for (uint32_t nTile = 0; nTile < nTiles_; ++nTile) {
                for (uint32_t channelBlock = 0;
                     channelBlock < channelBlocks; ++channelBlock) {
                    Nd2NzParams copy;
                    copy.ndNum = static_cast<uint16_t>(kernelSpatial_);
                    copy.nValue = TILE;
                    copy.dValue = TILE;
                    copy.srcNdMatrixStride =
                        tiling_.inChannels * tiling_.outChannels;
                    copy.srcDValue = tiling_.outChannels;
                    copy.dstNzC0Stride = TILE;
                    copy.dstNzNStride = 1;
                    copy.dstNzMatrixStride = TILE_ELEMS;
                    const uint32_t sourceOffset =
                        channelBlock * TILE * tiling_.outChannels +
                        nTile * TILE;
                    const uint32_t destinationOffset =
                        (nTile * kTiles_ +
                         channelBlock * kernelSpatial_) * TILE_ELEMS;
                    DataCopy(
                        b1[destinationOffset], filterGm_[sourceOffset], copy);
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        LocalTensor<half> aligned = alignedWeightBuf_.Get<half>();
        LocalTensor<half> scratch = weightScratchBuf_.Get<half>();
        LocalTensor<half> packed = packedWeightBuf_.Get<half>();
        const DataCopyParams tileCopy(
            TILE, 1, static_cast<uint16_t>(kTiles_ - 1U), 0);

        for (uint32_t nTile = 0; nTile < nTiles_; ++nTile) {
            for (uint32_t output = 0; output < TILE; ++output) {
                const uint32_t outputChannel = nTile * TILE + output;
                for (uint32_t channelBlock = 0;
                     channelBlock < tiling_.inChannels / TILE; ++channelBlock) {
                    const uint32_t channelBlockOffset = outputChannel * kSize_ +
                        channelBlock * TILE * kernelSpatial_;
                    if constexpr (!LARGE_SPATIAL) {
                        DataCopyExtParams copy(
                            TILE, kernelSpatial_ * sizeof(half), 0, 0, 0);
                        DataCopyPadExtParams<half> pad(
                            true, 0, TILE - kernelSpatial_, static_cast<half>(0.0f));
                        DataCopyPad(aligned, filterGm_[channelBlockOffset], copy, pad);
                        PipeBarrier<PIPE_ALL>();

                        uint64_t srcList[TILE];
                        uint64_t dstList[TILE];
                        for (uint16_t lane = 0; lane < TILE; ++lane) {
                            srcList[lane] = reinterpret_cast<uint64_t>(
                                aligned[lane * TILE].GetPhyAddr());
                            if (lane < kernelSpatial_) {
                                const uint32_t destinationOffset = output * kSize_ +
                                    channelBlock * kernelSpatial_ * TILE +
                                    lane * TILE;
                                dstList[lane] = reinterpret_cast<uint64_t>(
                                    packed[destinationOffset].GetPhyAddr());
                            } else {
                                dstList[lane] = reinterpret_cast<uint64_t>(
                                    scratch[(lane - kernelSpatial_) * TILE].GetPhyAddr());
                            }
                        }
                        TransDataTo5HDParams trans(false, false, 1, 0, 0);
                        TransDataTo5HD<half>(dstList, srcList, trans);
                        PipeBarrier<PIPE_ALL>();
                    } else {
                        for (uint32_t spatialStart = 0;
                             spatialStart < kernelSpatial_; spatialStart += TILE) {
                            const uint16_t extent = static_cast<uint16_t>(
                                kernelSpatial_ - spatialStart >= TILE
                                    ? TILE
                                    : kernelSpatial_ - spatialStart);
                            DataCopyExtParams copy(
                                TILE,
                                extent * sizeof(half),
                                (kernelSpatial_ - extent) * sizeof(half),
                                0,
                                0);
                            DataCopyPadExtParams<half> pad(
                                true, 0, TILE - extent, static_cast<half>(0.0f));
                            DataCopyPad(
                                aligned,
                                filterGm_[channelBlockOffset + spatialStart],
                                copy,
                                pad);
                            PipeBarrier<PIPE_ALL>();

                            uint64_t srcList[TILE];
                            uint64_t dstList[TILE];
                            for (uint16_t lane = 0; lane < TILE; ++lane) {
                                srcList[lane] = reinterpret_cast<uint64_t>(
                                    aligned[lane * TILE].GetPhyAddr());
                                if (lane < extent) {
                                    const uint32_t destinationOffset = output * kSize_ +
                                        channelBlock * kernelSpatial_ * TILE +
                                        (spatialStart + lane) * TILE;
                                    dstList[lane] = reinterpret_cast<uint64_t>(
                                        packed[destinationOffset].GetPhyAddr());
                                } else {
                                    dstList[lane] = reinterpret_cast<uint64_t>(
                                        scratch[(lane - extent) * TILE].GetPhyAddr());
                                }
                            }
                            TransDataTo5HDParams trans(false, false, 1, 0, 0);
                            TransDataTo5HD<half>(dstList, srcList, trans);
                            PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }

            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                const uint32_t b1Offset =
                    (nTile * kTiles_ + kTile) * TILE_ELEMS;
                DataCopy(b1[b1Offset], packed[kTile * TILE], tileCopy);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline LocalTensor<half> PrepareBiasTile(uint32_t outputBase)
    {
        LocalTensor<half> biasTile = biasTileBuf_.Get<half>();
        LocalTensor<half> biasL1 = biasL1Buf_.Get<half>();
        DataCopy(
            biasTile, biasGm_[outputBase], DataCopyParams(1, 1, 0, 0));
        PipeBarrier<PIPE_ALL>();
        DataCopy(biasL1, biasTile, DataCopyParams(1, 2, 0, 0));
        PipeBarrier<PIPE_ALL>();
        LocalTensor<half> biasBt = biasBtQueue_.AllocTensor<half>();
        DataCopy(biasBt, biasL1, DataCopyParams(1, 2, 0, 0));
        biasBtQueue_.EnQue(biasBt);
        LocalTensor<half> ready = biasBtQueue_.DeQue<half>();
        PipeBarrier<PIPE_ALL>();
        return ready;
    }

    __aicore__ inline void ComputeOutputBlock(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch, uint32_t nTile)
    {
        for (uint32_t mStart = 0; mStart < outputM_;) {
            const uint16_t currentM = static_cast<uint16_t>(
                outputM_ - mStart >= M_BLOCK ? M_BLOCK : TILE);
            LocalTensor<half> c1 = c1Queue_.AllocTensor<half>();
            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                LocalTensor<half> a2 = a2Queue_.AllocTensor<half>();
                LoadFeatureTile(a2, a1, mStart, kTile * TILE, currentM);

                LocalTensor<half> b2 = b2Queue_.AllocTensor<half>();
                const uint32_t b1Offset =
                    (nTile * kTiles_ + kTile) * TILE_ELEMS;
                if constexpr (NHWC) {
                    LoadData2DParamsV2 bLoad;
                    bLoad.mStartPosition = 0;
                    bLoad.kStartPosition = 0;
                    bLoad.mStep = 1;
                    bLoad.kStep = 1;
                    bLoad.srcStride = 1;
                    bLoad.dstStride = 1;
                    bLoad.ifTranspose = true;
                    LoadData(b2, b1[b1Offset], bLoad);
                } else {
                    LoadData2DParamsV2 bLoad;
                    bLoad.mStartPosition = 0;
                    bLoad.kStartPosition = 0;
                    bLoad.mStep = 1;
                    bLoad.kStep = 1;
                    bLoad.srcStride = 1;
                    bLoad.dstStride = 1;
                    LoadData(b2, b1[b1Offset], bLoad);
                }

                a2Queue_.EnQue(a2);
                b2Queue_.EnQue(b2);
                LocalTensor<half> a2Ready = a2Queue_.DeQue<half>();
                LocalTensor<half> b2Ready = b2Queue_.DeQue<half>();
                MmadParams mm;
                mm.m = currentM;
                mm.n = TILE;
                mm.k = TILE;
                if constexpr (HAS_BIAS) {
                    if (kTile == 0U) {
                        mm.cmatrixSource = true;
                        mm.cmatrixInitVal = false;
                        Mmad(c1, a2Ready, b2Ready, biasBt, mm);
                    } else {
                        mm.cmatrixSource = false;
                        mm.cmatrixInitVal = false;
                        Mmad(c1, a2Ready, b2Ready, mm);
                    }
                } else {
                    mm.cmatrixInitVal = (kTile == 0U);
                    Mmad(c1, a2Ready, b2Ready, mm);
                }
                a2Queue_.FreeTensor(a2Ready);
                b2Queue_.FreeTensor(b2Ready);
            }

            c1Queue_.EnQue(c1);
            LocalTensor<half> c1Ready = c1Queue_.DeQue<half>();
            PublishNchwBlock(c1Ready, batch, nTile, mStart, currentM);
            c1Queue_.FreeTensor(c1Ready);
            mStart += currentM;
        }
    }

    __aicore__ inline void ComputeOutputBlockTail(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch, uint32_t nTile)
    {
        for (uint32_t mStart = 0; mStart < outputM_;) {
            const uint32_t remainingM = outputM_ - mStart;
            const uint16_t currentM = static_cast<uint16_t>(
                remainingM >= M_BLOCK
                    ? M_BLOCK
                    : (remainingM >= TILE ? TILE : remainingM));
            const uint16_t alignedM = static_cast<uint16_t>(
                (currentM + TILE - 1U) / TILE * TILE);
            LocalTensor<half> c1 = c1Queue_.AllocTensor<half>();
            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                LocalTensor<half> a2 = a2Queue_.AllocTensor<half>();
                LoadFeatureTile(a2, a1, mStart, kTile * TILE, alignedM);

                LocalTensor<half> b2 = b2Queue_.AllocTensor<half>();
                const uint32_t b1Offset =
                    (nTile * kTiles_ + kTile) * TILE_ELEMS;
                if constexpr (NHWC) {
                    LoadData2DParamsV2 bLoad;
                    bLoad.mStartPosition = 0;
                    bLoad.kStartPosition = 0;
                    bLoad.mStep = 1;
                    bLoad.kStep = 1;
                    bLoad.srcStride = 1;
                    bLoad.dstStride = 1;
                    bLoad.ifTranspose = true;
                    LoadData(b2, b1[b1Offset], bLoad);
                } else {
                    LoadData2DParamsV2 bLoad;
                    bLoad.mStartPosition = 0;
                    bLoad.kStartPosition = 0;
                    bLoad.mStep = 1;
                    bLoad.kStep = 1;
                    bLoad.srcStride = 1;
                    bLoad.dstStride = 1;
                    LoadData(b2, b1[b1Offset], bLoad);
                }

                a2Queue_.EnQue(a2);
                b2Queue_.EnQue(b2);
                LocalTensor<half> a2Ready = a2Queue_.DeQue<half>();
                LocalTensor<half> b2Ready = b2Queue_.DeQue<half>();
                MmadParams mm;
                mm.m = alignedM;
                mm.n = TILE;
                mm.k = TILE;
                if constexpr (HAS_BIAS) {
                    if (kTile == 0U) {
                        mm.cmatrixSource = true;
                        mm.cmatrixInitVal = false;
                        Mmad(c1, a2Ready, b2Ready, biasBt, mm);
                    } else {
                        mm.cmatrixSource = false;
                        mm.cmatrixInitVal = false;
                        Mmad(c1, a2Ready, b2Ready, mm);
                    }
                } else {
                    mm.cmatrixInitVal = (kTile == 0U);
                    Mmad(c1, a2Ready, b2Ready, mm);
                }
                a2Queue_.FreeTensor(a2Ready);
                b2Queue_.FreeTensor(b2Ready);
            }

            c1Queue_.EnQue(c1);
            LocalTensor<half> c1Ready = c1Queue_.DeQue<half>();
            PublishNchwBlockTail(
                c1Ready, batch, nTile, mStart, currentM, alignedM);
            c1Queue_.FreeTensor(c1Ready);
            mStart += currentM;
        }
    }

    __aicore__ inline void LoadFeatureTile(
        const LocalTensor<half>& a2, const LocalTensor<half>& a1,
        uint32_t mStart, uint32_t kStart, uint16_t mExtent)
    {
        LoadData3DParamsV2<half> load;
        load.padList[0] = static_cast<uint8_t>(tiling_.padLeft);
        load.padList[1] = static_cast<uint8_t>(tiling_.padRight);
        load.padList[2] = static_cast<uint8_t>(tiling_.padTop);
        load.padList[3] = static_cast<uint8_t>(tiling_.padBottom);
        load.l1H = static_cast<uint16_t>(tiling_.inputH);
        load.l1W = static_cast<uint16_t>(tiling_.inputW);
        load.channelSize = static_cast<uint16_t>(tiling_.inChannels);
        load.kExtension = TILE;
        load.mExtension = mExtent;
        load.kStartPt = static_cast<uint16_t>(kStart);
        load.mStartPt = static_cast<uint16_t>(mStart);
        load.strideW = static_cast<uint8_t>(tiling_.strideW);
        load.strideH = static_cast<uint8_t>(tiling_.strideH);
        load.filterW = static_cast<uint8_t>(tiling_.kernelW);
        load.filterH = static_cast<uint8_t>(tiling_.kernelH);
        load.dilationFilterW = static_cast<uint8_t>(tiling_.dilationW);
        load.dilationFilterH = static_cast<uint8_t>(tiling_.dilationH);
        load.enTranspose = false;
        load.enSmallK = false;
        load.padValue = static_cast<half>(0.0f);
        LoadData<half, LOAD3D_PROFILE_CONFIG>(a2, a1, load);
    }

    __aicore__ inline void PublishNchwBlock(
        const LocalTensor<half>& c1, uint32_t batch,
        uint32_t nTile, uint32_t mStart, uint16_t mExtent)
    {
        if constexpr (NHWC) {
            FixpipeParamsV220 fix(
                TILE, mExtent, mExtent, tiling_.outChannels, false);
            const uint32_t outputOffset = batch * outputBatchElems_ +
                mStart * tiling_.outChannels + nTile * TILE;
            Fixpipe<half, half, CFG_ROW_MAJOR>(outputGm_[outputOffset], c1, fix);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        LocalTensor<half> outputBlock = outputTileBuf_.Get<half>();
        LocalTensor<half> transposed = transposedOutputBuf_.Get<half>();
        LocalTensor<half> outputL1 = mobileOutputL1Buf_.Get<half>();
        FixpipeParamsV220 fix(TILE, mExtent, mExtent, TILE, false);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outputL1, c1, fix);
        PipeBarrier<PIPE_ALL>();
        DataCopy(
            outputBlock, outputL1,
            DataCopyParams(
                static_cast<uint16_t>(mExtent * TILE * sizeof(half) / 32U),
                1, 0, 0));
        PipeBarrier<PIPE_ALL>();

        const DataCopyParams nchwStore(
            TILE, 1, 0, static_cast<uint16_t>(mTiles_ - 1U));
        for (uint16_t subM = 0; subM < mExtent / TILE; ++subM) {
            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            const uint32_t sourceOffset = subM * TILE_ELEMS;
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = reinterpret_cast<uint64_t>(
                    outputBlock[sourceOffset + lane * TILE].GetPhyAddr());
                dstList[lane] = reinterpret_cast<uint64_t>(
                    transposed[lane * TILE].GetPhyAddr());
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();

            const uint32_t outputOffset = batch * outputBatchElems_ +
                nTile * TILE * outputM_ + mStart + subM * TILE;
            DataCopy(outputGm_[outputOffset], transposed, nchwStore);
        }
    }

    __aicore__ inline void PublishNchwBlockTail(
        const LocalTensor<half>& c1, uint32_t batch,
        uint32_t nTile, uint32_t mStart,
        uint16_t mExtent, uint16_t mAligned)
    {
        if constexpr (NHWC) {
            FixpipeParamsV220 fix(
                TILE, mExtent, mAligned, tiling_.outChannels, false);
            const uint32_t outputOffset = batch * outputBatchElems_ +
                mStart * tiling_.outChannels + nTile * TILE;
            Fixpipe<half, half, CFG_ROW_MAJOR>(outputGm_[outputOffset], c1, fix);
            PipeBarrier<PIPE_ALL>();
            return;
        }

        LocalTensor<half> outputBlock = outputTileBuf_.Get<half>();
        LocalTensor<half> transposed = transposedOutputBuf_.Get<half>();
        LocalTensor<half> outputL1 = mobileOutputL1Buf_.Get<half>();
        FixpipeParamsV220 fix(TILE, mExtent, mAligned, TILE, false);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outputL1, c1, fix);
        PipeBarrier<PIPE_ALL>();
        DataCopy(
            outputBlock, outputL1,
            DataCopyParams(
                static_cast<uint16_t>(mAligned * TILE * sizeof(half) / 32U),
                1, 0, 0));
        PipeBarrier<PIPE_ALL>();

        const uint16_t subMTiles =
            static_cast<uint16_t>((mExtent + TILE - 1U) / TILE);
        for (uint16_t subM = 0; subM < subMTiles; ++subM) {
            const uint16_t validSubM = static_cast<uint16_t>(
                mExtent - subM * TILE >= TILE
                    ? TILE
                    : mExtent - subM * TILE);
            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            const uint32_t sourceOffset = subM * TILE_ELEMS;
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = reinterpret_cast<uint64_t>(
                    outputBlock[sourceOffset + lane * TILE].GetPhyAddr());
                dstList[lane] = reinterpret_cast<uint64_t>(
                    transposed[lane * TILE].GetPhyAddr());
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();

            const uint32_t outputOffset = batch * outputBatchElems_ +
                nTile * TILE * outputM_ + mStart + subM * TILE;
            const DataCopyExtParams tailCopy(
                1, validSubM * sizeof(half), 0, 0, 0);
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                DataCopyPad(
                    outputGm_[outputOffset + lane * outputM_],
                    transposed[lane * TILE], tailCopy);
            }
        }
    }

private:
    Conv2DV2TilingDataPod tiling_ {};
    uint32_t inputSpatial_ = 0;
    uint32_t outputM_ = 0;
    uint32_t kernelSpatial_ = 0;
    uint32_t kSize_ = 0;
    uint32_t kTiles_ = 0;
    uint32_t mTiles_ = 0;
    uint32_t nTiles_ = 0;
    uint32_t inputBatchElems_ = 0;
    uint32_t filterElems_ = 0;
    uint32_t outputBatchElems_ = 0;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xTileBuf_;
    TBuf<TPosition::VECCALC> transposedXTileBuf_;
    TBuf<TPosition::VECCALC> alignedWeightBuf_;
    TBuf<TPosition::VECCALC> weightScratchBuf_;
    TBuf<TPosition::VECCALC> packedWeightBuf_;
    TBuf<TPosition::VECCALC> outputTileBuf_;
    TBuf<TPosition::VECCALC> transposedOutputBuf_;
    TBuf<TPosition::VECCALC> biasTileBuf_;
    TBuf<TPosition::A1> a1Buf_;
    TBuf<TPosition::B1> b1Buf_;
    TBuf<TPosition::A1> biasL1Buf_;
    TBuf<TPosition::C1> mobileOutputL1Buf_;
    TQue<TPosition::A2, 1> a2Queue_;
    TQue<TPosition::B2, 1> b2Queue_;
    TQue<TPosition::CO1, 1> c1Queue_;
    TQue<TPosition::C2, 1> biasBtQueue_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> filterGm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<half> outputGm_;
};

template <bool INPUT_SPATIAL_TAIL = false, bool HAS_BIAS = true,
          bool K_SPLIT = false>
class KernelConv2DV2GroupedCtailBiasNchw {
public:
    __aicore__ inline KernelConv2DV2GroupedCtailBiasNchw() {}

    __aicore__ inline bool Init(
        GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR output, GM_ADDR tilingAddress,
        const Conv2DV2TilingDataPod& tiling)
    {
        tiling_ = tiling;
        if (!ValidateTiling()) {
            return false;
        }

        inputSpatial_ = tiling_.inputH * tiling_.inputW;
        outputM_ = tiling_.outputH * tiling_.outputW;
        kernelSpatial_ = tiling_.kernelH * tiling_.kernelW;
        groupChannels_ = tiling_.inChannels / tiling_.groups;
        groupOutChannels_ = tiling_.outChannels / tiling_.groups;
        kSize_ = TILE * kernelSpatial_;
        kTiles_ = kernelSpatial_;
        mTiles_ = (outputM_ + TILE - 1U) / TILE;
        nTilesPerGroup_ = (groupOutChannels_ + TILE - 1U) / TILE;
        inputBatchElems_ = tiling_.inChannels * inputSpatial_;
        filterElems_ = tiling_.outChannels * groupChannels_ * kernelSpatial_;
        outputBatchElems_ = tiling_.outChannels * outputM_;

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x), tiling_.batch * inputBatchElems_);
        filterGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(filter), filterElems_);
        if constexpr (HAS_BIAS) {
            biasGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(bias), tiling_.outChannels);
        }
        tilingGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(tilingAddress), TILING_POD_HALFS);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(output), tiling_.batch * outputBatchElems_);

        pipe_.InitBuffer(xTileBuf_, TILE_BYTES);
        pipe_.InitBuffer(transposedXTileBuf_, TILE_BYTES);
        pipe_.InitBuffer(alignedWeightBuf_, TILE_BYTES);
        pipe_.InitBuffer(weightScratchBuf_, TILE_BYTES);
        pipe_.InitBuffer(packedWeightBuf_, kSize_ * TILE * sizeof(half));
        pipe_.InitBuffer(biasTileBuf_, BIAS_TRANSFER_ELEMS * sizeof(half));
        pipe_.InitBuffer(
            outputTileBuf_, K_SPLIT ? OUTPUT_BLOCK_BYTES : TILE_BYTES);
        pipe_.InitBuffer(transposedOutputBuf_, TILE_BYTES);
        pipe_.InitBuffer(a1Buf_, TILE * inputSpatial_ * sizeof(half));
        pipe_.InitBuffer(b1Buf_, kSize_ * TILE * sizeof(half));
        pipe_.InitBuffer(
            a2Queue_, 1,
            K_SPLIT ? OUTPUT_BLOCK_BYTES : TILE_BYTES);
        pipe_.InitBuffer(b2Queue_, 1, TILE_BYTES);
        pipe_.InitBuffer(
            c1Queue_, 1,
            K_SPLIT ? OUTPUT_BLOCK_BYTES : TILE_BYTES);
        pipe_.InitBuffer(
            mobileOutputL1Buf_,
            K_SPLIT ? OUTPUT_BLOCK_BYTES : TILE_BYTES);
        if constexpr (HAS_BIAS) {
            pipe_.InitBuffer(biasL1Buf_, BIAS_TRANSFER_ELEMS * sizeof(half));
            pipe_.InitBuffer(
                biasBtQueue_, 1, BIAS_TRANSFER_ELEMS * sizeof(half));
        }
        return true;
    }

    __aicore__ inline void Process()
    {
        LocalTensor<half> a1 = a1Buf_.Get<half>();
        LocalTensor<half> b1 = b1Buf_.Get<half>();
        PrepareZeroRow();

        if constexpr (K_SPLIT) {
            ProcessKSplit(a1, b1);
            return;
        }

        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (tiling_.profile == DEPTHWISE_BIAS_NCHW_F16_PROFILE) {
            for (uint32_t batch = 0; batch < tiling_.batch; ++batch) {
                for (uint32_t outputBase = blockIdx * TILE;
                     outputBase < tiling_.outChannels;
                     outputBase += blockNum * TILE) {
                    const uint32_t validOutputs =
                        tiling_.outChannels - outputBase >= TILE
                            ? TILE
                            : tiling_.outChannels - outputBase;
                    PrepareFeatureBlock(
                        a1, batch, outputBase, validOutputs);
                    PrepareDepthwiseWeightTile(
                        b1, outputBase, validOutputs);
                    if constexpr (HAS_BIAS) {
                        LocalTensor<half> biasBt =
                            PrepareBiasTile(outputBase, validOutputs);
                        ComputeAllMTiles(
                            a1, b1, biasBt, batch, outputBase, validOutputs);
                        biasBtQueue_.FreeTensor(biasBt);
                    } else {
                        LocalTensor<half> noBias;
                        ComputeAllMTiles(
                            a1, b1, noBias, batch, outputBase, validOutputs);
                    }
                }
            }
            return;
        }

        for (uint32_t batch = 0; batch < tiling_.batch; ++batch) {
            for (uint32_t group = 0; group < tiling_.groups; ++group) {
                PrepareFeatureBlock(
                    a1, batch, group * groupChannels_, groupChannels_);
                for (uint32_t nTile = 0; nTile < nTilesPerGroup_; ++nTile) {
                    const uint32_t globalTile = group * nTilesPerGroup_ + nTile;
                    if (globalTile % blockNum != blockIdx) {
                        continue;
                    }
                    const uint32_t outputBase =
                        group * groupOutChannels_ + nTile * TILE;
                    const uint32_t validOutputs =
                        groupOutChannels_ - nTile * TILE >= TILE
                            ? TILE
                            : groupOutChannels_ - nTile * TILE;
                    PrepareWeightTile(b1, outputBase, validOutputs);
                    if constexpr (HAS_BIAS) {
                        LocalTensor<half> biasBt =
                            PrepareBiasTile(outputBase, validOutputs);
                        ComputeAllMTiles(
                            a1, b1, biasBt, batch, outputBase, validOutputs);
                        biasBtQueue_.FreeTensor(biasBt);
                    } else {
                        LocalTensor<half> noBias;
                        ComputeAllMTiles(
                            a1, b1, noBias, batch, outputBase, validOutputs);
                    }
                }
            }
        }
    }

private:
    __aicore__ inline void ProcessKSplit(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1)
    {
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        for (uint32_t batch = 0; batch < tiling_.batch; ++batch) {
            for (uint32_t group = 0; group < tiling_.groups; ++group) {
                for (uint32_t nTile = 0; nTile < nTilesPerGroup_; ++nTile) {
                    const uint32_t globalTile = group * nTilesPerGroup_ + nTile;
                    if (globalTile % blockNum != blockIdx) {
                        continue;
                    }
                    const uint32_t outputBase =
                        group * groupOutChannels_ + nTile * TILE;
                    const uint32_t validOutputs =
                        groupOutChannels_ - nTile * TILE >= TILE
                            ? TILE
                            : groupOutChannels_ - nTile * TILE;
                    if constexpr (HAS_BIAS) {
                        LocalTensor<half> biasBt =
                            PrepareBiasTile(outputBase, validOutputs);
                        ComputeKSplitMTiles(
                            a1, b1, biasBt, batch, group,
                            outputBase, validOutputs);
                        biasBtQueue_.FreeTensor(biasBt);
                    } else {
                        LocalTensor<half> noBias;
                        ComputeKSplitMTiles(
                            a1, b1, noBias, batch, group,
                            outputBase, validOutputs);
                    }
                }
            }
        }
    }

    __aicore__ inline void ComputeKSplitMTiles(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch, uint32_t group,
        uint32_t outputBase, uint32_t validOutputs)
    {
        for (uint32_t mStart = 0; mStart < outputM_;) {
            const uint32_t remainingM = outputM_ - mStart;
            const uint16_t validM = static_cast<uint16_t>(
                remainingM >= M_BLOCK ? M_BLOCK : remainingM);
            const uint16_t alignedM = static_cast<uint16_t>(
                (validM + TILE - 1U) / TILE * TILE);
            LocalTensor<half> c1 = c1Queue_.AllocTensor<half>();
            const uint32_t channelBlocks =
                (groupChannels_ + TILE - 1U) / TILE;
            for (uint32_t channelBlock = 0;
                 channelBlock < channelBlocks; ++channelBlock) {
                const uint32_t channelOffset = channelBlock * TILE;
                const uint32_t validChannels =
                    groupChannels_ - channelOffset >= TILE
                        ? TILE
                        : groupChannels_ - channelOffset;
                PrepareFeatureBlock(
                    a1, batch,
                    group * groupChannels_ + channelOffset,
                    validChannels);
                PrepareWeightTile(
                    b1, outputBase, validOutputs,
                    channelOffset, validChannels);
                for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                    LocalTensor<half> a2 = a2Queue_.AllocTensor<half>();
                    LoadFeatureTile(
                        a2, a1, mStart, kTile * TILE, alignedM);
                    LocalTensor<half> b2 = b2Queue_.AllocTensor<half>();
                    LoadData2DParamsV2 bLoad;
                    bLoad.mStartPosition = 0;
                    bLoad.kStartPosition = 0;
                    bLoad.mStep = 1;
                    bLoad.kStep = 1;
                    bLoad.srcStride = 1;
                    bLoad.dstStride = 1;
                    LoadData(b2, b1[kTile * TILE_ELEMS], bLoad);
                    a2Queue_.EnQue(a2);
                    b2Queue_.EnQue(b2);
                    LocalTensor<half> a2Ready = a2Queue_.DeQue<half>();
                    LocalTensor<half> b2Ready = b2Queue_.DeQue<half>();

                    const bool firstContribution =
                        channelBlock == 0U && kTile == 0U;
                    MmadParams mm;
                    mm.m = alignedM;
                    mm.n = TILE;
                    mm.k = TILE;
                    if constexpr (HAS_BIAS) {
                        if (firstContribution) {
                            mm.cmatrixSource = true;
                            mm.cmatrixInitVal = false;
                            Mmad(c1, a2Ready, b2Ready, biasBt, mm);
                        } else {
                            mm.cmatrixSource = false;
                            mm.cmatrixInitVal = false;
                            Mmad(c1, a2Ready, b2Ready, mm);
                        }
                    } else {
                        mm.cmatrixInitVal = firstContribution;
                        Mmad(c1, a2Ready, b2Ready, mm);
                    }
                    // K-split rewrites A1/B1 between channel slices.  Make
                    // the current L0A/L0B consumption and L0C accumulation
                    // complete before either staging buffer is repopulated.
                    PipeBarrier<PIPE_ALL>();
                    a2Queue_.FreeTensor(a2Ready);
                    b2Queue_.FreeTensor(b2Ready);
                }
            }
            c1Queue_.EnQue(c1);
            LocalTensor<half> ready = c1Queue_.DeQue<half>();
            PublishKSplitNchwBlock(
                ready, batch, outputBase, validOutputs,
                mStart, validM, alignedM);
            c1Queue_.FreeTensor(ready);
            mStart += validM;
        }
    }

    __aicore__ inline void ComputeAllMTiles(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs)
    {
        for (uint32_t mStart = 0; mStart < outputM_; mStart += TILE) {
            const uint16_t validM = static_cast<uint16_t>(
                outputM_ - mStart >= TILE ? TILE : outputM_ - mStart);
            ComputeTile(
                a1, b1, biasBt, batch, outputBase,
                validOutputs, mStart, validM);
        }
    }

    __aicore__ inline void PrepareZeroRow()
    {
        LocalTensor<half> biasTile = biasTileBuf_.Get<half>();
        DataCopyExtParams copy(1, 2U * sizeof(half), 0, 0, 0);
        DataCopyPadExtParams<half> pad(
            true, 0, TILE - 2U, static_cast<half>(0.0f));
        DataCopyPad(biasTile[TILE], tilingGm_[OFFSET_X_HALF], copy, pad);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline bool ValidateTiling() const
    {
        const bool groupedProfile =
            tiling_.profile == GROUPED_CTAIL_BIAS_NCHW_F16_PROFILE;
        const bool depthwiseProfile =
            tiling_.profile == DEPTHWISE_BIAS_NCHW_F16_PROFILE;
        const bool kSplitProfile =
            tiling_.profile == KSPLIT_NCHW_F16_PROFILE;
        const bool expectedProfile = K_SPLIT
            ? kSplitProfile
            : (groupedProfile || depthwiseProfile);
        if (tiling_.version != 2U || !expectedProfile ||
            tiling_.batch == 0U || tiling_.inChannels == 0U ||
            tiling_.inputH == 0U || tiling_.inputW == 0U ||
            tiling_.outChannels == 0U || tiling_.outputH == 0U ||
            tiling_.outputW == 0U || tiling_.kernelH == 0U ||
            tiling_.kernelW == 0U || tiling_.strideH == 0U ||
            tiling_.strideW == 0U || tiling_.dilationH == 0U ||
            tiling_.dilationW == 0U || tiling_.groups == 0U ||
            (!K_SPLIT && tiling_.groups < 2U) ||
            tiling_.hasBias != static_cast<uint32_t>(HAS_BIAS) ||
            tiling_.offsetX != 0 ||
            tiling_.inChannels % tiling_.groups != 0U ||
            tiling_.outChannels % tiling_.groups != 0U) {
            return false;
        }
        if (depthwiseProfile &&
            (tiling_.groups != tiling_.inChannels ||
             tiling_.groups != tiling_.outChannels)) {
            return false;
        }

        const uint64_t inputSpatial =
            static_cast<uint64_t>(tiling_.inputH) * tiling_.inputW;
        const uint64_t outputM =
            static_cast<uint64_t>(tiling_.outputH) * tiling_.outputW;
        const uint64_t kernelSpatial =
            static_cast<uint64_t>(tiling_.kernelH) * tiling_.kernelW;
        const uint64_t groupChannels = tiling_.inChannels / tiling_.groups;
        const uint64_t groupOutChannels = tiling_.outChannels / tiling_.groups;
        const uint64_t kSize = TILE * kernelSpatial;
        if (groupChannels == 0U || (!K_SPLIT && groupChannels > TILE) ||
            groupOutChannels == 0U ||
            kernelSpatial > TILE) {
            return false;
        }
        if constexpr (INPUT_SPATIAL_TAIL) {
            if (inputSpatial % TILE == 0U) {
                return false;
            }
        } else {
            if (inputSpatial % TILE != 0U) {
                return false;
            }
        }

        const uint64_t effectiveH =
            (tiling_.kernelH - 1U) * tiling_.dilationH + 1U;
        const uint64_t effectiveW =
            (tiling_.kernelW - 1U) * tiling_.dilationW + 1U;
        const uint64_t paddedH = static_cast<uint64_t>(tiling_.inputH) +
            tiling_.padTop + tiling_.padBottom;
        const uint64_t paddedW = static_cast<uint64_t>(tiling_.inputW) +
            tiling_.padLeft + tiling_.padRight;
        if (paddedH < effectiveH || paddedW < effectiveW ||
            (paddedH - effectiveH) / tiling_.strideH + 1U != tiling_.outputH ||
            (paddedW - effectiveW) / tiling_.strideW + 1U != tiling_.outputW ||
            tiling_.padTop > 255U || tiling_.padBottom > 255U ||
            tiling_.padLeft > 255U || tiling_.padRight > 255U ||
            tiling_.strideH > 255U || tiling_.strideW > 255U ||
            tiling_.dilationH > 255U || tiling_.dilationW > 255U) {
            return false;
        }

        uint64_t l1Usage =
            (TILE * inputSpatial + TILE * kSize + BIAS_TRANSFER_ELEMS) *
            sizeof(half);
        l1Usage += K_SPLIT ? OUTPUT_BLOCK_BYTES : TILE_BYTES;
        const uint64_t ubUsage = 6U * TILE_BYTES +
            (K_SPLIT ? OUTPUT_BLOCK_BYTES - TILE_BYTES : 0U) +
            kSize * TILE * sizeof(half) + BIAS_TRANSFER_ELEMS * sizeof(half);
        const uint64_t inputElems =
            static_cast<uint64_t>(tiling_.batch) * tiling_.inChannels * inputSpatial;
        const uint64_t filterElems =
            static_cast<uint64_t>(tiling_.outChannels) * groupChannels * kernelSpatial;
        const uint64_t outputElems =
            static_cast<uint64_t>(tiling_.batch) * tiling_.outChannels * outputM;
        if (l1Usage > L1_BYTES || ubUsage > UB_BYTES ||
            inputSpatial / TILE > 65536U || outputM / TILE > 65536U ||
            outputM > 65535U || kSize > 65535U ||
            tiling_.inputH > 65535U || tiling_.inputW > 65535U ||
            inputElems > 0xFFFFFFFFULL || filterElems > 0xFFFFFFFFULL ||
            outputElems > 0xFFFFFFFFULL) {
            return false;
        }
        return true;
    }

    __aicore__ inline void PrepareFeatureBlock(
        const LocalTensor<half>& a1, uint32_t batch,
        uint32_t inputChannelBase, uint32_t inputChannelCount)
    {
        if constexpr (INPUT_SPATIAL_TAIL) {
            PrepareFeatureBlockTail(
                a1, batch, inputChannelBase, inputChannelCount);
            return;
        }
        LocalTensor<half> sourceTile = xTileBuf_.Get<half>();
        LocalTensor<half> transposedTile = transposedXTileBuf_.Get<half>();
        LocalTensor<half> zeroRow = biasTileBuf_.Get<half>()[TILE];
        const DataCopyParams gather(
            static_cast<uint16_t>(inputChannelCount), 1,
            static_cast<uint16_t>(inputSpatial_ / TILE - 1U), 0);
        const uint32_t groupOffset = batch * inputBatchElems_ +
            inputChannelBase * inputSpatial_;
        for (uint32_t spatialBlock = 0;
             spatialBlock < inputSpatial_ / TILE; ++spatialBlock) {
            DataCopy(
                sourceTile,
                xGm_[groupOffset + spatialBlock * TILE],
                gather);
            PipeBarrier<PIPE_ALL>();

            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = lane < inputChannelCount
                    ? reinterpret_cast<uint64_t>(
                        sourceTile[lane * TILE].GetPhyAddr())
                    : reinterpret_cast<uint64_t>(zeroRow.GetPhyAddr());
                dstList[lane] = reinterpret_cast<uint64_t>(
                    transposedTile[lane * TILE].GetPhyAddr());
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();
            DataCopy(a1[spatialBlock * TILE_ELEMS], transposedTile, TILE_ELEMS);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void PrepareFeatureBlockTail(
        const LocalTensor<half>& a1, uint32_t batch,
        uint32_t inputChannelBase, uint32_t inputChannelCount)
    {
        LocalTensor<half> sourceTile = xTileBuf_.Get<half>();
        LocalTensor<half> transposedTile = transposedXTileBuf_.Get<half>();
        LocalTensor<half> zeroRow = biasTileBuf_.Get<half>()[TILE];
        const uint32_t groupOffset = batch * inputBatchElems_ +
            inputChannelBase * inputSpatial_;
        const uint32_t spatialBlocks =
            (inputSpatial_ + TILE - 1U) / TILE;
        for (uint32_t spatialBlock = 0;
             spatialBlock < spatialBlocks; ++spatialBlock) {
            const uint32_t spatialStart = spatialBlock * TILE;
            const uint16_t validSpatial = static_cast<uint16_t>(
                inputSpatial_ - spatialStart >= TILE
                    ? TILE
                    : inputSpatial_ - spatialStart);
            const DataCopyExtParams gather(
                static_cast<uint16_t>(inputChannelCount),
                validSpatial * sizeof(half),
                (inputSpatial_ - validSpatial) * sizeof(half), 0, 0);
            const DataCopyPadExtParams<half> pad(
                true, 0, TILE - validSpatial,
                static_cast<half>(0.0f));
            DataCopyPad(
                sourceTile,
                xGm_[groupOffset + spatialStart], gather, pad);
            PipeBarrier<PIPE_ALL>();

            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = lane < inputChannelCount
                    ? reinterpret_cast<uint64_t>(
                        sourceTile[lane * TILE].GetPhyAddr())
                    : reinterpret_cast<uint64_t>(zeroRow.GetPhyAddr());
                dstList[lane] = reinterpret_cast<uint64_t>(
                    transposedTile[lane * TILE].GetPhyAddr());
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();
            DataCopy(
                a1[spatialStart * TILE], transposedTile,
                validSpatial * TILE);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void PrepareDepthwiseWeightTile(
        const LocalTensor<half>& b1, uint32_t outputBase,
        uint32_t validOutputs)
    {
        LocalTensor<half> aligned = alignedWeightBuf_.Get<half>();
        LocalTensor<half> scratch = weightScratchBuf_.Get<half>();
        LocalTensor<half> packed = packedWeightBuf_.Get<half>();
        LocalTensor<half> zeroRow = biasTileBuf_.Get<half>()[TILE];
        for (uint16_t output = 0; output < validOutputs; ++output) {
            const uint32_t sourceOffset =
                (outputBase + output) * kernelSpatial_;
            DataCopyExtParams copy(
                1, kernelSpatial_ * sizeof(half), 0, 0, 0);
            DataCopyPadExtParams<half> pad(
                true, 0, TILE - kernelSpatial_, static_cast<half>(0.0f));
            DataCopyPad(aligned, filterGm_[sourceOffset], copy, pad);
            PipeBarrier<PIPE_ALL>();

            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = lane == output
                    ? reinterpret_cast<uint64_t>(aligned.GetPhyAddr())
                    : reinterpret_cast<uint64_t>(zeroRow.GetPhyAddr());
                if (lane < kernelSpatial_) {
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        packed[output * kSize_ + lane * TILE].GetPhyAddr());
                } else {
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        scratch[(lane - kernelSpatial_) * TILE].GetPhyAddr());
                }
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();
        }

        const DataCopyParams tileCopy(
            TILE, 1, static_cast<uint16_t>(kTiles_ - 1U), 0);
        for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
            DataCopy(b1[kTile * TILE_ELEMS], packed[kTile * TILE], tileCopy);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PrepareWeightTile(
        const LocalTensor<half>& b1, uint32_t outputBase,
        uint32_t validOutputs, uint32_t channelOffset = 0U,
        uint32_t channelCount = 0U)
    {
        LocalTensor<half> aligned = alignedWeightBuf_.Get<half>();
        LocalTensor<half> scratch = weightScratchBuf_.Get<half>();
        LocalTensor<half> packed = packedWeightBuf_.Get<half>();
        LocalTensor<half> zeroRow = biasTileBuf_.Get<half>()[TILE];
        const uint32_t copiedChannels =
            channelCount == 0U ? groupChannels_ : channelCount;
        for (uint16_t output = 0; output < TILE; ++output) {
            if (output >= validOutputs) {
                continue;
            }
            const uint32_t sourceOffset =
                (outputBase + output) * groupChannels_ * kernelSpatial_ +
                channelOffset * kernelSpatial_;
            DataCopyExtParams copy(
                static_cast<uint16_t>(copiedChannels),
                kernelSpatial_ * sizeof(half), 0, 0, 0);
            DataCopyPadExtParams<half> pad(
                true, 0, TILE - kernelSpatial_, static_cast<half>(0.0f));
            DataCopyPad(aligned, filterGm_[sourceOffset], copy, pad);
            PipeBarrier<PIPE_ALL>();

            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = lane < copiedChannels
                    ? reinterpret_cast<uint64_t>(
                        aligned[lane * TILE].GetPhyAddr())
                    : reinterpret_cast<uint64_t>(zeroRow.GetPhyAddr());
                if (lane < kernelSpatial_) {
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        packed[output * kSize_ + lane * TILE].GetPhyAddr());
                } else {
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        scratch[(lane - kernelSpatial_) * TILE].GetPhyAddr());
                }
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();
        }

        const DataCopyParams tileCopy(
            TILE, 1, static_cast<uint16_t>(kTiles_ - 1U), 0);
        for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
            DataCopy(b1[kTile * TILE_ELEMS], packed[kTile * TILE], tileCopy);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline LocalTensor<half> PrepareBiasTile(
        uint32_t outputBase, uint32_t validOutputs)
    {
        LocalTensor<half> biasTile = biasTileBuf_.Get<half>();
        LocalTensor<half> biasL1 = biasL1Buf_.Get<half>();
        if (validOutputs == TILE) {
            DataCopy(
                biasTile, biasGm_[outputBase], DataCopyParams(1, 1, 0, 0));
        } else {
            DataCopyExtParams copy(
                1, validOutputs * sizeof(half), 0, 0, 0);
            DataCopyPadExtParams<half> pad(
                true, 0, TILE - validOutputs, static_cast<half>(0.0f));
            DataCopyPad(biasTile, biasGm_[outputBase], copy, pad);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(biasL1, biasTile, DataCopyParams(1, 2, 0, 0));
        PipeBarrier<PIPE_ALL>();
        LocalTensor<half> biasBt = biasBtQueue_.AllocTensor<half>();
        DataCopy(biasBt, biasL1, DataCopyParams(1, 2, 0, 0));
        biasBtQueue_.EnQue(biasBt);
        LocalTensor<half> ready = biasBtQueue_.DeQue<half>();
        PipeBarrier<PIPE_ALL>();
        return ready;
    }

    __aicore__ inline void ComputeTile(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs,
        uint32_t mStart, uint16_t validM)
    {
        LocalTensor<half> c1 = c1Queue_.AllocTensor<half>();
        for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
            LocalTensor<half> a2 = a2Queue_.AllocTensor<half>();
            LoadFeatureTile(a2, a1, mStart, kTile * TILE);
            LocalTensor<half> b2 = b2Queue_.AllocTensor<half>();
            LoadData2DParamsV2 bLoad;
            bLoad.mStartPosition = 0;
            bLoad.kStartPosition = 0;
            bLoad.mStep = 1;
            bLoad.kStep = 1;
            bLoad.srcStride = 1;
            bLoad.dstStride = 1;
            LoadData(b2, b1[kTile * TILE_ELEMS], bLoad);
            a2Queue_.EnQue(a2);
            b2Queue_.EnQue(b2);
            LocalTensor<half> a2Ready = a2Queue_.DeQue<half>();
            LocalTensor<half> b2Ready = b2Queue_.DeQue<half>();

            MmadParams mm;
            mm.m = TILE;
            mm.n = TILE;
            mm.k = TILE;
            if constexpr (HAS_BIAS) {
                if (kTile == 0U) {
                    mm.cmatrixSource = true;
                    mm.cmatrixInitVal = false;
                    Mmad(c1, a2Ready, b2Ready, biasBt, mm);
                } else {
                    mm.cmatrixSource = false;
                    mm.cmatrixInitVal = false;
                    Mmad(c1, a2Ready, b2Ready, mm);
                }
            } else {
                mm.cmatrixInitVal = (kTile == 0U);
                Mmad(c1, a2Ready, b2Ready, mm);
            }
            a2Queue_.FreeTensor(a2Ready);
            b2Queue_.FreeTensor(b2Ready);
        }
        c1Queue_.EnQue(c1);
        LocalTensor<half> ready = c1Queue_.DeQue<half>();
        PublishNchwTile(
            ready, batch, outputBase, validOutputs, mStart, validM);
        c1Queue_.FreeTensor(ready);
    }

    __aicore__ inline void LoadFeatureTile(
        const LocalTensor<half>& a2, const LocalTensor<half>& a1,
        uint32_t mStart, uint32_t kStart, uint16_t mExtent = TILE)
    {
        LoadData3DParamsV2<half> load;
        load.padList[0] = static_cast<uint8_t>(tiling_.padLeft);
        load.padList[1] = static_cast<uint8_t>(tiling_.padRight);
        load.padList[2] = static_cast<uint8_t>(tiling_.padTop);
        load.padList[3] = static_cast<uint8_t>(tiling_.padBottom);
        load.l1H = static_cast<uint16_t>(tiling_.inputH);
        load.l1W = static_cast<uint16_t>(tiling_.inputW);
        load.channelSize = TILE;
        load.kExtension = TILE;
        load.mExtension = mExtent;
        load.kStartPt = static_cast<uint16_t>(kStart);
        load.mStartPt = static_cast<uint16_t>(mStart);
        load.strideW = static_cast<uint8_t>(tiling_.strideW);
        load.strideH = static_cast<uint8_t>(tiling_.strideH);
        load.filterW = static_cast<uint8_t>(tiling_.kernelW);
        load.filterH = static_cast<uint8_t>(tiling_.kernelH);
        load.dilationFilterW = static_cast<uint8_t>(tiling_.dilationW);
        load.dilationFilterH = static_cast<uint8_t>(tiling_.dilationH);
        load.enTranspose = false;
        load.enSmallK = false;
        load.padValue = static_cast<half>(0.0f);
        LoadData<half, LOAD3D_PROFILE_CONFIG>(a2, a1, load);
    }

    __aicore__ inline void PublishKSplitNchwBlock(
        const LocalTensor<half>& c1, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs,
        uint32_t mStart, uint16_t mExtent, uint16_t mAligned)
    {
        LocalTensor<half> outputBlock = outputTileBuf_.Get<half>();
        LocalTensor<half> transposed = transposedOutputBuf_.Get<half>();
        LocalTensor<half> outputL1 = mobileOutputL1Buf_.Get<half>();
        FixpipeParamsV220 fix(TILE, mExtent, mAligned, TILE, false);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outputL1, c1, fix);
        PipeBarrier<PIPE_ALL>();
        DataCopy(
            outputBlock, outputL1,
            DataCopyParams(
                static_cast<uint16_t>(
                    mAligned * TILE * sizeof(half) / 32U),
                1, 0, 0));
        PipeBarrier<PIPE_ALL>();

        const uint16_t subMTiles = static_cast<uint16_t>(
            (mExtent + TILE - 1U) / TILE);
        for (uint16_t subM = 0; subM < subMTiles; ++subM) {
            const uint16_t validSubM = static_cast<uint16_t>(
                mExtent - subM * TILE >= TILE
                    ? TILE
                    : mExtent - subM * TILE);
            uint64_t srcList[TILE];
            uint64_t dstList[TILE];
            const uint32_t sourceOffset = subM * TILE_ELEMS;
            for (uint16_t lane = 0; lane < TILE; ++lane) {
                srcList[lane] = reinterpret_cast<uint64_t>(
                    outputBlock[sourceOffset + lane * TILE].GetPhyAddr());
                dstList[lane] = reinterpret_cast<uint64_t>(
                    transposed[lane * TILE].GetPhyAddr());
            }
            TransDataTo5HDParams trans(false, false, 1, 0, 0);
            TransDataTo5HD<half>(dstList, srcList, trans);
            PipeBarrier<PIPE_ALL>();

            const uint32_t outputOffset =
                batch * outputBatchElems_ + outputBase * outputM_ +
                mStart + subM * TILE;
            const DataCopyExtParams tailCopy(
                1, validSubM * sizeof(half), 0, 0, 0);
            for (uint16_t lane = 0; lane < validOutputs; ++lane) {
                DataCopyPad(
                    outputGm_[outputOffset + lane * outputM_],
                    transposed[lane * TILE], tailCopy);
            }
        }
    }

    __aicore__ inline void PublishNchwTile(
        const LocalTensor<half>& c1, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs,
        uint32_t mStart, uint16_t validM)
    {
        LocalTensor<half> outputTile = outputTileBuf_.Get<half>();
        LocalTensor<half> transposed = transposedOutputBuf_.Get<half>();
        LocalTensor<half> outputL1 = mobileOutputL1Buf_.Get<half>();
        FixpipeParamsV220 fix(TILE, validM, TILE, TILE, false);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outputL1, c1, fix);
        PipeBarrier<PIPE_ALL>();
        DataCopy(
            outputTile, outputL1,
            DataCopyParams(TILE, 1, 0, 0));
        PipeBarrier<PIPE_ALL>();

        uint64_t srcList[TILE];
        uint64_t dstList[TILE];
        for (uint16_t lane = 0; lane < TILE; ++lane) {
            srcList[lane] = reinterpret_cast<uint64_t>(
                outputTile[lane * TILE].GetPhyAddr());
            dstList[lane] = reinterpret_cast<uint64_t>(
                transposed[lane * TILE].GetPhyAddr());
        }
        TransDataTo5HDParams trans(false, false, 1, 0, 0);
        TransDataTo5HD<half>(dstList, srcList, trans);
        PipeBarrier<PIPE_ALL>();
        const uint32_t outputOffset =
            batch * outputBatchElems_ + outputBase * outputM_ + mStart;
        if (outputM_ % TILE == 0U && validM == TILE) {
            DataCopy(
                outputGm_[outputOffset], transposed,
                DataCopyParams(
                    static_cast<uint16_t>(validOutputs), 1, 0,
                    static_cast<uint16_t>(mTiles_ - 1U)));
        } else {
            const DataCopyExtParams tailCopy(
                1, validM * sizeof(half), 0, 0, 0);
            for (uint16_t lane = 0; lane < validOutputs; ++lane) {
                DataCopyPad(
                    outputGm_[outputOffset + lane * outputM_],
                    transposed[lane * TILE], tailCopy);
            }
        }
    }

private:
    Conv2DV2TilingDataPod tiling_ {};
    uint32_t inputSpatial_ = 0;
    uint32_t outputM_ = 0;
    uint32_t kernelSpatial_ = 0;
    uint32_t groupChannels_ = 0;
    uint32_t groupOutChannels_ = 0;
    uint32_t kSize_ = 0;
    uint32_t kTiles_ = 0;
    uint32_t mTiles_ = 0;
    uint32_t nTilesPerGroup_ = 0;
    uint32_t inputBatchElems_ = 0;
    uint32_t filterElems_ = 0;
    uint32_t outputBatchElems_ = 0;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xTileBuf_;
    TBuf<TPosition::VECCALC> transposedXTileBuf_;
    TBuf<TPosition::VECCALC> alignedWeightBuf_;
    TBuf<TPosition::VECCALC> weightScratchBuf_;
    TBuf<TPosition::VECCALC> packedWeightBuf_;
    TBuf<TPosition::VECCALC> biasTileBuf_;
    TBuf<TPosition::VECCALC> outputTileBuf_;
    TBuf<TPosition::VECCALC> transposedOutputBuf_;
    TBuf<TPosition::A1> a1Buf_;
    TBuf<TPosition::B1> b1Buf_;
    TBuf<TPosition::A1> biasL1Buf_;
    TBuf<TPosition::C1> mobileOutputL1Buf_;
    TQue<TPosition::A2, 1> a2Queue_;
    TQue<TPosition::B2, 1> b2Queue_;
    TQue<TPosition::CO1, 1> c1Queue_;
    TQue<TPosition::C2, 1> biasBtQueue_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> filterGm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<half> tilingGm_;
    GlobalTensor<half> outputGm_;
};

template <bool HAS_BIAS>
class KernelConv2DV2PatchProjectionNchw {
public:
    __aicore__ inline KernelConv2DV2PatchProjectionNchw() {}

    __aicore__ inline bool Init(
        GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR output,
        const Conv2DV2TilingDataPod& tiling)
    {
        tiling_ = tiling;
        if (!ValidateTiling()) {
            return false;
        }
        inputSpatial_ = tiling_.inputH * tiling_.inputW;
        outputM_ = tiling_.outputH * tiling_.outputW;
        fullK_ = tiling_.inChannels * tiling_.kernelH * tiling_.kernelW;
        kTiles_ = fullK_ / TILE;
        alignedRowM_ = (tiling_.outputW + TILE - 1U) / TILE * TILE;
        rowChunk_ = M_BLOCK / alignedRowM_;
        if (rowChunk_ > PATCH_ROW_CHUNK) {
            rowChunk_ = PATCH_ROW_CHUNK;
        }
        nTiles_ = (tiling_.outChannels + TILE - 1U) / TILE;
        inputBatchElems_ = tiling_.inChannels * inputSpatial_;
        filterElems_ = tiling_.outChannels * fullK_;
        outputBatchElems_ = tiling_.outChannels * outputM_;

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x), tiling_.batch * inputBatchElems_);
        filterGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(filter), filterElems_);
        if constexpr (HAS_BIAS) {
            biasGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ half*>(bias), tiling_.outChannels);
        }
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(output), tiling_.batch * outputBatchElems_);

        const uint32_t a1TileElems = alignedRowM_ * TILE;
        pipe_.InitBuffer(
            a1Buf_, rowChunk_ * kTiles_ *
                a1TileElems * sizeof(half));
        pipe_.InitBuffer(b1Buf_, kTiles_ * TILE_ELEMS * sizeof(half));
        pipe_.InitBuffer(weightTailBuf_, TILE_BYTES);
        pipe_.InitBuffer(outputTileBuf_, OUTPUT_BLOCK_BYTES);
        pipe_.InitBuffer(transposedOutputBuf_, TILE_BYTES);
        pipe_.InitBuffer(
            a2Queue_, 1,
            rowChunk_ * alignedRowM_ *
                PATCH_K_BLOCK * sizeof(half));
        pipe_.InitBuffer(
            b2Queue_, 1, PATCH_K_BLOCK * TILE * sizeof(half));
        pipe_.InitBuffer(c1Queue_, 1, OUTPUT_BLOCK_BYTES);
        pipe_.InitBuffer(mobileOutputL1Buf_, OUTPUT_BLOCK_BYTES);
        if constexpr (HAS_BIAS) {
            pipe_.InitBuffer(biasTileBuf_, BIAS_TRANSFER_ELEMS * sizeof(half));
            pipe_.InitBuffer(biasL1Buf_, BIAS_TRANSFER_ELEMS * sizeof(half));
            pipe_.InitBuffer(
                biasBtQueue_, 1, BIAS_TRANSFER_ELEMS * sizeof(half));
        }
        return true;
    }

    __aicore__ inline void Process()
    {
        LocalTensor<half> a1 = a1Buf_.Get<half>();
        LocalTensor<half> b1 = b1Buf_.Get<half>();
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        for (uint32_t batch = 0; batch < tiling_.batch; ++batch) {
            for (uint32_t outputRow = 0;
                 outputRow < tiling_.outputH;
                 outputRow += rowChunk_) {
                const uint32_t rowCount =
                    tiling_.outputH - outputRow >= rowChunk_
                        ? rowChunk_
                        : tiling_.outputH - outputRow;
                PrepareFeatureRows(a1, batch, outputRow, rowCount);
                for (uint32_t nTile = blockIdx;
                     nTile < nTiles_; nTile += blockNum) {
                    const uint32_t outputBase = nTile * TILE;
                    const uint32_t validOutputs =
                        tiling_.outChannels - outputBase >= TILE
                            ? TILE
                            : tiling_.outChannels - outputBase;
                    PrepareWeightTile(b1, outputBase, validOutputs);
                    if constexpr (HAS_BIAS) {
                        LocalTensor<half> biasBt =
                            PrepareBiasTile(outputBase, validOutputs);
                        ComputeOutputRows(
                            a1, b1, biasBt, batch, outputBase,
                            validOutputs, outputRow, rowCount);
                        biasBtQueue_.FreeTensor(biasBt);
                    } else {
                        LocalTensor<half> noBias;
                        ComputeOutputRows(
                            a1, b1, noBias, batch, outputBase,
                            validOutputs, outputRow, rowCount);
                    }
                }
            }
        }
    }

private:
    __aicore__ inline bool ValidateTiling() const
    {
        if (PATCH_ROW_CHUNK < 1 ||
            PATCH_ROW_CHUNK > 4 ||
            tiling_.version != 2U ||
            tiling_.profile != PATCH_PROJECTION_NCHW_F16_PROFILE ||
            tiling_.batch == 0U || tiling_.inChannels == 0U ||
            tiling_.inChannels > TILE || tiling_.inputH == 0U ||
            tiling_.inputW == 0U || tiling_.outChannels == 0U ||
            tiling_.outputH == 0U || tiling_.outputW == 0U ||
            tiling_.outputW > M_BLOCK || tiling_.kernelH == 0U ||
            tiling_.kernelW != TILE || tiling_.strideH == 0U ||
            tiling_.strideW != TILE || tiling_.dilationH != 1U ||
            tiling_.dilationW != 1U || tiling_.padTop != 0U ||
            tiling_.padBottom != 0U || tiling_.padLeft != 0U ||
            tiling_.padRight != 0U || tiling_.groups != 1U ||
            tiling_.hasBias != static_cast<uint32_t>(HAS_BIAS) ||
            tiling_.offsetX != 0) {
            return false;
        }
        const uint64_t expectedH =
            (static_cast<uint64_t>(tiling_.inputH) - tiling_.kernelH) /
                tiling_.strideH + 1U;
        const uint64_t expectedW =
            (static_cast<uint64_t>(tiling_.inputW) - tiling_.kernelW) /
                tiling_.strideW + 1U;
        if (tiling_.inputH < tiling_.kernelH ||
            tiling_.inputW < tiling_.kernelW ||
            expectedH != tiling_.outputH || expectedW != tiling_.outputW) {
            return false;
        }
        const uint64_t fullK = static_cast<uint64_t>(tiling_.inChannels) *
            tiling_.kernelH * tiling_.kernelW;
        const uint64_t kTiles = fullK / TILE;
        const uint64_t alignedM =
            (tiling_.outputW + TILE - 1U) / TILE * TILE;
        const uint64_t patchRows =
            M_BLOCK / alignedM < PATCH_ROW_CHUNK
                ? M_BLOCK / alignedM
                : PATCH_ROW_CHUNK;
        const uint64_t l1Usage =
            patchRows * kTiles * alignedM * TILE * sizeof(half) +
            kTiles * TILE_ELEMS * sizeof(half) +
            BIAS_TRANSFER_ELEMS * sizeof(half) + OUTPUT_BLOCK_BYTES;
        const uint64_t inputElems = static_cast<uint64_t>(tiling_.batch) *
            tiling_.inChannels * tiling_.inputH * tiling_.inputW;
        const uint64_t filterElems =
            static_cast<uint64_t>(tiling_.outChannels) * fullK;
        const uint64_t outputElems = static_cast<uint64_t>(tiling_.batch) *
            tiling_.outChannels * tiling_.outputH * tiling_.outputW;
        return fullK % TILE == 0U && kTiles > 0U && kTiles <= 65536U &&
            fullK / TILE <= 65536U && alignedM <= M_BLOCK &&
            l1Usage <= L1_BYTES && inputElems <= 0xFFFFFFFFULL &&
            filterElems <= 0xFFFFFFFFULL && outputElems <= 0xFFFFFFFFULL;
    }

    __aicore__ inline void PrepareFeatureRows(
        const LocalTensor<half>& a1, uint32_t batch,
        uint32_t outputRow, uint32_t rowCount)
    {
        const uint32_t matrixElems = alignedRowM_ * TILE;
        for (uint32_t row = 0; row < rowCount; ++row) {
            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                const uint32_t channel = kTile / tiling_.kernelH;
                const uint32_t kernelRow = kTile % tiling_.kernelH;
                const uint32_t inputRow =
                    (outputRow + row) * tiling_.strideH + kernelRow;
                const uint32_t sourceOffset = batch * inputBatchElems_ +
                    channel * inputSpatial_ + inputRow * tiling_.inputW;
                Nd2NzParams copy;
                copy.ndNum = 1;
                copy.nValue = static_cast<uint16_t>(tiling_.outputW);
                copy.dValue = TILE;
                copy.srcNdMatrixStride = 0;
                copy.srcDValue = TILE;
                copy.dstNzC0Stride = static_cast<uint16_t>(alignedRowM_);
                copy.dstNzNStride = 1;
                copy.dstNzMatrixStride = 0;
                const uint32_t destination =
                    kTile * rowCount * matrixElems +
                    row * matrixElems;
                DataCopy(a1[destination], xGm_[sourceOffset], copy);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void PrepareWeightTile(
        const LocalTensor<half>& b1, uint32_t outputBase,
        uint32_t validOutputs)
    {
        const uint16_t sourceStride =
            static_cast<uint16_t>(fullK_ / TILE - 1U);
        if (validOutputs == TILE) {
            const DataCopyParams copy(TILE, 1, sourceStride, 0);
            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                const uint32_t source = outputBase * fullK_ + kTile * TILE;
                DataCopy(
                    b1[kTile * TILE_ELEMS], filterGm_[source], copy);
            }
        } else {
            LocalTensor<half> tail = weightTailBuf_.Get<half>();
            Duplicate(tail, static_cast<half>(0.0f), TILE);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t kTile = 0; kTile < kTiles_; ++kTile) {
                for (uint32_t output = 0; output < TILE; ++output) {
                    const uint32_t destination =
                        kTile * TILE_ELEMS + output * TILE;
                    if (output < validOutputs) {
                        const uint32_t source =
                            (outputBase + output) * fullK_ + kTile * TILE;
                        DataCopy(
                            b1[destination], filterGm_[source],
                            DataCopyParams(1, 1, 0, 0));
                    } else {
                        DataCopy(
                            b1[destination], tail,
                            DataCopyParams(1, 1, 0, 0));
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline LocalTensor<half> PrepareBiasTile(
        uint32_t outputBase, uint32_t validOutputs)
    {
        LocalTensor<half> biasTile = biasTileBuf_.Get<half>();
        LocalTensor<half> biasL1 = biasL1Buf_.Get<half>();
        if (validOutputs == TILE) {
            DataCopy(
                biasTile, biasGm_[outputBase], DataCopyParams(1, 1, 0, 0));
        } else {
            const DataCopyExtParams copy(
                1, validOutputs * sizeof(half), 0, 0, 0);
            const DataCopyPadExtParams<half> pad(
                true, 0, TILE - validOutputs, static_cast<half>(0.0f));
            DataCopyPad(biasTile, biasGm_[outputBase], copy, pad);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(biasL1, biasTile, DataCopyParams(1, 2, 0, 0));
        PipeBarrier<PIPE_ALL>();
        LocalTensor<half> biasBt = biasBtQueue_.AllocTensor<half>();
        DataCopy(biasBt, biasL1, DataCopyParams(1, 2, 0, 0));
        biasBtQueue_.EnQue(biasBt);
        LocalTensor<half> ready = biasBtQueue_.DeQue<half>();
        PipeBarrier<PIPE_ALL>();
        return ready;
    }

    __aicore__ inline void ComputeOutputRows(
        const LocalTensor<half>& a1, const LocalTensor<half>& b1,
        const LocalTensor<half>& biasBt, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs,
        uint32_t outputRow, uint32_t rowCount)
    {
        const uint32_t matrixElems = alignedRowM_ * TILE;
        const uint16_t combinedM = static_cast<uint16_t>(rowCount * alignedRowM_);
        LocalTensor<half> c1 = c1Queue_.AllocTensor<half>();
        const uint32_t kBlocks =
            (fullK_ + PATCH_K_BLOCK - 1U) / PATCH_K_BLOCK;
        for (uint32_t kBlock = 0; kBlock < kBlocks; ++kBlock) {
            const uint32_t kStart = kBlock * PATCH_K_BLOCK;
            const uint16_t currentK = static_cast<uint16_t>(
                fullK_ - kStart >= PATCH_K_BLOCK
                    ? PATCH_K_BLOCK
                    : fullK_ - kStart);
            LocalTensor<half> a2 = a2Queue_.AllocTensor<half>();
            LoadData2DParamsV2 aLoad;
            aLoad.mStartPosition = 0;
            aLoad.kStartPosition = 0;
            aLoad.mStep = static_cast<uint16_t>(combinedM / TILE);
            aLoad.kStep = static_cast<uint16_t>(currentK / TILE);
            aLoad.srcStride = static_cast<uint16_t>(combinedM / TILE);
            aLoad.dstStride = static_cast<uint16_t>(combinedM / TILE);
            const uint32_t a1Offset =
                (kStart / TILE) * rowCount * matrixElems;
            LoadData(a2, a1[a1Offset], aLoad);

            LocalTensor<half> b2 = b2Queue_.AllocTensor<half>();
            LoadData2DParamsV2 bLoad;
            bLoad.mStartPosition = 0;
            bLoad.kStartPosition = 0;
            bLoad.mStep = static_cast<uint16_t>(currentK / TILE);
            bLoad.kStep = 1;
            bLoad.srcStride = static_cast<uint16_t>(currentK / TILE);
            bLoad.dstStride = static_cast<uint16_t>(currentK / TILE);
            LoadData(b2, b1[(kStart / TILE) * TILE_ELEMS], bLoad);
            a2Queue_.EnQue(a2);
            b2Queue_.EnQue(b2);
            LocalTensor<half> a2Ready = a2Queue_.DeQue<half>();
            LocalTensor<half> b2Ready = b2Queue_.DeQue<half>();
            MmadParams mm;
            mm.m = combinedM;
            mm.n = TILE;
            mm.k = currentK;
            if constexpr (HAS_BIAS) {
                if (kBlock == 0U) {
                    mm.cmatrixSource = true;
                    mm.cmatrixInitVal = false;
                    Mmad(c1, a2Ready, b2Ready, biasBt, mm);
                } else {
                    mm.cmatrixSource = false;
                    mm.cmatrixInitVal = false;
                    Mmad(c1, a2Ready, b2Ready, mm);
                }
            } else {
                mm.cmatrixInitVal = (kBlock == 0U);
                Mmad(c1, a2Ready, b2Ready, mm);
            }
            a2Queue_.FreeTensor(a2Ready);
            b2Queue_.FreeTensor(b2Ready);
        }
        c1Queue_.EnQue(c1);
        LocalTensor<half> ready = c1Queue_.DeQue<half>();
        PublishNchwRows(
            ready, batch, outputBase, validOutputs,
            outputRow, rowCount, combinedM);
        c1Queue_.FreeTensor(ready);
    }

    __aicore__ inline void PublishNchwRows(
        const LocalTensor<half>& c1, uint32_t batch,
        uint32_t outputBase, uint32_t validOutputs,
        uint32_t outputRow, uint32_t rowCount, uint16_t combinedM)
    {
        LocalTensor<half> outputBlock = outputTileBuf_.Get<half>();
        LocalTensor<half> transposed = transposedOutputBuf_.Get<half>();
        LocalTensor<half> outputL1 = mobileOutputL1Buf_.Get<half>();
        FixpipeParamsV220 fix(
            TILE, combinedM, combinedM, TILE, false);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outputL1, c1, fix);
        PipeBarrier<PIPE_ALL>();
        DataCopy(
            outputBlock, outputL1,
            DataCopyParams(
                static_cast<uint16_t>(combinedM * TILE * sizeof(half) / 32U),
                1, 0, 0));
        PipeBarrier<PIPE_ALL>();
        const uint32_t subTiles = alignedRowM_ / TILE;
        for (uint32_t row = 0; row < rowCount; ++row) {
            for (uint32_t subM = 0; subM < subTiles; ++subM) {
                const uint16_t validM = static_cast<uint16_t>(
                    tiling_.outputW - subM * TILE >= TILE
                        ? TILE
                        : tiling_.outputW - subM * TILE);
                uint64_t srcList[TILE];
                uint64_t dstList[TILE];
                const uint32_t sourceOffset =
                    (row * alignedRowM_ + subM * TILE) * TILE;
                for (uint16_t lane = 0; lane < TILE; ++lane) {
                    srcList[lane] = reinterpret_cast<uint64_t>(
                        outputBlock[sourceOffset + lane * TILE].GetPhyAddr());
                    dstList[lane] = reinterpret_cast<uint64_t>(
                        transposed[lane * TILE].GetPhyAddr());
                }
                TransDataTo5HDParams trans(false, false, 1, 0, 0);
                TransDataTo5HD<half>(dstList, srcList, trans);
                PipeBarrier<PIPE_ALL>();
                const uint32_t mStart =
                    (outputRow + row) * tiling_.outputW + subM * TILE;
                const uint32_t outputOffset = batch * outputBatchElems_ +
                    outputBase * outputM_ + mStart;
                const DataCopyExtParams copy(
                    1, validM * sizeof(half), 0, 0, 0);
                for (uint16_t lane = 0; lane < validOutputs; ++lane) {
                    DataCopyPad(
                        outputGm_[outputOffset + lane * outputM_],
                        transposed[lane * TILE], copy);
                }
            }
        }
    }

private:
    Conv2DV2TilingDataPod tiling_ {};
    uint32_t inputSpatial_ = 0;
    uint32_t outputM_ = 0;
    uint32_t fullK_ = 0;
    uint32_t kTiles_ = 0;
    uint32_t alignedRowM_ = 0;
    uint32_t rowChunk_ = 0;
    uint32_t nTiles_ = 0;
    uint32_t inputBatchElems_ = 0;
    uint32_t filterElems_ = 0;
    uint32_t outputBatchElems_ = 0;
    TPipe pipe_;
    TBuf<TPosition::A1> a1Buf_;
    TBuf<TPosition::B1> b1Buf_;
    TBuf<TPosition::VECCALC> weightTailBuf_;
    TBuf<TPosition::VECCALC> outputTileBuf_;
    TBuf<TPosition::VECCALC> transposedOutputBuf_;
    TBuf<TPosition::VECCALC> biasTileBuf_;
    TBuf<TPosition::A1> biasL1Buf_;
    TBuf<TPosition::C1> mobileOutputL1Buf_;
    TQue<TPosition::A2, 1> a2Queue_;
    TQue<TPosition::B2, 1> b2Queue_;
    TQue<TPosition::CO1, 1> c1Queue_;
    TQue<TPosition::C2, 1> biasBtQueue_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> filterGm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<half> outputGm_;
};

__aicore__ static __attribute__((noinline)) void RunGroupedCtailBiasProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR tilingAddress,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2GroupedCtailBiasNchw<> op;
    if (op.Init(x, filter, bias, y, tilingAddress, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, false> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedMtailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunLargeSpatialAlignedProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<true, false> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunLargeSpatialAlignedMtailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<true, false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedNhwcHwcnProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedNhwcHwcnMtailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, true, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunGroupedCtailBiasInputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR tilingAddress,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2GroupedCtailBiasNchw<true> op;
    if (op.Init(x, filter, bias, y, tilingAddress, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedInputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, false, false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedInputOutputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, false, true, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunLargeSpatialAlignedInputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<true, false, false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunLargeSpatialAlignedInputOutputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<true, false, true, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedNhwcHwcnInputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, true, false, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

__aicore__ static __attribute__((noinline)) void RunAlignedNhwcHwcnInputOutputTailProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<false, true, true, true> op;
    if (op.Init(x, filter, nullptr, y, tilingData)) {
        op.Process();
    }
}

template <bool LARGE_SPATIAL, bool NHWC,
          bool OUTPUT_M_TAIL, bool INPUT_SPATIAL_TAIL>
__aicore__ static __attribute__((noinline)) void RunAlignedBiasProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2AlignedNchw<
        LARGE_SPATIAL, NHWC, OUTPUT_M_TAIL, INPUT_SPATIAL_TAIL, true> op;
    if (op.Init(x, filter, bias, y, tilingData)) {
        op.Process();
    }
}

template <bool INPUT_SPATIAL_TAIL>
__aicore__ static __attribute__((noinline)) void RunGroupedCtailNoBiasProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR y, GM_ADDR tilingAddress,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2GroupedCtailBiasNchw<INPUT_SPATIAL_TAIL, false> op;
    if (op.Init(x, filter, nullptr, y, tilingAddress, tilingData)) {
        op.Process();
    }
}

template <bool INPUT_SPATIAL_TAIL, bool HAS_BIAS>
__aicore__ static __attribute__((noinline)) void RunKSplitNchwProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
    GM_ADDR tilingAddress, const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2GroupedCtailBiasNchw<
        INPUT_SPATIAL_TAIL, HAS_BIAS, true> op;
    if (op.Init(x, filter, bias, y, tilingAddress, tilingData)) {
        op.Process();
    }
}

template <bool HAS_BIAS>
__aicore__ static __attribute__((noinline)) void RunPatchProjectionNchwProfile(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
    const Conv2DV2TilingDataPod& tilingData)
{
    KernelConv2DV2PatchProjectionNchw<HAS_BIAS> op;
    if (op.Init(x, filter, bias, y, tilingData)) {
        op.Process();
    }
}

extern "C" __global__ __aicore__ void conv2d_v2(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offsetW,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Conv2DV2TilingDataPod);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GET_TILING_DATA_WITH_STRUCT(Conv2DV2TilingDataPod, tilingData, tiling);
    (void)offsetW;
    (void)workspace;
    const bool inputTail =
        tilingData.inputH * tilingData.inputW % TILE != 0U;
    const bool outputTail =
        tilingData.outputH * tilingData.outputW % TILE != 0U;
    const bool hasBias = tilingData.hasBias != 0U;
    const bool groupedProfile =
        tilingData.profile == GROUPED_CTAIL_BIAS_NCHW_F16_PROFILE ||
        tilingData.profile == DEPTHWISE_BIAS_NCHW_F16_PROFILE;

    if (TILING_KEY_IS(8)) {
        if (tilingData.profile != PATCH_PROJECTION_NCHW_F16_PROFILE) {
            return;
        }
        if (hasBias) {
            RunPatchProjectionNchwProfile<true>(
                x, filter, bias, y, tilingData);
        } else {
            RunPatchProjectionNchwProfile<false>(
                x, filter, nullptr, y, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(7)) {
        if (tilingData.profile != KSPLIT_NCHW_F16_PROFILE) {
            return;
        }
        if (hasBias) {
            if (inputTail) {
                RunKSplitNchwProfile<true, true>(
                    x, filter, bias, y, tiling, tilingData);
            } else {
                RunKSplitNchwProfile<false, true>(
                    x, filter, bias, y, tiling, tilingData);
            }
        } else if (inputTail) {
            RunKSplitNchwProfile<true, false>(
                x, filter, nullptr, y, tiling, tilingData);
        } else {
            RunKSplitNchwProfile<false, false>(
                x, filter, nullptr, y, tiling, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(6)) {
        if (!groupedProfile) {
            return;
        }
        if (!hasBias) {
            if (!inputTail) {
                RunGroupedCtailNoBiasProfile<false>(
                    x, filter, y, tiling, tilingData);
            } else {
                RunGroupedCtailNoBiasProfile<true>(
                    x, filter, y, tiling, tilingData);
            }
        } else if (!inputTail) {
            RunGroupedCtailBiasProfile(
                x, filter, bias, y, tiling, tilingData);
        } else {
            RunGroupedCtailBiasInputTailProfile(
                x, filter, bias, y, tiling, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(1)) {
        if (hasBias || inputTail || groupedProfile ||
            tilingData.profile == ALIGNED_NHWC_HWCN_F16_PROFILE) {
            return;
        }
        if (tilingData.kernelH * tilingData.kernelW <= TILE) {
            if (!outputTail) {
                RunAlignedProfile(x, filter, y, tilingData);
            } else {
                RunAlignedMtailProfile(x, filter, y, tilingData);
            }
        } else if (!outputTail) {
            RunLargeSpatialAlignedProfile(x, filter, y, tilingData);
        } else {
            RunLargeSpatialAlignedMtailProfile(x, filter, y, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(2)) {
        if (hasBias || !inputTail || groupedProfile ||
            tilingData.profile == ALIGNED_NHWC_HWCN_F16_PROFILE) {
            return;
        }
        if (tilingData.kernelH * tilingData.kernelW <= TILE) {
            if (!outputTail) {
                RunAlignedInputTailProfile(x, filter, y, tilingData);
            } else {
                RunAlignedInputOutputTailProfile(
                    x, filter, y, tilingData);
            }
        } else if (!outputTail) {
            RunLargeSpatialAlignedInputTailProfile(
                x, filter, y, tilingData);
        } else {
            RunLargeSpatialAlignedInputOutputTailProfile(
                x, filter, y, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(3)) {
        if (hasBias || groupedProfile ||
            tilingData.profile != ALIGNED_NHWC_HWCN_F16_PROFILE) {
            return;
        }
        if (!inputTail) {
            if (!outputTail) {
                RunAlignedNhwcHwcnProfile(x, filter, y, tilingData);
            } else {
                RunAlignedNhwcHwcnMtailProfile(x, filter, y, tilingData);
            }
        } else if (!outputTail) {
            RunAlignedNhwcHwcnInputTailProfile(x, filter, y, tilingData);
        } else {
            RunAlignedNhwcHwcnInputOutputTailProfile(
                x, filter, y, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(4)) {
        if (!hasBias || groupedProfile ||
            tilingData.profile == ALIGNED_NHWC_HWCN_F16_PROFILE) {
            return;
        }
        const bool largeSpatial =
            tilingData.kernelH * tilingData.kernelW > TILE;
        if (!inputTail) {
            if (!largeSpatial && !outputTail) {
                RunAlignedBiasProfile<false, false, false, false>(
                    x, filter, bias, y, tilingData);
            } else if (!largeSpatial) {
                RunAlignedBiasProfile<false, false, true, false>(
                    x, filter, bias, y, tilingData);
            } else if (!outputTail) {
                RunAlignedBiasProfile<true, false, false, false>(
                    x, filter, bias, y, tilingData);
            } else {
                RunAlignedBiasProfile<true, false, true, false>(
                    x, filter, bias, y, tilingData);
            }
        } else if (!largeSpatial && !outputTail) {
            RunAlignedBiasProfile<false, false, false, true>(
                x, filter, bias, y, tilingData);
        } else if (!largeSpatial) {
            RunAlignedBiasProfile<false, false, true, true>(
                x, filter, bias, y, tilingData);
        } else if (!outputTail) {
            RunAlignedBiasProfile<true, false, false, true>(
                x, filter, bias, y, tilingData);
        } else {
            RunAlignedBiasProfile<true, false, true, true>(
                x, filter, bias, y, tilingData);
        }
        return;
    }

    if (TILING_KEY_IS(5)) {
        if (!hasBias || groupedProfile ||
            tilingData.profile != ALIGNED_NHWC_HWCN_F16_PROFILE) {
            return;
        }
        if (!inputTail) {
            if (!outputTail) {
                RunAlignedBiasProfile<false, true, false, false>(
                    x, filter, bias, y, tilingData);
            } else {
                RunAlignedBiasProfile<false, true, true, false>(
                    x, filter, bias, y, tilingData);
            }
        } else if (!outputTail) {
            RunAlignedBiasProfile<false, true, false, true>(
                x, filter, bias, y, tilingData);
        } else {
            RunAlignedBiasProfile<false, true, true, true>(
                x, filter, bias, y, tilingData);
        }
        return;
    }
}
