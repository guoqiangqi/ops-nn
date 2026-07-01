/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*! \file max_pool3d.cpp
 *  \brief V14-1 Ascend C kernel extracted from the direct-call prototype.
 */

#include "max_pool3d_common.h"
#include "max_pool3d_tiling_key.h"
template <typename T>
class KernelMaxPool3d {
public:
    __aicore__ inline KernelMaxPool3d() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR debug, GM_ADDR tiling)
    {
        const __gm__ MaxPool3DKernelTilingData *tilingData = (__gm__ MaxPool3DKernelTilingData *)tiling;
        n = tilingData->n;
        d = tilingData->d;
        h = tilingData->h;
        w = tilingData->w;
        c = tilingData->c;
        kd = tilingData->kd;
        kh = tilingData->kh;
        kw = tilingData->kw;
        sd = tilingData->sd;
        sh = tilingData->sh;
        sw = tilingData->sw;
        dd = tilingData->dd;
        dh = tilingData->dh;
        dw = tilingData->dw;
        od = tilingData->od;
        oh = tilingData->oh;
        ow = tilingData->ow;
        padFront = tilingData->padFront;
        padTop = tilingData->padTop;
        padLeft = tilingData->padLeft;
        dataFormat = tilingData->dataFormat;
        selectedBlockDim = tilingData->blockDim;
        strategyId = tilingData->strategyId;
        tileOutputW = tilingData->tileOutputW;
        tileChannel = tilingData->tileChannel;
        tileInputW = tilingData->tileInputW;
        configuredTilesPerCore = tilingData->tilesPerCore;
        configuredBufferNum = tilingData->bufferNum;

        inputLength = n * d * h * w * c;
        outputLength = n * od * oh * ow * c;

        xGm.SetGlobalBuffer((__gm__ T *)x, inputLength);
        yGm.SetGlobalBuffer((__gm__ T *)y, outputLength);
        debugGm.SetGlobalBuffer((__gm__ uint64_t *)debug,
                                DEBUG_BLOCK_CAPACITY * DEBUG_RECORD_WIDTH);
        pipe.InitBuffer(inputQueue, UB_BUFFER_NUM, UB_BUFFER_BYTES);
        pipe.InitBuffer(outputQueue, UB_BUFFER_NUM, UB_BUFFER_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint64_t channelBytes = c * sizeof(T);
        if (CanUseNdhwcGenericTilePipeline()) {
            ProcessNdhwcGenericTilePipeline();
            return;
        }
        if (CanUseNcdhwGenericTilePipeline()) {
            ProcessNcdhwGenericTilePipeline();
            return;
        }
        if (CanUseNcdhwWholeChannelFastPath()) {
            ProcessNcdhwWholeChannelFastPath();
            return;
        }
        if (CanUseNcdhwRowGroupFastPath()) {
            ProcessNcdhwRowGroupFastPath();
            return;
        }
        if (CanUseNcdhwRowVectorFastPath()) {
            ProcessNcdhwRowVectorFastPath();
            return;
        }
        if (CanUseNcdhwOutDPlaneFastPath()) {
            ProcessNcdhwOutDPlaneFastPath();
            return;
        }
        if (CanUseNdhwcFp32SpatialTileFastPath()) {
            ProcessNdhwcFp32SpatialTileFastPath();
            return;
        }
        if (CanUseNdhwcFp32VectorFastPath()) {
            ProcessNdhwcFp32VectorFastPath();
            return;
        }
        if (CanUseNdhwcFp32WindowVectorFastPath()) {
            ProcessNdhwcFp32WindowVectorFastPath();
            return;
        }
        if (CanUseNdhwcFp16VectorFastPath()) {
            ProcessNdhwcFp16VectorFastPath();
            return;
        }
        if (CanUseNcdhwFp32VectorFastPath() || CanUseNcdhwFp16VectorFastPath()) {
            ProcessNcdhwVectorFastPath();
            return;
        }
        if (CanUseNcdhwWideRowCopyFastPath()) {
            ProcessNcdhwWideRowCopyFastPath();
            return;
        }
        if (dataFormat == DATA_FORMAT_NDHWC &&
            channelBytes >= DATA_COPY_ALIGNMENT_BYTES) {
            ProcessNdhwcUb();
            return;
        }
        const uint64_t inputRowBytes = w * sizeof(T);
        const uint64_t outputRowBytes = ow * sizeof(T);
        if (dataFormat == DATA_FORMAT_NCDHW &&
            inputRowBytes >= DATA_COPY_ALIGNMENT_BYTES &&
            outputRowBytes >= DATA_COPY_ALIGNMENT_BYTES &&
            inputRowBytes <= UB_TILE_BYTES && outputRowBytes <= UB_TILE_BYTES) {
            ProcessNcdhwUb();
            return;
        }
        ProcessScalar();
    }

private:
    __aicore__ inline bool IsGenericVectorType() const
    {
        return sizeof(T) == sizeof(float) || sizeof(T) == sizeof(half);
    }

    // V14 generic pipeline: Host selects this only when every W tile is
    // contiguous, aligned, and fully in bounds. One KD/KH input span contains
    // all KW-shifted vectors required by the output tile.
    __aicore__ inline bool CanUseNdhwcGenericTilePipeline() const
    {
        if (!IsGenericVectorType() ||
            strategyId != MAX_POOL3D_STRATEGY_NDHWC_TILE ||
            dataFormat != DATA_FORMAT_NDHWC ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileOutputW == 0 || tileChannel != c || tileInputW == 0 ||
            od == 0 || oh == 0 || ow == 0 ||
            sw != 1 || padFront != 0 || padTop != 0 || padLeft != 0 ||
            ow % tileOutputW != 0 ||
            (od - 1) * sd + (kd - 1) * dd >= d ||
            (oh - 1) * sh + (kh - 1) * dh >= h ||
            (ow - 1) * sw + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t outputBytes =
            static_cast<uint64_t>(tileOutputW) * c * sizeof(T);
        const uint64_t inputBytes =
            static_cast<uint64_t>(tileInputW) * c * sizeof(T);
        const uint64_t expectedInputW =
            tileOutputW + (kw - 1) * dw;
        return expectedInputW == tileInputW &&
               outputBytes >= DATA_COPY_ALIGNMENT_BYTES &&
               outputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               inputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               outputBytes <= UB_BUFFER_BYTES &&
               inputBytes <= UB_BUFFER_BYTES;
    }

    __aicore__ inline bool CanUseNcdhwGenericTilePipeline() const
    {
        if (!IsGenericVectorType() ||
            strategyId != MAX_POOL3D_STRATEGY_NCDHW_TILE ||
            dataFormat != DATA_FORMAT_NCDHW ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileOutputW == 0 || tileChannel != 1 || tileInputW == 0 ||
            od == 0 || oh == 0 || ow == 0 ||
            padFront != 0 || padTop != 0 || padLeft != 0 ||
            ow % tileOutputW != 0 ||
            (w * sizeof(T)) % DATA_COPY_ALIGNMENT_BYTES != 0 ||
            (od - 1) * sd + (kd - 1) * dd >= d ||
            (oh - 1) * sh + (kh - 1) * dh >= h ||
            (ow - 1) * sw + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t outputBytes =
            static_cast<uint64_t>(tileOutputW) * sizeof(T);
        const uint64_t inputBytes =
            static_cast<uint64_t>(tileInputW) * sizeof(T);
        const uint64_t expectedInputW =
            (tileOutputW - 1) * sw + (kw - 1) * dw + 1;
        const uint64_t tileInputStartBytes =
            static_cast<uint64_t>(tileOutputW) * sw * sizeof(T);
        const uint32_t vectorOutputCount = RoundUpToDataCopyAlignment(
            static_cast<uint32_t>(tileOutputW));
        const uint32_t preparedInputCount = RoundUpToDataCopyAlignment(
            vectorOutputCount + static_cast<uint32_t>((kw - 1) * dw));
        return expectedInputW == tileInputW &&
               inputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               outputBytes <= UB_BUFFER_BYTES &&
               inputBytes <= UB_BUFFER_BYTES &&
               static_cast<uint64_t>(preparedInputCount) * sizeof(T) <=
                   UB_BUFFER_BYTES &&
               (tileOutputW == ow ||
                tileInputStartBytes % DATA_COPY_ALIGNMENT_BYTES == 0);
    }

    __aicore__ inline bool CanUseNcdhwRowGroupFastPath() const
    {
        if (!IsGenericVectorType() ||
            strategyId != MAX_POOL3D_STRATEGY_NCDHW_ROW_GROUP ||
            dataFormat != DATA_FORMAT_NCDHW ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileOutputW < 2 || tileChannel != 1 || tileInputW != w ||
            od == 0 || oh == 0 || ow == 0 ||
            sd != 1 || sh != 1 || sw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0 ||
            (od - 1) + (kd - 1) * dd >= d ||
            (oh - 1) + (kh - 1) * dh >= h ||
            (ow - 1) + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t rowsPerGroup = tileOutputW;
        const uint64_t inputRowsPerGroup =
            rowsPerGroup + (kh - 1) * dh;
        const uint64_t maxAlignmentPrefix =
            DATA_COPY_ALIGNMENT_BYTES - sizeof(T);
        const uint64_t inputBytes =
            inputRowsPerGroup * w * sizeof(T) + maxAlignmentPrefix;
        const uint64_t outputBytes =
            static_cast<uint64_t>(
                RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow))) *
            sizeof(T);
        return rowsPerGroup <= oh &&
               inputRowsPerGroup <= h &&
               inputBytes <= UB_BUFFER_BYTES &&
               outputBytes <= UB_BUFFER_BYTES;
    }

    __aicore__ inline bool CanUseNcdhwWholeChannelFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) ||
            strategyId != MAX_POOL3D_STRATEGY_NCDHW_WHOLE_CHANNEL ||
            dataFormat != DATA_FORMAT_NCDHW ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileChannel != 1 ||
            od == 0 || oh == 0 || ow == 0 ||
            sd != 1 || sh != 1 || sw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0 ||
            (od - 1) + (kd - 1) * dd >= d ||
            (oh - 1) + (kh - 1) * dh >= h ||
            (ow - 1) + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t inputChannelCount = d * h * w;
        const uint64_t outputChannelCount = od * oh * ow;
        const uint64_t inputBytes = inputChannelCount * sizeof(T);
        const uint64_t outputBytes = outputChannelCount * sizeof(T);
        return inputChannelCount == tileInputW &&
               outputChannelCount == tileOutputW &&
               inputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               outputBytes % CACHE_LINE_BYTES == 0 &&
               inputBytes <= UB_BUFFER_BYTES &&
               outputBytes <= UB_BUFFER_BYTES;
    }

    __aicore__ inline bool CanUseNcdhwOutDPlaneFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) ||
            strategyId != MAX_POOL3D_STRATEGY_NCDHW_OUTD_PLANE ||
            dataFormat != DATA_FORMAT_NCDHW ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileOutputW != ow || tileChannel != 1 ||
            tileInputW != h * w ||
            od == 0 || oh == 0 || ow == 0 ||
            kd != 2 || kh != 2 || kw != 2 ||
            sd != 1 || sh != 1 || sw != 1 ||
            dd != 2 || dh != 2 || dw != 2 ||
            padFront != 0 || padTop != 0 || padLeft != 0 ||
            (od - 1) + (kd - 1) * dd >= d ||
            (oh - 1) + (kh - 1) * dh >= h ||
            (ow - 1) + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t inputPlaneCount = h * w;
        const uint64_t inputPlaneBytes = inputPlaneCount * sizeof(T);
        const uint64_t paddedOutputCount =
            oh * RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow));
        const uint64_t outputBytes = paddedOutputCount * sizeof(T);
        return inputPlaneBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               (w * sizeof(T)) % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               inputPlaneBytes <= UB_BUFFER_BYTES &&
               outputBytes <= UB_BUFFER_BYTES;
    }

    __aicore__ inline bool CanUseNcdhwRowVectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) ||
            strategyId != MAX_POOL3D_STRATEGY_NCDHW_ROW_VECTOR ||
            dataFormat != DATA_FORMAT_NCDHW ||
            configuredBufferNum != UB_BUFFER_NUM ||
            tileOutputW != ow || tileChannel != 1 || tileInputW != w ||
            od == 0 || oh == 0 || ow == 0 ||
            sd != 1 || sh != 1 || sw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0 ||
            (od - 1) + (kd - 1) * dd >= d ||
            (oh - 1) + (kh - 1) * dh >= h ||
            (ow - 1) + (kw - 1) * dw >= w) {
            return false;
        }
        const uint64_t inputBytes = w * sizeof(T);
        const uint64_t outputBytes =
            RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow)) * sizeof(T);
        return inputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
               inputBytes <= UB_BUFFER_BYTES &&
               outputBytes <= UB_BUFFER_BYTES;
    }

    __aicore__ inline void ReduceNcdhwContiguousTile(
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<T> inputLocal,
        uint32_t outputCount) const
    {
        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
            const uint32_t sourceOffset =
                static_cast<uint32_t>(kernelW * dw);
            AscendC::Max(outputLocal, outputLocal,
                inputLocal[sourceOffset], outputCount);
        }
    }

    __aicore__ inline bool CanUseNcdhwVectorBody(
        uint32_t outputCount) const
    {
        return sw == 1 &&
               (static_cast<uint64_t>(outputCount) * sizeof(T)) %
                   DATA_COPY_ALIGNMENT_BYTES == 0;
    }

    __aicore__ inline void ReduceNcdhwStridedTile(
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<T> inputLocal,
        uint32_t outputCount) const
    {
        for (uint32_t outputOffset = 0; outputOffset < outputCount;
             ++outputOffset) {
            float currentValue =
                static_cast<float>(outputLocal.GetValue(outputOffset));
            const uint64_t inputStart =
                static_cast<uint64_t>(outputOffset) * sw;
            for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                const uint32_t sourceOffset = static_cast<uint32_t>(
                    inputStart + kernelW * dw);
                const float inputValue =
                    static_cast<float>(inputLocal.GetValue(sourceOffset));
                if (inputValue > currentValue) {
                    currentValue = inputValue;
                }
            }
            outputLocal.SetValue(outputOffset, static_cast<T>(currentValue));
        }
    }

    __aicore__ inline bool CanUseNcdhwRowGroupWVector() const
    {
        return sw == 1 &&
               ow > 0 &&
               ow + (kw - 1) * dw <= w;
    }

    __aicore__ inline bool CanUseNcdhwRowGroupDirectWVector() const
    {
        return (ow * sizeof(T)) % DATA_COPY_ALIGNMENT_BYTES == 0;
    }

    __aicore__ inline void ReduceNcdhwRowGroupWVector(
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<T> inputLocal,
        uint32_t rowAccumulator,
        uint32_t inputRowBase,
        uint32_t outputCount) const
    {
        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
            const uint32_t inputOffset = inputRowBase +
                static_cast<uint32_t>(kernelW * dw);
            AscendC::Max(outputLocal[rowAccumulator],
                         outputLocal[rowAccumulator],
                         inputLocal[inputOffset],
                         outputCount);
        }
    }

    __aicore__ inline void ReduceNcdhwRowGroupHybridWVector(
        AscendC::LocalTensor<T> outputLocal,
        AscendC::LocalTensor<T> inputLocal,
        AscendC::LocalTensor<T> shiftScratch,
        uint32_t rowAccumulator,
        uint32_t inputRowBase,
        uint32_t outputCount,
        uint32_t paddedOutputCount,
        uint32_t availableInputCount)
    {
        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
            const uint32_t inputOffset = inputRowBase +
                static_cast<uint32_t>(kernelW * dw);
            if (inputOffset + paddedOutputCount <= availableInputCount &&
                IsDataCopyAligned(inputOffset)) {
                AscendC::Max(outputLocal[rowAccumulator],
                             outputLocal[rowAccumulator],
                             inputLocal[inputOffset],
                             paddedOutputCount);
                continue;
            }

            for (uint32_t outputOffset = 0; outputOffset < outputCount;
                 ++outputOffset) {
                shiftScratch.SetValue(outputOffset,
                    inputLocal.GetValue(inputOffset + outputOffset));
            }
            AscendC::Max(outputLocal[rowAccumulator],
                         outputLocal[rowAccumulator],
                         shiftScratch,
                         paddedOutputCount);
        }
    }

    __aicore__ inline void CopyNcdhwOutputTile(
        uint64_t outputBase,
        AscendC::LocalTensor<T> outputLocal,
        uint32_t outputCount)
    {
        const uint64_t outputBytes =
            static_cast<uint64_t>(outputCount) * sizeof(T);
        if (outputBytes % DATA_COPY_ALIGNMENT_BYTES == 0 &&
            IsDataCopyAligned(outputBase)) {
            AscendC::DataCopy(yGm[outputBase], outputLocal, outputCount);
            return;
        }
        for (uint32_t outputOffset = 0; outputOffset < outputCount;
             ++outputOffset) {
            yGm.SetValue(outputBase + outputOffset,
                         outputLocal.GetValue(outputOffset));
        }
    }

    __aicore__ inline uint32_t RoundUpToDataCopyAlignment(
        uint32_t elementCount) const
    {
        const uint32_t alignmentElements =
            DATA_COPY_ALIGNMENT_BYTES / sizeof(T);
        return ((elementCount + alignmentElements - 1) /
                alignmentElements) * alignmentElements;
    }

    __aicore__ inline void ProcessNdhwcGenericTilePipeline()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t tilesPerRow = ow / tileOutputW;
        const uint64_t totalTiles = n * od * oh * tilesPerRow;
        const uint64_t baseTileCount = totalTiles / blockNum;
        const uint64_t remainingTiles = totalTiles % blockNum;
        const uint64_t startTile = blockIdx * baseTileCount +
            (blockIdx < remainingTiles ? blockIdx : remainingTiles);
        const uint64_t blockTileCount = baseTileCount +
            (blockIdx < remainingTiles ? 1 : 0);
        const uint64_t endTile = startTile + blockTileCount;

        uint64_t tileInRow = startTile % tilesPerRow;
        uint64_t rowIndex = startTile / tilesPerRow;
        uint64_t outH = rowIndex % oh;
        rowIndex /= oh;
        uint64_t outD = rowIndex % od;
        rowIndex /= od;
        uint64_t outN = rowIndex;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTile);
            debugGm.SetValue(debugOffset + 3, endTile);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, configuredTilesPerCore);
        }

        const uint32_t outputCount =
            static_cast<uint32_t>(static_cast<uint64_t>(tileOutputW) * c);
        const uint32_t inputCount =
            static_cast<uint32_t>(static_cast<uint64_t>(tileInputW) * c);
        const uint64_t planeCount = kd * kh;
        for (uint64_t tileIndex = startTile; tileIndex < endTile; ++tileIndex) {
            const uint64_t outWStart = tileInRow * tileOutputW;
            const uint64_t outputBase =
                ((((outN * od + outD) * oh + outH) * ow + outWStart) * c);
            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), outputCount);

            const uint64_t firstInputD = outD * sd;
            const uint64_t firstInputH = outH * sh;
            uint64_t firstInputBase =
                ((((outN * d + firstInputD) * h + firstInputH) * w +
                   outWStart) * c);
            AscendC::LocalTensor<T> firstInput = inputQueue.AllocTensor<T>();
            AscendC::DataCopy(firstInput, xGm[firstInputBase], inputCount);
            inputQueue.EnQue(firstInput);

            for (uint64_t planeIndex = 0; planeIndex < planeCount; ++planeIndex) {
                AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                const uint64_t nextPlane = planeIndex + 1;
                if (nextPlane < planeCount) {
                    const uint64_t nextKernelD = nextPlane / kh;
                    const uint64_t nextKernelH = nextPlane % kh;
                    const uint64_t nextInputD = outD * sd + nextKernelD * dd;
                    const uint64_t nextInputH = outH * sh + nextKernelH * dh;
                    const uint64_t nextInputBase =
                        ((((outN * d + nextInputD) * h + nextInputH) * w +
                           outWStart) * c);
                    AscendC::LocalTensor<T> nextInput =
                        inputQueue.AllocTensor<T>();
                    AscendC::DataCopy(nextInput, xGm[nextInputBase], inputCount);
                    inputQueue.EnQue(nextInput);
                }
                for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                    const uint32_t sourceOffset = static_cast<uint32_t>(
                        kernelW * dw * c);
                    AscendC::Max(outputLocal, outputLocal,
                        readyInput[sourceOffset], outputCount);
                }
                inputQueue.FreeTensor(readyInput);
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            AscendC::DataCopy(yGm[outputBase], readyOutput, outputCount);
            outputQueue.FreeTensor(readyOutput);

            ++tileInRow;
            if (tileInRow == tilesPerRow) {
                tileInRow = 0;
                ++outH;
                if (outH == oh) {
                    outH = 0;
                    ++outD;
                    if (outD == od) {
                        outD = 0;
                        ++outN;
                    }
                }
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNcdhwWholeChannelFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t channelTaskCount = n * c;
        const uint64_t baseTaskCount = channelTaskCount / blockNum;
        const uint64_t remainingTasks = channelTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t inputChannelCount =
            static_cast<uint32_t>(d * h * w);
        const uint32_t outputChannelCount =
            static_cast<uint32_t>(od * oh * ow);

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * outputChannelCount);
            debugGm.SetValue(debugOffset + 3, endTask * outputChannelCount);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, inputChannelCount);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            const uint64_t outC = taskIndex % c;
            const uint64_t outN = taskIndex / c;
            const uint64_t inputBase = (outN * c + outC) * d * h * w;
            const uint64_t outputBase = (outN * c + outC) * od * oh * ow;

            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
            AscendC::DataCopy(inputLocal, xGm[inputBase], inputChannelCount);
            inputQueue.EnQue(inputLocal);
            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();

            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), outputChannelCount);

            for (uint64_t outD = 0; outD < od; ++outD) {
                for (uint64_t outH = 0; outH < oh; ++outH) {
                    for (uint64_t outW = 0; outW < ow; ++outW) {
                        const uint32_t outputOffset = static_cast<uint32_t>(
                            (outD * oh + outH) * ow + outW);
                        float maxValue = FLOAT_NEGATIVE_INFINITY;
                        for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                            const uint64_t inputD = outD + kernelD * dd;
                            for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                                const uint64_t inputH = outH + kernelH * dh;
                                for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                                    const uint64_t inputW = outW + kernelW * dw;
                                    const uint32_t inputOffset = static_cast<uint32_t>(
                                        (inputD * h + inputH) * w + inputW);
                                    const float inputValue = static_cast<float>(
                                        readyInput.GetValue(inputOffset));
                                    if (inputValue > maxValue) {
                                        maxValue = inputValue;
                                    }
                                }
                            }
                        }
                        outputLocal.SetValue(outputOffset, static_cast<T>(maxValue));
                    }
                }
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            if ((static_cast<uint64_t>(outputChannelCount) * sizeof(T)) %
                    DATA_COPY_ALIGNMENT_BYTES == 0 &&
                IsDataCopyAligned(outputBase)) {
                AscendC::DataCopy(yGm[outputBase], readyOutput,
                                  outputChannelCount);
            } else {
                for (uint32_t outputOffset = 0;
                     outputOffset < outputChannelCount; ++outputOffset) {
                    yGm.SetValue(outputBase + outputOffset,
                                 readyOutput.GetValue(outputOffset));
                }
            }
            outputQueue.FreeTensor(readyOutput);
            inputQueue.FreeTensor(readyInput);
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNcdhwOutDPlaneFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t taskCount = n * c * od;
        uint64_t startTask = 0;
        uint64_t endTask = 0;
        const uint64_t outputPlaneBytes = oh * ow * sizeof(T);
        if (outputPlaneBytes % CACHE_LINE_BYTES != 0) {
            CalculateTailSafeSpatialRange(
                taskCount, outputPlaneBytes, blockNum, blockIdx,
                startTask, endTask);
        } else {
            const uint64_t baseTaskCount = taskCount / blockNum;
            const uint64_t remainingTasks = taskCount % blockNum;
            startTask = blockIdx * baseTaskCount +
                (blockIdx < remainingTasks ? blockIdx : remainingTasks);
            const uint64_t blockTaskCount = baseTaskCount +
                (blockIdx < remainingTasks ? 1 : 0);
            endTask = startTask + blockTaskCount;
        }
        const uint32_t inputPlaneCount = static_cast<uint32_t>(h * w);
        const uint32_t paddedOutputW =
            RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow));
        const uint32_t outputPlaneCount =
            static_cast<uint32_t>(oh) * paddedOutputW;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * oh * ow);
            debugGm.SetValue(debugOffset + 3, endTask * oh * ow);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, paddedOutputW);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), outputPlaneCount);

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const uint64_t inputD = outD + kernelD * dd;
                const uint64_t inputBase =
                    (((outN * c + outC) * d + inputD) * h * w);
                AscendC::LocalTensor<T> inputLocal =
                    inputQueue.AllocTensor<T>();
                AscendC::DataCopy(inputLocal, xGm[inputBase], inputPlaneCount);
                inputQueue.EnQue(inputLocal);
                AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                AscendC::LocalTensor<T> shiftScratch =
                    inputQueue.AllocTensor<T>();
                AscendC::Duplicate(shiftScratch,
                    static_cast<T>(FLOAT_NEGATIVE_INFINITY), paddedOutputW);

                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    for (uint32_t outH = 0;
                         outH < static_cast<uint32_t>(oh); ++outH) {
                        const uint32_t rowAccumulator =
                            outH * paddedOutputW;
                        const uint32_t inputRowBase =
                            static_cast<uint32_t>(
                                (outH + kernelH * dh) * w);
                        ReduceNcdhwRowGroupHybridWVector(
                            outputLocal, readyInput, shiftScratch,
                            rowAccumulator, inputRowBase,
                            static_cast<uint32_t>(ow), paddedOutputW,
                            inputPlaneCount);
                    }
                }
                inputQueue.FreeTensor(shiftScratch);
                inputQueue.FreeTensor(readyInput);
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            const uint64_t outputBase =
                (((outN * c + outC) * od + outD) * oh * ow);
            for (uint32_t outH = 0; outH < static_cast<uint32_t>(oh); ++outH) {
                const uint32_t rowAccumulator = outH * paddedOutputW;
                const uint64_t outputRowBase =
                    outputBase + static_cast<uint64_t>(outH) * ow;
                for (uint32_t outW = 0; outW < static_cast<uint32_t>(ow);
                     ++outW) {
                    yGm.SetValue(outputRowBase + outW,
                        readyOutput.GetValue(rowAccumulator + outW));
                }
            }
            outputQueue.FreeTensor(readyOutput);
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNcdhwRowVectorFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        uint64_t startTask = 0;
        uint64_t endTask = 0;
        const uint64_t outputRowBytes = ow * sizeof(T);
        if (outputRowBytes % CACHE_LINE_BYTES != 0) {
            CalculateTailSafeSpatialRange(
                rowTaskCount, outputRowBytes, blockNum, blockIdx,
                startTask, endTask);
        } else {
            const uint64_t baseTaskCount = rowTaskCount / blockNum;
            const uint64_t remainingTasks = rowTaskCount % blockNum;
            startTask = blockIdx * baseTaskCount +
                (blockIdx < remainingTasks ? blockIdx : remainingTasks);
            const uint64_t blockTaskCount = baseTaskCount +
                (blockIdx < remainingTasks ? 1 : 0);
            endTask = startTask + blockTaskCount;
        }

        const uint32_t inputRowCount = static_cast<uint32_t>(w);
        const uint32_t paddedOutputW =
            RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow));

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * ow);
            debugGm.SetValue(debugOffset + 3, endTask * ow);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, paddedOutputW);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;

            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), paddedOutputW);
            AscendC::LocalTensor<T> shiftScratch = inputQueue.AllocTensor<T>();
            AscendC::Duplicate(shiftScratch,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), paddedOutputW);

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const uint64_t inputD = outD + kernelD * dd;
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const uint64_t inputH = outH + kernelH * dh;
                    const uint64_t inputBase =
                        ((((outN * c + outC) * d + inputD) * h + inputH) * w);
                    AscendC::LocalTensor<T> inputLocal =
                        inputQueue.AllocTensor<T>();
                    AscendC::DataCopy(inputLocal, xGm[inputBase], inputRowCount);
                    inputQueue.EnQue(inputLocal);
                    AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                    ReduceNcdhwRowGroupHybridWVector(
                        outputLocal, readyInput, shiftScratch,
                        0, 0, static_cast<uint32_t>(ow),
                        paddedOutputW, inputRowCount);
                    inputQueue.FreeTensor(readyInput);
                }
            }

            inputQueue.FreeTensor(shiftScratch);
            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            const uint64_t outputBase = taskIndex * ow;
            for (uint32_t outW = 0; outW < static_cast<uint32_t>(ow);
                 ++outW) {
                yGm.SetValue(outputBase + outW,
                    readyOutput.GetValue(outW));
            }
            outputQueue.FreeTensor(readyOutput);
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNcdhwRowGroupFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowsPerGroup = tileOutputW;
        const uint64_t planeTaskCount = n * c * od;
        uint64_t startPlane = 0;
        uint64_t endPlane = 0;
        const uint64_t planeOutputBytes = oh * ow * sizeof(T);
        if (planeOutputBytes % CACHE_LINE_BYTES != 0) {
            CalculateTailSafeSpatialRange(
                planeTaskCount, planeOutputBytes, blockNum, blockIdx,
                startPlane, endPlane);
        } else {
            const uint64_t basePlaneCount = planeTaskCount / blockNum;
            const uint64_t remainingPlanes = planeTaskCount % blockNum;
            startPlane = blockIdx * basePlaneCount +
                (blockIdx < remainingPlanes ? blockIdx : remainingPlanes);
            const uint64_t blockPlaneCount = basePlaneCount +
                (blockIdx < remainingPlanes ? 1 : 0);
            endPlane = startPlane + blockPlaneCount;
        }
        const uint32_t rowAccumulatorStride =
            RoundUpToDataCopyAlignment(static_cast<uint32_t>(ow));

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startPlane * oh * ow);
            debugGm.SetValue(debugOffset + 3, endPlane * oh * ow);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, rowsPerGroup);
        }

        for (uint64_t planeIndex = startPlane; planeIndex < endPlane; ++planeIndex) {
            uint64_t planeTmp = planeIndex;
            const uint64_t firstOutD = planeTmp % od;
            planeTmp /= od;
            const uint64_t outC = planeTmp % c;
            planeTmp /= c;
            const uint64_t outN = planeTmp;

            for (uint64_t firstOutH = 0; firstOutH < oh;
                 firstOutH += rowsPerGroup) {
                const uint64_t activeRows =
                    (firstOutH + rowsPerGroup <= oh) ?
                    rowsPerGroup : (oh - firstOutH);
                const uint64_t inputRowsForGroup =
                    activeRows + (kh - 1) * dh;
                const uint64_t firstRowTask =
                    (((outN * c + outC) * od + firstOutD) * oh + firstOutH);
            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                static_cast<uint32_t>(rowsPerGroup * rowAccumulatorStride));

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const uint64_t inputD = firstOutD + kernelD * dd;
                const uint64_t rawInputBase =
                    ((((outN * c + outC) * d + inputD) * h + firstOutH) * w);
                const uint64_t alignedInputBase =
                    ((rawInputBase * sizeof(T)) / DATA_COPY_ALIGNMENT_BYTES) *
                    (DATA_COPY_ALIGNMENT_BYTES / sizeof(T));
                const uint32_t inputOffsetElements =
                    static_cast<uint32_t>(rawInputBase - alignedInputBase);
                const uint32_t inputCount = RoundUpToDataCopyAlignment(
                    static_cast<uint32_t>(
                        inputOffsetElements + inputRowsForGroup * w));
                AscendC::LocalTensor<T> inputLocal =
                    inputQueue.AllocTensor<T>();
                if (alignedInputBase + inputCount <= inputLength) {
                    AscendC::DataCopy(inputLocal, xGm[alignedInputBase], inputCount);
                } else {
                    AscendC::Duplicate(inputLocal,
                        static_cast<T>(FLOAT_NEGATIVE_INFINITY), inputCount);
                    const uint32_t validInputCount =
                        static_cast<uint32_t>(inputRowsForGroup * w);
                    for (uint32_t inputOffset = 0;
                         inputOffset < validInputCount; ++inputOffset) {
                        inputLocal.SetValue(inputOffsetElements + inputOffset,
                            xGm.GetValue(rawInputBase + inputOffset));
                    }
                }
                inputQueue.EnQue(inputLocal);
                AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                AscendC::LocalTensor<T> shiftScratch =
                    inputQueue.AllocTensor<T>();
                AscendC::Duplicate(shiftScratch,
                    static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                    rowAccumulatorStride);

                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    for (uint32_t rowOffset = 0;
                         rowOffset < static_cast<uint32_t>(activeRows);
                         ++rowOffset) {
                        const uint32_t rowAccumulator =
                            rowOffset * rowAccumulatorStride;
                        const uint32_t inputRowBase = inputOffsetElements +
                            (rowOffset + static_cast<uint32_t>(kernelH * dh)) *
                            static_cast<uint32_t>(w);
                        if (CanUseNcdhwRowGroupWVector()) {
                            if (CanUseNcdhwRowGroupDirectWVector()) {
                                ReduceNcdhwRowGroupWVector(
                                    outputLocal, readyInput, rowAccumulator,
                                    inputRowBase, static_cast<uint32_t>(ow));
                            } else {
                                ReduceNcdhwRowGroupHybridWVector(
                                    outputLocal, readyInput, shiftScratch,
                                    rowAccumulator, inputRowBase,
                                    static_cast<uint32_t>(ow),
                                    rowAccumulatorStride, inputCount);
                            }
                        } else {
                            for (uint32_t outputOffset = 0;
                                 outputOffset < static_cast<uint32_t>(ow);
                                 ++outputOffset) {
                                float currentValue = static_cast<float>(
                                    outputLocal.GetValue(
                                        rowAccumulator + outputOffset));
                                const uint32_t inputStart =
                                    inputRowBase + outputOffset * static_cast<uint32_t>(sw);
                                for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                                    const uint32_t inputOffset = inputStart +
                                        static_cast<uint32_t>(kernelW * dw);
                                    const float inputValue = static_cast<float>(
                                        readyInput.GetValue(inputOffset));
                                    if (inputValue > currentValue) {
                                        currentValue = inputValue;
                                    }
                                }
                                outputLocal.SetValue(rowAccumulator + outputOffset,
                                    static_cast<T>(currentValue));
                            }
                        }
                    }
                }
                inputQueue.FreeTensor(shiftScratch);
                inputQueue.FreeTensor(readyInput);
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            for (uint32_t rowOffset = 0;
                 rowOffset < static_cast<uint32_t>(activeRows);
                 ++rowOffset) {
                const uint64_t rowTask = firstRowTask + rowOffset;
                const uint64_t outputBase = rowTask * ow;
                const uint32_t rowAccumulator =
                    rowOffset * rowAccumulatorStride;
                for (uint32_t outputOffset = 0;
                     outputOffset < static_cast<uint32_t>(ow);
                     ++outputOffset) {
                    yGm.SetValue(outputBase + outputOffset,
                        readyOutput.GetValue(rowAccumulator + outputOffset));
                }
            }
            outputQueue.FreeTensor(readyOutput);
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNcdhwGenericTilePipeline()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t tilesPerRow = ow / tileOutputW;
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t totalTiles = rowTaskCount * tilesPerRow;
        uint64_t startTile = 0;
        uint64_t endTile = 0;
        const uint64_t outputRowBytes = ow * sizeof(T);
        if (outputRowBytes % CACHE_LINE_BYTES != 0) {
            uint64_t startRow = 0;
            uint64_t endRow = 0;
            CalculateTailSafeSpatialRange(
                rowTaskCount, outputRowBytes, blockNum, blockIdx,
                startRow, endRow);
            startTile = startRow * tilesPerRow;
            endTile = endRow * tilesPerRow;
        } else {
            const uint64_t baseTileCount = totalTiles / blockNum;
            const uint64_t remainingTiles = totalTiles % blockNum;
            startTile = blockIdx * baseTileCount +
                (blockIdx < remainingTiles ? blockIdx : remainingTiles);
            const uint64_t blockTileCount = baseTileCount +
                (blockIdx < remainingTiles ? 1 : 0);
            endTile = startTile + blockTileCount;
        }

        uint64_t tileInRow = startTile % tilesPerRow;
        uint64_t rowIndex = startTile / tilesPerRow;
        uint64_t outH = rowIndex % oh;
        rowIndex /= oh;
        uint64_t outD = rowIndex % od;
        rowIndex /= od;
        uint64_t outC = rowIndex % c;
        rowIndex /= c;
        uint64_t outN = rowIndex;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTile);
            debugGm.SetValue(debugOffset + 3, endTile);
            debugGm.SetValue(debugOffset + 4, strategyId);
            debugGm.SetValue(debugOffset + 5, configuredTilesPerCore);
        }

        const uint32_t outputCount = tileOutputW;
        const uint32_t vectorOutputCount =
            RoundUpToDataCopyAlignment(outputCount);
        const uint32_t inputCount = tileInputW;
        const uint32_t preparedInputCount = RoundUpToDataCopyAlignment(
            vectorOutputCount + static_cast<uint32_t>((kw - 1) * dw));
        const uint64_t planeCount = kd * kh;
        for (uint64_t tileIndex = startTile; tileIndex < endTile; ++tileIndex) {
            const uint64_t outWStart = tileInRow * tileOutputW;
            const uint64_t outputBase =
                ((((outN * c + outC) * od + outD) * oh + outH) * ow +
                 outWStart);
            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), vectorOutputCount);

            const uint64_t firstInputD = outD * sd;
            const uint64_t firstInputH = outH * sh;
            const uint64_t firstInputBase =
                ((((outN * c + outC) * d + firstInputD) * h +
                   firstInputH) * w + outWStart * sw);
            AscendC::LocalTensor<T> firstInput = inputQueue.AllocTensor<T>();
            AscendC::Duplicate(firstInput,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), preparedInputCount);
            AscendC::DataCopy(firstInput, xGm[firstInputBase], inputCount);
            inputQueue.EnQue(firstInput);

            for (uint64_t planeIndex = 0; planeIndex < planeCount; ++planeIndex) {
                AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                const uint64_t nextPlane = planeIndex + 1;
                if (nextPlane < planeCount) {
                    const uint64_t nextKernelD = nextPlane / kh;
                    const uint64_t nextKernelH = nextPlane % kh;
                    const uint64_t nextInputD = outD * sd + nextKernelD * dd;
                    const uint64_t nextInputH = outH * sh + nextKernelH * dh;
                    const uint64_t nextInputBase =
                        ((((outN * c + outC) * d + nextInputD) * h +
                           nextInputH) * w + outWStart * sw);
                    AscendC::LocalTensor<T> nextInput =
                        inputQueue.AllocTensor<T>();
                    AscendC::Duplicate(nextInput,
                        static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                        preparedInputCount);
                    AscendC::DataCopy(nextInput, xGm[nextInputBase], inputCount);
                    inputQueue.EnQue(nextInput);
                }
                if (CanUseNcdhwVectorBody(outputCount)) {
                    ReduceNcdhwContiguousTile(
                        outputLocal, readyInput, outputCount);
                } else {
                    ReduceNcdhwStridedTile(
                        outputLocal, readyInput, outputCount);
                }
                inputQueue.FreeTensor(readyInput);
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            CopyNcdhwOutputTile(outputBase, readyOutput, outputCount);
            outputQueue.FreeTensor(readyOutput);

            ++tileInRow;
            if (tileInRow == tilesPerRow) {
                tileInRow = 0;
                ++outH;
                if (outH == oh) {
                    outH = 0;
                    ++outD;
                    if (outD == od) {
                        outD = 0;
                        ++outC;
                        if (outC == c) {
                            outC = 0;
                            ++outN;
                        }
                    }
                }
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: V13 FP32 NDHWC fast path reduces one output spatial point
    // at a time. For large W rows this repeats queue allocation, DataCopy, and
    // kernel-loop overhead for adjacent outputs that are contiguous in memory.
    // CURRENT_EFFECT: V14-1 introduces the first NDHWC spatial-tile path. A
    // tile covers several adjacent W outputs and the full C row, so each
    // pooling-window slice is copied as one contiguous `tileW * C` vector.
    __aicore__ inline bool CanUseNdhwcFp32SpatialTileFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) || dataFormat != DATA_FORMAT_NDHWC) {
            return false;
        }
        const uint64_t channelBytes = c * sizeof(T);
        if (channelBytes < DATA_COPY_ALIGNMENT_BYTES ||
            channelBytes % DATA_COPY_ALIGNMENT_BYTES != 0 ||
            channelBytes > NDHWC_SPATIAL_TILE_BYTES) {
            return false;
        }
        if (dd != 1 || dh != 1 || dw != 1 ||
            sw != 1 || padFront != 0 || padTop != 0 || padLeft != 0) {
            return false;
        }
        const uint64_t maxTileW = NDHWC_SPATIAL_TILE_BYTES / channelBytes;
        if (maxTileW < 2 || ow < 2) {
            return false;
        }
        return (od == 0 || ((od - 1) * sd + (kd - 1) < d)) &&
               (oh == 0 || ((oh - 1) * sh + (kh - 1) < h)) &&
               (ow == 0 || ((ow - 1) * sw + (kw - 1) < w));
    }

    __aicore__ inline void ProcessNdhwcFp32SpatialTileFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * od * oh;
        const uint64_t baseRowCount = rowTaskCount / blockNum;
        const uint64_t remainingRows = rowTaskCount % blockNum;
        const uint64_t startRow = blockIdx * baseRowCount +
            (blockIdx < remainingRows ? blockIdx : remainingRows);
        const uint64_t blockRowCount = baseRowCount +
            (blockIdx < remainingRows ? 1 : 0);
        const uint64_t endRow = startRow + blockRowCount;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startRow * ow * c);
            debugGm.SetValue(debugOffset + 3, endRow * ow * c);
        }

        const uint64_t maxTileW = NDHWC_SPATIAL_TILE_BYTES / (c * sizeof(T));
        for (uint64_t rowIndex = startRow; rowIndex < endRow; ++rowIndex) {
            uint64_t tmp = rowIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputRowBase = rowIndex * ow * c;

            for (uint64_t outWStart = 0; outWStart < ow; outWStart += maxTileW) {
                const uint64_t remainingW = ow - outWStart;
                const uint64_t tileW = remainingW < maxTileW ? remainingW : maxTileW;
                const uint32_t vectorCount = static_cast<uint32_t>(tileW * c);
                AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                                   vectorCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const uint64_t inputD = outD * sd + kernelD;
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const uint64_t inputH = outH * sh + kernelH;
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const uint64_t inputWStart = outWStart + kernelW;
                            const uint64_t inputBase = ((((outN * d + inputD) * h +
                                inputH) * w + inputWStart) * c);

                            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                            AscendC::DataCopy(inputLocal, xGm[inputBase], vectorCount);
                            inputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                            AscendC::Max(outputLocal, outputLocal, readyInput, vectorCount);
                            inputQueue.FreeTensor(readyInput);
                        }
                    }
                }

                outputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                AscendC::DataCopy(yGm[outputRowBase + outWStart * c],
                                  readyOutput, vectorCount);
                outputQueue.FreeTensor(readyOutput);
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: V12 already moved NDHWC channel bodies through UB, but the
    // max update still used per-element GetValue/SetValue and scalar branches.
    // CURRENT_EFFECT: V13-1 limits the first optimization to the safe FP32
    // VALID-like NDHWC body, where all pooling-window coordinates are in range
    // and each channel tile can be updated with Ascend C vector Max.
    __aicore__ inline bool CanUseNdhwcFp32VectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) || dataFormat != DATA_FORMAT_NDHWC) {
            return false;
        }
        const uint64_t channelBytes = c * sizeof(T);
        if (channelBytes < DATA_COPY_ALIGNMENT_BYTES ||
            channelBytes % DATA_COPY_ALIGNMENT_BYTES != 0) {
            return false;
        }
        if (dd != 1 || dh != 1 || dw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0) {
            return false;
        }
        return (od == 0 || ((od - 1) * sd + (kd - 1) < d)) &&
               (oh == 0 || ((oh - 1) * sh + (kh - 1) < h)) &&
               (ow == 0 || ((ow - 1) * sw + (kw - 1) < w));
    }

    // REPLACE_REASON: V13-1 deliberately optimized only FP32 NDHWC to prove the
    // vector Max path in a narrow, measurable case. FP16 still fell back to the
    // V12 scalar channel update inside the UB path.
    // CURRENT_EFFECT: V13-2 enables the same VALID-like NDHWC vector Max fast
    // path for half, so case_053 should improve while case_057 remains on its
    // NCDHW path and BF16 remains on the raw-bit kernel.
    __aicore__ inline bool CanUseNdhwcFp16VectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(half)) || dataFormat != DATA_FORMAT_NDHWC) {
            return false;
        }
        const uint64_t channelBytes = c * sizeof(T);
        if (channelBytes < DATA_COPY_ALIGNMENT_BYTES ||
            channelBytes % DATA_COPY_ALIGNMENT_BYTES != 0) {
            return false;
        }
        if (dd != 1 || dh != 1 || dw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0) {
            return false;
        }
        return (od == 0 || ((od - 1) * sd + (kd - 1) < d)) &&
               (oh == 0 || ((oh - 1) * sh + (kh - 1) < h)) &&
               (ow == 0 || ((ow - 1) * sw + (kw - 1) < w));
    }

    // REPLACE_REASON: V13-1 optimized only fully in-bounds NDHWC FP32 cases.
    // SAME padding, dilation, and channel tails still fell back to ProcessNdhwcUb,
    // where the aligned channel body was reduced with scalar GetValue/SetValue.
    // CURRENT_EFFECT: V13-6 keeps the generic bounds checks for padding/dilation
    // but applies AscendC::Max to every aligned channel body. Residual channels
    // remain on the validated scalar tail, targeting case_065.
    __aicore__ inline bool CanUseNdhwcFp32WindowVectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) || dataFormat != DATA_FORMAT_NDHWC) {
            return false;
        }
        const uint32_t alignedChannelCount = AlignedElementCount(c);
        return alignedChannelCount > 0;
    }

    // REPLACE_REASON: V13-1/V13-2 optimized only NDHWC where C is contiguous.
    // NCDHW stores W contiguously, so the validated V12 path still reduced
    // each output W element with scalar GetValue/SetValue updates.
    // CURRENT_EFFECT: V13-3 enables a VALID-like NCDHW FP32 row fast path. It
    // keeps D/H/C/N task splitting but reduces one contiguous output W row with
    // AscendC::Max over shifted input W slices.
    __aicore__ inline bool CanUseNcdhwFp32VectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) || dataFormat != DATA_FORMAT_NCDHW) {
            return false;
        }
        return CanUseNcdhwVectorFastPathCommon();
    }

    // REPLACE_REASON: V13-3 proved the NCDHW W-row vector reduction on FP32, but
    // FP16 still needs to be tracked as its own performance target instead of an
    // optional side effect.
    // CURRENT_EFFECT: V13-4 formally routes half/float16 NCDHW rows through the
    // same contiguous W-row vector path. case_058_ncdhw_float16_ub is now part
    // of the active profiling set so its latency can be measured directly.
    __aicore__ inline bool CanUseNcdhwFp16VectorFastPath() const
    {
        if (!(sizeof(T) == sizeof(half)) || dataFormat != DATA_FORMAT_NCDHW) {
            return false;
        }
        return CanUseNcdhwVectorFastPathCommon();
    }

    __aicore__ inline bool CanUseNcdhwVectorFastPathCommon() const
    {
        const uint64_t inputRowBytes = w * sizeof(T);
        const uint64_t outputRowBytes = ow * sizeof(T);
        if (inputRowBytes < DATA_COPY_ALIGNMENT_BYTES ||
            outputRowBytes < DATA_COPY_ALIGNMENT_BYTES ||
            inputRowBytes > UB_TILE_BYTES ||
            outputRowBytes > UB_TILE_BYTES) {
            return false;
        }
        if (dd != 1 || dh != 1 || dw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0) {
            return false;
        }
        return (od == 0 || ((od - 1) * sd + (kd - 1) < d)) &&
               (oh == 0 || ((oh - 1) * sh + (kh - 1) < h)) &&
               (ow == 0 || ((ow - 1) * sw + (kw - 1) < w));
    }

    // REPLACE_REASON: The NCDHW vector row path deliberately rejected rows that
    // exceed one UB tile, so case_070 stayed on scalar GM access even though its
    // ksize/stride/dilation make MaxPool3D equivalent to copying each W row.
    // CURRENT_EFFECT: V13-7 handles that narrow oversized-row case by slicing W
    // into UB-sized aligned segments and moving each segment with DataCopy.
    __aicore__ inline bool CanUseNcdhwWideRowCopyFastPath() const
    {
        if (!(sizeof(T) == sizeof(float)) || dataFormat != DATA_FORMAT_NCDHW) {
            return false;
        }
        const uint64_t rowBytes = w * sizeof(T);
        if (rowBytes <= UB_TILE_BYTES ||
            rowBytes % DATA_COPY_ALIGNMENT_BYTES != 0) {
            return false;
        }
        return kd == 1 && kh == 1 && kw == 1 &&
               sd == 1 && sh == 1 && sw == 1 &&
               dd == 1 && dh == 1 && dw == 1 &&
               padFront == 0 && padTop == 0 && padLeft == 0 &&
               od == d && oh == h && ow == w;
    }

    // REPLACE_REASON: The V12 NDHWC UB path used DataCopy only for movement;
    // the actual max reduction was still scalar and dominated PipeUtilization.
    // CURRENT_EFFECT: V13-1 keeps the same tiling/multicore range but performs
    // channel-wise max updates with AscendC::Max, so case_052 should report a
    // higher vector ratio and a lower scalar ratio than the V13-0 baseline.
    __aicore__ inline void ProcessNdhwcFp32VectorFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        const uint64_t baseTaskCount = spatialTaskCount / blockNum;
        const uint64_t remainingTasks = spatialTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * c);
            debugGm.SetValue(debugOffset + 3, endTask * c);
        }

        const uint64_t tileElements = UB_TILE_BYTES / sizeof(T);
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            for (uint64_t channelStart = 0; channelStart < c;
                 channelStart += tileElements) {
                const uint64_t remainingChannels = c - channelStart;
                const uint32_t channelCount = static_cast<uint32_t>(
                    remainingChannels < tileElements ? remainingChannels : tileElements);
                AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                                   channelCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const uint64_t inputD = outD * sd + kernelD;
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const uint64_t inputH = outH * sh + kernelH;
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const uint64_t inputW = outW * sw + kernelW;
                            const uint64_t inputBase = ((((outN * d + inputD) * h +
                                inputH) * w + inputW) * c) + channelStart;

                            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                            AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                            inputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                            AscendC::Max(outputLocal, outputLocal, readyInput, channelCount);
                            inputQueue.FreeTensor(readyInput);
                        }
                    }
                }

                outputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                AscendC::DataCopy(yGm[outputBase + channelStart], readyOutput, channelCount);
                outputQueue.FreeTensor(readyOutput);
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: The FP16 NDHWC case has contiguous C elements just like
    // FP32, but before V13-2 its max update still executed a scalar loop over
    // every channel value.
    // CURRENT_EFFECT: V13-2 performs FP16 channel-tile max updates with
    // AscendC::Max, targeting case_053_ndhwc_float16_ub while preserving the
    // existing scalar fallback for tails and padding/dilation-heavy shapes.
    __aicore__ inline void ProcessNdhwcFp16VectorFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        const uint64_t baseTaskCount = spatialTaskCount / blockNum;
        const uint64_t remainingTasks = spatialTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * c);
            debugGm.SetValue(debugOffset + 3, endTask * c);
        }

        const uint64_t tileElements = UB_TILE_BYTES / sizeof(T);
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            for (uint64_t channelStart = 0; channelStart < c;
                 channelStart += tileElements) {
                const uint64_t remainingChannels = c - channelStart;
                const uint32_t channelCount = static_cast<uint32_t>(
                    remainingChannels < tileElements ? remainingChannels : tileElements);
                AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                                   channelCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const uint64_t inputD = outD * sd + kernelD;
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const uint64_t inputH = outH * sh + kernelH;
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const uint64_t inputW = outW * sw + kernelW;
                            const uint64_t inputBase = ((((outN * d + inputD) * h +
                                inputH) * w + inputW) * c) + channelStart;

                            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                            AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                            inputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                            AscendC::Max(outputLocal, outputLocal, readyInput, channelCount);
                            inputQueue.FreeTensor(readyInput);
                        }
                    }
                }

                outputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                AscendC::DataCopy(yGm[outputBase + channelStart], readyOutput, channelCount);
                outputQueue.FreeTensor(readyOutput);
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessNdhwcFp32WindowVectorFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        uint64_t startTask = 0;
        uint64_t endTask = 0;
        CalculateTailSafeSpatialRange(spatialTaskCount, c * sizeof(T),
                                      blockNum, blockIdx, startTask, endTask);

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * c);
            debugGm.SetValue(debugOffset + 3, endTask * c);
        }

        const uint64_t tileElements = UB_TILE_BYTES / sizeof(T);
        const uint32_t alignedChannelCount = AlignedElementCount(c);
        const bool hasChannelTail = alignedChannelCount < c;
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            for (uint64_t channelStart = 0; channelStart < alignedChannelCount;
                 channelStart += tileElements) {
                const uint64_t remainingChannels = alignedChannelCount - channelStart;
                const uint32_t channelCount = static_cast<uint32_t>(
                    remainingChannels < tileElements ? remainingChannels : tileElements);
                AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                                   channelCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    if (inputD < 0 || inputD >= static_cast<int64_t>(d)) {
                        continue;
                    }
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        if (inputH < 0 || inputH >= static_cast<int64_t>(h)) {
                            continue;
                        }
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                outW * sw + kernelW * dw) - static_cast<int64_t>(padLeft);
                            if (inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }

                            const uint64_t inputBase = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelStart;
                            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                            if (IsDataCopyAligned(inputBase)) {
                                AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                            } else {
                                for (uint32_t copyOffset = 0; copyOffset < channelCount;
                                     ++copyOffset) {
                                    inputLocal.SetValue(copyOffset,
                                        xGm.GetValue(inputBase + copyOffset));
                                }
                            }
                            inputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                            AscendC::Max(outputLocal, outputLocal, readyInput, channelCount);
                            inputQueue.FreeTensor(readyInput);
                        }
                    }
                }

                outputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                if (!hasChannelTail && IsDataCopyAligned(outputBase + channelStart)) {
                    AscendC::DataCopy(yGm[outputBase + channelStart], readyOutput, channelCount);
                } else {
                    for (uint32_t outputOffset = 0; outputOffset < channelCount;
                         ++outputOffset) {
                        yGm.SetValue(outputBase + channelStart + outputOffset,
                                     readyOutput.GetValue(outputOffset));
                    }
                }
                outputQueue.FreeTensor(readyOutput);
            }

            for (uint32_t channelOffset = alignedChannelCount;
                 channelOffset < static_cast<uint32_t>(c); ++channelOffset) {
                float maxValue = FLOAT_NEGATIVE_INFINITY;
                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                outW * sw + kernelW * dw) - static_cast<int64_t>(padLeft);
                            if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                                inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                                inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const uint64_t inputIndex = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelOffset;
                            const float inputValue = static_cast<float>(xGm.GetValue(inputIndex));
                            if (inputValue > maxValue) {
                                maxValue = inputValue;
                            }
                        }
                    }
                }
                yGm.SetValue(outputBase + channelOffset, static_cast<T>(maxValue));
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: The validated scalar path repeatedly reads every channel
    // value from GM for each pooling-window point and writes outputs one by one.
    // CURRENT_EFFECT: NDHWC FP32/FP16 channel bodies move through UB with
    // TPipe, TQue, LocalTensor, and DataCopy; residual channels are completed
    // by the integrated scalar tail inside the same output task.
    __aicore__ inline void ProcessNdhwcUb()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        const uint64_t baseTaskCount = spatialTaskCount / blockNum;
        const uint64_t remainingTasks = spatialTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * c);
            debugGm.SetValue(debugOffset + 3, endTask * c);
        }

        const uint64_t tileElements = UB_TILE_BYTES / sizeof(T);
        const uint32_t alignedChannelCount = AlignedElementCount(c);
        const bool hasChannelTail = alignedChannelCount < c;
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            for (uint64_t channelStart = 0; channelStart < alignedChannelCount;
                 channelStart += tileElements) {
                const uint64_t remainingChannels = alignedChannelCount - channelStart;
                const uint32_t channelCount = static_cast<uint32_t>(
                    remainingChannels < tileElements ? remainingChannels : tileElements);
                AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY), channelCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(outW * sw + kernelW * dw) -
                                static_cast<int64_t>(padLeft);
                            if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                                inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                                inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }

                            const uint64_t inputBase = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelStart;
                            AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                            if (IsDataCopyAligned(inputBase)) {
                                AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                            } else {
                                for (uint32_t copyOffset = 0; copyOffset < channelCount;
                                     ++copyOffset) {
                                    inputLocal.SetValue(copyOffset,
                                        xGm.GetValue(inputBase + copyOffset));
                                }
                            }
                            inputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();
                            for (uint32_t channelOffset = 0; channelOffset < channelCount;
                                 ++channelOffset) {
                                const float inputValue = static_cast<float>(
                                    readyInput.GetValue(channelOffset));
                                const float currentValue = static_cast<float>(
                                    outputLocal.GetValue(channelOffset));
                                if (inputValue > currentValue) {
                                    outputLocal.SetValue(channelOffset, static_cast<T>(inputValue));
                                }
                            }
                            inputQueue.FreeTensor(readyInput);
                        }
                    }
                }

                outputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                if (!hasChannelTail && IsDataCopyAligned(outputBase + channelStart)) {
                    AscendC::DataCopy(yGm[outputBase + channelStart], readyOutput, channelCount);
                } else {
                    for (uint32_t outputOffset = 0; outputOffset < channelCount;
                         ++outputOffset) {
                        yGm.SetValue(outputBase + channelStart + outputOffset,
                                     readyOutput.GetValue(outputOffset));
                    }
                }
                outputQueue.FreeTensor(readyOutput);
            }

            for (uint32_t channelOffset = alignedChannelCount;
                 channelOffset < static_cast<uint32_t>(c); ++channelOffset) {
                float maxValue = FLOAT_NEGATIVE_INFINITY;
                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                outW * sw + kernelW * dw) - static_cast<int64_t>(padLeft);
                            if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                                inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                                inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const uint64_t inputIndex = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelOffset;
                            const float inputValue = static_cast<float>(xGm.GetValue(inputIndex));
                            if (inputValue > maxValue) {
                                maxValue = inputValue;
                            }
                        }
                    }
                }
                yGm.SetValue(outputBase + channelOffset, static_cast<T>(maxValue));
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: The V12 NCDHW UB path copied an input W row to UB but then
    // walked every output W element and every kernel W position with scalar
    // GetValue/SetValue logic.
    // CURRENT_EFFECT: V13-3 initializes the full output W row once, then applies
    // AscendC::Max against contiguous readyInput[kernelW] slices. This targets
    // case_057_ncdhw_float32_ub and V13-4 case_058_ncdhw_float16_ub.
    __aicore__ inline void ProcessNcdhwVectorFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t baseTaskCount = rowTaskCount / blockNum;
        const uint64_t remainingTasks = rowTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t outputCount = static_cast<uint32_t>(ow);
        const uint32_t alignedInputCount = AlignedElementCount(w);
        const uint32_t alignedOutputCount = AlignedElementCount(ow);
        const bool hasOutputTail = alignedOutputCount < ow;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * ow);
            debugGm.SetValue(debugOffset + 3, endTask * ow);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * ow;

            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                               outputCount);

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const uint64_t inputD = outD * sd + kernelD;
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const uint64_t inputH = outH * sh + kernelH;
                    const uint64_t inputBase = ((((outN * c + outC) * d +
                        inputD) * h + inputH) * w);
                    AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                    AscendC::DataCopy(inputLocal, xGm[inputBase], alignedInputCount);
                    inputQueue.EnQue(inputLocal);
                    AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();

                    for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                        AscendC::Max(outputLocal, outputLocal,
                                     readyInput[static_cast<uint32_t>(kernelW)],
                                     outputCount);
                    }
                    inputQueue.FreeTensor(readyInput);
                }
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            uint32_t copiedOutputCount = 0;
            if (!hasOutputTail && IsDataCopyAligned(outputBase)) {
                AscendC::DataCopy(yGm[outputBase], readyOutput, alignedOutputCount);
                copiedOutputCount = alignedOutputCount;
            }
            for (uint32_t outputOffset = copiedOutputCount;
                 outputOffset < outputCount; ++outputOffset) {
                yGm.SetValue(outputBase + outputOffset,
                             readyOutput.GetValue(outputOffset));
            }
            outputQueue.FreeTensor(readyOutput);
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: V13-3/V13-4 optimized only NCDHW rows that fit in a
    // single UB tile. Wider rows, including case_070, remained on scalar GM
    // SetValue/GetValue even when the pooling window is exactly 1x1x1.
    // CURRENT_EFFECT: V13-7 splits each oversized W row into UB-sized aligned
    // chunks, copies GM->UB->GM with DataCopy, and keeps the existing row-level
    // multi-core partitioning. This targets the safe identity-pooling case only.
    __aicore__ inline void ProcessNcdhwWideRowCopyFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t baseTaskCount = rowTaskCount / blockNum;
        const uint64_t remainingTasks = rowTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t tileElements = UB_TILE_BYTES / sizeof(T);
        const uint32_t alignmentElements = DATA_COPY_ALIGNMENT_BYTES / sizeof(T);

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * ow);
            debugGm.SetValue(debugOffset + 3, endTask * ow);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            const uint64_t rowBase = ((((outN * c + outC) * d + outD) * h + outH) * w);
            const uint64_t outputBase = taskIndex * ow;

            for (uint64_t rowOffset = 0; rowOffset < ow; rowOffset += tileElements) {
                const uint64_t remaining = ow - rowOffset;
                const uint32_t copyCount = static_cast<uint32_t>(
                    remaining < tileElements ? remaining : tileElements);
                const bool canCopy = copyCount >= alignmentElements &&
                    (copyCount % alignmentElements) == 0 &&
                    IsDataCopyAligned(rowBase + rowOffset) &&
                    IsDataCopyAligned(outputBase + rowOffset);
                if (canCopy) {
                    AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                    AscendC::DataCopy(inputLocal, xGm[rowBase + rowOffset], copyCount);
                    inputQueue.EnQue(inputLocal);
                    AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();

                    AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
                    for (uint32_t localOffset = 0; localOffset < copyCount; ++localOffset) {
                        outputLocal.SetValue(localOffset,
                                             readyInput.GetValue(localOffset));
                    }
                    outputQueue.EnQue(outputLocal);
                    AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
                    AscendC::DataCopy(yGm[outputBase + rowOffset], readyOutput, copyCount);
                    outputQueue.FreeTensor(readyOutput);
                    inputQueue.FreeTensor(readyInput);
                    continue;
                }
                for (uint32_t scalarOffset = 0; scalarOffset < copyCount; ++scalarOffset) {
                    yGm.SetValue(outputBase + rowOffset + scalarOffset,
                                 xGm.GetValue(rowBase + rowOffset + scalarOffset));
                }
            }
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // V14-9: Simplified NCDHW UB path for tiny output W (ow < 8 for float).
    // Input row is DataCopy-aligned (w*sizeof(T) >= 32 B); output is written
    // back with SetValue.  All max reduction happens in UB.
    __aicore__ inline void ProcessNcdhwUbSmallW()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim &&
               "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t baseTaskCount = rowTaskCount / blockNum;
        const uint64_t remainingTasks = rowTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;

        const uint32_t paddedOut = static_cast<uint32_t>(w);
        const uint32_t outCount = static_cast<uint32_t>(ow);
        const uint32_t inCount = paddedOut;

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            const uint64_t outputBase =
                ((((outN * c + outC) * od + outD) * oh + outH) * ow);

            AscendC::LocalTensor<T> outputLocal =
                outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal,
                static_cast<T>(FLOAT_NEGATIVE_INFINITY), paddedOut);

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const int64_t inputD =
                    static_cast<int64_t>(outD * sd + kernelD * dd) -
                    static_cast<int64_t>(padFront);
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const int64_t inputH =
                        static_cast<int64_t>(outH * sh + kernelH * dh) -
                        static_cast<int64_t>(padTop);
                    if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                        inputH < 0 || inputH >= static_cast<int64_t>(h)) {
                        continue;
                    }
                    const uint64_t inputBase =
                        ((((outN * c + outC) * d +
                           static_cast<uint64_t>(inputD)) * h +
                           static_cast<uint64_t>(inputH)) * w);
                    AscendC::LocalTensor<T> inputLocal =
                        inputQueue.AllocTensor<T>();
                    AscendC::DataCopy(inputLocal, xGm[inputBase],
                                      inCount);

                    for (uint32_t outW = 0; outW < outCount; ++outW) {
                        float best = static_cast<float>(
                            outputLocal.GetValue(outW));
                        for (uint64_t kernelW = 0; kernelW < kw;
                             ++kernelW) {
                            const int64_t inW = static_cast<int64_t>(
                                static_cast<uint64_t>(outW) * sw +
                                kernelW * dw) -
                                static_cast<int64_t>(padLeft);
                            if (inW < 0 ||
                                inW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            float val = static_cast<float>(
                                inputLocal.GetValue(
                                    static_cast<uint32_t>(inW)));
                            if (val > best) best = val;
                        }
                        outputLocal.SetValue(outW,
                            static_cast<T>(best));
                    }
                    inputQueue.FreeTensor(inputLocal);
                }
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput =
                outputQueue.DeQue<T>();
            for (uint32_t outOff = 0; outOff < outCount; ++outOff) {
                yGm.SetValue(outputBase + outOff,
                             readyOutput.GetValue(outOff));
            }
            outputQueue.FreeTensor(readyOutput);
        }

        AscendC::DataCacheCleanAndInvalid<T,
            AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t,
            AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    // REPLACE_REASON: NCDHW stores W contiguously, so the NDHWC channel-copy
    // strategy cannot provide coalesced accesses for this layout.
    // CURRENT_EFFECT: An aligned NCDHW input row is copied to UB for every valid
    // D/H window point. One complete output W row is reduced in UB and copied
    // back in a single transfer; unsupported rows retain the scalar fallback.
    __aicore__ inline void ProcessNcdhwUb()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t baseTaskCount = rowTaskCount / blockNum;
        const uint64_t remainingTasks = rowTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t alignedInputCount = AlignedElementCount(w);
        const uint32_t alignedOutputCount = AlignedElementCount(ow);
        const bool hasOutputTail = alignedOutputCount < ow;

        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startTask * ow);
            debugGm.SetValue(debugOffset + 3, endTask * ow);
        }

        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * ow;

            AscendC::LocalTensor<T> outputLocal = outputQueue.AllocTensor<T>();
            AscendC::Duplicate(outputLocal, static_cast<T>(FLOAT_NEGATIVE_INFINITY),
                               static_cast<uint32_t>(ow));

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                    static_cast<int64_t>(padFront);
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                        static_cast<int64_t>(padTop);
                    if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                        inputH < 0 || inputH >= static_cast<int64_t>(h)) {
                        continue;
                    }

                    const uint64_t inputBase = ((((outN * c + outC) * d +
                        static_cast<uint64_t>(inputD)) * h +
                        static_cast<uint64_t>(inputH)) * w);
                    AscendC::LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
                    uint32_t copiedInputCount = 0;
                    if (IsDataCopyAligned(inputBase)) {
                        AscendC::DataCopy(inputLocal, xGm[inputBase], alignedInputCount);
                        copiedInputCount = alignedInputCount;
                    }
                    for (uint32_t inputOffset = copiedInputCount;
                         inputOffset < static_cast<uint32_t>(w); ++inputOffset) {
                        inputLocal.SetValue(inputOffset,
                            xGm.GetValue(inputBase + inputOffset));
                    }
                    inputQueue.EnQue(inputLocal);
                    AscendC::LocalTensor<T> readyInput = inputQueue.DeQue<T>();

                    for (uint32_t outW = 0; outW < static_cast<uint32_t>(ow); ++outW) {
                        float currentValue = static_cast<float>(outputLocal.GetValue(outW));
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                static_cast<uint64_t>(outW) * sw + kernelW * dw) -
                                static_cast<int64_t>(padLeft);
                            if (inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const float inputValue = static_cast<float>(
                                readyInput.GetValue(static_cast<uint32_t>(inputW)));
                            if (inputValue > currentValue) {
                                currentValue = inputValue;
                            }
                        }
                        outputLocal.SetValue(outW, static_cast<T>(currentValue));
                    }
                    inputQueue.FreeTensor(readyInput);
                }
            }

            outputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<T> readyOutput = outputQueue.DeQue<T>();
            uint32_t copiedOutputCount = 0;
            if (!hasOutputTail && IsDataCopyAligned(outputBase)) {
                AscendC::DataCopy(yGm[outputBase], readyOutput, alignedOutputCount);
                copiedOutputCount = alignedOutputCount;
            }
            for (uint32_t outputOffset = copiedOutputCount;
                 outputOffset < static_cast<uint32_t>(ow); ++outputOffset) {
                yGm.SetValue(outputBase + outputOffset,
                             readyOutput.GetValue(outputOffset));
            }
            outputQueue.FreeTensor(readyOutput);
        }

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline void ProcessScalar()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim && "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t elementsPerCacheLine = CACHE_LINE_BYTES / sizeof(T);
        const uint64_t cacheLineCount =
            (outputLength + elementsPerCacheLine - 1) / elementsPerCacheLine;
        const uint64_t baseCacheLineCount = cacheLineCount / blockNum;
        const uint64_t remainingCacheLines = cacheLineCount % blockNum;
        const uint64_t startCacheLine = blockIdx * baseCacheLineCount +
            (blockIdx < remainingCacheLines ? blockIdx : remainingCacheLines);
        const uint64_t blockCacheLineCount = baseCacheLineCount +
            (blockIdx < remainingCacheLines ? 1 : 0);
        const uint64_t endCacheLine = startCacheLine + blockCacheLineCount;
        const uint64_t startIndex = startCacheLine * elementsPerCacheLine;
        const uint64_t alignedEndIndex = endCacheLine * elementsPerCacheLine;
        const uint64_t endIndex = alignedEndIndex < outputLength ? alignedEndIndex : outputLength;
        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startIndex);
            debugGm.SetValue(debugOffset + 3, endIndex);
        }
        for (uint64_t outIndex = startIndex; outIndex < endIndex; ++outIndex) {
            uint64_t outN = 0;
            uint64_t outD = 0;
            uint64_t outH = 0;
            uint64_t outW = 0;
            uint64_t outC = 0;
            uint64_t tmp = outIndex;
            if (dataFormat == DATA_FORMAT_NCDHW) {
                outW = tmp % ow;
                tmp /= ow;
                outH = tmp % oh;
                tmp /= oh;
                outD = tmp % od;
                tmp /= od;
                outC = tmp % c;
                tmp /= c;
                outN = tmp;
            } else {
                outC = tmp % c;
                tmp /= c;
                outW = tmp % ow;
                tmp /= ow;
                outH = tmp % oh;
                tmp /= oh;
                outD = tmp % od;
                tmp /= od;
                outN = tmp;
            }

            float maxValue = 0.0f;
            bool hasValue = false;
            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                    static_cast<int64_t>(padFront);
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                        static_cast<int64_t>(padTop);
                    for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                        const int64_t inputW = static_cast<int64_t>(outW * sw + kernelW * dw) -
                            static_cast<int64_t>(padLeft);
                        if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                            inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                            inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                            continue;
                        }

                        const uint64_t inputIndex = GetInputIndex(outN,
                            static_cast<uint64_t>(inputD),
                            static_cast<uint64_t>(inputH),
                            static_cast<uint64_t>(inputW),
                            outC);
                        const float value = static_cast<float>(xGm.GetValue(inputIndex));
                        if (!hasValue || value > maxValue) {
                            maxValue = value;
                            hasValue = true;
                        }
                    }
                }
            }

            yGm.SetValue(outIndex, static_cast<T>(hasValue ? maxValue : FLOAT_NEGATIVE_INFINITY));
        }

        // REPLACE_REASON: Multi-core scalar SetValue stores can leave the final
        // partial cache line dirty, so Host reads zeros even though the block ran.
        // CURRENT_EFFECT: Every block writes back all dirty output and diagnostic
        // cache lines before returning from the kernel.
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

private:
    __aicore__ inline bool IsDataCopyAligned(uint64_t elementOffset) const
    {
        return elementOffset * sizeof(T) % DATA_COPY_ALIGNMENT_BYTES == 0;
    }

    __aicore__ inline uint32_t AlignedElementCount(uint64_t elementCount) const
    {
        const uint64_t alignedBytes =
            (elementCount * sizeof(T) / DATA_COPY_ALIGNMENT_BYTES) *
            DATA_COPY_ALIGNMENT_BYTES;
        return static_cast<uint32_t>(alignedBytes / sizeof(T));
    }

    __aicore__ inline uint64_t Gcd(uint64_t left, uint64_t right) const
    {
        while (right != 0) {
            const uint64_t tmp = left % right;
            left = right;
            right = tmp;
        }
        return left == 0 ? 1 : left;
    }

    __aicore__ inline void CalculateTailSafeSpatialRange(uint64_t spatialTaskCount,
                                                         uint64_t rowBytes,
                                                         uint64_t blockNum,
                                                         uint64_t blockIdx,
                                                         uint64_t &startTask,
                                                         uint64_t &endTask) const
    {
        const uint64_t gcd = Gcd(rowBytes, CACHE_LINE_BYTES);
        const uint64_t taskGroup = CACHE_LINE_BYTES / gcd;
        const uint64_t groupCount = (spatialTaskCount + taskGroup - 1) / taskGroup;
        const uint64_t baseGroupCount = groupCount / blockNum;
        const uint64_t remainingGroups = groupCount % blockNum;
        const uint64_t startGroup = blockIdx * baseGroupCount +
            (blockIdx < remainingGroups ? blockIdx : remainingGroups);
        const uint64_t blockGroupCount = baseGroupCount +
            (blockIdx < remainingGroups ? 1 : 0);
        const uint64_t endGroup = startGroup + blockGroupCount;
        startTask = startGroup * taskGroup;
        const uint64_t rawEndTask = endGroup * taskGroup;
        endTask = rawEndTask < spatialTaskCount ? rawEndTask : spatialTaskCount;
    }

    __aicore__ inline uint64_t GetInputIndex(uint64_t inputN, uint64_t inputD,
                                             uint64_t inputH, uint64_t inputW, uint64_t inputC) const
    {
        if (dataFormat == DATA_FORMAT_NCDHW) {
            return ((((inputN * c + inputC) * d + inputD) * h + inputH) * w + inputW);
        }
        return ((((inputN * d + inputD) * h + inputH) * w + inputW) * c + inputC);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, UB_BUFFER_NUM> inputQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, UB_BUFFER_NUM> outputQueue;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;
    AscendC::GlobalTensor<uint64_t> debugGm;
    uint64_t n;
    uint64_t d;
    uint64_t h;
    uint64_t w;
    uint64_t c;
    uint64_t kd;
    uint64_t kh;
    uint64_t kw;
    uint64_t sd;
    uint64_t sh;
    uint64_t sw;
    uint64_t dd;
    uint64_t dh;
    uint64_t dw;
    uint64_t od;
    uint64_t oh;
    uint64_t ow;
    uint64_t padFront;
    uint64_t padTop;
    uint64_t padLeft;
    uint32_t dataFormat;
    uint64_t inputLength;
    uint64_t outputLength;
    uint32_t selectedBlockDim;
    uint32_t strategyId;
    uint32_t tileOutputW;
    uint32_t tileChannel;
    uint32_t tileInputW;
    uint32_t configuredTilesPerCore;
    uint32_t configuredBufferNum;
};

class KernelMaxPool3dBFloat16 {
public:
    __aicore__ inline KernelMaxPool3dBFloat16() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR debug, GM_ADDR tiling)
    {
        const __gm__ MaxPool3DKernelTilingData *tilingData = (__gm__ MaxPool3DKernelTilingData *)tiling;
        n = tilingData->n;
        d = tilingData->d;
        h = tilingData->h;
        w = tilingData->w;
        c = tilingData->c;
        kd = tilingData->kd;
        kh = tilingData->kh;
        kw = tilingData->kw;
        sd = tilingData->sd;
        sh = tilingData->sh;
        sw = tilingData->sw;
        dd = tilingData->dd;
        dh = tilingData->dh;
        dw = tilingData->dw;
        od = tilingData->od;
        oh = tilingData->oh;
        ow = tilingData->ow;
        padFront = tilingData->padFront;
        padTop = tilingData->padTop;
        padLeft = tilingData->padLeft;
        dataFormat = tilingData->dataFormat;
        selectedBlockDim = tilingData->blockDim;

        inputLength = n * d * h * w * c;
        outputLength = n * od * oh * ow * c;
        xGm.SetGlobalBuffer((__gm__ uint16_t *)x, inputLength);
        yGm.SetGlobalBuffer((__gm__ uint16_t *)y, outputLength);
        debugGm.SetGlobalBuffer((__gm__ uint64_t *)debug,
                                DEBUG_BLOCK_CAPACITY * DEBUG_RECORD_WIDTH);
        bfloat16Pipe.InitBuffer(bfloat16InputQueue, UB_BUFFER_NUM, UB_TILE_BYTES);
        bfloat16Pipe.InitBuffer(bfloat16OutputQueue, UB_BUFFER_NUM, UB_TILE_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint64_t channelBytes = c * sizeof(uint16_t);
        if (CanUseBfloat16NdhwcFastPath()) {
            ProcessBfloat16NdhwcFastPath();
            return;
        }
        if (dataFormat == DATA_FORMAT_NDHWC &&
            channelBytes >= DATA_COPY_ALIGNMENT_BYTES) {
            ProcessBfloat16NdhwcUb();
            return;
        }
        const uint64_t inputRowBytes = w * sizeof(uint16_t);
        const uint64_t outputRowBytes = ow * sizeof(uint16_t);
        if (dataFormat == DATA_FORMAT_NCDHW &&
            inputRowBytes >= DATA_COPY_ALIGNMENT_BYTES &&
            outputRowBytes >= DATA_COPY_ALIGNMENT_BYTES &&
            inputRowBytes <= UB_TILE_BYTES && outputRowBytes <= UB_TILE_BYTES) {
            ProcessBfloat16NcdhwUb();
            return;
        }
        ProcessScalar();
    }

private:
    // REPLACE_REASON: The V12/V13 BF16 NDHWC UB path was correct but still paid
    // padding/dilation boundary checks and alignment fallbacks for every
    // pooling-window point, even for the clean VALID-like profiling case.
    // CURRENT_EFFECT: V13-5 added the narrow BF16 NDHWC fast path. V13-8 seeds
    // the output tile from the first valid window point. V13-9 also replaces
    // repeated generic order-key comparisons with a sign-aware BF16 bit compare,
    // avoiding unsupported BF16 casts while reducing scalar compare work for
    // case_061.
    __aicore__ inline bool CanUseBfloat16NdhwcFastPath() const
    {
        if (dataFormat != DATA_FORMAT_NDHWC) {
            return false;
        }
        const uint64_t channelBytes = c * sizeof(uint16_t);
        if (channelBytes < DATA_COPY_ALIGNMENT_BYTES ||
            channelBytes % DATA_COPY_ALIGNMENT_BYTES != 0 ||
            channelBytes > UB_TILE_BYTES) {
            return false;
        }
        if (dd != 1 || dh != 1 || dw != 1 ||
            padFront != 0 || padTop != 0 || padLeft != 0) {
            return false;
        }
        return (od == 0 || ((od - 1) * sd + (kd - 1) < d)) &&
               (oh == 0 || ((oh - 1) * sh + (kh - 1) < h)) &&
               (ow == 0 || ((ow - 1) * sw + (kw - 1) < w));
    }

    __aicore__ inline void ProcessBfloat16NdhwcFastPath()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        const uint64_t baseTaskCount = spatialTaskCount / blockNum;
        const uint64_t remainingTasks = spatialTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t channelCount = static_cast<uint32_t>(c);

        RecordBlockRange(blockIdx, blockNum, startTask * c, endTask * c);
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            AscendC::LocalTensor<uint16_t> outputLocal =
                bfloat16OutputQueue.AllocTensor<uint16_t>();
            bool hasSeedValue = false;

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const uint64_t inputD = outD * sd + kernelD;
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const uint64_t inputH = outH * sh + kernelH;
                    for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                        const uint64_t inputW = outW * sw + kernelW;
                        const uint64_t inputBase = ((((outN * d + inputD) * h +
                            inputH) * w + inputW) * c);
                        AscendC::LocalTensor<uint16_t> inputLocal =
                            bfloat16InputQueue.AllocTensor<uint16_t>();
                        AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                        bfloat16InputQueue.EnQue(inputLocal);
                        AscendC::LocalTensor<uint16_t> readyInput =
                            bfloat16InputQueue.DeQue<uint16_t>();
                        if (!hasSeedValue) {
                            CopyBfloat16LocalTensor(outputLocal, readyInput, channelCount);
                            hasSeedValue = true;
                            bfloat16InputQueue.FreeTensor(readyInput);
                            continue;
                        }
                        for (uint32_t channelOffset = 0; channelOffset < channelCount;
                             ++channelOffset) {
                            const uint16_t inputBits = readyInput.GetValue(channelOffset);
                            const uint16_t currentBits = outputLocal.GetValue(channelOffset);
                            if (IsBfloat16GreaterFast(inputBits, currentBits)) {
                                outputLocal.SetValue(channelOffset, inputBits);
                            }
                        }
                        bfloat16InputQueue.FreeTensor(readyInput);
                    }
                }
            }

            bfloat16OutputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<uint16_t> readyOutput =
                bfloat16OutputQueue.DeQue<uint16_t>();
            AscendC::DataCopy(yGm[outputBase], readyOutput, channelCount);
            bfloat16OutputQueue.FreeTensor(readyOutput);
        }
        AscendC::DataCacheCleanAndInvalid<uint16_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        FlushDebug();
    }

    // REPLACE_REASON: The BF16 scalar kernel previously performed one GM access
    // per pooling value because native BF16 scalar casts are unsupported on the
    // target compiler/backend.
    // CURRENT_EFFECT: Aligned NDHWC channel segments move as raw uint16_t values
    // through UB. Reduction compares BFloat16OrderKey values without BF16 casts.
    __aicore__ inline void ProcessBfloat16NdhwcUb()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t spatialTaskCount = n * od * oh * ow;
        const uint64_t baseTaskCount = spatialTaskCount / blockNum;
        const uint64_t remainingTasks = spatialTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;

        RecordBlockRange(blockIdx, blockNum, startTask * c, endTask * c);
        const uint64_t tileElements = UB_TILE_BYTES / sizeof(uint16_t);
        const uint32_t alignedChannelCount = AlignedElementCount(c);
        const bool hasChannelTail = alignedChannelCount < c;
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outW = tmp % ow;
            tmp /= ow;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * c;

            for (uint64_t channelStart = 0; channelStart < alignedChannelCount;
                 channelStart += tileElements) {
                const uint64_t remainingChannels = alignedChannelCount - channelStart;
                const uint32_t channelCount = static_cast<uint32_t>(
                    remainingChannels < tileElements ? remainingChannels : tileElements);
                AscendC::LocalTensor<uint16_t> outputLocal =
                    bfloat16OutputQueue.AllocTensor<uint16_t>();
                AscendC::Duplicate(outputLocal, static_cast<uint16_t>(0xFF80U), channelCount);

                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                outW * sw + kernelW * dw) - static_cast<int64_t>(padLeft);
                            if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                                inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                                inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const uint64_t inputBase = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelStart;
                            AscendC::LocalTensor<uint16_t> inputLocal =
                                bfloat16InputQueue.AllocTensor<uint16_t>();
                            if (IsDataCopyAligned(inputBase)) {
                                AscendC::DataCopy(inputLocal, xGm[inputBase], channelCount);
                            } else {
                                for (uint32_t copyOffset = 0; copyOffset < channelCount;
                                     ++copyOffset) {
                                    inputLocal.SetValue(copyOffset,
                                        xGm.GetValue(inputBase + copyOffset));
                                }
                            }
                            bfloat16InputQueue.EnQue(inputLocal);
                            AscendC::LocalTensor<uint16_t> readyInput =
                                bfloat16InputQueue.DeQue<uint16_t>();
                            for (uint32_t channelOffset = 0; channelOffset < channelCount;
                                 ++channelOffset) {
                                const uint16_t inputBits = readyInput.GetValue(channelOffset);
                                const uint16_t currentBits = outputLocal.GetValue(channelOffset);
                                if (BFloat16OrderKey(inputBits) >
                                    BFloat16OrderKey(currentBits)) {
                                    outputLocal.SetValue(channelOffset, inputBits);
                                }
                            }
                            bfloat16InputQueue.FreeTensor(readyInput);
                        }
                    }
                }
                bfloat16OutputQueue.EnQue(outputLocal);
                AscendC::LocalTensor<uint16_t> readyOutput =
                    bfloat16OutputQueue.DeQue<uint16_t>();
                if (!hasChannelTail && IsDataCopyAligned(outputBase + channelStart)) {
                    AscendC::DataCopy(yGm[outputBase + channelStart], readyOutput, channelCount);
                } else {
                    for (uint32_t outputOffset = 0; outputOffset < channelCount;
                         ++outputOffset) {
                        yGm.SetValue(outputBase + channelStart + outputOffset,
                                     readyOutput.GetValue(outputOffset));
                    }
                }
                bfloat16OutputQueue.FreeTensor(readyOutput);
            }

            for (uint32_t channelOffset = alignedChannelCount;
                 channelOffset < static_cast<uint32_t>(c); ++channelOffset) {
                uint16_t maxBits = static_cast<uint16_t>(0xFF80U);
                for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                    const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                        static_cast<int64_t>(padFront);
                    for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                        const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                            static_cast<int64_t>(padTop);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                outW * sw + kernelW * dw) - static_cast<int64_t>(padLeft);
                            if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                                inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                                inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const uint64_t inputIndex = ((((outN * d +
                                static_cast<uint64_t>(inputD)) * h +
                                static_cast<uint64_t>(inputH)) * w +
                                static_cast<uint64_t>(inputW)) * c) + channelOffset;
                            const uint16_t inputBits = xGm.GetValue(inputIndex);
                            if (BFloat16OrderKey(inputBits) > BFloat16OrderKey(maxBits)) {
                                maxBits = inputBits;
                            }
                        }
                    }
                }
                yGm.SetValue(outputBase + channelOffset, maxBits);
            }
        }
        AscendC::DataCacheCleanAndInvalid<uint16_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        FlushDebug();
    }

    // REPLACE_REASON: NCDHW BF16 rows are contiguous in W but previously stayed
    // on scalar GM accesses even when they satisfied DataCopy alignment.
    // CURRENT_EFFECT: Aligned input/output W rows are transferred as uint16_t,
    // reduced in UB with raw-bit ordering, and written back one row at a time.
    __aicore__ inline void ProcessBfloat16NcdhwUb()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t rowTaskCount = n * c * od * oh;
        const uint64_t baseTaskCount = rowTaskCount / blockNum;
        const uint64_t remainingTasks = rowTaskCount % blockNum;
        const uint64_t startTask = blockIdx * baseTaskCount +
            (blockIdx < remainingTasks ? blockIdx : remainingTasks);
        const uint64_t blockTaskCount = baseTaskCount +
            (blockIdx < remainingTasks ? 1 : 0);
        const uint64_t endTask = startTask + blockTaskCount;
        const uint32_t alignedInputCount = AlignedElementCount(w);
        const uint32_t alignedOutputCount = AlignedElementCount(ow);
        const bool hasOutputTail = alignedOutputCount < ow;

        RecordBlockRange(blockIdx, blockNum, startTask * ow, endTask * ow);
        for (uint64_t taskIndex = startTask; taskIndex < endTask; ++taskIndex) {
            uint64_t tmp = taskIndex;
            const uint64_t outH = tmp % oh;
            tmp /= oh;
            const uint64_t outD = tmp % od;
            tmp /= od;
            const uint64_t outC = tmp % c;
            tmp /= c;
            const uint64_t outN = tmp;
            const uint64_t outputBase = taskIndex * ow;
            AscendC::LocalTensor<uint16_t> outputLocal =
                bfloat16OutputQueue.AllocTensor<uint16_t>();
            AscendC::Duplicate(outputLocal, static_cast<uint16_t>(0xFF80U),
                               static_cast<uint32_t>(ow));

            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                    static_cast<int64_t>(padFront);
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                        static_cast<int64_t>(padTop);
                    if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                        inputH < 0 || inputH >= static_cast<int64_t>(h)) {
                        continue;
                    }
                    const uint64_t inputBase = ((((outN * c + outC) * d +
                        static_cast<uint64_t>(inputD)) * h +
                        static_cast<uint64_t>(inputH)) * w);
                    AscendC::LocalTensor<uint16_t> inputLocal =
                        bfloat16InputQueue.AllocTensor<uint16_t>();
                    uint32_t copiedInputCount = 0;
                    if (IsDataCopyAligned(inputBase)) {
                        AscendC::DataCopy(inputLocal, xGm[inputBase], alignedInputCount);
                        copiedInputCount = alignedInputCount;
                    }
                    for (uint32_t inputOffset = copiedInputCount;
                         inputOffset < static_cast<uint32_t>(w); ++inputOffset) {
                        inputLocal.SetValue(inputOffset,
                            xGm.GetValue(inputBase + inputOffset));
                    }
                    bfloat16InputQueue.EnQue(inputLocal);
                    AscendC::LocalTensor<uint16_t> readyInput =
                        bfloat16InputQueue.DeQue<uint16_t>();
                    for (uint32_t outW = 0; outW < static_cast<uint32_t>(ow); ++outW) {
                        uint16_t currentBits = outputLocal.GetValue(outW);
                        for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                            const int64_t inputW = static_cast<int64_t>(
                                static_cast<uint64_t>(outW) * sw + kernelW * dw) -
                                static_cast<int64_t>(padLeft);
                            if (inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                                continue;
                            }
                            const uint16_t inputBits = readyInput.GetValue(
                                static_cast<uint32_t>(inputW));
                            if (BFloat16OrderKey(inputBits) >
                                BFloat16OrderKey(currentBits)) {
                                currentBits = inputBits;
                            }
                        }
                        outputLocal.SetValue(outW, currentBits);
                    }
                    bfloat16InputQueue.FreeTensor(readyInput);
                }
            }
            bfloat16OutputQueue.EnQue(outputLocal);
            AscendC::LocalTensor<uint16_t> readyOutput =
                bfloat16OutputQueue.DeQue<uint16_t>();
            uint32_t copiedOutputCount = 0;
            if (!hasOutputTail && IsDataCopyAligned(outputBase)) {
                AscendC::DataCopy(yGm[outputBase], readyOutput, alignedOutputCount);
                copiedOutputCount = alignedOutputCount;
            }
            for (uint32_t outputOffset = copiedOutputCount;
                 outputOffset < static_cast<uint32_t>(ow); ++outputOffset) {
                yGm.SetValue(outputBase + outputOffset,
                             readyOutput.GetValue(outputOffset));
            }
            bfloat16OutputQueue.FreeTensor(readyOutput);
        }
        AscendC::DataCacheCleanAndInvalid<uint16_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        FlushDebug();
    }

    __aicore__ inline void ProcessScalar()
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        ASSERT(AscendC::GetBlockNum() == selectedBlockDim && "block dim must match tiling!");
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        const uint64_t elementsPerCacheLine = CACHE_LINE_BYTES / sizeof(uint16_t);
        const uint64_t cacheLineCount =
            (outputLength + elementsPerCacheLine - 1) / elementsPerCacheLine;
        const uint64_t baseCacheLineCount = cacheLineCount / blockNum;
        const uint64_t remainingCacheLines = cacheLineCount % blockNum;
        const uint64_t startCacheLine = blockIdx * baseCacheLineCount +
            (blockIdx < remainingCacheLines ? blockIdx : remainingCacheLines);
        const uint64_t blockCacheLineCount = baseCacheLineCount +
            (blockIdx < remainingCacheLines ? 1 : 0);
        const uint64_t endCacheLine = startCacheLine + blockCacheLineCount;
        const uint64_t startIndex = startCacheLine * elementsPerCacheLine;
        const uint64_t alignedEndIndex = endCacheLine * elementsPerCacheLine;
        const uint64_t endIndex = alignedEndIndex < outputLength ? alignedEndIndex : outputLength;
        if (blockIdx < DEBUG_BLOCK_CAPACITY) {
            const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
            debugGm.SetValue(debugOffset, blockIdx);
            debugGm.SetValue(debugOffset + 1, blockNum);
            debugGm.SetValue(debugOffset + 2, startIndex);
            debugGm.SetValue(debugOffset + 3, endIndex);
        }
        for (uint64_t outIndex = startIndex; outIndex < endIndex; ++outIndex) {
            uint64_t outN = 0;
            uint64_t outD = 0;
            uint64_t outH = 0;
            uint64_t outW = 0;
            uint64_t outC = 0;
            DecodeOutputIndex(outIndex, outN, outD, outH, outW, outC);

            uint16_t maxBits = 0;
            bool hasValue = false;
            for (uint64_t kernelD = 0; kernelD < kd; ++kernelD) {
                const int64_t inputD = static_cast<int64_t>(outD * sd + kernelD * dd) -
                    static_cast<int64_t>(padFront);
                for (uint64_t kernelH = 0; kernelH < kh; ++kernelH) {
                    const int64_t inputH = static_cast<int64_t>(outH * sh + kernelH * dh) -
                        static_cast<int64_t>(padTop);
                    for (uint64_t kernelW = 0; kernelW < kw; ++kernelW) {
                        const int64_t inputW = static_cast<int64_t>(outW * sw + kernelW * dw) -
                            static_cast<int64_t>(padLeft);
                        if (inputD < 0 || inputD >= static_cast<int64_t>(d) ||
                            inputH < 0 || inputH >= static_cast<int64_t>(h) ||
                            inputW < 0 || inputW >= static_cast<int64_t>(w)) {
                            continue;
                        }

                        const uint64_t inputIndex = GetInputIndex(outN,
                            static_cast<uint64_t>(inputD), static_cast<uint64_t>(inputH),
                            static_cast<uint64_t>(inputW), outC);
                        const uint16_t valueBits = xGm.GetValue(inputIndex);
                        if (!hasValue || BFloat16OrderKey(valueBits) > BFloat16OrderKey(maxBits)) {
                            maxBits = valueBits;
                            hasValue = true;
                        }
                    }
                }
            }

            yGm.SetValue(outIndex, hasValue ? maxBits : static_cast<uint16_t>(0xFF80U));
        }


        // REPLACE_REASON: BF16 uses the same scalar GM store path, so its final
        // partial cache line also needs an explicit write-back in multi-core runs.
        // CURRENT_EFFECT: BF16 output and block diagnostics are visible to Host
        // after every block completes.
        AscendC::DataCacheCleanAndInvalid<uint16_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(yGm);
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

private:
    __aicore__ inline bool IsDataCopyAligned(uint64_t elementOffset) const
    {
        return elementOffset * sizeof(uint16_t) % DATA_COPY_ALIGNMENT_BYTES == 0;
    }

    __aicore__ inline uint32_t AlignedElementCount(uint64_t elementCount) const
    {
        const uint64_t alignedBytes =
            (elementCount * sizeof(uint16_t) / DATA_COPY_ALIGNMENT_BYTES) *
            DATA_COPY_ALIGNMENT_BYTES;
        return static_cast<uint32_t>(alignedBytes / sizeof(uint16_t));
    }

    __aicore__ inline void RecordBlockRange(uint64_t blockIdx, uint64_t blockNum,
                                            uint64_t startIndex, uint64_t endIndex)
    {
        if (blockIdx >= DEBUG_BLOCK_CAPACITY) {
            return;
        }
        const uint64_t debugOffset = blockIdx * DEBUG_RECORD_WIDTH;
        debugGm.SetValue(debugOffset, blockIdx);
        debugGm.SetValue(debugOffset + 1, blockNum);
        debugGm.SetValue(debugOffset + 2, startIndex);
        debugGm.SetValue(debugOffset + 3, endIndex);
    }

    __aicore__ inline void FlushDebug()
    {
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
            AscendC::DcciDst::CACHELINE_OUT>(debugGm);
    }

    __aicore__ inline uint16_t BFloat16OrderKey(uint16_t bits) const
    {
        return (bits & 0x8000U) != 0 ? static_cast<uint16_t>(~bits) :
                                      static_cast<uint16_t>(bits | 0x8000U);
    }

    __aicore__ inline bool IsBfloat16GreaterFast(uint16_t left, uint16_t right) const
    {
        const uint16_t leftSign = left & 0x8000U;
        const uint16_t rightSign = right & 0x8000U;
        if (leftSign != rightSign) {
            return leftSign == 0;
        }
        if (leftSign == 0) {
            return left > right;
        }
        return left < right;
    }

    __aicore__ inline void CopyBfloat16LocalTensor(
        AscendC::LocalTensor<uint16_t> dst,
        AscendC::LocalTensor<uint16_t> src,
        uint32_t count) const
    {
        for (uint32_t offset = 0; offset < count; ++offset) {
            dst.SetValue(offset, src.GetValue(offset));
        }
    }

    __aicore__ inline void DecodeOutputIndex(uint64_t outIndex, uint64_t &outN, uint64_t &outD,
                                             uint64_t &outH, uint64_t &outW, uint64_t &outC) const
    {
        uint64_t tmp = outIndex;
        if (dataFormat == DATA_FORMAT_NCDHW) {
            outW = tmp % ow;
            tmp /= ow;
            outH = tmp % oh;
            tmp /= oh;
            outD = tmp % od;
            tmp /= od;
            outC = tmp % c;
            tmp /= c;
            outN = tmp;
            return;
        }
        outC = tmp % c;
        tmp /= c;
        outW = tmp % ow;
        tmp /= ow;
        outH = tmp % oh;
        tmp /= oh;
        outD = tmp % od;
        tmp /= od;
        outN = tmp;
    }

    __aicore__ inline uint64_t GetInputIndex(uint64_t inputN, uint64_t inputD,
                                             uint64_t inputH, uint64_t inputW,
                                             uint64_t inputC) const
    {
        if (dataFormat == DATA_FORMAT_NCDHW) {
            return ((((inputN * c + inputC) * d + inputD) * h + inputH) * w + inputW);
        }
        return ((((inputN * d + inputD) * h + inputH) * w + inputW) * c + inputC);
    }

private:
    AscendC::TPipe bfloat16Pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, UB_BUFFER_NUM> bfloat16InputQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, UB_BUFFER_NUM> bfloat16OutputQueue;
    AscendC::GlobalTensor<uint16_t> xGm;
    AscendC::GlobalTensor<uint16_t> yGm;
    AscendC::GlobalTensor<uint64_t> debugGm;
    uint64_t n;
    uint64_t d;
    uint64_t h;
    uint64_t w;
    uint64_t c;
    uint64_t kd;
    uint64_t kh;
    uint64_t kw;
    uint64_t sd;
    uint64_t sh;
    uint64_t sw;
    uint64_t dd;
    uint64_t dh;
    uint64_t dw;
    uint64_t od;
    uint64_t oh;
    uint64_t ow;
    uint64_t padFront;
    uint64_t padTop;
    uint64_t padLeft;
    uint32_t dataFormat;
    uint64_t inputLength;
    uint64_t outputLength;
    uint32_t selectedBlockDim;
};

template <uint32_t schMode>
__global__ __aicore__ void max_pool3d(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPool3dTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaxPool3dTilingData, tilingData, tiling);
    (void)tilingData;

    if constexpr (schMode == MAX_POOL3D_SCH_MODE_FLOAT) {
        KernelMaxPool3d<float> op;
        op.Init(x, y, workspace, tiling);
        op.Process();
    }
    if constexpr (schMode == MAX_POOL3D_SCH_MODE_FLOAT16) {
        KernelMaxPool3d<half> op;
        op.Init(x, y, workspace, tiling);
        op.Process();
    }
    if constexpr (schMode == MAX_POOL3D_SCH_MODE_BF16) {
        KernelMaxPool3dBFloat16 op;
        op.Init(x, y, workspace, tiling);
        op.Process();
    }
}
