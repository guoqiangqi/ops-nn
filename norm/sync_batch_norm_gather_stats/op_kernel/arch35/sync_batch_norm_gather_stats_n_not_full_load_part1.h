/* Internal continuation of sync_batch_norm_gather_stats_n_not_full_load.h. */
                inQueue.FreeTensor(sum1Ub);
            }
            int64_t sum2Offset = ubTimes * this->cFactor + (basicBlockIdx + this->nLoop) * this->nFactor * this->cLen;
            if (basicBlockIdx < this->nMainFoldCount) {
                CopyInSumSquare(inQueue, inGm, sum2Offset, this->nFactor, currentCNum);
                LocalTensor<T> sum2Ub = inQueue.DeQue<T>();
                __ubuf__ T* sum2Local = (__ubuf__ T*)sum2Ub.GetPhyAddr();
                if constexpr (std::is_same<T, float>::value) {
                    FoldSumSquareVF(sum1Local, sum2Local, this->nFactor * currentCAlignNum);
                } else {
                    FoldSumSquareVF(sumSquareBuffLocal, sum2Local, this->nFactor * currentCAlignNum);
                }
                inQueue.FreeTensor(sum2Ub);
            } else if ((basicBlockIdx == this->nMainFoldCount) && (this->nTail > 0)) {
                CopyInSumSquare(inQueue, inGm, sum2Offset, this->nTail, currentCNum);
                LocalTensor<T> sum2Ub = inQueue.DeQue<T>();
                __ubuf__ T* sum2Local = (__ubuf__ T*)sum2Ub.GetPhyAddr();
                if constexpr (std::is_same<T, float>::value) {
                    FoldSumSquareVF(sum1Local, sum2Local, this->nTail * currentCAlignNum);
                } else {
                    FoldSumSquareVF(sumSquareBuffLocal, sum2Local, this->nTail * currentCAlignNum);
                }
                inQueue.FreeTensor(sum2Ub);
            }

            int64_t cacheId = GetCacheId(basicBlockIdx);
            int64_t tempIndex = this->cacheBufferCount * this->cFactor;
            uint32_t shape[] = {static_cast<uint32_t>(this->nFactor), static_cast<uint32_t>(currentCAlignNum)};
            if constexpr (std::is_same<T, float>::value) {
                ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumSquareAllCacheUb[tempIndex], sum1Ub, shape,
                                                                     false);
                inQueue.FreeTensor(sum1Ub);
            } else {
                ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumSquareAllCacheUb[tempIndex], sumSquareBuffUb,
                                                                     shape, false);
            }
            UpdateCache<float>(sumSquareAllCacheUb, sumSquareAllCacheUb[tempIndex], cacheId, this->cFactor,
                               currentCNum);
        }
        Copy(sumSquareAllCacheUb[(this->cacheBufferCount + resOffset) * this->cFactor],
             sumSquareAllCacheUb[this->resultCacheId * this->cFactor], this->cFactor);
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t currentCNum)
    {
        LocalTensor<T> batchMeanLocal = batchMeanQueue.DeQue<T>();
        LocalTensor<T> batchVarLocal = batchRstdQueue.DeQue<T>();
        LocalTensor<T> runningMeanOutLocal = runningMeanOutQueue.DeQue<T>();
        LocalTensor<T> runningVarOutLocal = runningVarOutQueue.DeQue<T>();

        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = 1;
        dataCopyExtParams.blockLen = currentCNum * sizeof(T);
        dataCopyExtParams.srcStride = 0;
        dataCopyExtParams.dstStride = 0;
        DataCopyPad(batchMeanGm[offset], batchMeanLocal, dataCopyExtParams);
        DataCopyPad(batchRstdGm[offset], batchVarLocal, dataCopyExtParams);
        DataCopyPad(runningMeanOutGm[offset], runningMeanOutLocal, dataCopyExtParams);
        DataCopyPad(runningVarOutGm[offset], runningVarOutLocal, dataCopyExtParams);

        batchMeanQueue.FreeTensor(batchMeanLocal);
        batchRstdQueue.FreeTensor(batchVarLocal);
        runningMeanOutQueue.FreeTensor(runningMeanOutLocal);
        runningVarOutQueue.FreeTensor(runningVarOutLocal);
    }

    __aicore__ inline void LoadTensorForDtypeT(RegTensor<float>& dst, __ubuf__ T* src, MaskReg& preg)
    {
        if constexpr (IsSameType<T, float>::value) {
            LoadAlign<float, LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src);
        } else { // fp16、bf16
            RegTensor<T> xFp16;
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ T*)src));
            Cast<float, T, castTraitB162B32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void StoreTensorForDtypeT(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& preg)
    {
        if constexpr (IsSameType<T, float>::value) {
            StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, preg);
        } else {
            AscendC::Reg::RegTensor<T> xFp16;
            Cast<T, float, castTraitB32B16>(xFp16, src, preg);
            StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void NFullLoadBatchNormVF(float momentum, float eps, int64_t currentCNum, int64_t int64CountAll,
                                                __ubuf__ float* sumAllLocal, __ubuf__ float* squareSumAllLocal,
                                                __ubuf__ T* runningMeanLocal, __ubuf__ T* runningVarLocal,
                                                __ubuf__ T* batchMeanLocal, __ubuf__ T* batchVarLocal,
                                                __ubuf__ T* runningMeanOutLocal, __ubuf__ T* runningVarOutLocal)
    {
        float float32CountAll = static_cast<float>(int64CountAll);
        float reciCountAll = float(1.0) / float32CountAll;
        float invCountAllMom = float32CountAll / (float32CountAll - 1) * momentum;
        float oneSubMomentum = float(1.0) - momentum;
        uint16_t cLoopCount = ops::CeilDiv(currentCNum, static_cast<int64_t>(VL_FP32));
        uint32_t sreg = currentCNum;

        __VEC_SCOPE__
        {
            RegTensor<float> sumAll;
            RegTensor<float> squareSum;
            RegTensor<float> runningMean;
            RegTensor<float> runningVar;

            MaskReg pregLoop;

            for (uint16_t cIndex = 0; cIndex < cLoopCount; cIndex++) {
                pregLoop = UpdateMask<float>(sreg);
                LoadAlign<float, LoadDist::DIST_NORM>(sumAll, sumAllLocal + cIndex * VL_FP32);
                Muls(sumAll, sumAll, reciCountAll, pregLoop);
                StoreTensorForDtypeT(batchMeanLocal + cIndex * VL_FP32, sumAll, pregLoop);
                Mul(runningVar, sumAll, sumAll, pregLoop);
                LoadTensorForDtypeT(runningMean, runningMeanLocal + cIndex * VL_FP32, pregLoop);
                Muls(sumAll, sumAll, momentum, pregLoop);
                Muls(runningMean, runningMean, oneSubMomentum, pregLoop);
                Add(runningMean, runningMean, sumAll, pregLoop);
                StoreTensorForDtypeT(runningMeanOutLocal + cIndex * VL_FP32, runningMean, pregLoop);
                LoadAlign<float, LoadDist::DIST_NORM>(squareSum, squareSumAllLocal + cIndex * VL_FP32);
                Muls(squareSum, squareSum, reciCountAll, pregLoop);
                Sub(runningVar, squareSum, runningVar, pregLoop);
                Adds(sumAll, runningVar, eps, pregLoop);
                Sqrt(sumAll, sumAll, pregLoop);
                Duplicate(squareSum, float(1.0), pregLoop);
                Div(sumAll, squareSum, sumAll, pregLoop);
                StoreTensorForDtypeT(batchVarLocal + cIndex * VL_FP32, sumAll, pregLoop);
                Muls(runningVar, runningVar, invCountAllMom, pregLoop);
                LoadTensorForDtypeT(squareSum, runningVarLocal + cIndex * VL_FP32, pregLoop);
                Muls(squareSum, squareSum, oneSubMomentum, pregLoop);
                Add(runningVar, runningVar, squareSum, pregLoop);
                StoreTensorForDtypeT(runningVarOutLocal + cIndex * VL_FP32, runningVar, pregLoop);
            }
        }
    }

    /* global memory address */
    GlobalTensor<T> sumGm;
    GlobalTensor<T> squareSumGm;
    GlobalTensor<int32_t> countGm;
    GlobalTensor<T> runningMeanInGm;
    GlobalTensor<T> runningVarInGm;

    GlobalTensor<T> batchMeanGm;
    GlobalTensor<T> batchRstdGm;
    GlobalTensor<T> runningMeanOutGm;
    GlobalTensor<T> runningVarOutGm;

    /* variable */
    int64_t blockDim;
    int64_t cLen;
    int64_t cFactor;
    int64_t cBlockLoop;
    int64_t cTail;
    int64_t nFactor;
    int64_t nLoop;
    int64_t nMainFoldCount;
    int64_t nTail;
    int64_t cacheBufferCount;
    int64_t cLoopMainBlock;
    int64_t cTileMainBlock;
    int32_t resultCacheId;
    float momentum;
    float eps;

    /* ascendc variable */
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> sumQueue;
    TQue<QuePosition::VECIN, 1> squareSumQueue;
    TQue<QuePosition::VECIN, 1> countQueue;
    TQue<QuePosition::VECIN, 1> runningMeanInQueue;
    TQue<QuePosition::VECIN, 1> runningVarInQueue;

    TQue<QuePosition::VECOUT, 1> batchMeanQueue;
    TQue<QuePosition::VECOUT, 1> batchRstdQueue;
    TQue<QuePosition::VECOUT, 1> runningMeanOutQueue;
    TQue<QuePosition::VECOUT, 1> runningVarOutQueue;

    TBuf<TPosition::VECCALC> countBuff;
    TBuf<TPosition::VECCALC> sumSquareAllCacheBuff;
    TBuf<TPosition::VECCALC> countAllCacheBuff;

    TBuf<TPosition::VECCALC> sumSquareBuff; // B16场景下需要一个buffer
};
} // namespace SyncBatchNormGatherStats
#endif // __SYNC_BATCH_NORM_GATHER_STATS_N_NOT_FULL_LOAD__
