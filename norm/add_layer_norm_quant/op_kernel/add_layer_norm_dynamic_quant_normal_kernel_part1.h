/* Internal continuation of add_layer_norm_dynamic_quant_normal_kernel.h. */
        scales2Que.EnQue(scale2Local);
    }

    __aicore__ inline void CopyOut(uint64_t gmOffset, uint64_t gmOffsetScale, int32_t rowCount)
    {
        LocalTensor<int8_t> outY12 = outRowQue.template DeQue<int8_t>();
        LocalTensor<float> scale1Out = scales1Que.template DeQue<float>();
        LocalTensor<float> scale2Out;
        if (this->smooth2Exist) {
            scale2Out = scales2Que.template DeQue<float>();
        }
        auto outY1 = outY12[0];
        DataCopyEx(this->y1Gm[gmOffset], outY1, this->numLastDim, rowCount);
        DataCopyEx(scales1Gm[gmOffsetScale], scale1Out, rowCount);
        if (this->smooth2Exist) {
            LocalTensor<int8_t> xLocalInt8 = xBufFp32.Get<int8_t>();
            DataCopyEx(this->y2Gm[gmOffset], xLocalInt8, this->numLastDim, rowCount);
            DataCopyEx(scales2Gm[gmOffsetScale], scale2Out, rowCount);
            event_t eventMTE3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventMTE3V);
            WaitFlag<HardEvent::MTE3_V>(eventMTE3V);
            scales2Que.FreeTensor(scale2Out);
        }
        outRowQue.FreeTensor(outY12);
        scales1Que.FreeTensor(scale1Out);
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        LocalTensor<T> gammaLocal = gammaBuf.template Get<T>();
        LocalTensor<T> betaLocal = betaBuf.template Get<T>();
        DataCopyEx(gammaLocal, this->gammaGm, this->numLastDim);
        DataCopyEx(betaLocal, this->betaGm, this->numLastDim);
        if constexpr (IS_BIAS_BROADCAST) {
            LocalTensor<T> biasLocal = biasBuf.template Get<T>();
            DataCopyEx(biasLocal, this->biasGm, this->numLastDim);
        }
    }

    __aicore__ inline void CopyInSmooth12()
    {
        if (this->smooth1Exist) {
            LocalTensor<T> smooth12CopyIn = inRowsQue.template AllocTensor<T>();
            DataCopyEx(smooth12CopyIn[0], smooth1Gm, this->numLastDim);
            if (this->smooth2Exist) {
                DataCopyEx(smooth12CopyIn[this->numLastDimAligned], smooth2Gm, this->numLastDim);
            }
            inRowsQue.EnQue(smooth12CopyIn);
        }
    }

    __aicore__ inline void ScaleTensor(LocalTensor<float>& srcTensor, LocalTensor<float>& tmpTensor,
                                       LocalTensor<float>& scaleTensor, int32_t size, int32_t nums)
    {
        float maxTemp;
        float scaleTemp;
        event_t eventVS;
        event_t eventSV;
        Abs(tmpTensor, srcTensor, size); // tmpLocal <-- |y * smooth1|
        PipeBarrier<PIPE_V>();
        for (int32_t rid = 0; rid < nums; ++rid) {
            ReduceMaxInplace(tmpTensor[rid * this->numLastDimAligned], this->numLastDim);
            eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventVS);
            WaitFlag<HardEvent::V_S>(eventVS);
            maxTemp = tmpTensor[rid * this->numLastDimAligned].GetValue(0); // Reduce
            scaleTemp = maxTemp / DYNAMIC_QUANT_DIVIDEND;
            scaleTensor.SetValue(rid, scaleTemp);
            eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventSV);
            WaitFlag<HardEvent::S_V>(eventSV);
            auto srcSlice = srcTensor[rid * this->numLastDimAligned];
            auto dividendTensor = divisorBuf.Get<float>();
            DivScalarFP32(srcSlice, srcSlice, dividendTensor, scaleTemp, this->numLastDim); // srcTensor <-- y / scale
        }
    }

    __aicore__ inline void doBrcbRstdShape(const LocalTensor<float>& dstLocal, const LocalTensor<float>& src1Local,
                                           uint32_t calcRowNum)
    {
        uint32_t splidRow = 240;
        uint32_t rowRepeatLoop = calcRowNum / splidRow;
        uint32_t rowRepeatTail = calcRowNum - rowRepeatLoop * splidRow;
        for (uint32_t r_i = 0; r_i < rowRepeatLoop; r_i++) {
            Brcb(dstLocal[r_i * splidRow * MOV_8], src1Local[r_i * splidRow], splidRow, {1, 8});
            PipeBarrier<PIPE_V>();
        }
        if (rowRepeatTail > 0) {
            Brcb(dstLocal[rowRepeatLoop * splidRow * MOV_8], src1Local[rowRepeatLoop * splidRow], rowRepeatTail,
                 {1, 8});
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void repeatByRow(const LocalTensor<float>& dstLocal, const LocalTensor<float>& src1Local,
                                       const LocalTensor<float>& src2Local, uint32_t cmdType, uint32_t strideParams[4])
    {
        uint32_t singlT = 255;
        uint32_t calc_row_num = strideParams[0];
        uint32_t rowRepeatLoop = calc_row_num / singlT;
        uint32_t rowRepeatTail = calc_row_num - rowRepeatLoop * singlT;
        for (uint32_t r_i = 0; r_i < rowRepeatLoop; r_i++) {
            uint32_t offset2 = strideParams[1] == 1 ? r_i * singlT * MOV_8 : 0;
            uint32_t offset1 = r_i * singlT * this->numLastDimAligned;
            strideParams[0] = singlT;
            // 1=Add 2=Mul
            if (cmdType == 1) {
                addRepeat(dstLocal[offset1], src1Local[offset1], src2Local[offset2], strideParams);
            } else {
                mulRepeat(dstLocal[offset1], src1Local[offset1], src2Local[offset2], strideParams);
            }
        }
        if (rowRepeatTail > 0) {
            strideParams[0] = rowRepeatTail;
            uint32_t offset2 = strideParams[1] == 1 ? rowRepeatLoop * singlT * MOV_8 : 0;
            uint32_t offset1 = rowRepeatLoop * singlT * this->numLastDimAligned;
            if (cmdType == 1) {
                addRepeat(dstLocal[offset1], src1Local[offset1], src2Local[offset2], strideParams);
            } else {
                mulRepeat(dstLocal[offset1], src1Local[offset1], src2Local[offset2], strideParams);
            }
        }
    }

    __aicore__ inline void addRepeat(LocalTensor<float> dstLocal, LocalTensor<float> src1Local,
                                     LocalTensor<float> src2Local, uint32_t strideParams[4])
    {
        uint32_t calcRowNum = strideParams[0];
        // 1=rstd  2=gamma
        uint32_t type = strideParams[1];
        uint8_t src1BlkStride = static_cast<uint8_t>(strideParams[2]);
        uint8_t src1RepStride = static_cast<uint8_t>(strideParams[3]);
        uint32_t repeatParams[6] = {strideParams[2], strideParams[3], strideParams[4],
                                    strideParams[5], strideParams[6], strideParams[7]};
        for (uint32_t m_i = 0; m_i < this->mulLoopFp32; m_i++) {
            uint32_t src2Offset = type == 2 ? m_i * NUM_PER_REP_FP32 : 0;
            Add(dstLocal[m_i * NUM_PER_REP_FP32], src1Local[m_i * NUM_PER_REP_FP32], src2Local[src2Offset],
                NUM_PER_REP_FP32, calcRowNum,
                {1, 1, src1BlkStride, this->dstRepStrideFp32, this->dstRepStrideFp32, src1RepStride});
            PipeBarrier<PIPE_V>();
        }
        if (this->mulTailFp32 > 0) {
            uint32_t src2Offset = type == 2 ? this->mulLoopFp32 * NUM_PER_REP_FP32 : 0;
            Add(dstLocal[this->mulLoopFp32 * NUM_PER_REP_FP32], src1Local[this->mulLoopFp32 * NUM_PER_REP_FP32],
                src2Local[src2Offset], this->mulTailFp32, calcRowNum,
                {1, 1, src1BlkStride, this->dstRepStrideFp32, this->dstRepStrideFp32, src1RepStride});
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void mulRepeat(LocalTensor<float> dstLocal, LocalTensor<float> src1Local,
                                     LocalTensor<float> src2Local, uint32_t strideParams[4])
    {
        uint32_t calcRowNum = strideParams[0];
        // 1=rstd  2=gamma
        uint32_t type = strideParams[1];
        uint8_t src1BlkStride = static_cast<uint8_t>(strideParams[2]);
        uint8_t src1RepStride = static_cast<uint8_t>(strideParams[3]);
        for (uint32_t m_i = 0; m_i < this->mulLoopFp32; m_i++) {
            uint32_t src2Offset = type == 2 ? m_i * NUM_PER_REP_FP32 : 0;
            Mul(dstLocal[m_i * NUM_PER_REP_FP32], src1Local[m_i * NUM_PER_REP_FP32], src2Local[src2Offset],
                NUM_PER_REP_FP32, calcRowNum,
                {1, 1, src1BlkStride, this->dstRepStrideFp32, this->dstRepStrideFp32, src1RepStride});
            PipeBarrier<PIPE_V>();
        }
        if (this->mulTailFp32 > 0) {
            uint32_t src2Offset = type == 2 ? this->mulLoopFp32 * NUM_PER_REP_FP32 : 0;
            Mul(dstLocal[this->mulLoopFp32 * NUM_PER_REP_FP32], src1Local[this->mulLoopFp32 * NUM_PER_REP_FP32],
                src2Local[src2Offset], this->mulTailFp32, calcRowNum,
                {1, 1, src1BlkStride, this->dstRepStrideFp32, this->dstRepStrideFp32, src1RepStride});
            PipeBarrier<PIPE_V>();
        }
    }

private:
    TPipe* Ppipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inRowsQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outRowQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scales1Que;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scales2Que;

    TBuf<TPosition::VECCALC> xBufFp32;
    TBuf<TPosition::VECCALC> yBufFp32;

    TBuf<TPosition::VECCALC> divisorBuf;
    TBuf<TPosition::VECCALC> reducebBuf1;
    TBuf<TPosition::VECCALC> reducebBuf2;
    TBuf<TPosition::VECCALC> betaBuf;
    TBuf<TPosition::VECCALC> gammaBuf;
    TBuf<TPosition::VECCALC> biasBuf;

    GlobalTensor<T> smooth1Gm;
    GlobalTensor<T> smooth2Gm;
    GlobalTensor<float> scales1Gm;
    GlobalTensor<float> scales2Gm;

    bool smooth1Exist = false;
    bool smooth2Exist = false;
};

#endif // __ADD_LAYER_NORM_DYNAMIC_QUANT_NORMAL_KERNEL_H_
