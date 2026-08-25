/*!
 * \file block_lstm_grad_tiling.h
 * \brief TilingData for unified BlockLSTMGrad (V1+V2) -- fp32, Ascend 950PR.
 */
#ifndef BLOCK_LSTM_GRAD_TILING_H
#define BLOCK_LSTM_GRAD_TILING_H
#include <cstdint>

struct BlockLstmGradTilingData {
    uint32_t batch;        // B
    uint32_t inputSize;    // I
    uint32_t hiddenSize;   // H
    uint32_t timeStep;     // T
    uint32_t seqLenMax;    // <= T

    uint32_t rowsPerBlock; // mBlk
    uint32_t blockDim;     // B / rowsPerBlock

    uint32_t tChunkX;
    uint32_t iChunk;
    uint32_t tChunkW;
    uint32_t jChunk;
    uint32_t reduceMode;

    uint32_t usePeephole;  // 0 or 1
    uint32_t gateOrder;    // 0=IFCO (V2), 1=ICFO (V1)

    uint32_t offDg;        // [T, B, 4H]
    uint32_t offXhT;       // [blockDim, I+H, T*rowsPerBlock]
    uint32_t offWPar;      // [blockDim, I+H, 4H] w_grad partials per cluster
    uint32_t offBPar;      // [blockDim, 4H] b_grad partials per cluster
    uint32_t offPeepPar;   // [blockDim, 3*H] peephole grad partials per cluster
};

#endif   // BLOCK_LSTM_GRAD_TILING_H
