/*!
 * \file block_lstm_tiling.h
 * \brief TilingData for unified BlockLSTM (V1+V2) -- forward, fp32, Ascend 950PR (dav_3510).
 */
#ifndef BLOCK_LSTM_TILING_H
#define BLOCK_LSTM_TILING_H
#include <cstdint>

struct BlockLstmTilingData {
    uint32_t batch;        // B
    uint32_t inputSize;    // I
    uint32_t hiddenSize;   // H
    uint32_t timeStep;     // T
    uint32_t seqLenMax;    // <= T

    uint32_t rowsPerBlock; // batch rows owned by one cluster (mBlk)
    uint32_t blockDim;     // ceil(B / rowsPerBlock)

    uint32_t tChunk;
    uint32_t kChunk;

    // V1+V2 unified attributes
    float forgetBias;      // V1 default 1.0, V2 default 0.0
    float cellClip;        // V1 default 3.0, V2 default 0.0 (0 = no clip)
    uint32_t usePeephole;  // 0 or 1
    uint32_t gateOrder;    // 0=IFCO (V2), 1=ICFO (V1)

    // Workspace offsets in ELEMENTS (fp32), from the start of the user area.
    uint32_t offIgates;    // [T, B, 4H]
    uint32_t offHAll;      // [T+1, B, H]   slot 0 = h_prev
    uint32_t offCAll;      // [T+1, B, H]   slot 0 = cs_prev
    uint32_t offStore;     // [T, B, 4H]    i, f, ci(g), o post-activation
};

#endif   // BLOCK_LSTM_TILING_H
