/**
 * Tiling计算：qbmm_gelu_quant_fusion
 */

#pragma once

#include "qbmm_gelu_quant_fusion_tiling_data.h"

namespace QbmmGeluQuantFusion {

class QbmmGeluQuantFusionTiling {
public:
    void CalcTiling(int64_t M, int64_t N, int64_t K, int64_t blockSize) {
        constexpr int64_t BASE_M = 128;
        constexpr int64_t BASE_N = 128;
        constexpr int64_t BASE_K = 128;
        
        tilingData_.m = M;
        tilingData_.n = N;
        tilingData_.k = K;
        tilingData_.baseM = BASE_M;
        tilingData_.baseN = BASE_N;
        tilingData_.baseK = BASE_K;
        tilingData_.blockSize = blockSize;
        
        tilingData_.usedCoreNum = CalcCoreNum(M, N);
        tilingData_.mTailTile = M % BASE_M;
        tilingData_.nTailTile = N % BASE_N;
        
        tilingData_.stepK = CalcStepK(K, BASE_K);
        tilingData_.scaleKL1 = 1;
        
        tilingData_.workspaceSize = CalcWorkspaceSize(M, N, K, blockSize);
    }
    
    uint64_t GetWorkspaceSize() const {
        return tilingData_.workspaceSize;
    }
    
    const QbmmGeluQuantFusionTilingData& GetTilingData() const {
        return tilingData_;
    }
    
private:
    int64_t CalcCoreNum(int64_t M, int64_t N) {
        constexpr int64_t MAX_CORE_NUM = 32;
        int64_t coreNum = (M / 128) * (N / 128);
        return std::min(coreNum, MAX_CORE_NUM);
    }
    
    int64_t CalcStepK(int64_t K, int64_t BASE_K) {
        return std::max(1L, K / BASE_K / 4);
    }
    
    uint64_t CalcWorkspaceSize(int64_t M, int64_t N, int64_t K, int64_t blockSize) {
        uint64_t matmulWorkspace = M * N * sizeof(float);
        uint64_t scaleWorkspace = M * (N / blockSize) * sizeof(fp8_e8m0_t);
        return matmulWorkspace + scaleWorkspace;
    }
    
    QbmmGeluQuantFusionTilingData tilingData_;
};

}