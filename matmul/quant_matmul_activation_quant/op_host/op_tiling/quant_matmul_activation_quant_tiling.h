/**
 * Tiling计算：quant_matmul_activation_quant
 */

#pragma once

#include "quant_matmul_activation_quant_tiling_data.h"

namespace QuantMatmulActivationQuant {

class QuantMatmulActivationQuantTiling {
public:
    void CalcTiling(
        int64_t M, int64_t N, int64_t K, 
        int64_t axis, int64_t scaleAlg,
        bool transX1, bool transX2)
    {
        constexpr int64_t BASE_M = 128;
        constexpr int64_t BASE_N = 128;
        constexpr int64_t BASE_K = 128;
        constexpr int64_t BLOCK_SIZE = 32;
        
        tilingData_.m = M;
        tilingData_.n = N;
        tilingData_.k = K;
        tilingData_.baseM = BASE_M;
        tilingData_.baseN = BASE_N;
        tilingData_.baseK = BASE_K;
        tilingData_.axis = axis;
        tilingData_.scaleAlg = scaleAlg;
        tilingData_.transposeX1 = transX1 ? 1 : 0;
        tilingData_.transposeX2 = transX2 ? 1 : 0;
        
        tilingData_.usedCoreNum = CalcCoreNum(M, N);
        tilingData_.mTailTile = M % BASE_M;
        tilingData_.nTailTile = N % BASE_N;
        
        tilingData_.stepK = CalcStepK(K, BASE_K);
        tilingData_.scaleKL1 = 1;
        
        tilingData_.workspaceSize = CalcWorkspaceSize(M, N, K, scaleAlg);
        
        if (strcmp(activationType_, "gelu_tanh") == 0) {
            tilingData_.activationType = GELU_TANH;
        } else if (strcmp(activationType_, "gelu_erf") == 0) {
            tilingData_.activationType = GELU_ERF;
        }
        
        tilingData_.roundMode = 0;  // rint
        tilingData_.dstTypeMax = dstTypeMax_;
    }
    
    void SetActivationType(const char* activationType) {
        strcpy(activationType_, activationType);
    }
    
    void SetDstTypeMax(double dstTypeMax) {
        dstTypeMax_ = dstTypeMax;
    }
    
    uint64_t GetWorkspaceSize() const {
        return tilingData_.workspaceSize;
    }
    
    const QuantMatmulActivationQuantTilingData& GetTilingData() const {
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
    
    uint64_t CalcWorkspaceSize(int64_t M, int64_t N, int64_t K, int64_t scaleAlg) {
        uint64_t matmulWorkspace = M * N * sizeof(float);
        uint64_t activationWorkspace = M * N * sizeof(bfloat16_t);
        
        int64_t blockSize = 32;
        if (scaleAlg == CUSTOM_FP4) {
            blockSize = 16;
        }
        
        uint64_t scaleWorkspace = M * (N / blockSize) * sizeof(fp8_e8m0_t);
        
        return matmulWorkspace + activationWorkspace + scaleWorkspace;
    }
    
    QuantMatmulActivationQuantTilingData tilingData_;
    char activationType_[32] = "gelu_tanh";
    double dstTypeMax_ = 6.0;
};

}