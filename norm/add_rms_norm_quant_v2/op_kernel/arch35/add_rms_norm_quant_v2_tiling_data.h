#ifndef ADD_RMS_NORM_QUANT_V2_TILING_DATA_H_
#define ADD_RMS_NORM_QUANT_V2_TILING_DATA_H_

struct AddRmsNormQuantV2RegbaseTilingData {
    uint64_t numM;
    uint64_t numN;
    uint64_t baseM;
    uint64_t baseN;
    uint64_t baseNReduceAlign;
    uint64_t baseNDtypeAlign;
    uint64_t powerLoop;
    uint64_t powerSplit;
    uint64_t mPerCore;
    uint64_t mLastCore;
    float avgFactor;
    float epsilon;
    uint32_t divMode;
    uint64_t resOutGmAddr;  // GM address of resOut output (passed via tiling to avoid kernel arg count mismatch)
};

#endif
