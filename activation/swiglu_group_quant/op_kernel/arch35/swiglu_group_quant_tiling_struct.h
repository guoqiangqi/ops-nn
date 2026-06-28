#ifndef SWIGLU_GROUP_QUANT_TILING_STRUCT_H
#define SWIGLU_GROUP_QUANT_TILING_STRUCT_H

struct SwigluGroupQuantDynamicQuantTilingData {
    int64_t totalTokens{0};
    int64_t dim2H{0};
    int64_t dimH{0};
    int64_t isGroup{0};
    int64_t hasWeight{0};
    int64_t hasClamp{0};
    int64_t outputOrigin{0};
    float clampLimit{0.0f};
    float dstTypeMaxFinite{0.0f};
    int64_t tileTokens{0};
    int64_t usedCoreNum{0};
    int64_t tokensPerCore{0};
    int64_t groupNum{0};
};

#endif
