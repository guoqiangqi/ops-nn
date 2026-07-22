// Tiling结构体定义的头文件
#pragma once

#include <cstdint>

struct InstanceNormTilingData {
    uint64_t length;
    uint32_t n;
    uint32_t c;
    uint32_t h;
    uint32_t w;
    uint32_t spatial;
    uint32_t tileLength;
    uint32_t blockDim;
    uint32_t isNchw;
    uint32_t gammaMode;
    uint32_t betaMode;
    float epsilon;
    float reciprocalSpatial;
};
