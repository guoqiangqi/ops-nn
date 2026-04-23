#ifndef _FAKE_QUANT_WITH_MIN_MAX_ARGS_TILING_DATA_H_
#define _FAKE_QUANT_WITH_MIN_MAX_ARGS_TILING_DATA_H_

struct FakeQuantWithMinMaxArgsTilingData {
    uint64_t totalLength = 0;
    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t tailLength = 0;
    float nudgedMin = 0.0f;
    float nudgedMax = 0.0f;
    float scale = 0.0f;
    float invScale = 0.0f;
    uint32_t floorTmpSize = 0;
    bool useDoubleBuf = false;
};

#endif
