#ifndef __CLONE_CUSTOM_TILING_DATA_H__
#define __CLONE_CUSTOM_TILING_DATA_H__

#include <cstdint>

struct CloneCustomTilingData {
    uint32_t elementsPerCore;  // 每个核处理的元素数量
    uint32_t tileSize;         // UB处理的tile大小
    uint32_t innerLoops;       // 每个核内部循环次数
    uint32_t lastTileSize;     // 最后一个tile的大小（可能小于tileSize）
};

#endif // __CLONE_CUSTOM_TILING_DATA_H__
