#ifndef __AVERAGE_POOLING_2D_CUSTOM_TILLING_DATA_H__
#define __AVERAGE_POOLING_2D_CUSTOM_TILLING_DATA_H__

struct AveragePooling2dCustomTilingData {
    uint32_t batchSize;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t outH;
    uint32_t outW;
    uint32_t kernelH;
    uint32_t kernelW;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t paddingH;
    uint32_t paddingW;
    uint32_t tileW;
    uint32_t totalTasks;
    uint32_t tasksPerCore;
};
#endif
