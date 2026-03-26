/*!
 * \file reduce_log_sum_exp_tiling_data.h
 * \brief tiling data struct
*/

#ifndef REDUCE_LOG_SUM_TILING_DATA_H_
#define REDUCE_LOG_SUM_TILING_DATA_H_

constexpr size_t MAX_DIM_NUM = 20;
struct ReduceLogSumTilingData{
    uint32_t cycleDataNum;
    uint32_t cycleNum;  
    uint32_t coreDataNum;
    uint32_t tailCoreNum;  
    uint32_t tileDataNum;
    uint32_t tileNum;
    uint32_t tailDataNum;
    uint32_t inputNum;
    uint32_t axesNum;
    uint32_t shapeDimNum;
    int32_t axes[MAX_DIM_NUM];
    int32_t shapeNum[MAX_DIM_NUM];
    int32_t reduceMask[MAX_DIM_NUM];
    int32_t strides[MAX_DIM_NUM];
};
#endif