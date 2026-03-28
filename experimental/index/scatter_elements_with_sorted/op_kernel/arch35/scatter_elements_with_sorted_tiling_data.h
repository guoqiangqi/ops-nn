/**
 * \file scatter_elements_with_sorted_tiling_data.h
 * \brief ScatterElementsWithSorted TilingData structure definition (arch35)
 */

#ifndef _SCATTER_ELEMENTS_WITH_SORTED_TILING_DATA_ARCH35_H_
#define _SCATTER_ELEMENTS_WITH_SORTED_TILING_DATA_ARCH35_H_

struct ScatterElementsWithSortedTilingData {
    // Dimension information
    int64_t outerSize;         // Product of all dimensions before axis
    int64_t axisDataSize;      // Size of data along the axis dimension
    int64_t axisIdxSize;       // Size of indices along the axis dimension
    int64_t innerSize;         // Product of all dimensions after axis

    // Multi-core split
    int64_t coreOuterStart;    // Starting outer row for this core (set by kernel)
    int64_t coreOuterLen;      // Number of outer rows per core

    // UB split
    int64_t innerTileSize;     // Number of inner elements processed per UB batch

    // UB overflow batch processing (iteration 4)
    // Mode 0: idxBatchSize=0, dataSegSize=0 => no batching (everything fits in UB)
    // Mode 1: idxBatchSize>0, dataSegSize=0 => batch indices/updates only (data fits in UB)
    // Mode 2: dataSegSize>0 => segment data along axis, process indices per segment
    int64_t idxBatchSize;      // Number of indices elements per UB batch (mode 1)
    int64_t dataSegSize;       // Number of data elements per segment along axis (mode 2)

    // Operator parameters
    int32_t reductionMode;     // Reduction mode: 0=none, 1=add, 2=mul, 3=min, 4=max

    // Data type information
    int32_t dataTypeSize;      // Bytes per element of data/updates (1/2/4/8)
    int32_t indicesTypeSize;   // Bytes per element of indices (4 for int32, 8 for int64)
};

#endif // _SCATTER_ELEMENTS_WITH_SORTED_TILING_DATA_ARCH35_H_
