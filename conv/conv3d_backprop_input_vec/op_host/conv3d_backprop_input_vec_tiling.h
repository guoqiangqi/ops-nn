#ifndef CONV3D_BACKPROP_INPUT_VEC_TILING_H
#define CONV3D_BACKPROP_INPUT_VEC_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Conv3dBackpropInputVecTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutC);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutD);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutH);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutW);
    TILING_DATA_FIELD_DEF(uint32_t, gradInC);
    TILING_DATA_FIELD_DEF(uint32_t, gradInD);
    TILING_DATA_FIELD_DEF(uint32_t, gradInH);
    TILING_DATA_FIELD_DEF(uint32_t, gradInW);
    TILING_DATA_FIELD_DEF(uint32_t, kernelD);
    TILING_DATA_FIELD_DEF(uint32_t, kernelH);
    TILING_DATA_FIELD_DEF(uint32_t, kernelW);
    TILING_DATA_FIELD_DEF(uint32_t, inputCo);

    TILING_DATA_FIELD_DEF(uint32_t, strideD);
    TILING_DATA_FIELD_DEF(uint32_t, strideH);
    TILING_DATA_FIELD_DEF(uint32_t, strideW);
    TILING_DATA_FIELD_DEF(uint32_t, dilationD);
    TILING_DATA_FIELD_DEF(uint32_t, dilationH);
    TILING_DATA_FIELD_DEF(uint32_t, dilationW);
    TILING_DATA_FIELD_DEF(uint32_t, padFront);
    TILING_DATA_FIELD_DEF(uint32_t, padBack);
    TILING_DATA_FIELD_DEF(uint32_t, padTop);
    TILING_DATA_FIELD_DEF(uint32_t, padBottom);
    TILING_DATA_FIELD_DEF(uint32_t, padLeft);
    TILING_DATA_FIELD_DEF(uint32_t, padRight);

    TILING_DATA_FIELD_DEF(int32_t, padHDx);
    TILING_DATA_FIELD_DEF(int32_t, padTDx);
    TILING_DATA_FIELD_DEF(int32_t, padUDx);
    TILING_DATA_FIELD_DEF(int32_t, padDDx);
    TILING_DATA_FIELD_DEF(int32_t, padLDx);
    TILING_DATA_FIELD_DEF(int32_t, padRDx);

    TILING_DATA_FIELD_DEF(uint32_t, gradOutPadD);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutPadH);
    TILING_DATA_FIELD_DEF(uint32_t, gradOutPadW);

    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    TILING_DATA_FIELD_DEF(uint32_t, blocksPerCore);
    TILING_DATA_FIELD_DEF(uint32_t, useWholeWindow);
    TILING_DATA_FIELD_DEF(uint8_t, dtypeBytes);
    TILING_DATA_FIELD_DEF(uint32_t, dilatedHk);
    TILING_DATA_FIELD_DEF(uint32_t, dilatedWk);
    TILING_DATA_FIELD_DEF(uint32_t, alignedWo);
    TILING_DATA_FIELD_DEF(uint32_t, alignedWoStride);
    TILING_DATA_FIELD_DEF(uint32_t, alignedDilatedW);
    TILING_DATA_FIELD_DEF(uint32_t, dataPerBlock);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Conv3dBackpropInputVec, Conv3dBackpropInputVecTilingData);
}
#endif
