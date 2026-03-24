/**
 * \file foreach_div_scalar_arch35.cpp
 * \brief ForeachDivScalar kernel entry (arch35 / Ascend910B)
 *
 * Template parameter:
 *   - D_T_X: Data type, mapped from ASCENDC_TPL_DATATYPE_DECL
 *
 * Kernel arguments (fixed order: inputs -> outputs -> workspace -> tiling):
 *   - x:         TensorList input (contiguous GM memory)
 *   - scalar:    Scalar tensor (single float element on GM)
 *   - y:         TensorList output (contiguous GM memory)
 *   - workspace: Workspace memory
 *   - tiling:    Tiling data
 */

#include "arch35/foreach_div_scalar.h"

template <typename D_T_X>
__global__ __aicore__ void foreach_div_scalar(GM_ADDR x, GM_ADDR scalar, GM_ADDR y,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachDivScalarTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachDivScalarTilingData, tilingData, tiling);
    NsForeachDivScalar::ForeachDivScalar<D_T_X> op;
    op.Init(x, scalar, y, &tilingData);
    op.Process();
}
