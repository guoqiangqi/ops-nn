#include "quant_matmul_activation_quant.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_matmul_activation_quant_tiling_data.h"
#include "quant_matmul_activation_quant_tiling_key.h"

using namespace AscendC;
using namespace matmul;

template <
    int8_t A_TRANS, int8_t B_TRANS, int8_t fullLoadMode>
__global__ __aicore__ void quant_matmul_activation_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
    GM_ADDR tilingGM)
{
    TPipe tPipe;
    REGISTER_TILING_DEFAULT(QMMAQ::QuantMatmulActivationQuantTilingData);
    GET_TILING_DATA(tilingData, tilingGM);
    AscendC::PRINTF("kernelcpp!");
    constexpr bool aTran = (A_TRANS == 1);
    constexpr bool bTran = (B_TRANS == 1);
    using layoutA = AscendC::Std::conditional_t<aTran, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>;
    using layoutB = AscendC::Std::conditional_t<bTran, AscendC::Te::ZNLayoutPtn, AscendC::Te::NZLayoutPtn>;
    // GET_TILING_DATA_WITH_STRUCT(QuantMatmulActivationQuant::QuantMatmulActivationQuantTilingData, tilingData, tilingGM);

    QuantMatmulActivationQuantKernel<                                                                             
                DTYPE_X1, DTYPE_X2, DTYPE_Y, layoutA, layoutB, Blaze::Gemm::MatMulL0C2Out::ON_THE_FLY, fullLoadMode>
                (x1, x2, x1_scale, x2_scale, bias, y, y_scale, workspace, &tilingData);
}
