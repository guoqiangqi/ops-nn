#include "quant_matmul_activation_quant.h"
#include "quant_matmul_activation_quant_tiling_data.h"
#include "quant_matmul_activation_quant_tiling_key.h"
#include "quant_matmul_activation_quant.h"
#include "quant_matmul_activation_quant_tiling_data_printer.h"
#include "tensor_api/tensor.h"
// #include "matmul/matmul.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
using namespace AscendC;
// using namespace matmul;

template<
    int8_t A_TRANS, int8_t B_TRANS, uint64_t FULL_LOAD_MODE = 0>
__global__ __aicore__ void quant_matmul_activation_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace,
    GM_ADDR tilingGM)
{
    TPipe tPipe;
    // KERNEL_TASK_TYPE_DEFAULT(ASCENDC_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(QMMAQ::QuantMatmulActivationQuantTilingData);
    GET_TILING_DATA(tilingData, tilingGM);

    // 打印整个TilingData
    // PrintQuantMatmulActivationQuantTilingData(tilingData);

    // AscendC::PRINTF("kernelcpp!");
    constexpr bool aTran = (A_TRANS == 1);
    constexpr bool bTran = (B_TRANS == 1);
    AscendC::PRINTF("aTrans: %d", aTran);
    AscendC::PRINTF("bTrans: %d", bTran);
    using layoutA = AscendC::Std::conditional_t<aTran, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn>;
    using layoutB = AscendC::Std::conditional_t<bTran, AscendC::Te::ZNLayoutPtn, AscendC::Te::NZLayoutPtn>;

    QuantMatmulActivationQuantKernel<                                                                             
                DTYPE_X1, DTYPE_X2, DTYPE_Y, layoutA, layoutB,
                AscendC::Te::NDExtLayoutPtn, FULL_LOAD_MODE>
                (x1, x2, x1_scale, x2_scale, bias, y, y_scale, workspace, &tilingData);

}

