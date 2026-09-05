file(WRITE "${STUB_DIR}/transpose_quant_batch_mat_mul_mx.h" "// stub for UT host compile\n")
file(WRITE "${STUB_DIR}/transpose_quant_batch_mat_mul_fixpipe_quant.h"
    "#pragma once\n"
    "#include \"../../mat_mul_v3/arch35/mat_mul_tiling_data.h\"\n"
    "template <class A_TYPE, class B_TYPE, class SCALE_TYPE, class C_TYPE, class BIAS_TYPE, class aLayout, class bLayout,\n"
    "          class cLayout, uint64_t FULL_LOAD_MODE = 0, uint64_t PERM_X1 = 0, uint64_t NON_CONTIGUOUS_TYPE = 0>\n"
    "__aicore__ inline void TqbmmFixpipeQuantTensorApiKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias,\n"
    "                                                         GM_ADDR perTokenScale, GM_ADDR cGM,\n"
    "                                                         const BatchMatMulV3TilingData& tilingData) {}\n")
file(WRITE "${STUB_DIR}/transpose_quant_batch_mat_mul_mix.h"
    "#pragma once\n"
    "#include \"../../mat_mul_v3/arch35/mat_mul_tiling_data.h\"\n"
    "template <class A_TYPE, class B_TYPE, class X2_SCALE_TYPE, class X1_SCALE_TYPE, class C_TYPE, class BIAS_TYPE,\n"
    "          class aLayout, class bLayout, class cLayout, uint64_t FULL_LOAD_MODE = 0, uint64_t PERM_X1 = 0,\n"
    "          uint64_t NON_CONTIGUOUS_TYPE = 0>\n"
    "__aicore__ inline void TqbmmMixTensorApiKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR scale, GM_ADDR bias,\n"
    "                                                 GM_ADDR perTokenScale, GM_ADDR cGM,\n"
    "                                                 const BatchMatMulV3TilingData& tilingData) {}\n")
