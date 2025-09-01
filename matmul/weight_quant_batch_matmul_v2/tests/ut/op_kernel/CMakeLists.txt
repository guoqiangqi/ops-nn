return()
if(UT_TEST_ALL OR FAST_OP_UT)
include_directories(
        ${ASCEND_DIR}/opensdk/opensdk/gtest/include
        ${ASCEND_DIR}/compiler/tikcpp/tikcfw
        ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
        ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
        ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/common/
        ${CANN_ROOT}/ops/built-in/tests/ut/op_tiling_test
        ${ASCEND_DIR}/runtime/highlevel_api
        ${ASCEND_DIR}/include/ascendc/highlevel_api
        ${CMAKE_CURRENT_SOURCE_DIR}/
        ${CANN_ROOT}/ops/common
        ${CANN_ROOT}/ops/built-in/tests/ut/fast_op_test
        )

SET(PRIVATE_L
    c_sec
    mmpa
    error_manager
    pem_davinci
    tikicpulib::ascend910B1
    pthread
)

add_library(weight_quant_batch_matmul_v2 SHARED
            ${CANN_ROOT}/ops/matmul/weight_quant_batch_matmul_v2/op_kernel/weight_quant_batch_matmul_v2.cpp
            ./test_weight_quant_batch_matmul_v2.cpp
)

target_compile_options(weight_quant_batch_matmul_v2 PRIVATE
    -DDTYPE_X=bfloat16_t -DORIG_DTYPE_X=DT_BF16 -DFORMAT_X=FORMAT_ND
    -DDTYPE_WEIGHT=int4b_t -DORIG_DTYPE_WEIGHT=DT_INT4 -DFORMAT_WEIGHT=FORMAT_ND
    -DDTYPE_ANTIQUANT_SCALE=bfloat16_t -DORIG_DTYPE_ANTIQUANT_SCALE=DT_BF16 -DFORMAT_ANTIQUANT_SCALE=FORMAT_ND
    -DDTYPE_ANTIQUANT_OFFSET=bfloat16_t -DORIG_DTYPE_ANTIQUANT_OFFSET=DT_BF16 -DFORMAT_ANTIQUANT_OFFSET=FORMAT_ND
    -DDTYPE_QUANT_SCALE=uint64_t -DORIG_DTYPE_QUANT_SCALE=DT_UINT64 -DFORMAT_QUANT_SCALE=FORMAT_ND
    -DDTYPE_QUANT_OFFSET=float -DORIG_DTYPE_QUANT_OFFSET=DT_FLOAT -DFORMAT_QUANT_OFFSET=FORMAT_ND
    -DDTYPE_BIAS=float -DORIG_DTYPE_BIAS=DT_FLOAT -DFORMAT_BIAS=FORMAT_ND
    -DDTYPE_Y=bfloat16_t -DORIG_DTYPE_Y=DT_BF16 -DFORMAT_Y=FORMAT_ND
    -D__CCE_AICORE__=220 -g -include ${CMAKE_CURRENT_SOURCE_DIR}/weight_quant_batch_matmul_v2_tiling.h)

target_link_libraries(weight_quant_batch_matmul_v2 PRIVATE
                      $<BUILD_INTERFACE:intf_llt_pub_asan>
                      -Wl,--whole-archive
                      -Wl,--no-as-needed
                      ${PRIVATE_L}
                      -Wl,--as-needed
                      -Wl,--no-whole-archive
)

endif()
