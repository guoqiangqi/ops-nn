return()
if (UT_TEST_ALL OR FAST_OP_UT)
add_library(dynamic_rnnv2 SHARED
            ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/dynamic_rnnv2/dynamic_rnn_v2_910b.cpp
            ./test_dynamic_rnn_v2.cpp
)

target_compile_options(dynamic_rnnv2 PRIVATE -g -include ${CMAKE_CURRENT_SOURCE_DIR}/dynamic_rnn_v2.h)

target_include_directories(dynamic_rnnv2 PRIVATE
                          ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                          ${CMAKE_CURRENT_SOURCE_DIR}/dynamic_rnnv2
)

SET(PRIVATE_L
    c_sec
    mmpa
    error_manager
    pem_davinci
    tikicpulib::ascend910B1
    pthread
)

target_link_libraries(dynamic_rnnv2 PRIVATE
                      $<BUILD_INTERFACE:intf_llt_pub_asan>
                      -Wl,--whole-archive
                      -Wl,--no-as-needed
                      ${PRIVATE_L}
                      -Wl,--as-needed
                      -Wl,--no-whole-archive
)
endif()



