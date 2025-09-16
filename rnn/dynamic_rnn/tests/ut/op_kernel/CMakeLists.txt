return()
if(UT_TEST_ALL OR FAST_OP_UT)
add_library(dynamic_rnn SHARED
            ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/dynamic_rnn/dynamic_rnn_910b.cpp
            ./test_dynamic_rnn.cpp
)

target_compile_options(dynamic_rnn PRIVATE -g -include ${CMAKE_CURRENT_SOURCE_DIR}/dynamic_rnn.h)

target_include_directories(dynamic_rnn PRIVATE
                          ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                          ${CANN_ROOT}/ops/rnn/dynamic_rnn/tests/ut/op_kernel
)

SET(PRIVATE_L
    c_sec
    mmpa
    error_manager
    pem_davinci
    tikicpulib::ascend910B1
    pthread
)

target_link_libraries(dynamic_rnn PRIVATE
                      $<BUILD_INTERFACE:intf_llt_pub_asan>
                      -Wl,--whole-archive
                      -Wl,--no-as-needed
                      ${PRIVATE_L}
                      -Wl,--as-needed
                      -Wl,--no-whole-archive
)
endif()