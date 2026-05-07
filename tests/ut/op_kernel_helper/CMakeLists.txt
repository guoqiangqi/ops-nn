add_library(kernel_ut_data_helper_obj OBJECT
    kernel_ut_data_helper.cpp
    kernel_ut_data_executor.cpp
)

target_include_directories(kernel_ut_data_helper_obj PRIVATE
    ${GTEST_INCLUDE}
    ${ASCEND_DIR}/include
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/pkg_inc
    ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel_helper
)

target_compile_features(kernel_ut_data_helper_obj PRIVATE cxx_std_17)

target_compile_options(kernel_ut_data_helper_obj PRIVATE
    -fno-access-control
)

target_link_libraries(kernel_ut_data_helper_obj PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
    gtest
)