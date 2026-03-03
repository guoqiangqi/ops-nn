# l1_loss_grad/tests/ut/op_kernel/CMakeLists.txt

if (UT_TEST_ALL OR OP_KERNEL_UT)
    set(l1_loss_grad_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/l1_loss_grad_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/l1_loss_grad_infershape.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/l1_loss_grad_def.cpp
        )

    AddOpTestCase(l1_loss_grad "ascend910b" "" "${l1_loss_grad_tiling_files}")
endif()