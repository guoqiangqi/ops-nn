add_executable(matmul_tensor_api main.cpp)

target_compile_options(matmul_tensor_api PRIVATE
    "-xasc"
    "--npu-arch=dav-3510"
    "-w"
    "-O3"
)

target_link_libraries(matmul_tensor_api PRIVATE
    cann_samples::ascend_base
    cann_samples::tensor_api
)

install(TARGETS matmul_tensor_api
    RUNTIME DESTINATION matmul_tensor_api
)
