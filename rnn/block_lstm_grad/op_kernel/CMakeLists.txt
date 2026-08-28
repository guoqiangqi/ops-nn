# (copyright header)

# Tiling header lives in op_host/ (host layer). Copy to build's ascendc dir
# so kernel impl.h can #include "block_lstm_grad_tiling.h" during asc_opc build.
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/block_lstm_grad_tiling.h
     DESTINATION ${CMAKE_BINARY_DIR}/tbe/ascendc/block_lstm_grad/arch35)

# MIX_AIC_1_2 kernel, SINGLE TU: fp32/fp16 both instantiated in block_lstm_grad.cpp and
# selected at runtime by tiling key (set from the input dtype in TilingFunc).
add_kernel_sources(
    KERNEL_SRC arch35/block_lstm_grad.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    OPTIONS "-DENABLE_CV_COMM_VIA_SSBUF=1" "-D__MIX_CORE_AIC_RATION__=2" "-DBWD_LOOP_NO_ENTRY=1"
)
