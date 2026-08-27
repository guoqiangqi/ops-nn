# ... (copyright header) ...

# MIX_AIC_1_2 kernel: FP32 + FP16. FP16 detected via __inputs__ dtype in generated Python.
add_kernel_sources(
    KERNEL_SRC arch35/block_lstm.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    OPTIONS "-DENABLE_CV_COMM_VIA_SSBUF=1" "-D__MIX_CORE_AIC_RATION__=2" "-DFWD_LOOP_NO_ENTRY=1"
)
