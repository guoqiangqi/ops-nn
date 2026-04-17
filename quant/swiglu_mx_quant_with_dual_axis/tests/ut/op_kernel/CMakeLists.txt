if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(swiglu_mx_quant_with_dual_axis "ascend950pr_9599" "-DDTYPE_X=bfloat16_t -DDTYPE_Y1=fp8_e4m3fn_t")
endif()