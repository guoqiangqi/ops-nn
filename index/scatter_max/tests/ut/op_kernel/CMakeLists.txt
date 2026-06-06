if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(scatter_max "ascend950pr_9599" "")
endif()