if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(kvarn_store_tile_k_kernel "ascend950pr_9599" "")
endif()
