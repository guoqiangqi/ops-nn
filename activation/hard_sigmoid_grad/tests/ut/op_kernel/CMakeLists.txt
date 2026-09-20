if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(hard_sigmoid_grad "ascend950pr_9599" "-DDTYPE_GRADIENTS=float")
endif()
