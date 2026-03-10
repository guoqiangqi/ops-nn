if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(confusion_softmax_grad "ascend950pr_9599" "")
endif()