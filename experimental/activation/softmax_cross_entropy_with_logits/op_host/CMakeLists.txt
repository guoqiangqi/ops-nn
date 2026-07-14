add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE softmax_cross_entropy_with_logits
    ACLNNTYPE aclnn_exclude
)
