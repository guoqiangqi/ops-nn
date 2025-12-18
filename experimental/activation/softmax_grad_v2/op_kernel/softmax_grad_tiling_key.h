\
    /**
     * softmax_grad_v2 tiling key declare (aligned with add_example_tiling_key.h style)
     */
    #ifndef SOFTMAX_GRAD_TILING_KEY_H
    #define SOFTMAX_GRAD_TILING_KEY_H

    #include "ascendc/host_api/tiling/template_argument.h"

    #define SOFTMAX_GRAD_TPL_SCH_MODE_FP16 0
    #define SOFTMAX_GRAD_TPL_SCH_MODE_FP32 1
    #define SOFTMAX_GRAD_TPL_SCH_MODE_BF16 2

    ASCENDC_TPL_ARGS_DECL(SoftmaxGradV2,
        ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
            SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
            SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
            SOFTMAX_GRAD_TPL_SCH_MODE_BF16)
    );

    ASCENDC_TPL_SEL(
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                SOFTMAX_GRAD_TPL_SCH_MODE_FP16,
                SOFTMAX_GRAD_TPL_SCH_MODE_FP32,
                SOFTMAX_GRAD_TPL_SCH_MODE_BF16)));

    #endif // SOFTMAX_GRAD_TILING_KEY_H
