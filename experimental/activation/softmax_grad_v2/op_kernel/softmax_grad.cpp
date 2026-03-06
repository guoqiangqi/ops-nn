\
    /**
     * SoftmaxGradV2 aicore kernel entry (refactored to align with add_example template style)
     */

    #include "softmax_grad_v2.h"
    #include "kernel_tiling/kernel_tiling.h"
    #include "softmax_grad_v2_tiling_key.h"

    using namespace SoftmaxGradV2;

    enum class SoftmaxGradV2TilingKeyEnum : uint32_t {
        TILING_KEY_FP16 = 0,
        TILING_KEY_FP32 = 1,
        TILING_KEY_BF16 = 2,
    };

    template <uint32_t schMode>
    __global__ __aicore__ void softmax_grad_v2(GM_ADDR gradSoftmax,
                                            GM_ADDR softmax,
                                            GM_ADDR gradX,
                                            GM_ADDR workspace,
                                            GM_ADDR tiling)
    {
        REGISTER_TILING_DEFAULT(SoftmaxGradV2TilingData);
        GET_TILING_DATA_WITH_STRUCT(SoftmaxGradV2TilingData, tilingData, tiling);

        if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradV2TilingKeyEnum::TILING_KEY_FP16)) {
            SoftmaxGradV2ND<half> op;
            // 注意：softmax 在前，gradSoftmax 在后
            op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
            op.Process();
        } else if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradV2TilingKeyEnum::TILING_KEY_FP32)) {
            SoftmaxGradV2ND<float> op;
            op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
            op.Process();
        } else if constexpr (schMode == static_cast<uint32_t>(SoftmaxGradV2TilingKeyEnum::TILING_KEY_BF16)) {
            SoftmaxGradV2ND<bfloat16_t> op;
            op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
            op.Process();
        } else {
            SoftmaxGradV2ND<float> op;
            op.Init(softmax, gradSoftmax, gradX, workspace, &tilingData);
            op.Process();
        }
    }
