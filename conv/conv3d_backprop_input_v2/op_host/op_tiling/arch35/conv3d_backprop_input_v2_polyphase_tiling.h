/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Shared P9 compact-K polyphase tiling for Conv3D transpose/backprop-input
 * arch35.  Conv3DTransposeV2 supplies only the operation type and selector;
 * all admission, resource search, and native serialization live here.
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H

#include "conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_polyphase_contract.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DBackpropInputV2PolyphaseTiling : public Conv3DDXV2InnerProductTiling {
public:
    explicit Conv3DBackpropInputV2PolyphaseTiling(gert::TilingContext* context)
        : Conv3DDXV2InnerProductTiling(context)
    {
        Reset();
    }
    ~Conv3DBackpropInputV2PolyphaseTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    uint64_t GetTilingKey() const override;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_POLYPHASE_TILING_H
