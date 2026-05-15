/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file fake_quant_affine_cachemask_apt.cpp
 * \brief FakeQuantAffineCachemask kernel 入口（arch35 / DAV_3510）
 *
 * 16 个 TilingKey 实例（4 PT + 4 TPC + 4 PC + 4 PH）通过 if constexpr 静态分发到
 * FakeQuantPerTensorRegbase / FakeQuantTransposePerChannelRegbase /
 * FakeQuantPerChannelRegbase / FakeQuantPerHeadRegbase 四个模板。严禁使用 TILING_KEY_IS 宏。
 *
 * 模板参数顺序与 op_kernel/arch35/fake_quant_affine_cachemask_tiling_key.h
 * 中 ASCENDC_TPL_ARGS_DECL 一致：
 *   - D_T_X    : x dtype（float / half）
 *   - D_T_ZP   : zp dtype（int32_t / half / float）
 *   - PER_MODE : 0=PerTensor, 1=TransposePerChannel, 2=PerChannel, 3=PerHead
 */

#if (__NPU_ARCH__ == 3510)
#include "arch35/fake_quant_affine_cachemask_per_tensor_regbase.h"
#include "arch35/fake_quant_affine_cachemask_transpose_perchannel_regbase.h"
#include "arch35/fake_quant_affine_cachemask_per_channel_regbase.h"
#include "arch35/fake_quant_affine_cachemask_per_head_regbase.h"
#include "arch35/fake_quant_affine_cachemask_tiling_data.h"
#endif

template <typename D_T_X, typename D_T_ZP, int PER_MODE>
__global__ __aicore__ void fake_quant_affine_cachemask(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
    GM_ADDR workspace, GM_ADDR tiling)
{
#if (__NPU_ARCH__ == 3510)
    REGISTER_TILING_DEFAULT(FakeQuantAffineCachemaskRegbaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(FakeQuantAffineCachemaskRegbaseTilingData, tilingData, tiling);

    if constexpr (PER_MODE == 0) {
        NsFakeQuantAffineCachemask::FakeQuantPerTensorRegbase<D_T_X, D_T_ZP> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else if constexpr (PER_MODE == 1) {
        // 旧 per-channel（aclnn L2 Transpose 后），保留作为回归基线；tiling 不再路由至此
        NsFakeQuantAffineCachemask::FakeQuantTransposePerChannelRegbase<D_T_X, D_T_ZP> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else if constexpr (PER_MODE == 2) {
        // 纯 kernel/tiling 级 per-channel：scale/zp 长度=tailDim（尾轴量化）
        NsFakeQuantAffineCachemask::FakeQuantPerChannelRegbase<D_T_X, D_T_ZP> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    } else {
        // PER_MODE==3: per-head（非尾轴量化，无 L2 Transpose，cycling scale/zp）
        NsFakeQuantAffineCachemask::FakeQuantPerHeadRegbase<D_T_X, D_T_ZP> op;
        op.Init(x, scale, zero_point, y, mask, &tilingData);
        op.Process();
    }
#else
    (void)x; (void)scale; (void)zero_point; (void)y; (void)mask; (void)workspace; (void)tiling;
#endif
}
