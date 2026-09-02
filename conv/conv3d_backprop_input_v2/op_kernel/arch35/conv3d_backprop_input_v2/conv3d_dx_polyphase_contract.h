/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Public contract shared by the Conv3DTransposeV2 P9 selector, host tiler,
 * and the shared Conv3D backprop-input polyphase kernel.  Keep all numeric
 * ABI and template-selector values in this header; the operation-specific
 * key headers only refer to the preprocessor-safe constants below.
 */
#ifndef CONV3D_DX_POLYPHASE_CONTRACT_H
#define CONV3D_DX_POLYPHASE_CONTRACT_H

#include <cstdint>

// These names are intentionally macros because ASCENDC_TPL_* arguments are
// preprocessor expressions.  They are the single source of the P9 tuple
// values; the constexpr mirror below is used for host/kernel contract checks.
#define CONV3D_DX_POLYPHASE_LOAD_B2 4
#define CONV3D_DX_POLYPHASE_KERNEL_SPLIT 0
#define CONV3D_DX_POLYPHASE_GROUP_MODE 0
#define CONV3D_DX_POLYPHASE_IS_BASIC 1
#define CONV3D_DX_POLYPHASE_LOAD_B1 5

namespace Conv3DPolyphaseContract {

constexpr uint8_t kAbiVersion = 2U;
constexpr uint8_t kBranchS2Preserve = 1U;
constexpr uint8_t kBranchGroupRetile = 2U;
constexpr uint8_t kBranchDenseNzReuse = 3U;
constexpr uint8_t kBranchDenseNzIngress = 4U;
constexpr uint8_t kAllPhaseB1 = 1U;
constexpr uint8_t kOnePhaseB1 = 2U;
constexpr uint8_t kPostBias = 1U;

constexpr uint8_t kLoadB2 = CONV3D_DX_POLYPHASE_LOAD_B2;
constexpr uint8_t kKernelSplit = CONV3D_DX_POLYPHASE_KERNEL_SPLIT;
constexpr uint8_t kGroupMode = CONV3D_DX_POLYPHASE_GROUP_MODE;
constexpr bool kIsBasic = CONV3D_DX_POLYPHASE_IS_BASIC != 0;
constexpr uint8_t kLoadB1 = CONV3D_DX_POLYPHASE_LOAD_B1;

constexpr uint32_t kReservedCount = 8U;
constexpr uint32_t kReservedAbiIndex = 0U;
constexpr uint32_t kReservedBranchIndex = 1U;
constexpr uint32_t kReservedB1PbufferIndex = 2U;
constexpr uint32_t kReservedPostBiasIndex = 3U;

constexpr uint64_t EncodeTilingKey(uint8_t loadB2, uint8_t kernelSplit, uint8_t groupMode,
                                   bool isBasic, uint8_t loadB1)
{
    return static_cast<uint64_t>(loadB2) | (static_cast<uint64_t>(kernelSplit) << 8U) |
           (static_cast<uint64_t>(groupMode) << 16U) | (static_cast<uint64_t>(isBasic ? 1U : 0U) << 24U) |
           (static_cast<uint64_t>(loadB1) << 25U);
}

constexpr uint64_t kRawTilingKey = 184549380ULL; // 0x0B000004

static_assert(EncodeTilingKey(kLoadB2, kKernelSplit, kGroupMode, kIsBasic, kLoadB1) == kRawTilingKey,
              "P9 polyphase tuple and raw tiling key must remain self-consistent");

} // namespace Conv3DPolyphaseContract

#endif // CONV3D_DX_POLYPHASE_CONTRACT_H
