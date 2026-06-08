/**
 * dual_level_quant_batch_matmul_launcher.cpp
 *
 * Compiled with -xasc to provide host-callable launch wrappers.
 * Bridges host code (main.cpp) and device code (entry.h)
 * by wrapping <<<>>> kernel launches in plain C++ functions.
 */

#include "kernel/arch35/dual_level_quant_batch_matmul_entry.h"
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

// Host-callable launch wrapper for fp16 output variant.
// Parameters use uint8_t* so the header doesn't need Ascend C device attributes.
// Inside here (compiled with -xasc), we cast to GM_ADDR for the <<<>>> launch.
void launch_dual_level_quant_batch_matmul_fp16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1Level0Scale, uint8_t* x1Level1Scale,
    uint8_t* x2Level0Scale, uint8_t* x2Level1Scale,
    uint8_t* bias, uint8_t* y,
    uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream)
{
    // C-style cast from uint8_t* to __gm__ uint8_t* (GM_ADDR)
    // This is valid because on device, uint8_t* and __gm__ uint8_t* are the same
    auto gmX1 = (GM_ADDR)x1;
    auto gmX2 = (GM_ADDR)x2;
    auto gmX1L0 = (GM_ADDR)x1Level0Scale;
    auto gmX1L1 = (GM_ADDR)x1Level1Scale;
    auto gmX2L0 = (GM_ADDR)x2Level0Scale;
    auto gmX2L1 = (GM_ADDR)x2Level1Scale;
    auto gmBias = (GM_ADDR)bias;
    auto gmY = (GM_ADDR)y;
    auto gmWs = (GM_ADDR)workspace;

    dual_level_quant_batch_matmul_fp16<<<blockDim, nullptr, stream>>>(
        gmX1, gmX2, gmX1L0, gmX1L1, gmX2L0, gmX2L1, gmBias, gmY, gmWs, tilingData);
}
