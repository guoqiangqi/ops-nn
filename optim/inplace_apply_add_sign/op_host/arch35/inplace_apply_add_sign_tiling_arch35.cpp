/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_tiling_arch35.cpp
 * \brief inplace_apply_add_sign_tiling_arch35 source file
 */
#include "../../op_kernel/arch35/inplace_apply_add_sign_tiling_data.h"
// tiling_context.h
#include "exe_graph/runtime/tiling_context.h"
// tensor.h: gert::Tensor for querying input dtype / format / scalar data.
#include "exe_graph/runtime/tensor.h"
// tensor_data.h: gert::TensorPlacementUtils (IsOnHost guard for scalar reads).
#include "exe_graph/runtime/tensor_data.h"
// types.h: ge::DT_FLOAT / ge::DT_FLOAT16 / ge::DT_BF16 / ge::FORMAT_ND.
#include "graph/types.h"
// op_def_registry.h: IMPL_OP_OPTILING macro for tiling registration.
#include "register/op_def_registry.h"
// platform_ascendc.h: PlatformAscendC (GetCoreNumAiv / GetCoreMemSize).
#include "tiling/platform/platform_ascendc.h"
// platform_infos_def.h: fe::PlatFormInfos / fe::LocalMemType::UB.
#include "platform/platform_infos_def.h"
// Own header: declares TilingFunc.
#include "inplace_apply_add_sign_tiling_arch35.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>

namespace optiling {

// ===========================================================================
// §1. Constants (source: DESIGN.md §9.1 P-table / §9.3 / §9.4 / §9.5)
// ===========================================================================

// §9.3 step 1/2: supported dtype / format sets.
static const std::set<ge::DataType>& SupportedDtypes() {
    static const std::set<ge::DataType> s = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
    return s;
}
static const std::set<ge::Format>& SupportedFormats() {
    static const std::set<ge::Format> s = {ge::FORMAT_ND};
    return s;
}

// §9.3 step 3: max rank = 8.
constexpr int64_t MAX_RANK = 8;

// §9.5: multi-core split constants.
constexpr int64_t MIN_TILING_BITS_PER_CORE = 32768;  // 4 KB per core, in bits.
constexpr int64_t ELEM_ALIGN_FACTOR        = 512;    // blockFormer alignment (elements).

// §9.4: UB split constant.
constexpr int64_t ALIGN_256 = 256;  // UB alignment in bytes (Vector optimal).

// §9.1: Ascend950 AIV representative platform values (UB = 192 KiB = 196608 B,
//   available AIV core count = 32).  These are the real Ascend950 values per
//   §9.1; used as a fallback only when GetPlatformInfo() returns no platform
//   data (e.g. host-side unit-test environment with a default-constructed
//   fe::PlatFormInfos).  In production the CANN runtime populates the platform
//   info with the actual on-chip values, which for Ascend950 are exactly these.
constexpr int64_t UBI_SIZE_REPRESENTATIVE       = 196608;
constexpr int32_t AVAIL_CORE_NUM_REPRESENTATIVE = 32;

// §9.1 P-table: dtype → (elemBytes, bufferNum, K) per dtype branch.
//   FP32 : elemBytes=4, bufferNum=5 (var/m_out/grad/sign_grad/sign_m_out), K=0
//   FP16 : elemBytes=2, bufferNum=3 (var_h/m_h/grad_h),            K=5 (5 FP32 mid buffers)
//   BF16 : elemBytes=2, bufferNum=3,                                 K=5
struct DtypeBranchConstants {
    int32_t elemBytes;
    int32_t bufferNum;
    int32_t K;
};
static DtypeBranchConstants GetDtypeConstants(ge::DataType dt) {
    switch (dt) {
        case ge::DT_FLOAT:   return {4, 5, 0};
        case ge::DT_FLOAT16: return {2, 3, 5};
        case ge::DT_BF16:    return {2, 3, 5};
        default:             return {0, 0, 0};
    }
}

// ===========================================================================
// §2. Integer helpers (CeilDiv / AlignUp / AlignDown)
// ===========================================================================

static inline int64_t CeilDiv(int64_t a, int64_t b) {
    if (b <= 0) return 0;
    return (a + b - 1) / b;
}
static inline int64_t AlignUp(int64_t v, int64_t f) {
    if (f <= 0) return v;
    return CeilDiv(v, f) * f;
}
static inline int64_t AlignDown(int64_t v, int64_t f) {
    if (f <= 0) return v;
    return (v / f) * f;
}

// ===========================================================================
// §3. FP16 / BF16 → FP32 bit-pattern conversion (§9.2: scalars stored as FP32)
//   FP16: IEEE 754 half → FP32 (sign+exp+mantissa expansion).
//   BF16: BF16 = FP32 high 16 bits → FP32 = (uint32_t)bf16 << 16.
// ===========================================================================

static float Fp16BitsToFloat(uint16_t bits) {
    uint32_t sign = static_cast<uint32_t>(bits >> 15) & 0x1u;
    uint32_t exp  = static_cast<uint32_t>(bits >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(bits) & 0x3FFu;
    uint32_t fp32;
    if (exp == 0) {
        if (mant == 0) {
            fp32 = sign << 31;                       // ±0
        } else {
            // subnormal: normalise
            uint32_t e = 0;
            while ((mant & 0x400u) == 0u) { mant <<= 1u; ++e; }
            mant &= 0x3FFu;
            fp32 = (sign << 31) | ((127u - 15u - e + 1u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fp32 = (sign << 31) | (0xFFu << 23) | (mant << 13);  // inf / nan
    } else {
        fp32 = (sign << 31) | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &fp32, sizeof(float));
    return f;
}

static float Bf16BitsToFloat(uint16_t bits) {
    uint32_t fp32 = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &fp32, sizeof(float));
    return f;
}

// Read a rank-0 scalar tensor's value as FP32 (§9.2).  Returns 0.0f when the
// tensor is null, carries an unsupported dtype, OR is placed on device
// (kOnDeviceHbm) — device pointers cannot be safely dereferenced from the
// host-side TilingFunc. When scalars are on device, the caller sets
// scalarsValid=0 and the kernel reads scalar values from GM instead.
static float ReadScalarAsFp32(const gert::Tensor* t) {
    if (t == nullptr) return 0.0f;
    if (!gert::TensorPlacementUtils::IsOnHost(t->GetPlacement())) return 0.0f;
    const void* addr = t->GetAddr();
    if (addr == nullptr) return 0.0f;
    ge::DataType dt = t->GetDataType();
    switch (dt) {
        case ge::DT_FLOAT:
            return *static_cast<const float*>(addr);
        case ge::DT_FLOAT16:
            return Fp16BitsToFloat(*static_cast<const uint16_t*>(addr));
        case ge::DT_BF16:
            return Bf16BitsToFloat(*static_cast<const uint16_t*>(addr));
        default:
            return 0.0f;
    }
}

// ===========================================================================
// §4. Shape helpers
// ===========================================================================

// Product of all dims of a shape (empty shape → 1, matching oracle dim0=∏shape).
static int64_t ShapeProduct(const gert::Shape& s) {
    int64_t prod = 1;
    for (size_t i = 0; i < s.GetDimNum(); ++i) {
        int64_t d = s.GetDim(i);
        if (d < 0) return 0;
        prod *= d;
    }
    return prod;
}

static bool ShapeEqual(const gert::Shape& a, const gert::Shape& b) {
    if (a.GetDimNum() != b.GetDimNum()) return false;
    for (size_t i = 0; i < a.GetDimNum(); ++i) {
        if (a.GetDim(i) != b.GetDim(i)) return false;
    }
    return true;
}

// ===========================================================================
// §5. §9.3 validation — 5-step order: dtype → format → dim → attr → shape.
//   Returns true when all checks pass; false otherwise (caller returns FAILED).
// ===========================================================================

static bool ValidateInputs(gert::TilingContext* context) {
    // 7 inputs: var(0) m(1) lr(2) alpha(3) sign_decay(4) beta(5) grad(6)
    // 2 outputs: var(0) m(1)
    constexpr size_t kNumInputs = 7;

    // --- Step 1: dtype — all 7 inputs ∈ {FP16, BF16, FP32} and identical ---
    // TOPK-2: use GetInputDesc (not GetInputTensor) for dtype queries.
    // GetInputDesc is available in both binary-tiling (compile-time) and
    // runtime paths and returns the correct dtype without nullptr fallback.
    const auto* varDesc = context->GetInputDesc(0);
    if (varDesc != nullptr) {
        ge::DataType varDt = varDesc->GetDataType();
        if (SupportedDtypes().find(varDt) == SupportedDtypes().end()) return false;
        for (size_t i = 1; i < kNumInputs; ++i) {
            const auto* d = context->GetInputDesc(i);
            if (d == nullptr) continue;  // skip if desc not available
            ge::DataType dt = d->GetDataType();
            if (SupportedDtypes().find(dt) == SupportedDtypes().end()) return false;
            if (dt != varDt) return false;
        }
    }

    // --- Step 2: format — all 7 inputs format == ND ---
    // Only check when GetInputTensor is available (runtime path); format
    // queries use the Tensor API (GetStorageFormat), not the Desc API.
    const gert::Tensor* varTensor = context->GetInputTensor(0);
    if (varTensor != nullptr) {
        for (size_t i = 0; i < kNumInputs; ++i) {
            const gert::Tensor* t = context->GetInputTensor(i);
            if (t == nullptr) continue;
            if (SupportedFormats().find(t->GetStorageFormat()) == SupportedFormats().end()) return false;
        }
    }

    // --- Step 3: rank — var/m/grad rank ∈ [0, 8] ---
    const gert::StorageShape* varShape  = context->GetInputShape(0);
    const gert::StorageShape* mShape    = context->GetInputShape(1);
    const gert::StorageShape* gradShape = context->GetInputShape(6);
    if (varShape == nullptr || mShape == nullptr || gradShape == nullptr) return false;
    if (static_cast<int64_t>(varShape->GetStorageShape().GetDimNum()) > MAX_RANK) return false;
    if (static_cast<int64_t>(mShape->GetStorageShape().GetDimNum())   > MAX_RANK) return false;
    if (static_cast<int64_t>(gradShape->GetStorageShape().GetDimNum()) > MAX_RANK) return false;

    // --- Step 4: attr — use_locking is OPTIONAL bool (default false), bool is
    //     always legal, no range check (§9.3 step 4). Skipped. ---

    // --- Step 5: shape — var/m/grad identical; 4 scalars (lr/alpha/sign_decay/beta) rank=0 ---
    if (!ShapeEqual(varShape->GetStorageShape(), mShape->GetStorageShape()))   return false;
    if (!ShapeEqual(varShape->GetStorageShape(), gradShape->GetStorageShape())) return false;
    // scalar inputs at indices 2/3/4/5 must be rank=0 (true scalar) or rank=1
    // with dim=1 (TTK/framework may represent scalars as (1,) tensors).
    for (size_t i = 2; i <= 5; ++i) {
        const gert::StorageShape* s = context->GetInputShape(i);
        if (s == nullptr) return false;
        const auto& shape = s->GetStorageShape();
        if (shape.GetDimNum() == 0) continue;  // true scalar ()
        if (shape.GetDimNum() == 1 && shape.GetDim(0) == 1) continue;  // scalar as (1,)
        return false;
    }
    return true;
}

// ===========================================================================
// §6. §9.5 multi-core split + §9.4 UB split
//   Computes coreNum / blockFormer / blockNum / blockTail / ubFormer /
//   ubLoopOf* / ubTailOf* and writes them into the TilingData.
//   Only called when dim0 > 0 (non-empty tensor).
// ===========================================================================

static void ComputeSplit(InplaceApplyAddSignTilingData* td,
                         int64_t dim0, ge::DataType varDt,
                         int64_t ubiSize, int32_t availCoreNum) {
    DtypeBranchConstants dc = GetDtypeConstants(varDt);
    int64_t elemBytes = dc.elemBytes;

    // --- §9.5 multi-core split ---
    int64_t minDtypeBits = elemBytes * 8;                              // FP32=32, FP16/BF16=16
    int64_t rawCores = CeilDiv(dim0 * minDtypeBits, MIN_TILING_BITS_PER_CORE);
    int64_t coreNum = std::min(rawCores, static_cast<int64_t>(availCoreNum));
    if (coreNum < 1) coreNum = 1;

    int64_t perCore     = CeilDiv(dim0, coreNum);
    int64_t blockFormer = AlignUp(perCore, ELEM_ALIGN_FACTOR);
    int64_t blockNum    = CeilDiv(dim0, blockFormer);
    int64_t blockTail   = dim0 - (blockNum - 1) * blockFormer;

    td->coreNum     = static_cast<int32_t>(coreNum);
    td->blockFormer = blockFormer;
    td->blockNum    = blockNum;

    // --- §9.4 UB split ---
    int64_t bufferDivisor = static_cast<int64_t>(dc.bufferNum) * elemBytes +
                            static_cast<int64_t>(dc.K) * 4;          // FP32=20, FP16/BF16=26 B/elem
    int64_t maxElemNum  = ubiSize / bufferDivisor;
    int64_t alignFactor = ALIGN_256 / elemBytes;                      // FP32=64, FP16/BF16=128
    int64_t ubFormer    = AlignDown(maxElemNum, alignFactor);
    if (ubFormer < 1) ubFormer = alignFactor;
    td->ubFormer = ubFormer;

    // --- §9.7 UB loop / tail fields ---
    td->ubLoopOfFormerBlock = CeilDiv(blockFormer, ubFormer);
    td->ubTailOfFormerBlock = blockFormer - (td->ubLoopOfFormerBlock - 1) * ubFormer;
    td->ubLoopOfTailBlock   = CeilDiv(blockTail, ubFormer);
    td->ubTailOfTailBlock   = blockTail - (td->ubLoopOfTailBlock - 1) * ubFormer;
}

// ===========================================================================
// §8. TilingFunc entry (§9.9 overall structure)
// ===========================================================================

ge::graphStatus TilingForInplaceApplyAddSign(gert::TilingContext* context)
{
    // --- §9.9 step B: GetPlatformInfo → ubiSize / availableCoreNum ---
    int64_t  ubiSize       = UBI_SIZE_REPRESENTATIVE;
    int32_t  availCoreNum  = AVAIL_CORE_NUM_REPRESENTATIVE;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC plat(platformInfo);
        uint32_t aivCores = plat.GetCoreNumAiv();
        uint64_t ubBytes  = 0;
        plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
        if (aivCores > 0)  availCoreNum = static_cast<int32_t>(aivCores);
        if (ubBytes  > 0)  ubiSize      = static_cast<int64_t>(ubBytes);
    }

    // --- §9.9 step C: read 4 scalar inputs (lr/alpha/sign_decay/beta) → FP32 ---
    //   Track whether scalar data was actually available AND on host.
    //   In TTK binary-tiling (compile-time) path, GetInputTensor returns
    //   nullptr → scalars are 0.0f and scalarsValid=0; kernel reads from GM.
    //   In aclnn runtime path with host-allocated scalars (aclrtMallocHost,
    //   placement=kOnHost), GetAddr() returns a host addr → scalarsValid=1.
    //   In TTK aclnn profiling path, scalars are on device (kOnDeviceHbm);
    //   GetAddr() returns a device pointer that cannot be dereferenced from
    //   host → scalarsValid=0; kernel reads from GM (apt.cpp branch).
    const gert::Tensor* lrT = context->GetInputTensor(2);
    const gert::Tensor* alphaT = context->GetInputTensor(3);
    const gert::Tensor* signDecayT = context->GetInputTensor(4);
    const gert::Tensor* betaT = context->GetInputTensor(5);
    // scalarsValid=1 only when all 4 scalar tensors are on HOST (kOnHost /
    // kFollowing). When scalars are on device (kOnDeviceHbm, e.g. TTK aclnn
    // path where all aclTensors carry HBM addresses), GetAddr() returns a
    // device pointer that cannot be safely dereferenced from host-side
    // TilingFunc — dereferencing would SIGSEGV. In that case scalarsValid=0
    // and the kernel reads scalar values directly from GM (apt.cpp
    // scalarsValid==0 branch).
    auto isHostScalar = [](const gert::Tensor* t) -> bool {
        if (t == nullptr) return false;
        if (!gert::TensorPlacementUtils::IsOnHost(t->GetPlacement())) return false;
        return t->GetAddr() != nullptr;
    };
    int32_t scalarsValid = (isHostScalar(lrT) && isHostScalar(alphaT) &&
                            isHostScalar(signDecayT) && isHostScalar(betaT)) ? 1 : 0;
    float lr        = ReadScalarAsFp32(lrT);
    float alpha     = ReadScalarAsFp32(alphaT);
    float signDecay = ReadScalarAsFp32(signDecayT);
    float beta      = ReadScalarAsFp32(betaT);

    // --- §9.9 step D: §9.3 validation (dtype→format→dim→attr→shape) ---
    if (!ValidateInputs(context)) {
        return ge::GRAPH_FAILED;
    }

    // Retrieve the TilingData write pointer.
    InplaceApplyAddSignTilingData* td = context->GetTilingData<InplaceApplyAddSignTilingData>();
    if (td == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // cpp-secure 5.1: use memset_s instead of memset for safe zeroing.
    errno_t memsetRet = memset_s(td, sizeof(InplaceApplyAddSignTilingData), 0,
                                 sizeof(InplaceApplyAddSignTilingData));
    if (memsetRet != EOK) {
        return ge::GRAPH_FAILED;
    }

    // --- §9.9 step E: dim0 = ∏(var.shape) (EleWise flatten 1D) ---
    const gert::StorageShape* varShape = context->GetInputShape(0);
    int64_t dim0 = (varShape != nullptr) ? ShapeProduct(varShape->GetStorageShape()) : 0;
    td->dim0 = dim0;

    // --- §9.9 step F: empty-tensor short-circuit (isEmpty=1) ---
    int64_t isEmpty = (dim0 == 0) ? 1 : 0;
    td->isEmpty = isEmpty;

    // Determine var dtype for ComputeSplit.
    // TOPK-2: use GetInputDesc (not GetInputTensor) for dtype queries —
    // available in both binary-tiling (compile-time) and runtime paths,
    // returns the correct dtype without nullptr fallback to DT_FLOAT.
    ge::DataType varDt = ge::DT_FLOAT;
    const auto* varDesc = context->GetInputDesc(0);
    if (varDesc != nullptr) {
        varDt = varDesc->GetDataType();
    }

    if (isEmpty == 0) {
        // --- §9.9 step H/I: multi-core split (§9.5) + UB split (§9.4) ---
        ComputeSplit(td, dim0, varDt, ubiSize, availCoreNum);
    }
    // For empty tensor: coreNum/blockFormer/blockNum/ubFormer/loop/tail remain 0
    //   (cleared by memset), matching §9.5/§9.4 short-circuit notes.

    // --- §9.9 step J: fill TilingData scalar fields (always, even if empty) ---
    td->lrFp32           = lr;
    td->alphaFp32        = alpha;
    td->signDecayFp32    = signDecay;
    td->betaFp32         = beta;
    td->oneMinusBetaFp32 = 1.0f - beta;   // Host pre-compute (§9.7)
    td->scalarsValid = scalarsValid;       // §9.2: 1=real data, 0=compile-time default

    // --- §9.9 step M: SetBlockDim(min(coreNum, blockNum)) ---
    //   Empty tensor → coreNum=0; use blockDim=1 (not 0) so the framework
    //   accepts the tiling result. Kernel Process short-circuits on isEmpty
    //   and never touches UB/GM, so 1 block with no work is safe.
    //   F1 fix: blockDim = min(coreNum, blockNum). blockFormer is 512-aligned,
    //   so blockNum may be < coreNum; launching coreNum cores would let idle
    //   cores (blockIdx ∈ [blockNum, coreNum-1]) compute offset > dim0 and
    //   DataCopyPad out-of-bounds GM. Kernel Process() also guards this.
    uint32_t blockDim = (isEmpty == 1) ? 1u
                        : static_cast<uint32_t>(
                              std::min(td->coreNum, static_cast<int32_t>(td->blockNum)));
    context->SetBlockDim(blockDim);

    // Workspace: InplaceApplyAddSign needs no scratch memory (§9.7).
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// IMPL_OP_OPTILING(InplaceApplyAddSign) — register tiling function with CANN.
//   .Tiling(TilingFunc, sizeof(...)): registers the runtime tiling callback
//   and explicitly sets max_tiling_data_size so the framework allocates a
//   TilingData buffer large enough for InplaceApplyAddSignTilingData in both
//   the aclnn runtime path and the TTK binary-tiling (compile-time) path.
//   .TilingInputsDataDependency({2, 3, 4, 5}): tells the framework to copy the
//   data of inputs at indices 2/3/4/5 (lr/alpha/sign_decay/beta — rank-0
//   scalar tensors) to host before calling TilingFunc, so ReadScalarAsFp32
//   can read their values via GetAddr() without dereferencing a device pointer.
// =============================================================================
IMPL_OP_OPTILING(InplaceApplyAddSign)
    .Tiling(TilingForInplaceApplyAddSign, sizeof(InplaceApplyAddSignTilingData))
    .TilingInputsDataDependency({2, 3, 4, 5},
        {gert::TILING_ON_HOST, gert::TILING_ON_HOST, gert::TILING_ON_HOST, gert::TILING_ON_HOST});

} // namespace optiling
