// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Declarations only, for host C++ name-lookup/template regression checks.
// This is not an AscendC emulator and must never be used for NPU builds.
#pragma once

#include <cstdint>

#define __aicore__
#define __ubuf__
#define __VEC_SCOPE__ if (true)
using bfloat16_t = uint16_t;
enum pipe_t { PIPE_S, PIPE_V, PIPE_M, PIPE_MTE1, PIPE_MTE2, PIPE_MTE3, PIPE_FIX };

namespace AscendC {
constexpr uint32_t VECTOR_REG_WIDTH = 256;
constexpr uint32_t ONE_BLK_SIZE = 32;
enum class CMPMODE : uint8_t { LT, GT, EQ, LE, GE, NE };
enum class RoundMode : uint8_t { UNKNOWN, CAST_RINT };
using TEventID = uint16_t;
enum class HardEvent { MTE3_S, V_S };
template <uint8_t Mode, pipe_t Pipe> void CrossCoreSetFlag(uint16_t);
template <uint8_t Mode, pipe_t Pipe> void CrossCoreWaitFlag(uint16_t);
template <HardEvent Event> void SetFlag(TEventID);
template <HardEvent Event> void WaitFlag(TEventID);

namespace Reg {
enum class RegLayout : uint8_t { ZERO };
enum class SatMode : uint8_t { UNKNOWN, NO_SAT };
enum class MaskMergeMode : uint8_t { ZEROING };
enum class StoreDist : uint8_t { DIST_NORM_B16, DIST_PACK_B32 };
enum class LoadDist : uint8_t { DIST_UNPACK_B16 };
enum class PostLiteral : uint8_t { POST_MODE_UPDATE };
enum class MaskPattern { ALL };
struct CastTrait {
    RegLayout layout;
    SatMode saturation;
    MaskMergeMode merge;
    RoundMode round;
};
struct MaskReg {};
struct UnalignRegForStore {};
template <typename T> struct RegTensor {};

template <typename T> void Duplicate(RegTensor<T>&, T);
template <typename T> MaskReg UpdateMask(uint32_t&);
template <typename T, MaskPattern Pattern> MaskReg CreateMask();
template <typename T, StoreDist Dist> void DataCopy(T*, RegTensor<T>&, MaskReg&);
template <typename T, LoadDist Dist> void LoadAlign(RegTensor<T>&, T*);
template <typename T, PostLiteral Mode>
void StoreUnAlign(T*&, RegTensor<T>&, UnalignRegForStore&, uint32_t);
template <typename T> void StoreUnAlignPost(T*&, UnalignRegForStore&, int32_t);
template <typename D, typename S, const CastTrait& Trait>
void Cast(RegTensor<D>&, RegTensor<S>&, MaskReg&) {}
template <typename T> void Muls(RegTensor<T>&, RegTensor<T>&, T, MaskReg&);
template <typename T> void Adds(RegTensor<T>&, RegTensor<T>&, T, MaskReg&);
template <typename T> void Mul(RegTensor<T>&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T> void Div(RegTensor<T>&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T> void Max(RegTensor<T>&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T> void FusedMulDstAdd(RegTensor<T>&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T> void Exp(RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T, CMPMODE Mode>
void Compare(MaskReg&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
template <typename T> void Select(RegTensor<T>&, RegTensor<T>&, RegTensor<T>&, MaskReg&);
} // namespace Reg
} // namespace AscendC
