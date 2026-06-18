/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file fast_hadamard_quant.cpp
 * \brief FHT + grouped static int4 quant, exposed as torch.ops.ascend_ops_nn.fast_hadamard_quant.
 *
 * Ecosystem "最简算子" delivery: one TU with the pto-ISA device kernel (verbatim from the
 * standard-aclnn op_kernel, int4 packing via int4_cvt.hpp), the host launch, and the torch
 * registration. The kernel is launched with <<<>>> on torch_npu's current stream.
*/

#include <cmath>
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "torch_npu/csrc/framework/OpCommand.h"

// pto's kernel-launch codegen references its types at global scope, so the framework
// and pto headers must be included globally (NOT nested in the op namespace).
#include "kernel_operator.h"

// See fast_hadamard.cpp: pto's AICORE attribute + NPU backend are gated on MEMORY_BASE.
#ifndef MEMORY_BASE
#define MEMORY_BASE
#endif
#include <pto/pto-inst.hpp>

namespace ascend_ops {
namespace FastHadamardQuant {
using namespace pto;
// int4_cvt stays nested so its `namespace fast_hadamard_int4` is per-op isolated.
#include "int4_cvt.hpp"

#define DIV_ROUNDUP(x, y) (((x) + (y) - 1) / (y))

// Keep some slack below PTO's TMP_UB_OFFSET (184KB) while increasing the
// batched x tile a bit to improve samples_per_load for smaller block widths.
constexpr uint32_t X_BUFFER_BYTES = 32 * 1024;
constexpr uint32_t UB_HALF_BYTES = X_BUFFER_BYTES / 2;
constexpr uint32_t ELEMENTS_PER_TILE = X_BUFFER_BYTES / sizeof(half);
constexpr uint32_t Y_BUFFER_BYTES = ELEMENTS_PER_TILE / 2;
constexpr uint32_t UB_USABLE_BYTES = 184 * 1024;
constexpr unsigned X_PING = 0x00000;
constexpr unsigned Y_PING = X_PING + X_BUFFER_BYTES + 0x100;
constexpr unsigned X_PONG = Y_PING + Y_BUFFER_BYTES + 0x100;
constexpr unsigned Y_PONG = X_PONG + X_BUFFER_BYTES + 0x100;
constexpr unsigned EVEN_BASE = Y_PONG + Y_BUFFER_BYTES + 0x100;
constexpr unsigned ODD_BASE = EVEN_BASE + UB_HALF_BYTES + 0x100;
static_assert(ODD_BASE + UB_HALF_BYTES <= UB_USABLE_BYTES,
              "Fused Hadamard+quantize UB layout exceeds usable UB.");

#define FAST_HADAMARD_BATCHED_CASES(X) \
  X(64, 6)                             \
  X(128, 7)                            \
  X(256, 8)                            \
  X(512, 9)                            \
  X(1024, 10)                          \
  X(2048, 11)                          \
  X(4096, 12)                          \
  X(8192, 13)                          \
  X(16384, 14)

namespace {

struct TileWork {
  uint32_t gm_offset, sample_count, elements;
};

template <typename InputT, uint32_t kN, uint32_t kLog2N>
AICORE void runBatchedHadamardInPlace(unsigned x_base, uint32_t sample_count) {
  constexpr uint32_t kNHalf = kN >> 1;
  constexpr uint32_t kSamplesPerLoad = ELEMENTS_PER_TILE / kN;

  using FullTile = Tile<TileType::Vec, InputT, kSamplesPerLoad, kN,
                        BLayout::RowMajor, DYNAMIC, kN>;
  using HalfTile = Tile<TileType::Vec, InputT, kSamplesPerLoad, kNHalf,
                        BLayout::RowMajor, DYNAMIC, kNHalf>;
  using RowHalfTile =
      Tile<TileType::Vec, InputT, 1, kNHalf, BLayout::RowMajor, 1, kNHalf>;

  FullTile xBulkTile(sample_count);
  HalfTile evenTile(sample_count);
  HalfTile oddTile(sample_count);
  TASSIGN(xBulkTile, x_base);
  TASSIGN(evenTile, EVEN_BASE);
  TASSIGN(oddTile, ODD_BASE);

  for (uint32_t iter_m = 0; iter_m < kLog2N; ++iter_m) {
    TGATHER<HalfTile, FullTile, MaskPattern::P0101>(evenTile, xBulkTile);
    TGATHER<HalfTile, FullTile, MaskPattern::P1010>(oddTile, xBulkTile);

    pipe_barrier(PIPE_V);

    for (uint32_t s = 0; s < sample_count; ++s) {
      const unsigned row_base = x_base + s * kN * sizeof(InputT);
      const unsigned even_row_base = EVEN_BASE + s * kNHalf * sizeof(InputT);
      const unsigned odd_row_base = ODD_BASE + s * kNHalf * sizeof(InputT);

      RowHalfTile evenRow;
      RowHalfTile oddRow;
      RowHalfTile xFirstHalf;
      RowHalfTile xSecondHalf;
      TASSIGN(evenRow, even_row_base);
      TASSIGN(oddRow, odd_row_base);
      TASSIGN(xFirstHalf, row_base);
      TASSIGN(xSecondHalf, row_base + kNHalf * sizeof(InputT));

      TADD(xFirstHalf, evenRow, oddRow);
      TSUB(xSecondHalf, evenRow, oddRow);
    }

    pipe_barrier(PIPE_V);
  }
}

template <typename InputT>
AICORE void issueTLoad(__gm__ InputT *x, const TileWork &tile, unsigned x_base,
                       event_t ev) {
  using InShapeDim5 = pto::Shape<1, 1, 1, 1, ELEMENTS_PER_TILE>;
  using StridDim5 = pto::Stride<1, 1, 1, 1, 1>;
  using InGlobal = pto::GlobalTensor<InputT, InShapeDim5, StridDim5>;
  using FullTile = Tile<TileType::Vec, InputT, 1, ELEMENTS_PER_TILE,
                        BLayout::RowMajor, -1, -1>;

  FullTile xBulkTile(1, tile.elements);
  TASSIGN(xBulkTile, x_base);

  InGlobal xGlobal(x + tile.gm_offset);
  TASSIGN(xGlobal, (x + tile.gm_offset));

  wait_flag(PIPE_V, PIPE_MTE2, ev);
  TLOAD(xBulkTile, xGlobal);
  set_flag(PIPE_MTE2, PIPE_V, ev);
}

AICORE bool nextTile(uint32_t &sample_done, uint32_t gm_offset_base,
                     uint32_t samples_to_process, uint32_t samples_per_load,
                     uint32_t n, TileWork &tile) {
  if (sample_done >= samples_to_process) {
    return false;
  }

  tile.sample_count = min(samples_per_load, samples_to_process - sample_done);
  tile.elements = tile.sample_count * n;
  tile.gm_offset = gm_offset_base + sample_done * n;
  sample_done += tile.sample_count;
  return true;
}

template <typename InputT>
AICORE bool tryRunBatchedHadamard(unsigned x_base, uint32_t sample_count,
                                  uint32_t n, uint32_t log2_n) {
  switch (n) {
#define FAST_HADAMARD_BATCHED_DISPATCH_CASE(N, LOG2)                    \
  case N:                                                               \
    if (log2_n == LOG2) {                                               \
      runBatchedHadamardInPlace<InputT, N, LOG2>(x_base, sample_count); \
      return true;                                                      \
    }                                                                   \
    break;
    FAST_HADAMARD_BATCHED_CASES(FAST_HADAMARD_BATCHED_DISPATCH_CASE)
#undef FAST_HADAMARD_BATCHED_DISPATCH_CASE
    default:
      break;
  }
  return false;
}

template <typename InputT, typename OutputT>
AICORE void runTFastHadamardQuant(__gm__ InputT *x, __gm__ OutputT *y,
                                  __gm__ InputT *group_scales,
                                  __gm__ InputT *group_offsets,
                                  uint32_t scale_group_stride,
                                  uint32_t offset_group_stride, uint32_t batch,
                                  uint32_t n, uint32_t log2_n,
                                  uint32_t num_cores, uint32_t vid, float scale,
                                  uint32_t group_size, float q_offset) {
  set_mask_norm();
  set_vector_mask(-1, -1);

  if (n == 0 || (n & 1U) != 0 || n > ELEMENTS_PER_TILE) {
    return;
  }

  const uint32_t samples_per_core = DIV_ROUNDUP(batch, num_cores);
  const uint32_t sample_offset = samples_per_core * vid;
  if (sample_offset >= batch) {
    return;
  }

  uint32_t samples_to_process = samples_per_core;
  if (sample_offset + samples_to_process > batch) {
    samples_to_process = batch - sample_offset;
  }
  if (samples_to_process == 0) {
    return;
  }

  using InShapeDim5 = pto::Shape<1, 1, 1, 1, ELEMENTS_PER_TILE>;
  using OutShapeDim5 = pto::Shape<1, 1, 1, 1, ELEMENTS_PER_TILE / 2>;
  using StridDim5 = pto::Stride<1, 1, 1, 1, 1>;
  using OutGlobal = pto::GlobalTensor<OutputT, OutShapeDim5, StridDim5>;

  using FullTile = Tile<TileType::Vec, InputT, 1, ELEMENTS_PER_TILE,
                        BLayout::RowMajor, -1, -1>;
  using HalfTile = Tile<TileType::Vec, InputT, 1, ELEMENTS_PER_TILE / 2,
                        BLayout::RowMajor, -1, -1>;
  using QuantTile = Tile<TileType::Vec, OutputT, 1, ELEMENTS_PER_TILE / 2,
                         BLayout::RowMajor, -1, -1>;

  const uint32_t samples_per_load =
      (n < ELEMENTS_PER_TILE) ? (ELEMENTS_PER_TILE / n) : 1;
  const uint32_t n_half = n >> 1;
  const uint32_t packed_n = n >> 1;

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

  HalfTile evenTile(1, n_half);
  HalfTile oddTile(1, n_half);
  TASSIGN(evenTile, EVEN_BASE);
  TASSIGN(oddTile, ODD_BASE);

  uint32_t sample_done = 0;
  TileWork current_tile;
  const uint32_t gm_offset_base = sample_offset * n;
  if (!nextTile(sample_done, gm_offset_base, samples_to_process,
                samples_per_load, n, current_tile)) {
    return;
  }

  bool ping = true;
  issueTLoad(x, current_tile, X_PING, EVENT_ID0);

  while (true) {
    const event_t current_ev = ping ? (event_t)EVENT_ID0 : (event_t)EVENT_ID1;
    const unsigned current_x_base = ping ? X_PING : X_PONG;
    const unsigned current_y_base = ping ? Y_PING : Y_PONG;

    wait_flag(PIPE_MTE2, PIPE_V, current_ev);

    TileWork next_tile;
    const bool has_next =
        nextTile(sample_done, gm_offset_base, samples_to_process,
                 samples_per_load, n, next_tile);
    if (has_next) {
      const event_t next_ev = ping ? (event_t)EVENT_ID1 : (event_t)EVENT_ID0;
      const unsigned next_x_base = ping ? X_PONG : X_PING;
      issueTLoad(x, next_tile, next_x_base, next_ev);
    }

    FullTile xBulkTile(1, current_tile.elements);
    QuantTile yBulkTile(1, current_tile.elements >> 1);
    TASSIGN(xBulkTile, current_x_base);
    TASSIGN(yBulkTile, current_y_base);

    OutGlobal yGlobal(y + (current_tile.gm_offset >> 1));
    TASSIGN(yGlobal, (y + (current_tile.gm_offset >> 1)));

    if (!tryRunBatchedHadamard<InputT>(current_x_base,
                                       current_tile.sample_count, n, log2_n)) {
      for (uint32_t s = 0; s < current_tile.sample_count; ++s) {
        const unsigned row_base = current_x_base + s * n * sizeof(InputT);

        FullTile xRowTile(1, n);
        HalfTile xFirstHalf(1, n_half);
        HalfTile xSecondHalf(1, n_half);
        TASSIGN(xRowTile, row_base);
        TASSIGN(xFirstHalf, row_base);
        TASSIGN(xSecondHalf, row_base + n_half * sizeof(InputT));

        for (uint32_t iter_m = 0; iter_m < log2_n; ++iter_m) {
          TGATHER<HalfTile, FullTile, MaskPattern::P0101>(evenTile, xRowTile);
          TGATHER<HalfTile, FullTile, MaskPattern::P1010>(oddTile, xRowTile);

          pipe_barrier(PIPE_V);

          TADD(xFirstHalf, evenTile, oddTile);
          TSUB(xSecondHalf, evenTile, oddTile);

          pipe_barrier(PIPE_V);
        }
      }
    }
    const bool has_group_scales = group_scales != nullptr;
    const bool has_group_offsets = group_offsets != nullptr;
    if (!has_group_scales && !has_group_offsets) {
      // Uniform scale/offset is equivalent for any group_size, so keep the
      // whole-tile path and overlap the scale/add with the previous store on
      // the opposite ping-pong buffer before we touch yBulkTile again.
      TMULS(xBulkTile, xBulkTile, (InputT)scale);
      pipe_barrier(PIPE_V);
      if (q_offset != 0.0f) {
        TADDS(xBulkTile, xBulkTile, (InputT)q_offset);
        pipe_barrier(PIPE_V);
      }
      wait_flag(PIPE_MTE3, PIPE_V, current_ev);
      fast_hadamard_int4::TCVT_FP16_TO_INT4_PACKED(yBulkTile, xBulkTile,
                                                   RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
    } else {
      wait_flag(PIPE_MTE3, PIPE_V, current_ev);
      const uint32_t groups_per_row = n / group_size;
      const uint32_t row_index_base = current_tile.gm_offset / n;
      const uint32_t packed_group_size = group_size >> 1;
      for (uint32_t s = 0; s < current_tile.sample_count; ++s) {
        const uint32_t row_index = row_index_base + s;
        const unsigned row_x_base = current_x_base + s * n * sizeof(InputT);
        const unsigned row_y_base =
            current_y_base + s * packed_n * sizeof(OutputT);

        for (uint32_t g = 0; g < groups_per_row; ++g) {
          const unsigned group_x_base =
              row_x_base + g * group_size * sizeof(InputT);
          const unsigned group_y_base =
              row_y_base + g * packed_group_size * sizeof(OutputT);

          FullTile xGroupTile(1, group_size);
          QuantTile yGroupTile(1, packed_group_size);
          TASSIGN(xGroupTile, group_x_base);
          TASSIGN(yGroupTile, group_y_base);

          InputT group_scale = (InputT)scale;
          if (has_group_scales) {
            const uint32_t scale_index =
                (scale_group_stride == 0) ? g
                                          : row_index * scale_group_stride + g;
            group_scale = group_scales[scale_index];
          }

          TMULS(xGroupTile, xGroupTile, group_scale);
          pipe_barrier(PIPE_V);
          if (has_group_offsets || q_offset != 0.0f) {
            InputT group_offset = (InputT)q_offset;
            if (has_group_offsets) {
              const uint32_t offset_index =
                  (offset_group_stride == 0)
                      ? g
                      : row_index * offset_group_stride + g;
              group_offset = group_offsets[offset_index];
            }
            TADDS(xGroupTile, xGroupTile, group_offset);
            pipe_barrier(PIPE_V);
          }
          fast_hadamard_int4::TCVT_FP16_TO_INT4_PACKED(yGroupTile, xGroupTile,
                                                       RoundMode::CAST_NONE);
          pipe_barrier(PIPE_V);
        }
      }
    }

    set_flag(PIPE_V, PIPE_MTE3, current_ev);
    wait_flag(PIPE_V, PIPE_MTE3, current_ev);
    TSTORE(yGlobal, yBulkTile);
    set_flag(PIPE_MTE3, PIPE_V, current_ev);
    set_flag(PIPE_V, PIPE_MTE2, current_ev);

    if (!has_next) {
      break;
    }

    current_tile = next_tile;
    ping = !ping;
  }

  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

}  // namespace

// ---- Kernel launch entry (scalar args; num_cores/vid computed device-side) ----
__global__ __aicore__ void FastHadamardQuantKernel(
    __gm__ uint8_t *x, __gm__ uint8_t *group_scales, __gm__ uint8_t *group_offsets,
    __gm__ uint8_t *y, uint32_t scaleGroupStride, uint32_t offsetGroupStride, uint32_t batch,
    uint32_t n, uint32_t logN, float scale, uint32_t groupSize, float qOffset) {
#if defined(__DAV_VEC__)
  const uint32_t num_cores = get_block_num() * get_subblockdim();
  const uint32_t vid = get_block_idx() * get_subblockdim() + get_subblockid();
  runTFastHadamardQuant<half, int8_t>(
      (__gm__ half *)x, (__gm__ int8_t *)y, (__gm__ half *)group_scales,
      (__gm__ half *)group_offsets, scaleGroupStride, offsetGroupStride, batch, n, logN,
      num_cores, vid, scale, groupSize, qOffset);
#endif
}

void FastHadamardQuantKernelLaunch(uint32_t blockDim, void *stream, uint8_t *x,
                                   uint8_t *group_scales, uint8_t *group_offsets, uint8_t *y,
                                   uint32_t scaleGroupStride, uint32_t offsetGroupStride,
                                   uint32_t batch, uint32_t n, uint32_t logN, float scale,
                                   uint32_t groupSize, float qOffset) {
  FastHadamardQuantKernel<<<blockDim, nullptr, stream>>>(
      x, group_scales, group_offsets, y, scaleGroupStride, offsetGroupStride, batch, n, logN,
      scale, groupSize, qOffset);
}

constexpr int64_t MAX_HADAMARD_N = 16384;
constexpr uint32_t AIV_NUM = 40;  // vector cores on Atlas A2 (Ascend910B)

// Per-row stride into a grouped scale/offset tensor: groupsPerRow for a 2D [batch, groups]
// tensor, 0 (shared) for a 1D [groups] / broadcast tensor or when absent.
static uint32_t GroupStride(const c10::optional<at::Tensor> &t, uint32_t batch,
                            uint32_t groupsPerRow) {
  if (!t.has_value() || !t->defined()) {
    return 0;
  }
  const at::Tensor &s = t.value();
  if (s.dim() >= 2 && static_cast<uint32_t>(s.size(0)) == batch) {
    return groupsPerRow;
  }
  return 0;
}

int64_t FastHadamardQuantNpu(torch::Tensor &x, const c10::optional<torch::Tensor> &group_scales,
                             const c10::optional<torch::Tensor> &group_offsets, double scale,
                             int64_t group_size, double q_offset, torch::Tensor &y) {
  TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on the NPU device");
  TORCH_CHECK(torch_npu::utils::is_npu(y), "out must be on the NPU device");
  TORCH_CHECK(x.scalar_type() == at::kHalf, "x dtype must be float16");
  TORCH_CHECK(y.scalar_type() == at::kChar, "out dtype must be int8 (packed int4)");
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and out must be contiguous");
  TORCH_CHECK(x.dim() >= 1, "x rank must be >= 1");

  const int64_t n = x.size(x.dim() - 1);
  const int64_t totalElems = x.numel();
  TORCH_CHECK(n > 1 && n <= MAX_HADAMARD_N && (n & (n - 1)) == 0, "last dim n=", n,
              " must be a power of two in (2, ", MAX_HADAMARD_N, "]");
  TORCH_CHECK(totalElems % n == 0, "total elements not divisible by n");

  uint32_t logN = 0;
  for (int64_t v = n; v > 1; v >>= 1) {
    ++logN;
  }
  const uint32_t batch = static_cast<uint32_t>(totalElems / n);

  // Resolve group size: explicit attr wins; else infer from group_scales last dim; else whole row.
  uint32_t groupSize = static_cast<uint32_t>(n);
  if (group_size > 0) {
    groupSize = static_cast<uint32_t>(group_size);
  } else if (group_scales.has_value() && group_scales->defined()) {
    const int64_t gpr = group_scales->size(group_scales->dim() - 1);
    TORCH_CHECK(gpr > 0 && n % gpr == 0, "group_scales last dim must divide n");
    groupSize = static_cast<uint32_t>(n / gpr);
  }
  TORCH_CHECK(groupSize > 0 && (groupSize & 1) == 0 && n % groupSize == 0, "group_size=", groupSize,
              " must be an even divisor of n");
  const uint32_t groupsPerRow = static_cast<uint32_t>(n) / groupSize;

  uint32_t blockDim = (batch < AIV_NUM) ? batch : AIV_NUM;
  if (blockDim == 0) {
    blockDim = 1;
  }
  const uint32_t scaleGroupStride = GroupStride(group_scales, batch, groupsPerRow);
  const uint32_t offsetGroupStride = GroupStride(group_offsets, batch, groupsPerRow);
  uint8_t *gsPtr = (group_scales.has_value() && group_scales->defined())
                       ? (uint8_t *)group_scales->data_ptr()
                       : nullptr;
  uint8_t *goPtr = (group_offsets.has_value() && group_offsets->defined())
                       ? (uint8_t *)group_offsets->data_ptr()
                       : nullptr;
  const float scaleF = static_cast<float>(scale);
  const float qOffsetF = static_cast<float>(q_offset);

  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("fast_hadamard_quant", [=]() -> int {
    FastHadamardQuantKernelLaunch(blockDim, stream, (uint8_t *)x.data_ptr(), gsPtr, goPtr,
                                  (uint8_t *)y.data_ptr(), scaleGroupStride, offsetGroupStride,
                                  batch, static_cast<uint32_t>(n), logN, scaleF, groupSize,
                                  qOffsetF);
    return 0;
  });
  return 0;
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m) {
  m.def("fast_hadamard_quant(Tensor x, Tensor? group_scales, Tensor? group_offsets, float scale, "
        "int group_size, float q_offset, Tensor out) -> int");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m) {
  m.impl("fast_hadamard_quant", FastHadamardQuantNpu);
}

}  // namespace FastHadamardQuant
}  // namespace ascend_ops
