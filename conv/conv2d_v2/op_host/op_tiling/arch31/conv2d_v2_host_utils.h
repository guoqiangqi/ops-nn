/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CONV2D_V2_ARCH31_HOST_UTILS_H
#define CONV2D_V2_ARCH31_HOST_UTILS_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#include "../../../op_kernel/arch31/conv2d_v2_tiling_data.h"

namespace conv2d_v2_host {
constexpr uint64_t kTile = 16U;
constexpr uint64_t kTileBytes = 512U;
constexpr uint64_t kOutputBlockBytes = 4096U;
constexpr uint64_t kBiasTransferElements = 32U;
constexpr uint64_t kL1Bytes = 512U * 1024U;
constexpr uint64_t kUbBytes = 120U * 1024U;
constexpr uint32_t kKSplitNchwProfile = 5U;
constexpr uint32_t kPatchProjectionNchwProfile = 6U;
constexpr uint64_t kPatchProjectionRows = 4U;

enum : uint64_t {
    kAlignedNchwNoBiasKey = 1U,
    kInputTailNchwNoBiasKey = 2U,
    kNhwcNoBiasKey = 3U,
    kNchwBiasKey = 4U,
    kNhwcBiasKey = 5U,
    kGroupedKey = 6U,
    kKSplitNchwKey = 7U,
    kPatchProjectionNchwKey = 8U,
};

struct Geometry {
    uint64_t batch = 0U;
    uint64_t inChannels = 0U;
    uint64_t inputH = 0U;
    uint64_t inputW = 0U;
    uint64_t outChannels = 0U;
    uint64_t kernelH = 0U;
    uint64_t kernelW = 0U;
    uint64_t strideH = 0U;
    uint64_t strideW = 0U;
    uint64_t dilationH = 0U;
    uint64_t dilationW = 0U;
    uint64_t padTop = 0U;
    uint64_t padBottom = 0U;
    uint64_t padLeft = 0U;
    uint64_t padRight = 0U;
    uint64_t groups = 0U;
    int64_t offsetX = 0;
    bool nhwc = false;
    bool hasBias = false;
};

inline bool MulFits(uint64_t lhs, uint64_t rhs, uint64_t limit)
{
    return lhs == 0U || rhs <= limit / lhs;
}

inline uint64_t SamePad(
    uint64_t input, uint64_t kernel, uint64_t stride, uint64_t dilation)
{
    const uint64_t effective = dilation * (kernel - 1U) + 1U;
    const uint64_t tail = input % stride;
    const uint64_t covered = tail == 0U ? stride : tail;
    return effective > covered ? effective - covered : 0U;
}

inline bool ResolvePads(
    uint64_t inputH, uint64_t inputW, uint64_t kernelH, uint64_t kernelW,
    uint64_t strideH, uint64_t strideW,
    uint64_t dilationH, uint64_t dilationW,
    const int64_t explicitPads[4], const char* padMode,
    uint64_t resolved[4])
{
    if (padMode == nullptr || strideH == 0U || strideW == 0U ||
        dilationH == 0U || dilationW == 0U || kernelH == 0U ||
        kernelW == 0U) {
        return false;
    }
    if (std::strcmp(padMode, "SPECIFIC") == 0) {
        for (size_t index = 0U; index < 4U; ++index) {
            if (explicitPads[index] < 0) {
                return false;
            }
            resolved[index] = static_cast<uint64_t>(explicitPads[index]);
        }
        return true;
    }
    if (std::strcmp(padMode, "VALID") == 0) {
        std::fill(resolved, resolved + 4U, 0U);
        return true;
    }
    const bool upper = std::strcmp(padMode, "SAME") == 0 ||
        std::strcmp(padMode, "SAME_UPPER") == 0;
    const bool lower = std::strcmp(padMode, "SAME_LOWER") == 0;
    if (!upper && !lower) {
        return false;
    }
    const uint64_t padH = SamePad(
        inputH, kernelH, strideH, dilationH);
    const uint64_t padW = SamePad(
        inputW, kernelW, strideW, dilationW);
    if (upper) {
        resolved[0] = padH / 2U;
        resolved[1] = padH - resolved[0];
        resolved[2] = padW / 2U;
        resolved[3] = padW - resolved[2];
    } else {
        resolved[1] = padH / 2U;
        resolved[0] = padH - resolved[1];
        resolved[3] = padW / 2U;
        resolved[2] = padW - resolved[3];
    }
    return true;
}

inline bool BuildPlan(
    const Geometry& geometry,
    conv2d_v2_tiling::Conv2DV2TilingDataPod& plan)
{
    if (geometry.batch == 0U || geometry.inChannels == 0U ||
        geometry.inputH == 0U || geometry.inputW == 0U ||
        geometry.outChannels == 0U || geometry.kernelH == 0U ||
        geometry.kernelW == 0U || geometry.strideH == 0U ||
        geometry.strideW == 0U || geometry.dilationH == 0U ||
        geometry.dilationW == 0U || geometry.groups == 0U ||
        geometry.inChannels % geometry.groups != 0U ||
        geometry.outChannels % geometry.groups != 0U) {
        return false;
    }
    const uint64_t u32Max = std::numeric_limits<uint32_t>::max();
    const uint64_t values[] = {
        geometry.batch, geometry.inChannels, geometry.inputH,
        geometry.inputW, geometry.outChannels, geometry.kernelH,
        geometry.kernelW, geometry.strideH, geometry.strideW,
        geometry.dilationH, geometry.dilationW, geometry.padTop,
        geometry.padBottom, geometry.padLeft, geometry.padRight,
        geometry.groups,
    };
    for (uint64_t value : values) {
        if (value > u32Max) {
            return false;
        }
    }
    if (geometry.padTop > 255U || geometry.padBottom > 255U ||
        geometry.padLeft > 255U || geometry.padRight > 255U ||
        geometry.strideH > 255U || geometry.strideW > 255U ||
        geometry.dilationH > 255U || geometry.dilationW > 255U) {
        return false;
    }
    if (!MulFits(geometry.kernelH - 1U, geometry.dilationH, u32Max) ||
        !MulFits(geometry.kernelW - 1U, geometry.dilationW, u32Max)) {
        return false;
    }
    const uint64_t effectiveH =
        (geometry.kernelH - 1U) * geometry.dilationH + 1U;
    const uint64_t effectiveW =
        (geometry.kernelW - 1U) * geometry.dilationW + 1U;
    if (geometry.inputH > u32Max - geometry.padTop ||
        geometry.inputH + geometry.padTop > u32Max - geometry.padBottom ||
        geometry.inputW > u32Max - geometry.padLeft ||
        geometry.inputW + geometry.padLeft > u32Max - geometry.padRight) {
        return false;
    }
    const uint64_t paddedH =
        geometry.inputH + geometry.padTop + geometry.padBottom;
    const uint64_t paddedW =
        geometry.inputW + geometry.padLeft + geometry.padRight;
    if (paddedH < effectiveH || paddedW < effectiveW) {
        return false;
    }
    const uint64_t outputH =
        (paddedH - effectiveH) / geometry.strideH + 1U;
    const uint64_t outputW =
        (paddedW - effectiveW) / geometry.strideW + 1U;
    if (outputH == 0U || outputW == 0U || outputH > u32Max ||
        outputW > u32Max || !MulFits(geometry.inputH, geometry.inputW, u32Max) ||
        !MulFits(outputH, outputW, u32Max) ||
        !MulFits(geometry.kernelH, geometry.kernelW, u32Max)) {
        return false;
    }
    const uint64_t inputSpatial = geometry.inputH * geometry.inputW;
    const uint64_t outputM = outputH * outputW;
    const uint64_t kernelSpatial = geometry.kernelH * geometry.kernelW;
    uint32_t profile = 0U;
    uint64_t kSize = 0U;
    uint64_t l1Usage = 0U;
    uint64_t ubUsage = 0U;
    if (geometry.groups == 1U) {
        if (!MulFits(geometry.inChannels, kernelSpatial, u32Max) ||
            !MulFits(geometry.inChannels, inputSpatial, u32Max)) {
            return false;
        }
        const uint64_t fullKSize = geometry.inChannels * kernelSpatial;
        const bool fullLoadShape = geometry.inChannels % kTile == 0U &&
            geometry.outChannels % kTile == 0U &&
            fullKSize % kTile == 0U &&
            (!geometry.nhwc || kernelSpatial <= kTile);
        const uint64_t fullLoadL1 = fullLoadShape &&
            MulFits(geometry.outChannels, fullKSize, u32Max)
            ? (geometry.inChannels * inputSpatial +
               geometry.outChannels * fullKSize) * sizeof(uint16_t)
            : kL1Bytes + 1U;
        const uint64_t fullLoadUb = fullLoadShape
            ? 5U * kTileBytes + kOutputBlockBytes +
              fullKSize * kTile * sizeof(uint16_t)
            : kUbBytes + 1U;
        const bool patchProjectionShape = !geometry.nhwc &&
            geometry.inChannels <= kTile && geometry.kernelW == kTile &&
            geometry.strideW == kTile && geometry.dilationH == 1U &&
            geometry.dilationW == 1U && geometry.padTop == 0U &&
            geometry.padBottom == 0U && geometry.padLeft == 0U &&
            geometry.padRight == 0U && outputW <= 128U;
        if (fullLoadShape && fullLoadL1 <= kL1Bytes &&
            fullLoadUb <= kUbBytes) {
            profile = geometry.nhwc ? 3U : 1U;
            kSize = fullKSize;
            l1Usage = fullLoadL1;
            ubUsage = fullLoadUb;
        } else if (patchProjectionShape) {
            const uint64_t alignedRowM =
                (outputW + kTile - 1U) / kTile * kTile;
            const uint64_t kTiles = fullKSize / kTile;
            const uint64_t patchRows = std::min<uint64_t>(
                kPatchProjectionRows, 128U / alignedRowM);
            profile = kPatchProjectionNchwProfile;
            kSize = fullKSize;
            l1Usage = patchRows * kTiles * alignedRowM *
                kTile * sizeof(uint16_t) +
                kTiles * kTile * kTile * sizeof(uint16_t) +
                kBiasTransferElements * sizeof(uint16_t) +
                kOutputBlockBytes;
            ubUsage = 3U * kTileBytes + kOutputBlockBytes +
                kBiasTransferElements * sizeof(uint16_t);
        } else {
            // The source-backed fallback mirrors upstream K tiling: stage one
            // 16-channel slice of A/B and accumulate it into the same L0C.
            if (geometry.nhwc || kernelSpatial > kTile) {
                return false;
            }
            profile = kKSplitNchwProfile;
            kSize = kTile * kernelSpatial;
            l1Usage = (kTile * inputSpatial + kTile * kSize +
                kBiasTransferElements) * sizeof(uint16_t) +
                kOutputBlockBytes;
            ubUsage = 6U * kTileBytes + kSize * kTile * sizeof(uint16_t) +
                kBiasTransferElements * sizeof(uint16_t) +
                kOutputBlockBytes - kTileBytes;
        }
        if (inputSpatial / kTile > 65536U ||
            outputM / kTile > 65536U || kSize / kTile > 65536U ||
            outputM > 65535U || kSize > 65535U ||
            geometry.inputH > 65535U || geometry.inputW > 65535U ||
            geometry.inChannels > 65535U) {
            return false;
        }
    } else {
        if (geometry.nhwc) {
            return false;
        }
        const uint64_t groupChannels = geometry.inChannels / geometry.groups;
        const uint64_t groupOutputs = geometry.outChannels / geometry.groups;
        if (groupChannels == 0U || groupOutputs == 0U ||
            kernelSpatial > kTile) {
            return false;
        }
        const bool depthwise = geometry.groups == geometry.inChannels &&
            geometry.groups == geometry.outChannels;
        profile = depthwise ? 4U :
            (groupChannels <= kTile ? 2U : kKSplitNchwProfile);
        kSize = kTile * kernelSpatial;
        l1Usage = (kTile * inputSpatial + kTile * kSize +
            kBiasTransferElements) * sizeof(uint16_t) +
            (profile == kKSplitNchwProfile ? kOutputBlockBytes : 0U);
        ubUsage = 6U * kTileBytes + kSize * kTile * sizeof(uint16_t) +
            kBiasTransferElements * sizeof(uint16_t) +
            (profile == kKSplitNchwProfile ?
                kOutputBlockBytes - kTileBytes : 0U);
        if (inputSpatial / kTile > 65536U ||
            outputM / kTile > 65536U || outputM > 65535U ||
            kSize > 65535U || geometry.inputH > 65535U ||
            geometry.inputW > 65535U ||
            !MulFits(geometry.batch, geometry.inChannels, u32Max) ||
            !MulFits(geometry.batch * geometry.inChannels, inputSpatial, u32Max) ||
            !MulFits(geometry.outChannels, groupChannels, u32Max) ||
            !MulFits(geometry.outChannels * groupChannels, kernelSpatial, u32Max) ||
            !MulFits(geometry.batch, geometry.outChannels, u32Max) ||
            !MulFits(geometry.batch * geometry.outChannels, outputM, u32Max)) {
            return false;
        }
    }
    if (l1Usage > kL1Bytes || ubUsage > kUbBytes ||
        !MulFits(geometry.batch, geometry.inChannels, u32Max) ||
        !MulFits(geometry.batch * geometry.inChannels, inputSpatial, u32Max) ||
        !MulFits(geometry.batch, geometry.outChannels, u32Max) ||
        !MulFits(geometry.batch * geometry.outChannels, outputM, u32Max)) {
        return false;
    }

    plan = {};
    plan.version = 2U;
    plan.profile = profile;
    plan.batch = static_cast<uint32_t>(geometry.batch);
    plan.inChannels = static_cast<uint32_t>(geometry.inChannels);
    plan.inputH = static_cast<uint32_t>(geometry.inputH);
    plan.inputW = static_cast<uint32_t>(geometry.inputW);
    plan.outChannels = static_cast<uint32_t>(geometry.outChannels);
    plan.outputH = static_cast<uint32_t>(outputH);
    plan.outputW = static_cast<uint32_t>(outputW);
    plan.kernelH = static_cast<uint32_t>(geometry.kernelH);
    plan.kernelW = static_cast<uint32_t>(geometry.kernelW);
    plan.strideH = static_cast<uint32_t>(geometry.strideH);
    plan.strideW = static_cast<uint32_t>(geometry.strideW);
    plan.dilationH = static_cast<uint32_t>(geometry.dilationH);
    plan.dilationW = static_cast<uint32_t>(geometry.dilationW);
    plan.padTop = static_cast<uint32_t>(geometry.padTop);
    plan.padBottom = static_cast<uint32_t>(geometry.padBottom);
    plan.padLeft = static_cast<uint32_t>(geometry.padLeft);
    plan.padRight = static_cast<uint32_t>(geometry.padRight);
    plan.groups = static_cast<uint32_t>(geometry.groups);
    plan.hasBias = geometry.hasBias ? 1U : 0U;
    // Conv2DV2 is non-quantized.  Upstream accepts offset_x but does not
    // consume it on this path; keep the device-side padding contract at zero.
    plan.offsetX = 0;
    return true;
}

inline uint64_t SelectTilingKey(
    const Geometry& geometry,
    const conv2d_v2_tiling::Conv2DV2TilingDataPod& plan)
{
    if (plan.profile == kPatchProjectionNchwProfile) {
        return kPatchProjectionNchwKey;
    }
    if (plan.profile == kKSplitNchwProfile) {
        return kKSplitNchwKey;
    }
    if (geometry.groups > 1U) {
        return kGroupedKey;
    }
    if (geometry.hasBias) {
        return geometry.nhwc ? kNhwcBiasKey : kNchwBiasKey;
    }
    if (geometry.nhwc) {
        return kNhwcNoBiasKey;
    }
    const uint64_t inputSpatial = geometry.inputH * geometry.inputW;
    return inputSpatial % kTile == 0U ?
        kAlignedNchwNoBiasKey : kInputTailNchwNoBiasKey;
}
}  // namespace conv2d_v2_host

#endif
