/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_register_bitfields.h
 * \brief Bitfield structs and unions for register parameters
 */

#ifndef CONV_REGISTER_BITFIELDS_H
#define CONV_REGISTER_BITFIELDS_H

#include <cstdint>

// Load3D Config1 register (xt_) bitfield struct
// Bit layout based on conv_util.h offsets:
//  0-5: strideW (6 bits)
//  6-11: strideH (6 bits)
//  12-19: kernelW low 8 bits
//  20-27: kernelH low 8 bits
//  28-35: dilationW (8 bits)
//  36-43: dilationH (8 bits) - Note: overlaps with kernelW_9th/kernelH_9th at bits 36-37
//  36: kernelW 9th bit (when kernelW > 255)
//  37: kernelH 9th bit (when kernelH > 255)
//  38-47: reserved
//  48-63: channelSize (16 bits)
// Note: dilationH and kernel 9th bits overlap at bits 36-37. Hardware uses one or the other.
struct Load3DConfig1Reg {
    uint64_t strideW        : 6;   // bits 0-5
    uint64_t strideH        : 6;   // bits 6-11
    uint64_t kernelW        : 8;   // bits 12-19
    uint64_t kernelH        : 8;   // bits 20-27
    uint64_t dilationW     : 8;   // bits 28-35
    uint64_t dilationH     : 8;   // bits 36-43 (overlaps with kernelW_9th at bit 36)
    uint64_t kernelW_9th    : 1;   // bit 36 (overlaps with dilationH bit 0)
    uint64_t kernelH_9th    : 1;   // bit 37 (overlaps with dilationH bit 1)
    uint64_t reserved1      : 6;   // bits 38-43 (adjusted for overlap)
    uint64_t reserved2      : 4;   // bits 44-47
    uint64_t channelSize    : 16;  // bits 48-63
};

// Union for Load3D Config1 register
union Load3DConfig1Union {
    Load3DConfig1Reg reg;
    uint64_t value;
};

// Load3D Config0 register (xm_) bitfield struct
// Bit layout:
//  0-15: currentKL0 (16 bits)
//  16-31: mStep/mExtension (16 bits)
//  32-47: posK (16 bits)
//  48-63: posM (16 bits)
struct Load3DConfig0Reg {
    uint64_t currentKL0    : 16;  // bits 0-15
    uint64_t mStep          : 16;  // bits 16-31
    uint64_t posK           : 16;  // bits 32-47
    uint64_t posM           : 16;  // bits 48-63
};

// Union for Load3D Config0 register
union Load3DConfig0Union {
    Load3DConfig0Reg reg;
    uint64_t value;
};

#endif // CONV_REGISTER_BITFIELDS_H
