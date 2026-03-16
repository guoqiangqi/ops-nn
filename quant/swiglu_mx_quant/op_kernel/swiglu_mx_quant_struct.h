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
 * \file swiglu_mx_quant_struct.h
 * \brief TilingData structure and TilingKey constants for SwigluMxQuant operator.
 */

#ifndef SWIGLU_MX_QUANT_STRUCT_H
#define SWIGLU_MX_QUANT_STRUCT_H

// ============================================================
// TilingKey constants (global scope, outside namespace)
// ============================================================
// Encoding scheme (4-digit):
//   Thousands: input dtype (1=fp16, 2=bf16)
//   Hundreds:  output dtype (0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2)
//   Tens:      strategy (0=actdim-1+axis-1, 1=actdim-1+axis-2,
//                        2=actdim-2+axis-1, 3=actdim-2+axis-2)
//   Ones:      path (0=standard, 1=odd-scale, 4=full-load, 5=full-load+odd-scale)

// --- FP16 input, FP4_E2M1 output ---
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX1                 1000
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX1_ODD             1001
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX1_FULL            1004
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX1_FULL_ODD        1005
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX2                 1010
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX2_ODD             1011
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX2_FULL            1014
#define TILING_KEY_FP16_FP4E2M1_ACT1_AX2_FULL_ODD        1015
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX1                 1020
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX1_ODD             1021
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX1_FULL            1024
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX1_FULL_ODD        1025
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX2                 1030
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX2_ODD             1031
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX2_FULL            1034
#define TILING_KEY_FP16_FP4E2M1_ACT2_AX2_FULL_ODD        1035

// --- FP16 input, FP4_E1M2 output ---
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX1                 1100
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX1_ODD             1101
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX1_FULL            1104
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX1_FULL_ODD        1105
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX2                 1110
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX2_ODD             1111
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX2_FULL            1114
#define TILING_KEY_FP16_FP4E1M2_ACT1_AX2_FULL_ODD        1115
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX1                 1120
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX1_ODD             1121
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX1_FULL            1124
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX1_FULL_ODD        1125
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX2                 1130
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX2_ODD             1131
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX2_FULL            1134
#define TILING_KEY_FP16_FP4E1M2_ACT2_AX2_FULL_ODD        1135

// --- FP16 input, FP8_E4M3FN output ---
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX1                 1200
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX1_ODD             1201
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX1_FULL            1204
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX1_FULL_ODD        1205
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX2                 1210
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX2_ODD             1211
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX2_FULL            1214
#define TILING_KEY_FP16_FP8E4M3_ACT1_AX2_FULL_ODD        1215
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX1                 1220
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX1_ODD             1221
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX1_FULL            1224
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX1_FULL_ODD        1225
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX2                 1230
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX2_ODD             1231
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX2_FULL            1234
#define TILING_KEY_FP16_FP8E4M3_ACT2_AX2_FULL_ODD        1235

// --- FP16 input, FP8_E5M2 output ---
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX1                 1300
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX1_ODD             1301
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX1_FULL            1304
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX1_FULL_ODD        1305
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX2                 1310
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX2_ODD             1311
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX2_FULL            1314
#define TILING_KEY_FP16_FP8E5M2_ACT1_AX2_FULL_ODD        1315
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX1                 1320
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX1_ODD             1321
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX1_FULL            1324
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX1_FULL_ODD        1325
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX2                 1330
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX2_ODD             1331
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX2_FULL            1334
#define TILING_KEY_FP16_FP8E5M2_ACT2_AX2_FULL_ODD        1335

// --- BF16 input, FP4_E2M1 output ---
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX1                 2000
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX1_ODD             2001
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX1_FULL            2004
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX1_FULL_ODD        2005
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX2                 2010
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX2_ODD             2011
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX2_FULL            2014
#define TILING_KEY_BF16_FP4E2M1_ACT1_AX2_FULL_ODD        2015
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX1                 2020
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX1_ODD             2021
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX1_FULL            2024
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX1_FULL_ODD        2025
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX2                 2030
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX2_ODD             2031
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX2_FULL            2034
#define TILING_KEY_BF16_FP4E2M1_ACT2_AX2_FULL_ODD        2035

// --- BF16 input, FP4_E1M2 output ---
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX1                 2100
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX1_ODD             2101
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX1_FULL            2104
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX1_FULL_ODD        2105
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX2                 2110
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX2_ODD             2111
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX2_FULL            2114
#define TILING_KEY_BF16_FP4E1M2_ACT1_AX2_FULL_ODD        2115
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX1                 2120
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX1_ODD             2121
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX1_FULL            2124
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX1_FULL_ODD        2125
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX2                 2130
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX2_ODD             2131
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX2_FULL            2134
#define TILING_KEY_BF16_FP4E1M2_ACT2_AX2_FULL_ODD        2135

// --- BF16 input, FP8_E4M3FN output ---
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX1                 2200
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX1_ODD             2201
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX1_FULL            2204
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX1_FULL_ODD        2205
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX2                 2210
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX2_ODD             2211
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX2_FULL            2214
#define TILING_KEY_BF16_FP8E4M3_ACT1_AX2_FULL_ODD        2215
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX1                 2220
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX1_ODD             2221
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX1_FULL            2224
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX1_FULL_ODD        2225
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX2                 2230
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX2_ODD             2231
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX2_FULL            2234
#define TILING_KEY_BF16_FP8E4M3_ACT2_AX2_FULL_ODD        2235

// --- BF16 input, FP8_E5M2 output ---
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX1                 2300
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX1_ODD             2301
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX1_FULL            2304
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX1_FULL_ODD        2305
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX2                 2310
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX2_ODD             2311
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX2_FULL            2314
#define TILING_KEY_BF16_FP8E5M2_ACT1_AX2_FULL_ODD        2315
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX1                 2320
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX1_ODD             2321
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX1_FULL            2324
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX1_FULL_ODD        2325
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX2                 2330
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX2_ODD             2331
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX2_FULL            2334
#define TILING_KEY_BF16_FP8E5M2_ACT2_AX2_FULL_ODD        2335

#endif  // SWIGLU_MX_QUANT_STRUCT_H
