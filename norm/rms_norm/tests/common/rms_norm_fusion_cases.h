/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RMS_NORM_FUSION_CASES_H_
#define RMS_NORM_FUSION_CASES_H_
#include "rms_norm_fusion_graph_builder.h"

namespace rms_norm_test {
inline void ApplyKnownPrecisionRestrictions(std::vector<Case>& cases)
{
    for (auto& c : cases) {
        // Scope exclusions remain negative tests, not fusion coverage.
        if (c.epsilon != 0 || c.gammaMode != 1 || c.downcastScale || !c.keep || c.restore != 0) {
            c.valid = false;
            c.coverage = "out_of_scope/rejected/" + c.coverage;
        }
        const bool lowType = c.dtype == ge::DT_FLOAT16 || c.dtype == ge::DT_BF16;
        const bool zeroFromFp16 = c.eps == 0.0F && c.dtype == ge::DT_FLOAT16 && c.casts != 0;
        if ((c.casts == 0 && lowType) || (c.eps < std::numeric_limits<float>::min() && !zeroFromFp16)) {
            c.valid = false;
            c.coverage = "unsupported_precision/rejected/" + c.coverage;
        }
    }
}

// JD leaves axes and keep_dims unrestricted, but this pass only accepts true.
// Keep legal false-broadcast graphs as rejection regressions: they must remain
// unchanged even when real SDK inference succeeds or dimensions are dynamic.
inline std::vector<Case> JdAxisCases()
{
    std::vector<Case> cases;
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int root : {2, 4})
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0)
                    continue;
                auto add = [&](const std::string& suffix, auto change, bool valid = true) {
                    Case c;
                    c.name = "jd_axes_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" +
                             std::to_string(swaps) + "_" + suffix;
                    c.dtype = dtype;
                    c.casts = 1;
                    c.square = 2;
                    c.root = root;
                    c.swaps = swaps;
                    c.realDiv = true;
                    c.inferSource = true;
                    c.valid = valid;
                    c.coverage = "JD/axes/keepdims/control/" + suffix;
                    change(c);
                    cases.push_back(std::move(c));
                };
                add("duplicate", [](Case& c) { c.axes = {-1, -1}; });
                add("duplicate_alias", [](Case& c) { c.axes = {1, -1}; });
                add("duplicate_long", [](Case& c) { c.axes = Dims(70, -1); });
                for (bool keep : {true, false})
                    add(keep ? "empty_all_keep" : "empty_all_no_keep", [=](Case& c) {
                        c.axes = {};
                        c.noopWithEmptyAxes = false;
                        c.keep = keep;
                    });
                add("singleton_end", [](Case& c) {
                    c.dims = {2, 4, 1};
                    c.gamma = {1};
                    c.axes = {1};
                });
                add("singleton_gap", [](Case& c) {
                    c.dims = {2, 1, 4};
                    c.gamma = {4};
                    c.axes = {0, 2};
                });
                for (int kind = 0; kind < 3; ++kind)
                    add("false_" + std::to_string(kind), [=](Case& c) {
                        c.dims = kind == 2 ? Dims{-1, 4, 4} : Dims{4, 4, 4};
                        c.runtimeDims = {4, 4, 4};
                        c.gamma = {4};
                        c.axes = kind == 1 ? Dims{-2, -1} : Dims{-1};
                        c.keep = false;
                    });
                for (int kind = 0; kind < 3; ++kind)
                    add("expanded_" + std::to_string(kind), [=](Case& c) {
                        c.dims = kind == 0 ? Dims{2, 1} : kind == 1 ? Dims{2, 2, 1} : Dims{2, 1, 1};
                        c.outputDims = kind == 0 ? Dims{2, 2} : kind == 1 ? Dims{2, 2, 2} : Dims{2, 1, 2};
                        c.gamma = {2};
                        c.axes = kind == 2 ? Dims{-2, -1} : Dims{-1};
                        c.keep = false;
                    });
                add(
                    "false_residual",
                    [](Case& c) {
                        c.dims = {4, 4};
                        c.gamma = {4};
                        c.keep = false;
                        c.residual = true;
                    },
                    false);
                add("duplicate_internal_control", [](Case& c) { c.control = true; });
                for (int direction = 1; direction <= 5; ++direction)
                    add(
                        "root_control" + std::to_string(direction), [=](Case& c) { c.rootControl = direction; },
                        direction <= 3);
                for (bool rootControl : {false, true})
                    add(rootControl ? "dynamic_root_control" : "dynamic_internal_control", [=](Case& c) {
                        c.dims = {2, -1};
                        c.gamma = {-1};
                        c.runtimeDims = {2, 64};
                        c.runtimeGamma = {64};
                        c.rootControl = rootControl ? 3 : 0;
                        c.control = !rootControl;
                    });
                add("root_stream", [](Case& c) { c.rootStream = true; });
                add("empty_noop", [](Case& c) { c.axes = {}; }, false);
                add(
                    "nonsingleton_gap",
                    [](Case& c) {
                        c.dims = {2, 3, 4};
                        c.gamma = {4};
                        c.axes = {0, 2};
                    },
                    false);
                add("false_two_unknown", [](Case& c) {
                    c.dims = {-1, -1, 4, 4};
                    c.runtimeDims = {4, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_three_unknown", [](Case& c) {
                    c.dims = {-1, -1, -1, 4};
                    c.runtimeDims = {4, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_dynamic_singleton", [](Case& c) {
                    c.dims = {-1, -1, 4, 4};
                    c.runtimeDims = {1, 4, 4, 4};
                    c.gamma = {4};
                    c.keep = false;
                });
                add("false_dynamic_multi_axis", [](Case& c) {
                    c.dims = {-1, -1, 4, 4, 4};
                    c.runtimeDims = {4, 4, 4, 4, 4};
                    c.gamma = {4};
                    c.axes = {-2, -1};
                    c.keep = false;
                });
            }
    for (int mean : {1, 2})
        for (bool empty : {false, true}) {
            Case c;
            c.name = "jd_axes_sum" + std::to_string(mean) + (empty ? "_empty" : "_duplicate");
            c.dims = {2, 4};
            c.gamma = {4};
            c.axes = empty ? Dims{} : Dims{-1, -1};
            c.noopWithEmptyAxes = false;
            c.divisor = empty ? 8 : 4;
            c.mean = mean;
            c.inferSource = true;
            cases.push_back(c);
        }
    return cases;
}

inline std::vector<Case> ExtendedCases()
{
    std::vector<Case> cases;
    // Exhaustive in-scope core: 3 Q x 3 A x E1 x 6 R x 16 operand orders.
    for (int q = 0; q < 3; ++q)
        for (int a = 0; a < 3; ++a)
            for (int r = 0; r < 6; ++r)
                for (int swap = 0; swap < 16; ++swap) {
                    Case c;
                    c.name = "grid_q" + std::to_string(q) + "a" + std::to_string(a) + "e0r" + std::to_string(r) + "s" +
                             std::to_string(swap);
                    c.square = q;
                    c.mean = a;
                    c.root = r;
                    c.swaps = swap;
                    c.coverage = "Q/A/E1/R/G1/K0/T0/orders";
                    c.device = swap == (q * 6 + a * 2 + r) % 16;
                    cases.push_back(c);
                }
    auto add = [&](std::string name, auto change, bool valid = true, bool device = true) {
        Case c;
        c.name = std::move(name);
        c.valid = valid;
        c.device = device;
        c.coverage = c.name;
        change(c);
        cases.push_back(std::move(c));
    };
    // JD checks the normalized Cast's FP32 input, not equality of X, its
    // destination and gamma. Cover the three dtype boundaries independently.
    for (auto xType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (auto castType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            for (auto gammaType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                for (int root : {2, 4})
                    for (int swaps : {0, 4, 8, 12}) {
                        if (root == 4 && (swaps & 4) != 0)
                            continue;
                        add("jd_x" + std::to_string(xType) + "c" + std::to_string(castType) + "g" +
                                std::to_string(gammaType) + "r" + std::to_string(root + 1) + "s" +
                                std::to_string(swaps),
                            [=](Case& c) {
                                c.dtype = xType;
                                c.gammaDtype = gammaType;
                                c.normalizedCastType = castType;
                                c.casts = 1;
                                c.square = 2;
                                c.root = root;
                                c.swaps = swaps;
                                c.realDiv = true;
                                c.inferSource = true;
                            });
                        // Dynamic A1 must preserve all three independent dtype
                        // boundaries and operand orders, including dynamic gamma.
                        Case residual = cases.back();
                        Case dynamic = cases.back();
                        dynamic.name += "_dynamic_tail";
                        dynamic.coverage = dynamic.name;
                        dynamic.dims = {2, -1};
                        dynamic.gamma = {-1};
                        dynamic.runtimeDims = {2, 64};
                        dynamic.runtimeGamma = {64};
                        cases.push_back(std::move(dynamic));
                        // Exercise the same 162 JD dtype/port combinations with
                        // an external full-shape residual. This checks matching,
                        // not a promise that every runtime value meets precision.
                        residual.name += "_residual";
                        residual.coverage = residual.name;
                        residual.residual = true;
                        cases.push_back(std::move(residual));
                    }
    // Zero epsilon depends on the original X dtype, not the normalized Cast or
    // gamma dtype. Exercise both signs and retain FP32/BF16 as negative cases.
    for (auto xType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (auto castType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            for (auto gammaType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                for (int root : {2, 4})
                    for (int swaps : {0, 4, 8, 12}) {
                        if (root == 4 && (swaps & 4) != 0)
                            continue;
                        for (int negative = 0; negative < 2; ++negative)
                            add("zero_jd_x" + std::to_string(xType) + "c" + std::to_string(castType) + "g" +
                                    std::to_string(gammaType) + "r" + std::to_string(root + 1) + "s" +
                                    std::to_string(swaps) + "n" + std::to_string(negative),
                                [=](Case& c) {
                                    c.dtype = xType;
                                    c.gammaDtype = gammaType;
                                    c.normalizedCastType = castType;
                                    c.casts = 1;
                                    c.square = 2;
                                    c.root = root;
                                    c.swaps = swaps;
                                    c.eps = negative ? -0.0F : 0.0F;
                                    c.realDiv = true;
                                    c.inferSource = true;
                                });
                    }
    for (int q = 0; q < 3; ++q)
        for (int a = 0; a < 3; ++a)
            for (int r = 0; r < 6; ++r)
                add("zero_fp16_q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r),
                    [=](Case& c) {
                        c.dtype = ge::DT_FLOAT16;
                        c.casts = 1;
                        c.eps = 0.0F;
                        c.square = q;
                        c.mean = a;
                        c.root = r;
                    });
    for (int q = 0; q < 3; ++q)
        for (int a = 0; a < 3; ++a)
            for (int r = 0; r < 6; ++r)
                add("realdiv_q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r), [&](Case& c) {
                    c.square = q;
                    c.mean = a;
                    c.root = r;
                    c.epsilon = (q + a + r) % 3;
                    c.realDiv = true;
                    c.swaps = (q + a + r) % 16;
                });
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = dtype == ge::DT_FLOAT16 ? "fp16" : "bf16";
        for (int casts = 1; casts <= 3; ++casts)
            for (int a = 0; a < 3; ++a)
                for (int r = 0; r < 6; ++r)
                    add(d + "_mixed" + std::to_string(casts) + "a" + std::to_string(a) + "r" + std::to_string(r),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.casts = casts;
                            c.mean = a;
                            c.root = r;
                            c.square = (a + r) % 3;
                            c.epsilon = (a + casts) % 3;
                            c.swaps = (r * 5 + a + casts) % 16;
                            c.realDiv = r % 2 == 1;
                        });
        for (int q = 0; q < 3; ++q)
            for (int a = 0; a < 3; ++a)
                for (int r = 0; r < 6; ++r)
                    add(d + "_t1_q" + std::to_string(q) + "a" + std::to_string(a) + "r" + std::to_string(r),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.square = q;
                            c.mean = a;
                            c.root = r;
                            c.epsilon = (q + a + r) % 3;
                            c.swaps = (q * 3 + a + r) % 16;
                            c.eps = 0.125F;
                            c.typedConstants = true;
                        });
        add(
            d + "_t1_default_off",
            [&](Case& c) {
                c.dtype = dtype;
                c.typedConstants = true;
                c.eps = 0.125F;
            },
            false);
        add(
            d + "_t5",
            [&](Case& c) {
                c.dtype = dtype;
                c.casts = 1;
                c.downcastScale = true;
            },
            false);
        add(
            d + "_beta_t3",
            [&](Case& c) {
                c.dtype = dtype;
                c.casts = 3;
                c.beta = true;
            },
            false);
    }
    // All 16 fixed tail patterns, including both low dtypes for cast patterns.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int kind = 0; kind < 4; ++kind)
            for (int gammaSwap = 0; gammaSwap < 2; ++gammaSwap)
                add("tail_d" + std::to_string(dtype) + "k" + std::to_string(kind) + "g" + std::to_string(gammaSwap),
                    [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                        c.root = kind >= 2 ? 4 : 0;
                        c.realDiv = kind == 3;
                        c.swaps = (kind == 1 ? 4 : 0) + gammaSwap * 8;
                    });
    for (int restore = 1; restore <= 4; ++restore)
        for (bool atRoot : {false, true})
            for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
                add("k1_" + std::to_string(restore) + (atRoot ? "_root_d" : "_mean_d") + std::to_string(dtype),
                    [&](Case& c) {
                        c.restore = restore;
                        c.restoreAtRoot = atRoot;
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                    });
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = std::to_string(dtype);
        for (int64_t width : {1, 7, 65, 127, 1025, 4097})
            add("width_" + std::to_string(width) + "_d" + d, [&](Case& c) {
                c.dtype = dtype;
                c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                c.dims = {3, width};
                c.gamma = {width};
                c.divisor = width;
                c.mean = width % 3;
                c.root = width % 6;
            });
        for (bool restore : {false, true})
            add("multi_axis_d" + d + (restore ? "_k1" : "_k0"), [&](Case& c) {
                c.dtype = dtype;
                c.casts = dtype == ge::DT_FLOAT ? 0 : 1;
                c.dims = {2, 4, 16};
                c.gamma = {4, 16};
                c.axes = {-1, -2};
                c.tail = 2;
                c.restore = restore ? 1 : 0;
            });
    }
    add("k2_rank1", [](Case& c) {
        c.dims = {64};
        c.keep = false;
        c.inferSource = true;
    });
    add("k2_rank3_ones", [](Case& c) {
        c.dims = {1, 1, 64};
        c.keep = false;
        c.inferSource = true;
    });
    add("gamma_leading_ones", [](Case& c) { c.gamma = {1, 64}; });
    add("gamma_trailing_one", [](Case& c) {
        c.dims = {2, 64, 1};
        c.gamma = {64, 1};
        c.axes = {-2, -1};
        c.tail = 2;
    });
    add("multi_axis_sum", [](Case& c) {
        c.dims = {2, 4, 16};
        c.gamma = {4, 16};
        c.axes = {1, 2};
        c.tail = 2;
        c.mean = 1;
    });
    add("axes_int32", [](Case& c) { c.axesInt32 = true; });
    add("axis_positive", [](Case& c) { c.axes = {1}; });
    add("epsilon_one", [](Case& c) { c.epsilonShape = {1}; });
    add("epsilon_all_ones", [](Case& c) { c.epsilonShape = {1, 1}; });
    add("epsilon_zero", [](Case& c) { c.eps = 0; });
    add("epsilon_large", [](Case& c) { c.eps = 1.0F; });
    // Epsilon must survive ES construction and inference exactly, including
    // adjacent FP32 values around the IR default and the observed regression.
    const std::vector<float> epsilonValues{0.0F,
                                           std::numeric_limits<float>::denorm_min(),
                                           std::nextafter(std::numeric_limits<float>::min(), 0.0F),
                                           std::numeric_limits<float>::min(),
                                           std::nextafter(std::numeric_limits<float>::min(), 1.0F),
                                           1e-8F,
                                           1e-7F,
                                           std::nextafter(1e-6F, 0.0F),
                                           1e-6F,
                                           std::nextafter(1e-6F, 1.0F),
                                           1.013278961181640625e-6F,
                                           1.25e-6F,
                                           2e-6F,
                                           1.0013580322265625e-5F};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int casts = dtype == ge::DT_FLOAT ? 0 : 1; casts <= (dtype == ge::DT_FLOAT ? 0 : 3); ++casts)
            for (int expression = 0; expression < 3; ++expression)
                for (size_t index = 0; index < epsilonValues.size(); ++index)
                    add("epsilon_exact_d" + std::to_string(dtype) + "t" + std::to_string(casts) + "e" +
                            std::to_string(expression) + "v" + std::to_string(index),
                        [&](Case& c) {
                            c.dtype = dtype;
                            c.casts = casts;
                            c.epsilon = expression;
                            c.eps = epsilonValues[index];
                            c.coverage = "epsilon/exact_attribute/E1/E2/E3/T0/T2/T3/T4";
                        });
    add("independent_candidates", [](Case& c) { c.repeat = 1; });
    add("chained_candidates", [](Case& c) { c.repeat = 2; });
    add("shared_constant", [](Case& c) { c.sharedConstant = true; });
    add("dynamic_prefix", [](Case& c) {
        c.dims = {-1, 64};
        c.runtimeDims = {3, 64};
    });
    for (int mode : {0, 2, 3})
        add("g" + std::to_string(mode) + "_disabled", [&](Case& c) { c.gammaMode = mode; }, false);
    add("beta", [](Case& c) { c.beta = true; }, false);
    add("shared_statistics", [](Case& c) { c.side = true; }, false);
    add("runtime_epsilon", [](Case& c) { c.dynamicEpsilon = true; }, false);
    add("negative_epsilon", [](Case& c) { c.eps = -1e-5F; }, false);
    add(
        "near_square",
        [](Case& c) {
            c.square = 2;
            c.exponent = 1.9999F;
        },
        false);
    add(
        "near_rsqrt",
        [](Case& c) {
            c.root = 3;
            c.rootExponent = -0.4999F;
        },
        false);
    add(
        "near_sqrt",
        [](Case& c) {
            c.root = 5;
            c.rootExponent = -0.4999F;
        },
        false);
    add(
        "wrong_root_numerator",
        [](Case& c) {
            c.root = 2;
            c.rootNumerator = 2;
        },
        false);
    add(
        "wrong_reciprocal",
        [](Case& c) {
            c.mean = 1;
            c.divisor = 128;
        },
        false);
    add(
        "wrong_divisor",
        [](Case& c) {
            c.mean = 2;
            c.divisor = 128;
        },
        false);
    add(
        "reverse_mean",
        [](Case& c) {
            c.mean = 2;
            c.reverseMean = true;
        },
        false);
    add(
        "reverse_normalize",
        [](Case& c) {
            c.root = 4;
            c.reverseNormalize = true;
        },
        false);
    add("non_tail_axis", [](Case& c) { c.axes = {0}; }, false);
    add("batch_gamma", [](Case& c) { c.gamma = {2, 64}; });
    add("unrelated_square", [](Case& c) { c.differentX = true; }, false);
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (bool addV2 : {false, true}) {
            for (bool swap : {false, true}) {
                for (int casts : {1, 2, 3}) {
                    if (dtype == ge::DT_FLOAT && casts != 1)
                        continue;
                    const auto name = "residual_d" + std::to_string(dtype) + "v" + std::to_string(addV2) + "s" +
                                      std::to_string(swap) + "c" + std::to_string(casts);
                    auto configure = [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : casts;
                        c.residual = true;
                        c.residualSwap = swap;
                        c.residualAddV2 = addV2;
                    };
                    add(name, configure);
                    add(
                        name + "_channel_beta",
                        [&](Case& c) {
                            configure(c);
                            c.residualShape = {64};
                        },
                        false);
                }
            }
        }
    }
    // Both residual vetoes are lifted. Cover division/Add aliases, operand
    // orders and external Casts; device tests separately retain precision failures.
    for (int root : {2, 4, 5}) {
        for (bool realDiv : {false, true}) {
            for (bool addV2 : {false, true}) {
                for (bool swap : {false, true}) {
                    for (int outputCasts : {0, 2}) {
                        const auto name = "residual_division_r" + std::to_string(root) + "d" + std::to_string(realDiv) +
                                          "a" + std::to_string(addV2) + "s" + std::to_string(swap) + "c" +
                                          std::to_string(outputCasts);
                        add(
                            name,
                            [&](Case& c) {
                                c.square = 2;
                                c.root = root;
                                c.casts = 1;
                                c.realDiv = realDiv;
                                c.residual = true;
                                c.residualAddV2 = addV2;
                                c.residualSwap = swap;
                                c.outputCasts = outputCasts;
                            },
                            true);
                    }
                }
            }
        }
    }
    add("residual_multi_axis", [](Case& c) {
        c.residual = true;
        c.dims = {2, 4, 16};
        c.gamma = {4, 16};
        c.axes = {-2, -1};
        c.tail = 2;
    });
    for (bool beta : {false, true})
        add(
            beta ? "beta_after_two_casts" : "residual_after_two_casts",
            [&](Case& c) {
                c.dtype = ge::DT_FLOAT16;
                c.casts = 3;
                c.outputCasts = 1;
                c.beta = beta;
                c.residual = !beta;
            },
            !beta);
    add(
        "residual_and_beta_consumers",
        [](Case& c) {
            c.residual = true;
            c.residualAlsoBeta = true;
        },
        false);
    for (const auto& dims : {Dims{64}, Dims{1, 64}, Dims{1, 1, 64}})
        add(
            "residual_ambiguous_rank" + std::to_string(dims.size()),
            [&](Case& c) {
                c.residual = true;
                c.dims = dims;
            },
            false);
    add(
        "residual_dynamic_prefix",
        [](Case& c) {
            c.residual = true;
            c.dims = {-1, 64};
            c.runtimeDims = {3, 64};
        },
        false, false);
    add(
        "residual_broadcast_prefix",
        [](Case& c) {
            c.residual = true;
            c.residualShape = {1, 64};
        },
        false);
    for (int rank : {8, 9, 64})
        add(
            "rank_" + std::to_string(rank),
            [&](Case& c) {
                c.dims = Dims(rank, 1);
                c.dims.front() = 2;
                c.dims.back() = 64;
            },
            rank == 8, rank == 8);
    add(
        "four_restore_nodes",
        [](Case& c) {
            c.restore = 1;
            c.restoreDepth = 4;
        },
        true, false);
    add(
        "wrong_restore_shape",
        [](Case& c) {
            c.restore = 1;
            c.wrongRestore = true;
        },
        false, false);
    add(
        "zero_normalized_dimension",
        [](Case& c) {
            c.dims = {2, 0};
            c.gamma = {0};
        },
        false, false);
    add("zero_prefix_dimension", [](Case& c) { c.dims = {0, 64}; }, false, false);
    add(
        "unknown_tail",
        [](Case& c) {
            c.dims = {2, -1};
            c.gamma = {-1};
            c.runtimeDims = {2, 64};
            c.runtimeGamma = {64};
            c.inferSource = true;
        },
        true, false);
    add("unknown_rank", [](Case& c) { c.dims = {-2}; }, false, false);
    add(
        "rank_above_limit",
        [](Case& c) {
            c.dims = Dims(65, 1);
            c.dims.back() = 64;
        },
        false, false);
    add("gamma_rank_above_input", [](Case& c) {
        c.gamma = {1, 1, 64};
        c.outputDims = {1, 2, 64};
        c.inferSource = true;
    });
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const std::string d = dtype == ge::DT_FLOAT16 ? "fp16" : "bf16";
        auto configure = [&](Case& c) {
            c.dtype = dtype;
            c.typedConstants = true;
            // Exactly representable in both low dtypes; subnormal in FP16.
            c.eps = 0.000010013580322265625F;
        };
        add(d + "_t1_typical_epsilon", configure);
        for (int mean : {1, 2})
            add(d + "_t1_n7_a" + std::to_string(mean), [&](Case& c) {
                configure(c);
                c.dims = {3, 7};
                c.gamma = {7};
                c.divisor = 7;
                c.mean = mean;
            });
    }
    for (int rank = 1; rank <= 8; ++rank) {
        for (int tail = 1; tail <= rank; ++tail) {
            for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                add("shape_rank" + std::to_string(rank) + "_tail" + std::to_string(tail) + "_d" + std::to_string(dtype),
                    [&](Case& c) {
                        c.dims = Dims(rank, 2);
                        c.dims.back() = 7;
                        c.gamma = Dims(c.dims.end() - tail, c.dims.end());
                        c.axes.clear();
                        c.divisor = 1;
                        for (int axis = rank - tail; axis < rank; ++axis) {
                            c.axes.push_back(axis);
                            c.divisor *= c.dims[axis];
                        }
                        c.dtype = dtype;
                        c.casts = dtype == ge::DT_FLOAT ? 0 : 3;
                        c.mean = (rank + tail) % 3;
                        c.root = (rank + tail) % 6;
                        c.coverage = "rank/tail/odd_reduction/T0/T3";
                    });
            }
        }
    }
    // Keep former K1 chains as rejection regressions, including valid dynamic
    // graphs with restoration split across scalar epsilon/root operations.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int casts = dtype == ge::DT_FLOAT ? 0 : 1; casts <= (dtype == ge::DT_FLOAT ? 0 : 3); ++casts) {
            const std::string mode = "d" + std::to_string(dtype) + "c" + std::to_string(casts);
            for (int dynamic = 0; dynamic < 3; ++dynamic)
                for (int restore = 1; restore <= 4; ++restore) {
                    // A constant Reshape can infer only one unknown dimension.
                    if (dynamic == 2 && restore == 1)
                        continue;
                    for (int placement = 0; placement < 3; ++placement)
                        add("k1_chain_" + mode + "_dynamic" + std::to_string(dynamic) + "_restore" +
                                std::to_string(restore) + "_place" + std::to_string(placement),
                            [&](Case& c) {
                                c.dtype = dtype;
                                c.casts = casts;
                                c.dims = dynamic == 0 ? Dims{2, 4, 16} :
                                         dynamic == 1 ? Dims{-1, 4, 16} :
                                                        Dims{-1, -1, 4, 16};
                                c.runtimeDims = dynamic == 2 ? Dims{2, 3, 4, 16} : Dims{2, 4, 16};
                                c.gamma = {4, 16};
                                c.axes = {-2, -1};
                                c.tail = 2;
                                c.restore = restore;
                                c.restoreDepth = 2;
                                c.restoreAtRoot = placement == 1;
                                c.splitRestore = placement == 2;
                                c.epsilon = placement;
                                c.root = (restore + placement) % 6;
                                c.inferSource = true;
                            });
                }
            for (int castsAfter = 0; castsAfter < 3; ++castsAfter)
                add(
                    "beta_adds_" + mode + "_casts" + std::to_string(castsAfter),
                    [&](Case& c) {
                        c.dtype = dtype;
                        c.casts = casts;
                        c.beta = true;
                        c.betaAdds = true;
                        c.outputCasts = castsAfter;
                        c.inferSource = true;
                    },
                    false);
        }
    }
    for (auto& c : cases) {
        // The builder uses keep_dims=false for every restoration fixture.
        // Restoration nodes are still a separate, unsupported topology.
        if (c.restore != 0) {
            c.valid = false;
            c.coverage = "keep_dims=false/rejected/" + c.coverage;
        }
        if ((c.dtype == ge::DT_FLOAT16 || c.dtype == ge::DT_BF16) && c.casts == 0)
            c.valid = false;
    }
    // Keep opt-in counterexamples as rejection tests. A compatibility request
    // must not bypass the target's inability to preserve low-dtype statistics.
    const auto original = cases;
    for (const auto& c : original) {
        if (c.name.find("_t1_") == std::string::npos || c.name.find("default_off") != std::string::npos)
            continue;
        Case enabled = c;
        enabled.name = "compat_" + c.name;
        enabled.coverage = "T1/unsupported_precision/rejected_opt_in/" + c.coverage;
        enabled.lowPrecision = 1;
        enabled.valid = false;
        cases.push_back(std::move(enabled));
    }
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const auto prefix = "compat_d" + std::to_string(dtype);
        auto configure = [&](Case& c) {
            c.dtype = dtype;
            c.typedConstants = true;
            c.eps = 0.125F;
            c.lowPrecision = 1;
            c.valid = false;
        };
        for (int setting : {2, 3})
            add(
                prefix + "_setting" + std::to_string(setting),
                [&](Case& c) {
                    configure(c);
                    c.lowPrecision = setting;
                },
                false);
        add(
            prefix + "_residual",
            [&](Case& c) {
                configure(c);
                c.residual = true;
            },
            false);
        add(
            prefix + "_beta",
            [&](Case& c) {
                configure(c);
                c.beta = true;
            },
            false);
        add(
            prefix + "_t5",
            [&](Case& c) {
                configure(c);
                c.casts = 1;
                c.downcastScale = true;
            },
            false);
        add(
            prefix + "_side",
            [&](Case& c) {
                configure(c);
                c.side = true;
            },
            false);
        add(
            prefix + "_wrong_square",
            [&](Case& c) {
                configure(c);
                c.square = 2;
                c.exponent = 3;
            },
            false);
        add(prefix + "_multi_axis", [&](Case& c) {
            configure(c);
            c.dims = {2, 4, 16};
            c.gamma = {4, 16};
            c.axes = {-2, -1};
            c.tail = 2;
        });
        for (int restore = 1; restore <= 4; ++restore)
            add(prefix + "_restore" + std::to_string(restore), [&](Case& c) {
                configure(c);
                c.restore = restore;
            });
    }
    // JD does not restrict gamma shape or the original X dtype. Keep its Cast
    // and gamma Mul boundaries rather than passing unsupported inputs to RmsNorm.
    const std::vector<Dims> gammaShapes{{}, {1}, {2, 1}, {2, 64}, {-1}, {1, 2, 64}};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int root : {2, 4})
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0)
                    continue;
                const auto prefix = "jd_scope_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" +
                                    std::to_string(swaps);
                auto configure = [=](Case& c) {
                    c.dtype = dtype;
                    c.casts = 1;
                    c.square = 2;
                    c.root = root;
                    c.swaps = swaps;
                    c.realDiv = true;
                    c.inferSource = true;
                };
                for (size_t index = 0; index < gammaShapes.size(); ++index)
                    add(prefix + "_gamma" + std::to_string(index), [=](Case& c) {
                        configure(c);
                        c.gamma = gammaShapes[index];
                        if (index == 4)
                            c.runtimeGamma = {64};
                        if (index == 5)
                            c.outputDims = {1, 2, 64};
                    });
                add(prefix + "_shared_cast", [=](Case& c) {
                    configure(c);
                    c.sharedCast = true;
                });
                for (int rank : {1, 2, 3})
                    add(prefix + "_no_keep_rank" + std::to_string(rank), [=](Case& c) {
                        configure(c);
                        c.dims = Dims(rank, 1);
                        c.dims.back() = 64;
                        c.keep = false;
                    });
                add(prefix + "_no_keep_cross_row", [=](Case& c) {
                    configure(c);
                    c.dims = {2, 2};
                    c.gamma = {2};
                    c.keep = false;
                });
            }
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64, ge::DT_DOUBLE})
        for (int root : {2, 4})
            for (int swaps : {0, 4, 8, 12}) {
                if (root == 4 && (swaps & 4) != 0)
                    continue;
                add("jd_source_d" + std::to_string(dtype) + "r" + std::to_string(root) + "s" + std::to_string(swaps),
                    [=](Case& c) {
                        c.dtype = dtype;
                        c.gammaDtype = ge::DT_FLOAT;
                        c.normalizedCastType = ge::DT_FLOAT;
                        c.casts = 1;
                        c.square = 2;
                        c.root = root;
                        c.swaps = swaps;
                        c.realDiv = true;
                        c.inferSource = true;
                    });
            }
    // Runtime unit gamma follows the normalized suffix, independent of the
    // external gamma. Cover rank, singleton axes and multi-axis statistics.
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
        for (int root : {2, 4})
            for (int kind = 0; kind < 16; ++kind)
                add(
                    "dynamic_tail_d" + std::to_string(dtype) + "r" + std::to_string(root + 1) + "k" +
                        std::to_string(kind),
                    [=](Case& c) {
                        c.dtype = dtype;
                        c.casts = 1;
                        c.square = 2;
                        c.root = root;
                        c.realDiv = true;
                        c.inferSource = true;
                        c.dims = {2, -1};
                        c.gamma = {-1};
                        c.runtimeDims = {2, 64};
                        c.runtimeGamma = {64};
                        switch (kind) {
                            case 0:
                                c.gamma = {64};
                                break;
                            case 1:
                                c.dims = {-1, -1};
                                break;
                            case 2:
                                c.dims = {2, 4, -1};
                                c.gamma = {4, -1};
                                c.axes = {-2, -1};
                                c.runtimeDims = {2, 4, 16};
                                c.runtimeGamma = {4, 16};
                                break;
                            case 3:
                                c.dims = {-1, -1, -1};
                                c.gamma = {-1, -1};
                                c.axes = {-2, -1};
                                c.runtimeDims = {2, 4, 16};
                                c.runtimeGamma = {4, 16};
                                break;
                            case 4:
                                c.dims = {-1};
                                c.runtimeDims = {64};
                                break;
                            case 5:
                                c.axes = {};
                                c.noopWithEmptyAxes = false;
                                break;
                            case 6:
                                c.dims = {2, -1, 1};
                                c.axes = {1};
                                c.gamma = {-1, 1};
                                c.runtimeDims = {2, 64, 1};
                                c.runtimeGamma = {64, 1};
                                break;
                            case 7:
                                c.gamma = {};
                                c.runtimeGamma = {};
                                break;
                            case 8:
                                c.epsilonShape = {1};
                                break;
                            case 9:
                                c.epsilonShape = {1, 1};
                                break;
                            case 10:
                                c.mean = 1;
                                break;
                            case 11:
                                c.mean = 2;
                                break;
                            case 12:
                                c.eps = 0.0F;
                                break;
                            case 13:
                                c.eps = std::numeric_limits<float>::denorm_min();
                                break;
                            case 14:
                                c.side = true;
                                break;
                            case 15:
                                c.beta = true;
                                c.betaAdds = true;
                                break;
                        }
                    },
                    kind < 10);
    const auto axisCases = JdAxisCases();
    cases.insert(cases.end(), axisCases.begin(), axisCases.end());
    ApplyKnownPrecisionRestrictions(cases);
    return cases;
}

inline std::vector<Case> ExtendedUtCases() { return ExtendedCases(); }
} // namespace rms_norm_test
#endif
