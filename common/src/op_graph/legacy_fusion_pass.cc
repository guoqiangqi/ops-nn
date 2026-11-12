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
 * \file legacy_fusion_pass.cc
 * \brief 把桩头编入 libopgraph_nn.so，并在满足条件时登记 canndev 遗留（日落）fe 融合 pass 名字。
 */

// 仅当编译 soc 为 ascend950 时，当前 cpp 中的打桩注册内容才编入
#if defined(OP_GRAPH_NN_ASCEND950)

#include "version/ge-compiler_version.h"
#include "fe_fusion_pass_registry_stub.h"

#define GE_COMPILER_VERSION_900 90000000
// 编译期保护：构建环境 ge_compiler >= 9.0.0 才编入；宏未定义的旧版本头按不满足处理、静默不编入
// （与 cube_common.cc 既有写法一致；运行时检查在 STUB_REG_PASS 宏内）
#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900

// 登记 canndev 旧融合 pass 名字，名字/类型/attr 照抄 canndev 的 REG_PASS/REGISTER_PASS
// attr：FORBIDDEN_CLOSE=0x01、SINGLE_SCENE_OPEN=0x04；3 参 REGISTER_PASS 默认 0
// 只登记 nn 仓实现 Stage 为 kCompatibleInherited 且 canndev 有同名注册的 pass；下列两类不登记：
//   1. canndev 有同名注册但 nn 实现 Stage 为 kAfterInferShape(7 个)/kAfterBuiltinFusionPass(12 个)，
//      不在 kCompatibleInherited 表里，登记后 fe 查不到实现会报 "pattern fusion is nullptr"
//   2. canndev 无同名注册的 9 个 nn 新增 pass（如 SoftmaxGradExtFusionPass，canndev 注册名为
//      SoftmaxGradExtFusion），无 fe 表名字需要接管
// 白名单说明：46 个中 37 个在 OPP 白名单 3510(ascend950) 名单内、正常生效；其余 9 个（仅 5102
// 名单的 Conv2DTransposeWeightTransFusionPass、FusedMatMulFusionPass，及名单暂未收录的
// AConv2dMulFusion、Conv2DSqueezeBiasaddFusionPass、MatMulBiasAddOpenFusionPass、PadConv2dFusionPass、
// PadDepthwiseConv2dFusionPass、QuantBatchMatmulV3TransposeLimitFusionPass、
// WeightQuantBatchMatmulV2TransposeNZFusionPass）fe 会 force close 跳过，待 OPP 侧补名单后生效，故保留登记
STUB_REG_PASS("AConv2dMulFusion", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("ADepthwiseFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("AInplaceAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("AInplaceSubFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("AInplaceUpdateFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("AntiQuantMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("ASplitConv2dConcatPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("BatchMatMul2MulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("BatchMatMul2TransposeBatchMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("BatchMatMulTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("Conv2DFixPipeToExtendConv2DFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("Conv2DSqueezeBiasaddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("Conv2dToConv2dV2FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("Conv2DTQuantProcessFusionPass", fe::BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS, 0x04);
STUB_REG_PASS("Conv2DTransposeWeightTransFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("Conv3DDequantToQuantConv3DFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("EinsumPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("FusedMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("GatherToGatherV2FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("GemmToMatmulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("IndexByTensorStaticFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("MatMulBiasAddOpenFusionPass", fe::BUILT_IN_GRAPH_PASS, 0);
STUB_REG_PASS("MatmulQuantToFixpipeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("MatMulReshapeBiasAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0);
STUB_REG_PASS("MatmulReshapeTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0);
STUB_REG_PASS("MatmulToGemmOpFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("MatMulToMatmulV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("MatMulUnsqueezeSqueezeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("MaxPoolFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("MaxPoolGradWithArgmaxV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("MaxPoolWithArgmaxV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("PadConv2dFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("PadDepthwiseConv2dFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("QuantBatchMatmulInplaceAddTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("QuantBatchMatmulV3TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("QuantBatchMatmulV3TransposeLimitFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("QuantBatchMatmulV4ToV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("QuantBatchMatmulV4TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("QuantUnsqueezeConv2DFusionPass", fe::BUILT_IN_BEFORE_QUANT_OPTIMIZATION_GRAPH_PASS, 0x01);
STUB_REG_PASS("TensorScatterAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("TensorScatterUpdateFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("UniqueSortFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04);
STUB_REG_PASS("WeightQuantBatchMatmulV2TransposeNZFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("WhereFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01);
STUB_REG_PASS("ZZMatMulTOQBMMV3FusionPass", fe::SECOND_ROUND_BUILT_IN_GRAPH_PASS, 0x04);

#endif // defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
#endif // OP_GRAPH_NN_ASCEND950
