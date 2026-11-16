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
 * \brief 鎶婃々澶寸紪鍏?libopgraph_nn.so锛屽苟鍦ㄦ弧瓒虫潯浠舵椂鐧昏 canndev 閬楃暀锛堟棩钀斤級fe 铻嶅悎 pass 鍚嶅瓧銆? */

// 浠呭綋缂栬瘧 soc 涓?ascend950 鏃讹紝褰撳墠 cpp 涓殑鎵撴々娉ㄥ唽鍐呭鎵嶇紪鍏?#if defined(OP_GRAPH_NN_ASCEND950)

#include "version/ge-compiler_version.h"
#include "fe_fusion_pass_registry_stub.h"

// 缂栬瘧鏈熶繚鎶わ細鏋勫缓鐜 ge_compiler >= 9.0.0 鎵嶇紪鍏ワ紱瀹忔湭瀹氫箟鐨勬棫鐗堟湰澶存寜涓嶆弧瓒冲鐞嗐€侀潤榛樹笉缂栧叆
// 锛堜笌 cube_common.cc 鏃㈡湁鍐欐硶涓€鑷达紱杩愯鏃舵鏌ュ湪 STUB_REG_PASS 瀹忓唴锛?#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90000000

// 鐧昏 canndev 鏃ц瀺鍚?pass 鍚嶅瓧锛屽悕瀛?绫诲瀷/attr 鐓ф妱 canndev 鐨?REG_PASS/REGISTER_PASS
// attr锛欶ORBIDDEN_CLOSE=0x01銆丼INGLE_SCENE_OPEN=0x04锛? 鍙?REGISTER_PASS 榛樿 0
// 鍙櫥璁?nn 浠撳疄鐜?Stage 涓?kCompatibleInherited 涓?canndev 鏈夊悓鍚嶆敞鍐岀殑 pass锛涗笅鍒椾袱绫讳笉鐧昏锛?//   1. canndev 鏈夊悓鍚嶆敞鍐屼絾 nn 瀹炵幇 Stage 涓?kAfterInferShape(7 涓?/kAfterBuiltinFusionPass(12 涓?锛?//      涓嶅湪 kCompatibleInherited 琛ㄩ噷锛岀櫥璁板悗 fe 鏌ヤ笉鍒板疄鐜颁細鎶?"pattern fusion is nullptr"
//   2. canndev 鏃犲悓鍚嶆敞鍐岀殑 9 涓?nn 鏂板 pass锛堝 SoftmaxGradExtFusionPass锛宑anndev 娉ㄥ唽鍚嶄负
//      SoftmaxGradExtFusion锛夛紝鏃?fe 琛ㄥ悕瀛楅渶瑕佹帴绠?// 闂ㄦ帶瀵归綈鍘熷垯锛堥€?pass 涓?nn 瀹炵幇鐨?REG_FUSION_PASS 娉ㄥ唽鏉′欢涓€鑷达級锛?//   - 缂栬瘧鏈熼棬妲?= 瀹炵幇鐨?#if GE_COMPILER_VERSION_NUM 缂栬瘧瀹堝崼锛屾寜 9.0/9.1/9.2/9.3 鍒嗗潡缂栧叆锛?//     鏌愬潡鏈紪鍏ユ椂璇ョ粍瀹炵幇鍚屾牱鏈敞鍐岋紝鍚嶅瓧涓嶄細鍑虹幇"鍦ㄨ〃鏃犲疄鐜?鐨勯敊閰?//   - 杩愯鏈熼棬妲涳紙STUB_REG_PASS 绗?4 鍙傦級= 瀹炵幇鐨勮繍琛屾湡 Stage 鍒ゅ畾闃堝€硷細瀹炵幇涓?//     IsTargetVersion()/IsGeVersionSupported()/Get*Stage() 鍒ゅ畾鍨嬬殑锛堜笉瓒虫椂闄嶇骇 kAfterInferShape锛夛紝
//     妗╁彇鍚屼竴闃堝€硷紱瀹炵幇涓哄浐瀹?kCompatibleInherited 鐨勶紝妗╁彇 90000000
//   - MatmulQuantToFixpipeFusionPass 瀹炵幇棰濆渚濊禆 OriginDataType 鍏叡 API锛堝悓鐗堟湰鍙风殑涓嶅悓 CANN 鍖?//     API 鍙敤鎬у彲鑳戒笉鍚岋級锛屾々鍗曠嫭澶嶅埢寮辩鍙锋帰娴?// 鐧藉悕鍗曡鏄庯細47 涓腑 38 涓湪 OPP 鐧藉悕鍗?3510(ascend950) 鍚嶅崟鍐呫€佹甯哥敓鏁堬紱鍏朵綑 9 涓紙浠?5102
// 鍚嶅崟鐨?Conv2DTransposeWeightTransFusionPass銆丗usedMatMulFusionPass锛屽強鍚嶅崟鏆傛湭鏀跺綍鐨?// AConv2dMulFusion銆丆onv2DSqueezeBiasaddFusionPass銆丮atMulBiasAddOpenFusionPass銆丳adConv2dFusionPass銆?// PadDepthwiseConv2dFusionPass銆丵uantBatchMatmulV3TransposeLimitFusionPass銆?// WeightQuantBatchMatmulV2TransposeNZFusionPass锛塮e 浼?force close 璺宠繃锛屽緟 OPP 渚цˉ鍚嶅崟鍚庣敓鏁堬紝鏁呬繚鐣欑櫥璁?
// ===== 缂栬瘧闂ㄦ 9.0 缁勶紙22 涓級锛氬疄鐜版棤缂栬瘧瀹堝崼鎴栧畧鍗负 90000000 =====
STUB_REG_PASS("AInplaceAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("AInplaceSubFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("AInplaceUpdateFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("BatchMatMul2MulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("Conv2DTransposeWeightTransFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("EinsumPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("GatherToGatherV2FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("GemmToMatmulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("IndexByTensorStaticFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("MatmulReshapeTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0, 90000000);
STUB_REG_PASS("MatmulToGemmOpFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("MatMulToMatmulV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("MatMulUnsqueezeSqueezeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("MaxPoolFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("MaxPoolGradWithArgmaxV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("MaxPoolWithArgmaxV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("QuantBatchMatmulV4ToV3FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("TensorScatterAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("TensorScatterUpdateFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("UniqueSortFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("WhereFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("ZZMatMulTOQBMMV3FusionPass", fe::SECOND_ROUND_BUILT_IN_GRAPH_PASS, 0x04, 90000000);

#if GE_COMPILER_VERSION_NUM >= 90100000
// ===== 缂栬瘧闂ㄦ 9.1 缁勶紙22 涓級锛氬疄鐜扮紪璇戝畧鍗负 90000000 < 90100000 =====
// 鍥哄畾 kCompatibleInherited锛堣繍琛屾湡涓嶉檷绾э紝杩愯闂ㄦ 9.0锛?STUB_REG_PASS("AConv2dMulFusion", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("ADepthwiseFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("ASplitConv2dConcatPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("Conv2DFixPipeToExtendConv2DFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("Conv2DSqueezeBiasaddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("Conv2dToConv2dV2FusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("Conv3DDequantToQuantConv3DFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("PadConv2dFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("PadDepthwiseConv2dFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("QuantUnsqueezeConv2DFusionPass", fe::BUILT_IN_BEFORE_QUANT_OPTIMIZATION_GRAPH_PASS, 0x01, 90000000);
// 杩愯鍒ゅ畾鍨嬶紙瀹炵幇 IsTargetVersion()/IsGeVersionSupported() 闃堝€?90100000锛屼笉瓒抽檷绾?kAfterInferShape锛?STUB_REG_PASS("AntiQuantMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("BatchMatMul2TransposeBatchMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("BatchMatMulTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("FusedMatMulFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90100000);
STUB_REG_PASS("MatMulBiasAddOpenFusionPass", fe::BUILT_IN_GRAPH_PASS, 0, 90100000);
STUB_REG_PASS("MatMulReshapeBiasAddFusionPass", fe::BUILT_IN_GRAPH_PASS, 0, 90100000);
STUB_REG_PASS("QuantBatchMatmulInplaceAddTransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90100000);
STUB_REG_PASS("QuantBatchMatmulV3TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("QuantBatchMatmulV3TransposeLimitFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90100000);
STUB_REG_PASS("QuantBatchMatmulV4TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("WeightQuantBatchMatmulV2TransposeFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x04, 90100000);
STUB_REG_PASS("WeightQuantBatchMatmulV2TransposeNZFusionPass", fe::BUILT_IN_GRAPH_PASS, 0x01, 90100000);
#endif // GE_COMPILER_VERSION_NUM >= 90100000

#if GE_COMPILER_VERSION_NUM >= 90200000
// ===== 缂栬瘧闂ㄦ 9.2 缁勶紙1 涓級锛氬疄鐜扮紪璇戝畧鍗?90200000锛岃繍琛屾湡鐗堟湰闃堝€?90200000 涓斾緷璧?// OriginDataType 鍏叡 API锛堝悓鐗堟湰鍙风殑涓嶅悓 CANN 鍖?API 鍙敤鎬у彲鑳戒笉鍚岋級锛屾々澶嶅埢鍚屼竴寮辩鍙锋帰娴?=====
static ::fe::FusionPassRegistrar* stub_reg_matmul_quant_to_fixpipe __attribute__((
    unused)) = (::fe::StubIsGeCompilerVersionAtLeast(90200000) && ::fe::StubFixpipePublicApiAvailable()) ?
                   new ::fe::FusionPassRegistrar(
                       fe::BUILT_IN_GRAPH_PASS, "MatmulQuantToFixpipeFusionPass",
                       []() -> ::fe::GraphPass* { return nullptr; }, 0x01) :
                   nullptr;
#endif // GE_COMPILER_VERSION_NUM >= 90200000

#if GE_COMPILER_VERSION_NUM >= 90300000
// ===== 缂栬瘧闂ㄦ 9.3 缁勶紙2 涓級锛氬疄鐜扮紪璇戝畧鍗?90300000锛屽浐瀹?kCompatibleInherited锛堣繍琛岄棬妲?9.0锛?====
STUB_REG_PASS("AABiasaddConvFusion", fe::BUILT_IN_GRAPH_PASS, 0x01, 90000000);
STUB_REG_PASS("Conv2DQuantProcessFusionPass", fe::BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("Conv2DTQuantProcessFusionPass", fe::BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("Conv3DQuantProcessFusionPass", fe::BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS, 0x04, 90000000);
STUB_REG_PASS("DWConv2DQuantProcessFusionPass", fe::BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS, 0x04, 90000000);
#endif // GE_COMPILER_VERSION_NUM >= 90300000

#endif // defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90000000
#endif // OP_GRAPH_NN_ASCEND950
