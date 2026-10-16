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
 * \file group_norm_grad.h
 * \brief
 */
/*!
 * \file group_norm_grad.h
 * \brief tiling of GroupNormGrad op
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "op_host/tiling_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "op_host/tiling_templates_registry.h"
#include "ra_reduce_common_tiling.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GroupNormGradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, Tiling_key);               // 0
TILING_DATA_FIELD_DEF(uint64_t, N);                        // 1
TILING_DATA_FIELD_DEF(uint64_t, C);                        // 2
TILING_DATA_FIELD_DEF(uint64_t, HXW);                      // 3
TILING_DATA_FIELD_DEF(uint64_t, G);                        // 4
TILING_DATA_FIELD_DEF(uint64_t, NXG);                      // 5
TILING_DATA_FIELD_DEF(uint64_t, C_G);                      // 6
TILING_DATA_FIELD_DEF(uint64_t, task_num_per_core);        // 7
TILING_DATA_FIELD_DEF(uint64_t, task_num_per_tail_core);   // 8
TILING_DATA_FIELD_DEF(uint64_t, tail_core);                // 9
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_cap_C_num);       // 10
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_iter_C_num);      // 11
TILING_DATA_FIELD_DEF(uint64_t, mode1_ub_tail_C_num);      // 12
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_capacity_ele);    // 13
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_iteration_num);   // 14
TILING_DATA_FIELD_DEF(uint64_t, mode2_ub_tail_num);        // 15
TILING_DATA_FIELD_DEF(uint64_t, workSpaceSize);            // 16
TILING_DATA_FIELD_DEF(uint64_t, stage2CoreUsed);           // 17
TILING_DATA_FIELD_DEF(uint64_t, castEleNum);               // 18
TILING_DATA_FIELD_DEF(uint64_t, tailCastNum);              // 19
TILING_DATA_FIELD_DEF(uint64_t, coreBatchParts);           // 20
TILING_DATA_FIELD_DEF(uint64_t, coreBatchPartsTailRepeat); // 21
TILING_DATA_FIELD_DEF(uint64_t, repeatTime4Stage2);        // 22
TILING_DATA_FIELD_DEF(uint64_t, dx_is_require);            // 23
TILING_DATA_FIELD_DEF(uint64_t, dgamma_is_require);        // 24
TILING_DATA_FIELD_DEF(uint64_t, dbeta_is_require);         // 25
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad, GroupNormGradTilingData)

BEGIN_TILING_DATA_DEF(GroupNormGradBaseParams)
TILING_DATA_FIELD_DEF(int64_t, N);                         // 1
TILING_DATA_FIELD_DEF(int64_t, C);                         // 2
TILING_DATA_FIELD_DEF(int64_t, HXW);                       // 3
TILING_DATA_FIELD_DEF(int64_t, G);                         // 4
TILING_DATA_FIELD_DEF(int64_t, clrBlockSize);              // 5
TILING_DATA_FIELD_DEF(int64_t, clrTailBlockSize);          // 6
TILING_DATA_FIELD_DEF(uint32_t, clrBlockNum);              // 7
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerCore);           // 8
TILING_DATA_FIELD_DEF(uint32_t, taskNumPerTailCore);       // 9
TILING_DATA_FIELD_DEF(uint32_t, tailCore);                 // 10
TILING_DATA_FIELD_DEF(uint32_t, stage1CoreUsed);           // 11
TILING_DATA_FIELD_DEF(uint32_t, mode0UbCapGNum);           // 12
TILING_DATA_FIELD_DEF(uint32_t, mode1UbCapCNum);           // 13
TILING_DATA_FIELD_DEF(uint32_t, mode2UbCapEle);            // 14
TILING_DATA_FIELD_DEF(uint32_t, mode2UbIterNum);           // 15
TILING_DATA_FIELD_DEF(uint32_t, mode2UbTailNum);           // 16
TILING_DATA_FIELD_DEF(uint32_t, mode2MainLoopCnt);         // 17
TILING_DATA_FIELD_DEF(uint32_t, mode2FoldLoopCnt);         // 18
TILING_DATA_FIELD_DEF(uint32_t, mode2OneLoopSize);         // 19
TILING_DATA_FIELD_DEF(uint32_t, mode2FoldTail);            // 20
TILING_DATA_FIELD_DEF(uint32_t, workSpaceSize);            // 21
TILING_DATA_FIELD_DEF(int32_t, dxIsRequire);               // 22
TILING_DATA_FIELD_DEF(int32_t, dgammaIsRequire);           // 23
TILING_DATA_FIELD_DEF(int32_t, dbetaIsRequire);            // 24
TILING_DATA_FIELD_DEF(uint32_t, stage0TaskNumPerCore);     // 25
TILING_DATA_FIELD_DEF(uint32_t, stage0TaskNumPerTailCore); // 26
TILING_DATA_FIELD_DEF(uint32_t, stage0TailCore);           // 27
TILING_DATA_FIELD_DEF(uint32_t, stage0CoreUsed);           // 28
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradBaseParamsOp, GroupNormGradBaseParams)

BEGIN_TILING_DATA_DEF(GroupNormGradReduceParams)
TILING_DATA_FIELD_DEF(int64_t, binaryAddQuotient); // 1
TILING_DATA_FIELD_DEF(uint32_t, binaryAddK);       // 2
TILING_DATA_FIELD_DEF(uint32_t, binaryAddLastNum); // 3
TILING_DATA_FIELD_DEF(int64_t, binaryCGQuotient);  // 4
TILING_DATA_FIELD_DEF(uint32_t, binaryCGK);        // 5
TILING_DATA_FIELD_DEF(uint32_t, binaryCGLastNum);  // 6
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradReduceParamsOp, GroupNormGradReduceParams)

BEGIN_TILING_DATA_DEF(GroupNormGradKernel2Params)
TILING_DATA_FIELD_DEF(uint32_t, stage2Mode);
TILING_DATA_FIELD_DEF(uint32_t, cFactor);
TILING_DATA_FIELD_DEF(uint32_t, cBlockFactor);
TILING_DATA_FIELD_DEF(uint32_t, cTailBlockFactor);
TILING_DATA_FIELD_DEF(uint32_t, stage2CoreUsed);
TILING_DATA_FIELD_DEF(uint32_t, stage2BinaryAddK);
TILING_DATA_FIELD_DEF(uint32_t, cNumMode2PerCore);
TILING_DATA_FIELD_DEF(uint32_t, tailcNumMode2PerCore);
TILING_DATA_FIELD_DEF(int64_t, stage2BinaryAddQuotient);
TILING_DATA_FIELD_DEF(int64_t, reduceNCnt);    // workSpace中一共有多少个N
TILING_DATA_FIELD_DEF(int64_t, stage2LoopCnt); // 核内需要循环几次
TILING_DATA_FIELD_DEF(int64_t, stage2FactorN); // UB一次处理多少个N
// Stage2Mode2 Use
TILING_DATA_FIELD_DEF(int64_t, cFactorStage2Mode2);
TILING_DATA_FIELD_DEF(int64_t, cLoopMainBlock);
TILING_DATA_FIELD_DEF(int64_t, cTailMainBlock);
TILING_DATA_FIELD_DEF(int64_t, cLoopTailBlock);
TILING_DATA_FIELD_DEF(int64_t, cTailTailBlock);
TILING_DATA_FIELD_DEF(int64_t, nFactorStage2Mode2);
TILING_DATA_FIELD_DEF(int64_t, nLoop);
TILING_DATA_FIELD_DEF(int64_t, nMainFlodCount);
TILING_DATA_FIELD_DEF(int64_t, nTail);
TILING_DATA_FIELD_DEF(int64_t, cacheBufferCount);
TILING_DATA_FIELD_DEF(int32_t, resultCacheId);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGradKernel2ParamsOp, GroupNormGradKernel2Params)

BEGIN_TILING_DATA_DEF(GroupNormGradRegBaseTilingData)
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradBaseParams, gNGBaseParams);
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradReduceParams, gNGReduceParams);
TILING_DATA_FIELD_DEF_STRUCT(GroupNormGradKernel2Params, gNGKernel2Params);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad_101, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_102, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_103, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_104, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_105, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_201, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_202, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_203, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_204, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_205, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_301, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_302, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_303, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_304, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_305, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_401, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_402, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_403, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_404, GroupNormGradRegBaseTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_405, GroupNormGradRegBaseTilingData)

BEGIN_TILING_DATA_DEF(GroupNormGradEmptyTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNumDG);
TILING_DATA_FIELD_DEF(uint64_t, colsPerCoreDG);
TILING_DATA_FIELD_DEF(uint64_t, cols);
TILING_DATA_FIELD_DEF(uint32_t, ubSize);
TILING_DATA_FIELD_DEF(uint64_t, colsPerUBDG);
TILING_DATA_FIELD_DEF(uint64_t, coreUbBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, tailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreBlockCount);
TILING_DATA_FIELD_DEF(uint64_t, lastCoreTailUbCols);
TILING_DATA_FIELD_DEF(uint64_t, colsLastCoreDG);
TILING_DATA_FIELD_DEF(uint32_t, workspaceSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(GroupNormGrad_500, GroupNormGradEmptyTilingData)

// ---------------- c_per_g 模板（NG全载、CperG分核）tilingdata 组装 ----------------
// c_per_g_base：shape、require开关等公共量与各stage使用核数（kernel总体Init做派发守卫用）
BEGIN_TILING_DATA_DEF(c_per_g_base)
TILING_DATA_FIELD_DEF(int64_t, N);                     // N
TILING_DATA_FIELD_DEF(int64_t, C);                     // C
TILING_DATA_FIELD_DEF(int64_t, G);                     // G
TILING_DATA_FIELD_DEF(int64_t, C_per_g);               // CperG = C/G
TILING_DATA_FIELD_DEF(int64_t, HW);                    // H*W
TILING_DATA_FIELD_DEF(int32_t, ub_size);               // 平台UB大小（TBufPool预算）
TILING_DATA_FIELD_DEF(int32_t, dx_is_require);         // dx是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dgamma_is_require);     // dgamma是否需要计算
TILING_DATA_FIELD_DEF(int32_t, dbeta_is_require);      // dbeta是否需要计算
TILING_DATA_FIELD_DEF(uint32_t, stage1_used_core_num); // stage1使用的核数
TILING_DATA_FIELD_DEF(uint32_t, stage2_used_core_num); // stage2使用的核数
TILING_DATA_FIELD_DEF(uint32_t, stage3_used_core_num); // stage3使用的核数
TILING_DATA_FIELD_DEF(uint32_t, NG_align); // NG轴对齐大小（workspace布局与stage2共用，最小16保证b16行32B对齐）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(c_per_g_baseOp, c_per_g_base)

// c_per_g_stage1：reduce HW得到NC中间数据（ds/db），NC分核、HW全载
BEGIN_TILING_DATA_DEF(c_per_g_stage1)
TILING_DATA_FIELD_DEF(uint32_t, stage1_per_core);            // stage1主核处理NC数量
TILING_DATA_FIELD_DEF(uint32_t, stage1_tail_core);           // stage1尾核处理NC数量
TILING_DATA_FIELD_DEF(uint32_t, stage1_factor);              // stage1单次处理NC数量
TILING_DATA_FIELD_DEF(uint32_t, stage1_HW_align);            // stage1 HW轴对齐的大小（UB行pitch）
TILING_DATA_FIELD_DEF(uint32_t, stage1_dy_size);             // stage1 dy/x单buffer字节数（factor*HwAlign*T）
TILING_DATA_FIELD_DEF(uint32_t, stage1_binary_add_quotient); // HW>VLen时二分折叠长度
TILING_DATA_FIELD_DEF(uint32_t, stage1_binary_add_k);        // HW>VLen时二分折叠层数
TILING_DATA_FIELD_DEF(uint32_t, stage1_binary_add_last_num); // HW>VLen时二分折叠尾长
TILING_DATA_FIELD_DEF(uint32_t, stage1_binary_fold_size);    // HW>VLen时二分折叠临时空间字节数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(c_per_g_stage1Op, c_per_g_stage1)

// c_per_g_stage2：NC reduce成NG（sum1/sum2）+ dgamma中间量，NG全载、CperG分核
BEGIN_TILING_DATA_DEF(c_per_g_stage2)
TILING_DATA_FIELD_DEF(uint32_t, stage2_per_core);              // stage2主核处理CperG数量
TILING_DATA_FIELD_DEF(uint32_t, stage2_tail_core);             // stage2尾核处理CperG数量
TILING_DATA_FIELD_DEF(uint32_t, stage2_factor);                // stage2单次处理CperG数量
TILING_DATA_FIELD_DEF(uint32_t, stage2_factor_align);          // stage2 factor行pitch（元素，32B对齐）
TILING_DATA_FIELD_DEF(uint32_t, stage2_cache_buffer_count);    // stage2使用的cache数量
TILING_DATA_FIELD_DEF(uint32_t, stage2_main_core_basic_block); // stage2主核的折叠点索引
TILING_DATA_FIELD_DEF(uint32_t, stage2_tail_core_basic_block); // stage2尾核的折叠点索引
TILING_DATA_FIELD_DEF(uint32_t, stage2_main_result_cacheid);   // stage2主核的cache result索引
TILING_DATA_FIELD_DEF(uint32_t, stage2_tail_result_cacheid);   // stage2尾核的cache result索引
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(c_per_g_stage2Op, c_per_g_stage2)

// c_per_g_stage3：计算dx，CperG切分数据块
BEGIN_TILING_DATA_DEF(c_per_g_stage3)
TILING_DATA_FIELD_DEF(uint32_t, stage3_per_core);  // stage3主核处理数据块数量
TILING_DATA_FIELD_DEF(uint32_t, stage3_tail_core); // stage3尾核处理数据块数量
TILING_DATA_FIELD_DEF(uint32_t, stage3_factor);    // stage3单次处理CperG数量
TILING_DATA_FIELD_DEF(uint32_t, stage3_HW_align);  // stage3 HW轴对齐的大小（UB行pitch）
TILING_DATA_FIELD_DEF(uint32_t, stage3_dy_size);   // stage3 dy/x/dx单buffer字节数（factor*HwAlign*T）
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(c_per_g_stage3Op, c_per_g_stage3)

// c_per_g 模板tilingdata组装（stage4复用ra_reduce_common）
BEGIN_TILING_DATA_DEF(GroupNormGradCPerGTilingData)
TILING_DATA_FIELD_DEF_STRUCT(c_per_g_base, cPerGBase);
TILING_DATA_FIELD_DEF_STRUCT(c_per_g_stage1, cPerGStage1);
TILING_DATA_FIELD_DEF_STRUCT(c_per_g_stage2, cPerGStage2);
TILING_DATA_FIELD_DEF_STRUCT(c_per_g_stage3, cPerGStage3);
TILING_DATA_FIELD_DEF_STRUCT(ra_reduce_common, raReduceCommon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupNormGrad_601, GroupNormGradCPerGTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_602, GroupNormGradCPerGTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_603, GroupNormGradCPerGTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_604, GroupNormGradCPerGTilingData)
REGISTER_TILING_DATA_CLASS(GroupNormGrad_605, GroupNormGradCPerGTilingData)

struct GroupNormGradCompileInfo {
    int32_t totalCoreNum = 0;
    uint32_t sysWorkspaceSize = 0;
    uint64_t ubSizePlatForm = 0;
    uint32_t vectorLen = 0;
    uint32_t blockSize = 0;
    bool isRegBase{false};
};

struct TilingCalculationParameters {
    uint32_t tilingKey = -1;
    uint64_t n = 0;
    uint64_t c = 0;
    uint64_t hxw = 0;
    uint64_t g = 0;
    uint64_t nxg = 0;
    uint64_t channelPerGroup = 0;
    uint32_t taskNumPerCore = 0;
    uint32_t taskNumPerTailCore = 0;
    uint32_t tailCore = 0;
    uint32_t mode0UbCapGNum = 0;
    uint32_t mode1UbCapCNum = 0;
    uint32_t mode1UbIterCNum = 0;
    uint32_t mode1UbTailCNum = 0;
    uint32_t mode2UbCapacityEle = 0;
    uint32_t mode2UbIterationNum = 0;
    uint32_t mode2UbTailNum = 0;
    uint64_t workSpaceSize = 0;
    uint32_t stage2CoreUsed = 0;
    uint32_t castEleNum = 0;
    uint32_t tailCastNum = 0;
    uint32_t coreBatchParts = 0;
    uint32_t coreBatchPartsTailRepeat = 0;
    uint64_t repeatTime4Stage2 = 0;
    uint32_t coreNumUsed = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
};

// TilingKey 的 dtype 组合后缀，供各 regbase tiling 模板复用
enum class GNGDtypeKey : int { FLOAT_FLOAT = 1, HALF_HALF = 2, BF16_BF16 = 3, HALF_FLOAT = 4, BF16_FLOAT = 5 };

// regbase 各 tiling 模板共享的公共参数，由基类统一解析填充
struct ParamsGroupNormGrad {
    uint32_t coreNum = 0;                     // AIV 核数
    uint64_t ubSizePlatForm = 0;              // 平台 UB 大小
    uint32_t vectorLen = 0;                   // 矢量寄存器长度(fp32 元素数)
    uint32_t blockSize = 0;                   // UB 搬运对齐块大小
    uint32_t sysWorkspaceSize = 0;            // 系统 workspace 大小
    int64_t N = 0;                            // x/dy 的 N 维
    int64_t C = 0;                            // x/dy 的 C 维
    int64_t G = 0;                            // num_groups
    int64_t CPerG = 0;                        // C / G
    int64_t HxW = 1;                          // 空间维乘积
    ge::DataType tTypeStr = ge::DT_UNDEFINED; // T type: x, dy, dx
    ge::DataType uTypeStr = ge::DT_UNDEFINED; // U type: mean, rstd, gamma, dgamma, dbeta
    bool isRegBase = false;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
};

// group_norm_grad regbase 模板 tiling 公共基类：
// 仅内置公共参数 commonParams 与方法默认实现（参考 layer_norm_grad_v3 的 TilingBase 形态），
// 不内置任何模板私有成员；各 regbase tiling 模板（empty/mix 及后续新增）继承本类，
// 由注册路由机制按优先级调度
class GroupNormGradTilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit GroupNormGradTilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~GroupNormGradTilingBase() override = default;
    ParamsGroupNormGrad commonParams;

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（公共骨架，子类按需 override）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 2、获取平台信息（从 compileInfo 统一取值填充 commonParams）
    ge::graphStatus GetPlatformInfo() override;
    // 3、模板能力自判（默认恒 true，特殊条件场景由子类 override）
    bool IsCapable() override;
    // 4、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 5、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 6、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;
    // 公共输入校验（默认严格版：要求所有维度大于等于1；空tensor等宽松场景由子类 override）
    virtual ge::graphStatus InputCheck(gert::Shape& dyShape);
    // 公共参数校验（默认严格版；C为0等宽松场景由子类 override）
    virtual ge::graphStatus ParamsCheck();
};

// c_per_g 模板 tiling：NG全载、CperG分核的多核模板
// 覆盖范围：HW全载（单通道HW可入UB）；单核几乎不可能持有 CperG*HW（g_full_load不可行）；
//           NG<=64（否则CperG分核无意义，走mix模板）
// 计算划分4个stage：stage1 reduce HW得ds/db；stage2 NC reduce成NG + dgamma中间量；
//                   stage3 计算dx；stage4 NC reduce成C（复用ra_reduce_common）
class GroupNormGradCPerGTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradCPerGTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    // 1、获取INPUT/OUTPUT/ATTR信息（含HxW与require开关解析）
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、模板能力自判（g_full_load不可行 && HW可全载 && NG<=64）
    bool IsCapable() override;
    // 4、计算数据切分TilingData（4个stage）
    ge::graphStatus DoOpTiling() override;
    // 6、计算TilingKey（600 + dtype组合后缀）
    uint64_t GetTilingKey() const override;
    // 7、计算Workspace大小
    ge::graphStatus GetWorkspaceSize() override;
    // 8、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    uint32_t GetTypeSize(ge::DataType dtypeStr) const;
    void CalBinaryParams(int64_t reduceNum, int64_t& binaryQuotient, uint32_t& binaryK, uint32_t& binaryLastNum) const;
    ge::graphStatus Stage1Tiling();
    ge::graphStatus Stage2Tiling();
    ge::graphStatus Stage3Tiling();
    int64_t FindNearestPower2(const int64_t value) const;
    int64_t GetCacheID(const int64_t idx) const;
    bool Stage2FactorFeasible(const int64_t factor) const;
    void SetTilingData();
    void PrintTilingData() const;

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradCPerGTilingData tilingData;
    // shape派生量
    int64_t NxG_ = 0;
    int64_t NxC_ = 0;
    // stage1
    uint32_t stage1UsedCoreNum_ = 0;
    uint32_t stage1PerCore_ = 0;
    uint32_t stage1TailCore_ = 0; // 尾核处理的NC数量
    uint32_t stage1Factor_ = 0;
    uint32_t stage1HwAlign_ = 0;
    uint32_t stage1DySize_ = 0; // dy/x单buffer字节数（factor*HwAlign*T）
    uint32_t stage1BinaryAddQuotient_ = 0;
    uint32_t stage1BinaryAddK_ = 0;
    uint32_t stage1BinaryAddLastNum_ = 0;
    uint32_t stage1BinaryFoldSize_ = 0; // 二分折叠临时空间字节数
    // 公共
    uint32_t ubSize_ = 0;
    // stage2
    uint32_t stage2UsedCoreNum_ = 0;
    uint32_t stage2PerCore_ = 0;
    uint32_t stage2TailCore_ = 0; // 尾核处理的CperG数量
    uint32_t stage2Factor_ = 0;
    uint32_t stage2FactorAlign_ = 0; // factor行pitch（元素，32B对齐）
    uint32_t stage2NGAlign_ = 0;
    uint32_t stage2CacheBufferCount_ = 0;
    uint32_t stage2MainBasicBlock_ = 0;
    uint32_t stage2TailBasicBlock_ = 0;
    uint32_t stage2MainResultCacheId_ = 0;
    uint32_t stage2TailResultCacheId_ = 0;
    // stage3
    uint32_t stage3UsedCoreNum_ = 0;
    uint32_t stage3PerCore_ = 0;
    uint32_t stage3TailCore_ = 0; // 尾核处理的数据块数量
    uint32_t stage3Factor_ = 0;
    uint32_t stage3HwAlign_ = 0;
    uint32_t stage3DySize_ = 0; // dy/x/dx单buffer字节数（factor*HwAlign*T）
    // stage4（ra_reduce_common）
    ra_reduce_common raReduce_;
    uint32_t stage4CoreUsed_ = 0;
    uint32_t stage4Mode_ = 1;
    // workspace（float元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 600;
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_GROUPNORMGRAD_H
