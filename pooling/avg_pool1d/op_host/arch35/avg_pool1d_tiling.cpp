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
 * \file avg_pool1d_tiling.cpp
 * \brief Tiling implementation for avg_pool1d (MDE §3.2)
 */

/* ===========================================================================
 * 【文件整体说明】
 *
 * 本文件实现 avg_pool1d（一维平均池化）算子的 Tiling（切分）逻辑。
 *
 * 什么是 Tiling？
 *   Tiling 是 AscendC 算子开发中的一个关键环节。在算子真正运行到 NPU 上之前，
 *   框架需要根据"输入的形状（shape）"和"算子属性（attr）"计算出一系列切分参数，
 *   这些参数会被打包成 TilingData 结构体，传递给 kernel（在 NPU 上运行的核函数）。
 *   kernel 拿到这些参数后，就知道：要用几个核、每个核处理多少数据、输入的形状
 *   信息、池化窗口大小、步长、padding 等等。
 *
 * Tiling 的执行时机：
 *   Tiling 发生在"图编译阶段"（compile time），而不是"运行时"（runtime）。
 *   也就是说，当用户第一次调用这个算子时，框架会先编译图，编译过程中执行 Tiling
 *   函数计算出切分参数；之后真正执行时，kernel 直接使用这些参数。
 *   （注意：某些动态 shape 场景下 Tiling 也可能在运行时执行，但逻辑一致。）
 *
 * Tiling 与 InferShape 的区别：
 *   - InferShape（形状推导）：在图构建阶段，根据输入 shape 推导输出 shape。
 *     它只关心"输出的形状是什么"，不关心"怎么切分计算"。
 *     InferShape 在另一个文件（_infershape.cpp / _graph_infer.cpp）中实现。
 *   - Tiling（切分）：在编译阶段，根据输入 shape 和属性计算"核数划分、UB 内存分配、
 *     池化参数"等切分参数。它关心的是"如何在 NPU 上高效执行计算"。
 *   简单理解：InferShape 决定"输出长什么样"，Tiling 决定"怎么算"。
 *
 * 本文件包含以下主要部分：
 *   1. 常量定义：维度索引、维度上下限、padding 长度等约束常量
 *   2. 校验函数：ValidateDtype / ValidateShape / ValidateAttr / ValidateInputs
 *   3. 平台信息获取：GetPlatformInfo
 *   4. 形状与属性解析：ParseShapeAndAttrs
 *   5. 多核切分计算：ComputeCoreSplit
 *   6. Tiling 主函数：AvgPool1DTilingFunc
 *   7. TilingParse 回调：TilingParseForAvgPool1D
 *   8. 算子注册：IMPL_OP_OPTILING
 * ===========================================================================
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/avg_pool1d_tiling_data.h"
#include "../../op_kernel/arch35/avg_pool1d_tiling_key.h"
#include <string>

namespace optiling {

// ══ 命名常量（SE §2.2）════
// K_X_IDX：输入 x 在算子输入列表中的索引位置。
//   算子的输入可能有多个（如 x、bias 等），这里 x 是第 0 个输入，所以索引为 0。
constexpr int32_t K_X_IDX = 0;
// MIN_RANK：输入 x 的最小维度数（rank）。
//   avg_pool1d 处理的是一维池化，输入格式为 (N, C, L)，其中 N=批次、C=通道、L=长度。
//   所以至少需要 3 个维度。如果用户传入 2D 或 1D 张量，说明用法错误，需要拦截。
constexpr int64_t MIN_RANK = 3;       // SE §5.4: x rank >= 3 (3D 输入 (N, C, L))
// MAX_RANK：输入 x 的最大维度数。
//   AscendC 的 ND（N-Dimensional）格式最多支持 8 个维度。
//   超过 8D 的输入无法用 ND 格式表示，需要拦截。
constexpr int64_t MAX_RANK = 8;       // ND 格式维度上限 8D
// PAD_LIST_SIZE：padding 列表的期望长度。
//   一维池化只在 W（长度）方向做 padding，左右各一个值，所以 pads 列表长度必须为 2。
//   例如 pads=[1, 2] 表示左边补 1 个 0，右边补 2 个 0。
constexpr size_t PAD_LIST_SIZE = 2;   // SE §2.4: pads 长度必须为 2

// ══ 常量定义（MDE §3.2）════
// PER_CORE_MIN：每个核处理的最少元素数（下限）。
//   如果总元素数很少（比如只有 100 个），而芯片有 20 个核，直接均分每个核只分到 5 个元素，
//   核间调度开销反而大于计算收益。所以设定一个下限 1024，元素太少时少用核。
constexpr int64_t PER_CORE_MIN = 1024;
// DCACHE_SIZE：Data Cache（数据缓存）的大小，单位字节。
//   NPU 的 UB（Unified Buffer，统一缓冲区）中有一部分被预留给 Data Cache 使用，
//   这部分不能被算子使用。这里预留 32KB。
//   简单理解：UB 总空间里要先扣除这块"系统占用"，剩下的才是算子能用的。
constexpr uint32_t DCACHE_SIZE = 32 * 1024;
// STATIC_UB_ESTIMATE：静态 UB 内存预估。
//   指算子在编译时就能确定的、固定占用的 UB 内存大小。
//   本算子没有静态 UB 占用（所有 UB 分配都在运行时动态进行），所以为 0。
constexpr uint32_t STATIC_UB_ESTIMATE = 0;

/*!
 * \brief 算子编译期信息结构体（CompileInfo）。
 *
 * CompileInfo 是 TilingParse 回调函数用来存储"编译期需要保存的信息"的结构体。
 *   在图编译时，TilingParse 回调会被调用，它可以把一些信息存到 CompileInfo 中，
 *   供后续 Tiling 函数使用。
 *
 * 为什么这里是空结构体？
 *   本算子的 Tiling 完全依赖运行时的输入 shape 和属性，不需要在编译期保存任何
 *   额外信息。所以 CompileInfo 为空，TilingParse 回调也是空函数（直接返回成功）。
 *   但框架要求必须定义这个结构体（即使为空），因为 IMPL_OP_OPTILING 注册时
 *   需要指定 TilingParse 的模板参数类型。
 */
struct AvgPool1DCompileInfo {};

// ══ ValidateDtype（SE §2.2 Dtype 列 / §5.3 / §6.3）══
/*!
 * \brief 校验输入 x 的数据类型（dtype）是否合法。
 *
 * 校验了什么：
 *   检查输入 x 的 dtype 是否属于算子支持的类型集合 {float16, float32}。
 *   如果是其他类型（如 int8、int32 等），返回错误。
 *
 * 为什么需要校验：
 *   算子的 kernel 实现只针对 float16 和 float32 做了模板特化。
 *   如果用户传入了不支持的类型，kernel 在运行时会出错（类型不匹配）。
 *   在 Tiling 阶段提前校验，可以"快速失败"——在编译阶段就报错，
 *   而不是等到运行时才崩溃，便于开发者定位问题。
 *
 * \param context Tiling 上下文，提供访问输入描述、属性、平台信息的接口
 * \return ge::GRAPH_SUCCESS 校验通过；ge::GRAPH_FAILED 校验失败
 */
static ge::graphStatus ValidateDtype(gert::TilingContext* context)
{
    // 获取输入 x 的 Tensor 描述符（包含 dtype、shape、format 等信息）
    auto inputDesc = context->GetInputDesc(K_X_IDX);
    // 检查描述符指针是否为空（防御性编程）
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    // 从描述符中取出数据类型
    auto dtype = inputDesc->GetDataType();
    // SE §2.2: x dtype ∈ {float16, float32}
    // 如果 dtype 既不是 float16 也不是 float32，记录错误并返回失败
    // OP_CHECK_IF 宏：条件为真时执行第二个参数（这里是打日志），再执行第三个参数（返回失败）
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
            Ops::Base::ToString(dtype).c_str(), "dtype must be float16 or float32"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ══ ValidateShape（SE §5.4 ND改造: rank >= 3 / §6.3 L >= 0）══
/*!
 * \brief 校验输入 x 的形状（shape）是否合法。
 *
 * 校验了什么：
 *   1. 维度数（rank）必须 >= 3：因为输入格式为 (N, C, L)，至少 3 个维度
 *   2. 维度数（rank）必须 <= 8：ND 格式最多支持 8 维
 *   3. 最后一维 L 必须 >= 0：L=0 表示空 tensor（允许，输出也为空）；L<0 非法
 *
 * 为什么需要校验：
 *   - rank < 3：算子按 (N, C, L) 解析输入，维度不足会导致索引越界
 *   - rank > 8：ND 格式无法表示超过 8 维的张量
 *   - L < 0：维度长度不可能为负数，属于用户输入错误
 *   提前校验可以在编译阶段拦截非法输入，避免运行时崩溃。
 *
 * \param context Tiling 上下文
 * \return ge::GRAPH_SUCCESS 校验通过；ge::GRAPH_FAILED 校验失败
 */
static ge::graphStatus ValidateShape(gert::TilingContext* context)
{
    // 获取输入 x 的 shape 信息
    auto xShape = context->GetInputShape(K_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    // 获取存储形状（storage shape，即实际在内存中排列的形状）
    auto storageShape = xShape->GetStorageShape();
    // 获取维度数
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());
    // SE §5.4: x rank >= 3 (3D 输入 (N, C, L))
    OP_CHECK_IF(dimNum < MIN_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x",
            std::to_string(dimNum).c_str(), "rank must be >= 3"),
        return ge::GRAPH_FAILED);
    // ND 格式维度上限 8D
    OP_CHECK_IF(dimNum > MAX_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x",
            std::to_string(dimNum).c_str(), "rank must be <= 8 for ND format"),
        return ge::GRAPH_FAILED);
    // SE §6.3: L >= 0（空 tensor L=0 允许返回空输出，L < 0 需拦截）
    // 取最后一维的长度作为 L（池化方向）
    int64_t L = storageShape.GetDim(static_cast<size_t>(dimNum - 1));
    OP_CHECK_IF(L < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "L",
            std::to_string(L).c_str(), "L must be >= 0, L=0 is allowed for empty tensor"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ══ ValidateAttr（SE §2.4 算子属性）══
/*!
 * \brief 校验算子属性（attr）是否合法。
 *
 * 校验了什么：
 *   1. ksize（池化窗口大小）必须 >= 1：窗口大小至少为 1
 *   2. strides（步长）必须 >= 1：步长为 0 会导致死循环，必须拦截
 *   3. pads（填充列表）长度必须为 2：一维池化只有左右两个 padding 值
 *   4. pads 的每个元素必须 >= 0：padding 不能为负数
 *
 * 为什么需要校验：
 *   这些属性直接影响 kernel 的计算逻辑。如果属性非法（如 strides=0），
 *   kernel 运行时会出现死循环或除零错误。提前校验可以在编译阶段拦截问题。
 *
 * 属性在列表中的索引顺序（对应 _def.cpp 中的 ATTR 声明顺序）：
 *   索引 0: ksize
 *   索引 1: strides
 *   索引 2: pads（列表类型，用 ContinuousVector 表示）
 *   索引 3: ceil_mode（布尔值，是否向上取整）
 *   索引 4: count_include_pad（布尔值，除数是否包含 padding）
 *
 * \param context Tiling 上下文
 * \return ge::GRAPH_SUCCESS 校验通过；ge::GRAPH_FAILED 校验失败
 */
static ge::graphStatus ValidateAttr(gert::TilingContext* context)
{
    // 获取属性集合
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // ── 校验 ksize ──
    // 从属性列表索引 0 处读取 ksize（int64_t 类型指针）
    const auto* ksizePtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksizePtr);
    // SE §2.4: ksize >= 1
    OP_CHECK_IF(*ksizePtr < 1,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "ksize",
            std::to_string(*ksizePtr).c_str(), ">= 1"),
        return ge::GRAPH_FAILED);

    // ── 校验 strides ──
    // 从属性列表索引 1 处读取 strides
    const auto* stridesPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesPtr);
    // SE §2.4: strides >= 1（stride=0 报错）
    OP_CHECK_IF(*stridesPtr < 1,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "strides",
            std::to_string(*stridesPtr).c_str(), ">= 1"),
        return ge::GRAPH_FAILED);

    // ── 校验 pads ──
    // pads 是列表类型，用 gert::ContinuousVector 表示（连续内存的向量）
    const auto* padsVec = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsVec);
    // SE §2.4: pads 长度必须为 2
    OP_CHECK_IF(padsVec->GetSize() != PAD_LIST_SIZE,
        OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "pads",
            std::to_string(padsVec->GetSize()).c_str(), "2"),
        return ge::GRAPH_FAILED);
    // SE §2.4: pads 元素 >= 0
    // 从 ContinuousVector 中取出原始数据指针（int64_t 数组）
    const int64_t* pads = static_cast<const int64_t*>(padsVec->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);
    // 检查左右 padding 是否都 >= 0
    OP_CHECK_IF(pads[0] < 0 || pads[1] < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "pads",
            ("[" + std::to_string(pads[0]) + ", " + std::to_string(pads[1]) + "]").c_str(),
            "pads elements must be >= 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ══ ValidateInputs 调度器 ══
/*!
 * \brief 输入校验调度器——统一调用 dtype / shape / attr 三个校验子函数。
 *
 * 这个函数本身不做校验逻辑，只是按顺序调用三个校验子函数：
 *   1. ValidateDtype：校验数据类型
 *   2. ValidateShape：校验形状
 *   3. ValidateAttr：校验属性
 * 任一子函数失败则整体失败。
 *
 * 为什么要拆成调度器？
 *   职责分离：每个子函数只负责一类校验，代码更清晰、更容易维护。
 *   主函数（AvgPool1DTilingFunc）只需调用这一个调度器即可完成全部校验。
 *
 * \param context Tiling 上下文
 * \return ge::GRAPH_SUCCESS 全部校验通过；ge::GRAPH_FAILED 任一校验失败
 */
static ge::graphStatus ValidateInputs(gert::TilingContext* context)
{
    // 子函数内已有具体的 OP_LOGE_FOR_INVALID_* 错误信息，此处不再重复打印
    // OP_CHECK_IF：条件为真时执行 (void)0（什么都不做），再执行 return
    // 即：如果校验失败，直接返回 GRAPH_FAILED
    OP_CHECK_IF(ValidateDtype(context) != ge::GRAPH_SUCCESS, (void)0, return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateShape(context) != ge::GRAPH_SUCCESS, (void)0, return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateAttr(context) != ge::GRAPH_SUCCESS, (void)0, return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ══ DFX: 打印 TilingData 全部标量字段（仅 Debug 构建生效）══
/*!
 * \brief 打印 TilingData 的所有字段值（调试用途，DFX = Design for eXcellence）。
 *
 * 作用：
 *   在 Debug 构建模式下，将 TilingData 的所有标量字段值打印到日志中，
 *   便于开发者在调试时查看 Tiling 计算结果是否正确。
 *
 * 注意：
 *   OP_LOGD 是 Debug 级别日志，只在 Debug 构建时生效，Release 构建中会被编译去除，
 *   不影响性能。
 *
 * \param context Tiling 上下文（用于获取节点名等日志信息）
 * \param tiling 指向已填充好的 TilingData 结构体的指针
 */
static void DumpTilingData(gert::TilingContext* context, const AvgPool1dTilingData* tiling)
{
    // 打印所有 TilingData 字段：核数、总元素数、输入长度、输出长度、
    // 池化窗口、步长、左右 padding、是否计数 padding
    OP_LOGD(context,
        "AvgPool1dTilingData: needCoreNum=%d, totalOutputElements=%ld, L=%ld, L_out=%ld, "
        "ksize=%d, strides=%d, pad_left=%d, pad_right=%d, count_include_pad=%d",
        tiling->needCoreNum, tiling->totalOutputElements, tiling->L, tiling->L_out,
        tiling->ksize, tiling->strides, tiling->pad_left, tiling->pad_right,
        tiling->count_include_pad);
}

// ══ 获取平台信息 ══
/*!
 * \brief 获取 NPU 硬件平台信息（UB 大小、可用核数）。
 *
 * 获取了什么平台信息：
 *   1. coreNum：AI Vector 核（AIV）的数量。NPU 上有多个计算核，Tiling 需要
 *      知道有多少核可用，才能决定把数据切分成多少份。
 *   2. ubSize：UB（Unified Buffer，统一缓冲区）的总大小。UB 是 NPU 核上的
 *      高速缓存，Tiling 需要知道 UB 大小才能合理分配内存。
 *
 * 为什么需要平台信息：
 *   - 核数决定了多核切分策略：如果芯片有 20 个核，可以把数据分成 20 份并行计算
 *   - UB 大小决定了核内可用内存：kernel 在 UB 上分配临时缓冲区，Tiling 需要确保
 *     UB 够用，并把可用大小告诉框架（通过 SetLocalMemorySize）
 *
 * \param context Tiling 上下文
 * \param[out] ubSize 输出参数，返回 UB 总大小（字节）
 * \param[out] coreNum 输出参数，返回可用 AIV 核数
 * \return ge::GRAPH_SUCCESS 获取成功；ge::GRAPH_FAILED 获取失败（平台信息为空等）
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 从上下文获取平台信息指针（fe::PlatFormInfos 类型）
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    // 检查平台信息是否为空（极端情况下可能获取失败）
    OP_CHECK_IF(platformInfoPtr == nullptr,
        OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(context->GetNodeName(), "tiling",
            "platform_info", "null", "fail to get platform info"),
        return ge::GRAPH_FAILED);
    // 用平台信息指针构造 PlatformAscendC 对象，提供便捷的硬件查询接口
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    // 获取 AIV（AI Vector）核的数量
    coreNum = ascendcPlatform.GetCoreNumAiv();
    // 核数为 0 说明硬件异常，无法执行计算
    OP_CHECK_IF(coreNum == 0,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "coreNum",
            std::to_string(coreNum).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    // 获取 UB（Unified Buffer）的内存大小
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // UB 大小为 0 说明硬件异常
    OP_CHECK_IF(ubSize == 0,
        OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(context->GetNodeName(), "tiling",
            "ubSize", "0", "ubSize is 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ══ 计算 L_out（MDE §3.2 / SE §6.4）══
/*!
 * \brief 根据输入长度 L 和池化参数计算输出长度 L_out。
 *
 * 作用：
 *   avg_pool1d 的输出长度 L_out 取决于输入长度 L、窗口大小 ksize、步长 strides、
 *   padding（padLeft + padRight）和 ceil_mode（是否向上取整）。
 *
 * 计算公式：
 *   - floor 模式（ceil_mode=false）：L_out = (L + padLeft + padRight - ksize) / strides + 1
 *   - ceil 模式（ceil_mode=true）： L_out = (L + padLeft + padRight - ksize + strides - 1) / strides + 1
 *     ceil 模式中分子多了 (strides - 1)，利用整数除法向下取整的特性实现"向上取整"效果
 *
 * 特殊处理：
 *   1. L == 0（空输入）：直接返回 0（空输入产生空输出）
 *   2. pad_left > 0 时的尾部窗口裁剪：如果最后一个窗口完全落在 padding 区域
 *      （即 (L_out-1) * strides >= L + padLeft），说明这个窗口没有真实数据，
 *      应该去掉，L_out 减 1。这是 PyTorch 的标准行为。
 *   3. L_out < 0 保护：极端参数下可能算出负值，钳位到 0
 *
 * \param L 输入长度（最后一维大小）
 * \param ksize 池化窗口大小
 * \param strides 步长
 * \param padLeft 左侧 padding
 * \param padRight 右侧 padding
 * \param ceilMode 是否向上取整
 * \return 计算出的输出长度 L_out
 */
static int64_t ComputeLOut(int64_t L, int64_t ksize, int64_t strides,
    int64_t padLeft, int64_t padRight, bool ceilMode)
{
    // 空输入直接返回空输出
    if (L == 0) { return 0; }
    int64_t LOut;
    if (ceilMode) {
        // ceil 模式：向上取整。公式中 (strides - 1) 是"向上取整技巧"：
        //   对于整数除法 a/b，(a + b - 1) / b 等价于 ceil(a/b)
        LOut = (L + padLeft + padRight - ksize + strides - 1) / strides + 1;
    } else {
        // floor 模式：向下取整。整数除法天然向下取整
        LOut = (L + padLeft + padRight - ksize) / strides + 1;
    }
    // 尾部窗口裁剪：如果最后一个输出窗口的起始位置已经超过有效数据范围
    // (L_out - 1) * strides 是最后一个窗口的起始位置
    // L + padLeft 是去除右 padding 后的有效数据范围终点
    // 如果起始位置 >= 有效终点，说明最后窗口全在 padding 区，去掉它
    if (padLeft > 0 && (LOut - 1) * strides >= L + padLeft) {
        LOut -= 1;
    }
    // 防御性钳位：极端参数下 L_out 可能为负，钳位到 0
    if (LOut < 0) { LOut = 0; }
    return LOut;
}

// ══ 解析 shape 和属性，填充 TilingData ══
/*!
 * \brief 解析输入 shape 和算子属性，将结果填充到 TilingData 结构体中。
 *
 * 作用：
 *   这是 Tiling 的核心解析函数。它从上下文中读取输入 shape 和所有算子属性，
 *   经过计算后，把 kernel 需要的所有参数写入 TilingData 结构体。
 *
 * 解析过程：
 *   1. 从输入 shape 中提取 L（最后一维，池化方向长度）和 NC（前面所有维度的乘积）
 *   2. 从属性中读取 ksize、strides、pads、ceil_mode、count_include_pad
 *   3. 调用 ComputeLOut 计算输出长度 L_out
 *   4. 计算总输出元素数 = NC * L_out
 *   5. 将所有参数写入 TilingData 的对应字段
 *
 * TilingData 各字段含义：
 *   - L：输入的池化方向长度（即输入最后一维的大小）
 *   - L_out：输出的池化方向长度（经池化后的长度）
 *   - totalOutputElements：输出总元素数 = NC * L_out（用于多核切分）
 *   - ksize：池化窗口大小
 *   - strides：池化步长
 *   - pad_left：左侧 padding 大小
 *   - pad_right：右侧 padding 大小
 *   - count_include_pad：除数是否包含 padding（0=不包含，1=包含）
 *
 * 关于 NC 的解释：
 *   输入 shape 为 (N, C, L) 或更高维 (..., L)。NC = 前面所有维度的乘积。
 *   例如 shape=(2, 3, 10)，则 NC = 2*3 = 6，L = 10。
 *   NC 表示有多少个"独立的池化序列"——每个序列独立做一维池化。
 *
 * \param context Tiling 上下文
 * \param[out] tiling 指向 TilingData 结构体的指针，解析结果写入此处
 * \return ge::GRAPH_SUCCESS 解析成功；ge::GRAPH_FAILED 解析失败
 */
static ge::graphStatus ParseShapeAndAttrs(gert::TilingContext* context, AvgPool1dTilingData* tiling)
{
    // ── 第一步：解析输入 shape ──
    auto xShape = context->GetInputShape(K_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto storageShape = xShape->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(storageShape.GetDimNum());

    // L = 最后一维（池化方向的长度）
    // 例如 shape=(2, 3, 10)，dimNum=3，L = 第 2 维（索引从 0 开始）= 10
    int64_t L = storageShape.GetDim(static_cast<size_t>(dimNum - 1));
    // 将 L 写入 TilingData，kernel 需要它来计算窗口内数据的有效范围
    tiling->L = L;

    // NC = 前面所有维度的乘积（即"有多少个独立的池化序列"）
    // 例如 shape=(2, 3, 10)，NC = 2 * 3 = 6，表示有 6 个长度为 10 的序列要做池化
    int64_t nc = 1;
    for (int64_t i = 0; i < dimNum - 1; i++) {
        nc *= storageShape.GetDim(static_cast<size_t>(i));
    }

    // ── 第二步：读取算子属性 ──
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    // ksize：池化窗口大小（属性索引 0）
    int64_t ksize = *attrs->GetAttrPointer<int64_t>(0);
    // strides：池化步长（属性索引 1）
    int64_t strides = *attrs->GetAttrPointer<int64_t>(1);
    // pads：padding 列表（属性索引 2，ContinuousVector 类型）
    const auto* padsVec = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsVec);
    // 从 ContinuousVector 取出 int64_t 数组，pads[0]=左 padding，pads[1]=右 padding
    const int64_t* pads = static_cast<const int64_t*>(padsVec->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);
    int64_t padLeft = pads[0];
    int64_t padRight = pads[1];

    // ceil_mode：是否向上取整（属性索引 3，bool 类型）
    // 如果属性不存在（某些场景可能省略），默认 false（floor 模式）
    const auto* ceilModePtr = attrs->GetAttrPointer<bool>(3);
    bool ceilMode = (ceilModePtr != nullptr) ? *ceilModePtr : false;

    // count_include_pad：除数是否包含 padding（属性索引 4，bool 类型）
    // true：除数 = 窗口大小 ksize（包含 padding 的零）
    // false：除数 = 窗口中真实数据的个数（不包含 padding）
    const auto* cipPtr = attrs->GetAttrPointer<bool>(4);
    bool countIncludePad = (cipPtr != nullptr) ? *cipPtr : false;

    // ── 第三步：计算输出长度并填充 TilingData ──
    // 调用 ComputeLOut 计算输出长度 L_out
    int64_t LOut = ComputeLOut(L, ksize, strides, padLeft, padRight, ceilMode);
    // 写入输出长度
    tiling->L_out = LOut;
    // 写入总输出元素数 = NC * L_out
    // 这个值用于多核切分：把它除以核数就得到每个核处理的元素数
    tiling->totalOutputElements = nc * LOut;
    // 写入池化参数（转为 int32_t 节省 TilingData 传输带宽）
    tiling->ksize = static_cast<int32_t>(ksize);
    tiling->strides = static_cast<int32_t>(strides);
    tiling->pad_left = static_cast<int32_t>(padLeft);
    tiling->pad_right = static_cast<int32_t>(padRight);
    // bool 转 int（0 或 1），便于 kernel 中整数比较
    tiling->count_include_pad = countIncludePad ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

// ══ 核数切分（MDE §2.1 两步法）══
/*!
 * \brief 多核切分计算——决定使用多少个核来并行处理数据。
 *
 * 用通俗语言解释"两步法"逻辑：
 *
 * 问题：我们有 totalOutputElements 个输出元素要计算，芯片有 coreNum 个核。
 *       应该用几个核？每个核处理多少元素？
 *
 * 两步法逻辑：
 *   第一步（初步均分）：假设所有核都用上，计算每个核分到多少元素。
 *     perCoreElements = totalOutputElements / coreNum（向上取整）
 *     例如：10000 个元素，20 个核 → 每核 500 个元素
 *
 *   第二步（保底调整）：如果每核元素太少（< PER_CORE_MIN = 1024），
 *     说明数据量太少，用全部核不划算（核间调度开销 > 计算收益）。
 *     于是把每核元素量提到下限 1024，再反推需要多少核。
 *     needCoreNum = totalOutputElements / 1024（向上取整）
 *     例如：100 个元素，20 个核 → 每核本应 5 个，但太少 → 设为 1024
 *           → needCoreNum = 100 / 1024 = 1（向上取整）→ 只用 1 个核
 *
 *   最后做上界保护：needCoreNum 不能超过芯片总核数 coreNum。
 *
 * 结果写入 tiling->needCoreNum，后续会通过 SetBlockDim 设置给框架。
 *
 * 特殊情况：totalOutputElements <= 0（空输出）时，只用 1 个核（kernel 会直接返回）。
 *
 * \param[in,out] tiling TilingData 指针，读取 totalOutputElements，写入 needCoreNum
 * \param coreNum 芯片可用核数（来自 GetPlatformInfo）
 */
static void ComputeCoreSplit(AvgPool1DTilingData* tiling, int64_t coreNum)
{
    int64_t totalOutputElements = tiling->totalOutputElements;
    // 空输出：只用 1 个核，kernel 内部检测到 totalOutputElements <= 0 会直接返回
    if (totalOutputElements <= 0) {
        tiling->needCoreNum = 1;
        return;
    }
    // ── 第一步：初步均分 ──
    // 向上取整除法：(a + b - 1) / b 等价于 ceil(a / b)
    // 假设所有核都用，计算每核应分到的元素数
    int64_t perCoreElements = (totalOutputElements + coreNum - 1) / coreNum;
    // ── 第二步：保底调整 ──
    // 如果每核元素太少（< 1024），减少核数以避免"核多数据少"的浪费
    if (perCoreElements < PER_CORE_MIN) {
        perCoreElements = PER_CORE_MIN;
    }
    // 反推实际需要的核数 = 总元素数 / 每核元素数（向上取整）
    int64_t needCoreNum = (totalOutputElements + perCoreElements - 1) / perCoreElements;
    // 上界保护：不能超过芯片总核数
    if (needCoreNum > coreNum) { needCoreNum = coreNum; }
    // 下界保护：至少用 1 个核
    if (needCoreNum <= 0) { needCoreNum = 1; }
    // 写入 TilingData（转为 int32_t 节省带宽）
    tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
}

// ══ Tiling 主函数 ══
/*!
 * \brief avg_pool1d 的 Tiling 主函数——编排整个 Tiling 流程。
 *
 * 这是框架调用的入口函数。它按以下 8 个步骤完成 Tiling：
 *
 *   步骤 1：校验输入（dtype + shape + attr）
 *     调用 ValidateInputs，如果校验失败直接返回错误。
 *
 *   步骤 2：获取平台信息（核数 + UB 大小）
 *     调用 GetPlatformInfo，获取硬件的可用核数和 UB 大小。
 *
 *   步骤 3：获取 TilingData 并清零
 *     从上下文获取 TilingData 缓冲区指针，用 memset_s 清零，
 *     确保没有残留的脏数据。
 *
 *   步骤 4：解析 shape 和属性
 *     调用 ParseShapeAndAttrs，从输入和属性中提取所有参数，
 *     填充到 TilingData 中。
 *
 *   步骤 5：多核切分
 *     调用 ComputeCoreSplit，根据总元素数和核数计算需要使用多少核。
 *
 *   步骤 6：DFX 日志
 *     在 Debug 模式下打印 TilingData 的所有字段值，便于调试。
 *
 *   步骤 7：workspace 分配
 *     设置系统 workspace 大小（框架内部 API 使用的 workspace）。
 *     本算子不需要用户 workspace（没有中间数据需要临时存储）。
 *
 *   步骤 8：设置 BlockDim、LocalMemory、TilingKey
 *     - SetBlockDim：设置启动多少个核（= needCoreNum）
 *     - SetLocalMemorySize：设置每个核可用的 UB 大小（总 UB - DCACHE - 静态占用）
 *     - SetTilingKey：设置 TilingKey（编码场景模式，供 kernel 选择分支）
 *
 * \param context Tiling 上下文，框架传入，包含输入、属性、平台信息等
 * \return ge::GRAPH_SUCCESS Tiling 成功；ge::GRAPH_FAILED Tiling 失败
 */
static ge::graphStatus AvgPool1DTilingFunc(gert::TilingContext* context)
{
    // 打印 Info 级别日志，标记 Tiling 开始执行
    OP_LOGI(context->GetNodeName(), "AvgPool1DTiling is running");

    // ── 步骤 1：校验输入 ──
    // 调用校验调度器，检查 dtype、shape、attr 是否合法
    // 子函数内已有具体的 OP_LOGE_FOR_INVALID_* 错误信息
    OP_CHECK_IF(ValidateInputs(context) != ge::GRAPH_SUCCESS, (void)0, return ge::GRAPH_FAILED);

    // ── 步骤 2：获取平台信息 ──
    // ubSize：UB 总大小（字节），后续用于计算可用 UB
    // coreNum：可用核数，后续用于多核切分
    // 子函数内已有具体的 OP_LOGE_FOR_INVALID_* 错误信息
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        (void)0, return ge::GRAPH_FAILED);

    // ── 步骤 3：获取 TilingData 并清零 ──
    // 从上下文获取 TilingData 缓冲区指针（框架预分配的内存）
    AvgPool1DTilingData* tiling = context->GetTilingData<AvgPool1dTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    // 用 memset_s 将 TilingData 全部清零
    // 防止缓冲区中有残留的脏数据影响后续计算
    OP_CHECK_IF(memset_s(tiling, sizeof(AvgPool1dTilingData), 0, sizeof(AvgPool1dTilingData)) != EOK,
        OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(context->GetNodeName(), "tiling",
            "memset_s", "failed", "set tiling data error"),
        return ge::GRAPH_FAILED);

    // ── 步骤 4：解析 shape 和属性 ──
    // 从输入 shape 和属性中提取所有参数，填充到 TilingData
    OP_CHECK_IF(ParseShapeAndAttrs(context, tiling) != ge::GRAPH_SUCCESS,
        (void)0, return ge::GRAPH_FAILED);

    // ── 步骤 5：核数切分 ──
    // 根据总元素数和可用核数，计算实际需要使用多少核
    ComputeCoreSplit(tiling, coreNum);

    // ── 步骤 6：DFX 日志 ──
    // 在 Debug 模式下打印 TilingData 的所有字段值
    DumpTilingData(context, tiling);

    // ── 步骤 7：workspace 分配 ──
    // workspace 是 NPU 上的全局内存（GM），用于存储算子运行时的中间数据。
    // 本算子不需要用户 workspace（所有计算都在 kernel 内完成，无中间数据落盘），
    // 只需设置系统 workspace（框架内部 API 使用的空间）。
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    // 获取系统 API 所需的 workspace 大小
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // 向上下文申请 1 个 workspace 槽位
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    // 设置 workspace[0] 的大小为系统 workspace 大小
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);

    // ── 步骤 8：设置 BlockDim、LocalMemory、TilingKey ──
    // SetBlockDim：设置启动多少个核（block）。
    //   needCoreNum 是 ComputeCoreSplit 算出的实际核数，框架会启动这么多核。
    context->SetBlockDim(tiling->needCoreNum);
    // 检查 UB 是否足够：UB 总大小必须 > DCACHE + 静态占用
    // 如果不够，说明硬件配置异常，报错
    OP_CHECK_IF(ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE,
        OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(context->GetNodeName(), "tiling",
            "ubSize", std::to_string(ubSize).c_str(), "ubSize too small"),
        return ge::GRAPH_FAILED);
    // SetLocalMemorySize：设置每个核可用的 UB 大小。
    //   可用 UB = 总 UB - DCACHE 预留 - 静态 UB 预估
    //   告诉框架和 kernel：每个核上有这么多 UB 可以用
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    // SetTilingKey：设置 TilingKey，用于 kernel 选择执行分支。
    //   TilingKey 编码"场景模式"，本算子只有默认场景（AVG_POOL1D_SCH_MODE_DEFAULT）。
    //   GET_TPL_TILING_KEY 宏将枚举值转为框架需要的 uint64_t 格式。
    context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(AVG_POOL1D_SCH_MODE_DEFAULT)));

    // 打印 Tiling 完成日志，包含关键结果
    OP_LOGI(context->GetNodeName(), "AvgPool1DTiling done, needCoreNum=%d, totalOutputElements=%ld, L_out=%ld",
        tiling->needCoreNum, tiling->totalOutputElements, tiling->L_out);
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief TilingParse 回调函数——编译期信息解析。
 *
 * 为什么是空函数：
 *   TilingParse 是框架在图编译阶段调用的回调函数，用于从编译上下文中提取信息
 *   并保存到 CompileInfo 结构体中，供后续 Tiling 函数使用。
 *
 *   本算子的 Tiling 完全依赖运行时的输入 shape 和属性（在 AvgPool1DTilingFunc 中
 *   通过 context->GetInputShape / GetAttrs 获取），不需要在编译期保存任何额外信息。
 *   因此：
 *     - CompileInfo 结构体为空（struct AvgPool1DCompileInfo {}）
 *     - TilingParseForAvgPool1D 为空函数（直接返回成功）
 *
 *   但框架要求必须注册这个回调（IMPL_OP_OPTILING 中必须包含 .TilingParse<>()），
 *   否则算子注册不完整，编译会报错。所以即使为空，也必须存在。
 *
 * \param context TilingParse 上下文（本函数未使用，用 [[maybe_unused]] 标注避免编译警告）
 * \return ge::GRAPH_SUCCESS 固定返回成功
 */
static ge::graphStatus TilingParseForAvgPool1D([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

/* ===========================================================================
 * 【算子注册】
 *
 * IMPL_OP_OPTILING 宏：向框架注册 avg_pool1d 算子的 Tiling 实现。
 *
 * 注册含义：
 *   框架在编译图时，遇到 AvgPool1d 算子节点，需要知道该调用哪个函数来做 Tiling。
 *   IMPL_OP_OPTILING 就是把这个映射关系注册到框架中：
 *     "遇到 AvgPool1d 算子 → 调用 AvgPool1DTilingFunc 做 Tiling"
 *
 * 注册内容（三段式，缺一不可）：
 *   1. IMPL_OP_OPTILING(AvgPool1d)
 *      指定算子名称（必须与 _def.cpp 中 REG_OP 的名称一致，这里是 PascalCase 的 AvgPool1d）
 *
 *   2. .Tiling(AvgPool1DTilingFunc)
 *      注册 Tiling 主函数。框架编译图时调用此函数计算切分参数。
 *
 *   3. .TilingParse<AvgPool1DCompileInfo>(TilingParseForAvgPool1D)
 *      注册 TilingParse 回调函数，并指定 CompileInfo 类型。
 *      即使 TilingParseForAvgPool1D 是空函数，也必须注册，
 *      否则框架认为算子 Tiling 注册不完整。
 *
 * 注意：
 *   - 算子名 AvgPool1d 是 PascalCase（首字母大写），与 REG_OP 定义一致
 *   - 函数名 AvgPool1DTilingFunc 是开发者自定义的，不需要跟算子名完全一样
 * ===========================================================================
 */
IMPL_OP_OPTILING(AvgPool1d)
    .Tiling(AvgPool1DTilingFunc)
    .TilingParse<AvgPool1DCompileInfo>(TilingParseForAvgPool1D);

}  // namespace optiling
