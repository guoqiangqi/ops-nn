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
 * \file chamfer_distance_tiling_arch35.cpp
 * \brief
 */
#include <cstring>
#include "error_util.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/arch35/chamfer_distance_tiling_data.h"

namespace optiling {
using namespace Ops::Base;

namespace {
constexpr uint32_t INPUT_XYZ1_IDX = 0;
constexpr uint32_t INPUT_XYZ2_IDX = 1;

constexpr int64_t DTYPE_LEN_B16 = 2; // float16 / bfloat16
constexpr int64_t DTYPE_LEN_FP32 = 4;

constexpr size_t XYZ_DIM_NUM = 3;
constexpr size_t DIM_COORD = 0; // 首维固定为 2(x/y 两个坐标平面)
constexpr size_t DIM_B = 1;
constexpr size_t DIM_N = 2;
constexpr int64_t COORD_NUM = 2;

// 被查集合每个点在 UB 里的占用: 原始 x/y(输入 dtype, fp16/bf16 在 VF 内随路转 fp32, 不另占缓冲)
// + 距离缓冲(fp32)。归约在 VF 内用寄存器完成, 不需要与段等长的 work 缓冲。
constexpr int64_t DIST_BUF_PER_POINT = DTYPE_LEN_FP32; // 段内平方距离
// 归约结果缓冲的个数: 最小值、下标各占一个独立 UB block
constexpr int64_t RED_BUF_NUM = 2;
// queryTile(查询点一次驻留 UB 的个数)不设 host 常量: 直接取平台 fp32 向量 lane 数
// (vlFp32_, Init 中经 GetVRegSize 取得), 与 kernel 的 VL_FP32 同源, 避免 host 记账与
// kernel 缓冲分配的 VL 口径漂移。经 tilingData 下发, kernel 不再自带常量。
constexpr int64_t DTYPE_LEN_INT32 = 4;
// SIMD/SIMT 共用的 dcache, 与参照算子一致预留
constexpr uint64_t SIMD_SIMT_DCACHE_SIZE = static_cast<uint64_t>(32 * 1024);
// 小 batch 路由护栏阈值。上板实测判据与数据见 perf2/bguard/护栏实施与复验.md §1 与
// perf2/kfix/系数标定与硬化.md(kfix 轮 dtype 维度):
// BatchLane 以 batch 为 lane 且按查询点分核, B 小时单核只覆盖少量 batch, 却要跑满整段
// n×n VF(lane 闲置 + 分核冗余)。实测 N>=16 的 BatchLane/legacy 交叉点随 N 在 B≈85..176,
// 取保守上界作护栏标定基准: B<阈值 强制 legacy, B>=阈值 才允许 BatchLane。
// 阈值随 AIV 核数缩放(检视 S-G1): BatchLane 每核关键路径 ∝ VL*n^2(与 B 无关), legacy
// 每核关键路径 ∝ B*n^2/AIV, 交叉点 B* ∝ AIV, 故
//   guardBatchLimit = CeilDiv(BATCH_LANE_GUARD_BATCH_LIMIT * coreNum_, BATCH_LANE_GUARD_REF_AIV)。
// 标定参考档 950PR-56AIV(56/UB216KB/VL64): bguard 轮 249 点粗栅格矩阵 + kfix 轮 3 dtype×
// 3 轮中位细栅格(步长 8)矩阵。kfix 轮逐 dtype 上包络(N>=16, N=32 孤立带除外):
//   fp32=144(B144:16,120:63,104:84,88:90,136:143) / fp16=144(144:16,112:63,96:84,88:90;
//   N=143 超 b16 budget=90 不可行) / bf16=136(136:16,104:63,96:84,88:90)。
// dtype 字节折扣结论: 无折扣——三 dtype 包络互相差 <=1 栅格步, b16 交叉点不晚于 fp32
// (b16 BatchLane 的 fp32 staging 开销被 legacy 同等的窄加载抵消), 故保留单一 K 常量,
// 不做 per-dtype 表。取 160 = max 包络 144 + 2 栅格步(16)保守余量: 偏高只丢 B∈[144,160)
// 的边际增益(ratio≈1.0, <=0.4μs), 不破任何用例下限。56 仅是标定参考档的 AIV 核数
// (公式分母), 不是运行时假设; 运行时 AIV 由 GetCoreNumAiv() 查询并参与缩放,
// 未标定 SocVersion 走默认 K 并 OP_LOGW(Init)。假设同 arch35 档位 VL=64 不变(仅按
// AIV 缩放, 若 VL 变化需重测标定)。参考档 AIV=56 时严格回到 160(行为零漂移),
// AIV=16/72 档分别约为 46/206。
// N 结构残留(单阈值护栏的覆盖极限, 如实记录): N=32 孤立带交叉点 ~512..768(bf16 512/
// fp32,fp16 768), B∈[160,~512) 仍走 BatchLane(慢 <=3.2x); N=20 交叉点 ~48(低于 N=16 的
// 144, BatchLane 反常地早反超), B∈[48,160) 被护栏压到 legacy(慢 <=2.6x)。两者均非 dtype
// 维度问题(kfix 轮三 dtype 同构), 彻底覆盖需"按 N 分段交叉点表", 不在本护栏范围。
// N<=15 时 BatchLane 在 B>=32 已不慢于 legacy(kfix 轮 N=8/12 交叉点 32/32/16, 三 dtype
// 一致), 护栏不作用, 避免把小 N 的微用例劣化。
constexpr int64_t BATCH_LANE_GUARD_BATCH_LIMIT = 160; // 950PR-56AIV 档实测标定(包络 144/144/136+余量)
constexpr int64_t BATCH_LANE_GUARD_REF_AIV = 56;      // 标定档 AIV 核数(参考档, 非运行时假设)
// N 适用下限是实测值(N<=15 时 BatchLane 已不慢于 legacy), 不随 AIV 缩放(小 N 区间两端
// 成本都按核内计, 与核数弱相关)。kfix 轮实测三 dtype 一致(N=8/12 交叉点均为低档
// 32/32/16~32, N=16 跳高档 144/144/136), 无需 per-dtype 表。16 恰等于本档 VL/4 属数值
// 巧合, 不得按 VL 推导; VL 或档位变化需重测该下限。
constexpr int64_t BATCH_LANE_GUARD_MIN_N = 16;
} // namespace

class ChamferDistanceTiling {
public:
    explicit ChamferDistanceTiling(gert::TilingContext* context) : context_(context) {};

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    ge::graphStatus CheckInput();
    ge::graphStatus CalUbSplit();
    void CalCoreSplit();
    void PrintTilingData();

    gert::TilingContext* context_ = nullptr;
    ChamferDistanceArch35TilingData* tilingData_{nullptr};

    int64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
    int64_t vlFp32_ = 0;
    int64_t ubBlockSize_ = 0;
    int64_t xyzDtypeLen_ = DTYPE_LEN_FP32;
    size_t sysWorkspaceSize_ = 0;
};

ge::graphStatus ChamferDistanceTiling::CheckInput()
{
    auto xyz1Desc = context_->GetInputDesc(INPUT_XYZ1_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xyz1Desc);
    auto xyz1Dtype = xyz1Desc->GetDataType();
    OP_CHECK_IF((xyz1Dtype != ge::DT_FLOAT && xyz1Dtype != ge::DT_FLOAT16 && xyz1Dtype != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "xyz1", ToString(xyz1Dtype).c_str(),
                                          "FLOAT, FLOAT16 or BF16"),
                return ge::GRAPH_FAILED);
    // dtype 只影响 UB 记账; 内核实例由 def 的 dtype profile 驱动(DTYPE_XYZ1), 不进 TilingKey
    xyzDtypeLen_ = (xyz1Dtype == ge::DT_FLOAT) ? DTYPE_LEN_FP32 : DTYPE_LEN_B16;

    auto xyz2Desc = context_->GetInputDesc(INPUT_XYZ2_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xyz2Desc);
    OP_CHECK_IF((xyz2Desc->GetDataType() != xyz1Dtype),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "xyz2", ToString(xyz2Desc->GetDataType()).c_str(),
                                          "the same as xyz1 dtype"),
                return ge::GRAPH_FAILED);

    auto xyz1Shape = context_->GetInputShape(INPUT_XYZ1_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xyz1Shape);
    auto storageShape = xyz1Shape->GetStorageShape();
    OP_CHECK_IF(
        (storageShape.GetDimNum() != XYZ_DIM_NUM),
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "xyz1", std::to_string(storageShape.GetDimNum()), "3"),
        return ge::GRAPH_FAILED);
    // 首维是坐标轴(x/y 两个平面), 不是点数; 见 01 §6.1
    OP_CHECK_IF((storageShape.GetDim(DIM_COORD) != COORD_NUM),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "xyz1",
                                                      Ops::Base::ToString(storageShape).c_str(),
                                                      "dim 0 must be 2 (x/y coordinate planes)"),
                return ge::GRAPH_FAILED);

    auto xyz2Shape = context_->GetInputShape(INPUT_XYZ2_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xyz2Shape);
    OP_CHECK_IF((xyz2Shape->GetStorageShape() != storageShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "xyz2",
                                                      Ops::Base::ToString(xyz2Shape->GetStorageShape()).c_str(),
                                                      "must be the same as xyz1 shape"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void ChamferDistanceTiling::CalCoreSplit()
{
    int64_t taskNum = tilingData_->taskNum;
    if (taskNum <= 0) {
        tilingData_->realCoreNum = 0;
        tilingData_->tasksPerCore = 0;
        tilingData_->tailTasks = 0;
        return;
    }
    int64_t useCoreNum = taskNum > coreNum_ ? coreNum_ : taskNum;
    int64_t tasksPerCore = Ops::Base::CeilDiv(taskNum, useCoreNum);
    int64_t realCoreNum = Ops::Base::CeilDiv(taskNum, tasksPerCore);
    tilingData_->tasksPerCore = tasksPerCore;
    tilingData_->realCoreNum = realCoreNum;
    tilingData_->tailTasks = taskNum - tasksPerCore * (realCoreNum - 1);
}

ge::graphStatus ChamferDistanceTiling::CalUbSplit()
{
    int64_t n = tilingData_->n;
    if (tilingData_->taskNum <= 0 || n <= 0) {
        tilingData_->colsPerChunk = vlFp32_;
        tilingData_->chunkNum = 0;
        tilingData_->queryTile = vlFp32_;
        return ge::GRAPH_SUCCESS;
    }

    // ===== dual-path 路由判定(host 侧; 与 kernel Process() 的 chunkNum_>1 分流逐字一致) =====
    // BatchLane UB 记账(逐 tile 固定 VL(平台 fp32 lane 数)行 lane, 与 kernel InitBuffer 口径一致):
    //   fp32: 查询/被查 4 块原始平面(4*4) + dist 出队(4) + idx 出队(4) = 24 字节/(lane*列)
    //   b16 : 原始 4 平面(4*2) + fp32 staging 4 块(4*4) + dist staging(4) + dist 出队(2) + idx 出队(4)
    //       = 34 字节/(lane*列)(下方公式按 38 记账, 含出队项保守余量)
    //   acc Spill 三块恒分配, 但单分片主路径 SPILL=false 从不解引用, kernel 侧按最小 UB
    //   block 3*BLOCK_SIZE 固定分配(非别名实参) → 与列宽无关的固定开销, 不进逐 lane*列 记账。
    constexpr int64_t ACC_BUF_NUM = 3;
    int64_t bytesPerLaneCol = 4 * xyzDtypeLen_ + DTYPE_LEN_FP32 + DTYPE_LEN_INT32;
    if (xyzDtypeLen_ != DTYPE_LEN_FP32) {
        bytesPerLaneCol += 4 * DTYPE_LEN_FP32 + DTYPE_LEN_FP32 + xyzDtypeLen_;
    }
    int64_t usable = static_cast<int64_t>(ubSize_) - ACC_BUF_NUM * static_cast<int64_t>(ubBlockSize_);

    // 路由判据: N 整段驻留 BatchLane 单分片可行(budget>=n) 且 UB 不处于低档(budget>=VL)
    // 且未命中下方小 batch 护栏 → chunkNum=1, kernel 走 BatchLane 单分片主路径(N 全驻留,
    // 调优子集 N<=6 的 83 条 174x 收益与全部既有单分片 PASS 形态保持原行为); 否则 →
    // chunkNum>=2, kernel 回退基线逐查询点路径(多分片 BatchLane 数据通路缺陷 F-B 与
    // 单 batch 挂起 F-A 全部绕开)。
    int64_t lanes = vlFp32_;
    int64_t budget = usable / (lanes * bytesPerLaneCol);
    // 小 batch 护栏(阈值与实测数据见文件头常量注释): 命中时跳过 BatchLane 早返回,
    // 落到下方 legacy 分片; 与 chunkNum 判据合并为单一不变量——kernel 仍只按
    // chunkNum>1 分流(host/kernel 判据单点一致)。
    // 阈值按 AIV 核数缩放(检视 S-G1): 160 为 56-AIV 档实测标定基准, 交叉点 ∝ AIV;
    // 参考档 coreNum_=56 时严格等于 160, 行为零漂移。
    int64_t guardBatchLimit =
        Ops::Base::CeilDiv(BATCH_LANE_GUARD_BATCH_LIMIT * coreNum_, BATCH_LANE_GUARD_REF_AIV);
    const bool forceLegacy = (tilingData_->b < guardBatchLimit) && (n >= BATCH_LANE_GUARD_MIN_N);
    // 低 UB 防御(检视 C 点): budget<VL 时 legacy 的 VL 级固定缓冲无法构造(下方 S-9 CHECK
    // 会显式报错), 故 BatchLane 选用条件要求 budget>=VL。当前 950PR 档实测 budget fp32=143 /
    // b16=90 均 >=64, 行为不变; 低 UB 档显式失败而非静默走未标定的 BatchLane 路径。
    if (budget >= n && budget >= vlFp32_ && !forceLegacy) {
        tilingData_->colsPerChunk = n;
        tilingData_->chunkNum = 1;
        tilingData_->queryTile = vlFp32_;
        return ge::GRAPH_SUCCESS;
    }

    // 路由前提显式化(检视 S-9): 进入本分支意味无法选 BatchLane(budget<n、命中护栏或
    // 低 UB 防御 budget<VL); 必须 budget>=VL 才能保证 AlignDown(n-1,VL)>=VL 使
    // chunkNum>=2。否则 gap 回抬会把 chunkNum 打回 1, 而 BatchLane 记账装不下 N →
    // kernel UB 越界。违反时显式报错, 不做隐式假设(低 UB 档由此显式失败, 不静默选路)。
    OP_CHECK_IF((budget < vlFp32_),
                OP_LOGE(context_->GetNodeName(), "BatchLane budget %ld < VL %ld (n=%ld), cannot keep chunkNum>=2",
                        budget, vlFp32_, n),
                return ge::GRAPH_FAILED);

    // ===== legacy 逐查询点路径(chunkNum>=2): 按基线 c5649e6838 的旧记账反解扫描段长 =====
    // colsPerChunk 兼作旧路径的被查集合分段长, 段尽可能大以最小化分段数(GM 访存与
    // 每段归约同步开销均随段数线性增长)。
    // 随被查点数线性增长的部分: 原始 x/y(输入 dtype) + 距离缓冲
    int64_t bytesPerPoint = COORD_NUM * xyzDtypeLen_ + DIST_BUF_PER_POINT;
    // 与被查点数无关的固定缓冲, 逐项对应 kernel legacy 分支的 InitBuffer, 不留 kernel
    // 自行决定的部分:
    //   queryXBuf + queryYBuf : VL * 输入 dtype 各一份
    //   outDistQue            : VL * 输入 dtype
    //   bestBuf               : VL * fp32
    //   bestIdxBuf + outIdxQue: VL * int32 各一份
    //   redMinBuf + redIdxBuf : 各一个 UB block
    int64_t fixedBuf = vlFp32_ * ((COORD_NUM + 1) * xyzDtypeLen_ + DTYPE_LEN_FP32 + 2 * DTYPE_LEN_INT32) +
                       RED_BUF_NUM * static_cast<int64_t>(ubBlockSize_);
    int64_t usableLegacy = static_cast<int64_t>(ubSize_) - fixedBuf;
    int64_t budgetLegacy = usableLegacy / bytesPerPoint;
    int64_t colsPerChunk = budgetLegacy / vlFp32_ * vlFp32_; // 向下取 VL 对齐(旧路径缓冲口径)
    if (colsPerChunk < vlFp32_) {
        colsPerChunk = vlFp32_;
    }
    // 路由不变量(行级): 本分支 N 已超 BatchLane 单分片容量, 但旧路径的段容量远大于
    // BatchLane 列容量, 存在"colsPerChunk>=n"的 gap 区间。chunkNum 是 kernel 侧
    // dual-path 的唯一分流依据, 不允许出现"chunkNum==1 而 BatchLane 记账装不下 N"的
    // 矛盾形态 —— gap 区间强制 VL 对齐二分(段长取 AlignDown(n-1, VL)), 保 chunkNum>=2。
    // (950 上 budget>=vlFp32 恒成立 ⇒ 进本分支必有 n>=vlFp32+1 ⇒ AlignDown(n-1)>=vlFp32;
    //   二分仅多一次每查询点的段归约同步, 181 条回退清单最薄性能余量 5.2x, 开销可忽略)
    if (colsPerChunk >= n) {
        colsPerChunk = (n - 1) / vlFp32_ * vlFp32_; // AlignDown(n-1, VL)
        if (colsPerChunk < vlFp32_) {
            colsPerChunk = vlFp32_;
        }
    }
    tilingData_->colsPerChunk = colsPerChunk;
    tilingData_->chunkNum = Ops::Base::CeilDiv(n, colsPerChunk);
    tilingData_->queryTile = vlFp32_;
    // 护栏命中且 n<=VL 时 legacy 单段即覆盖全 N, 段数=1 会被 kernel 分流回 BatchLane;
    // 以 chunkNum=2 作 legacy 路由标识, kernel 在空段(len<=0)处提前退出(见 nd.h 同名逻辑)。
    if (forceLegacy && tilingData_->chunkNum < 2) {
        tilingData_->chunkNum = 2;
    }
    return ge::GRAPH_SUCCESS;
}

void ChamferDistanceTiling::PrintTilingData()
{
    auto nodeName = context_->GetNodeName();
    OP_LOGD(nodeName, "ChamferDistance tiling: b=%ld n=%ld taskNum=%ld realCoreNum=%ld", tilingData_->b, tilingData_->n,
            tilingData_->taskNum, tilingData_->realCoreNum);
    OP_LOGD(nodeName, "ChamferDistance tiling: tasksPerCore=%ld tailTasks=%ld colsPerChunk=%ld chunkNum=%ld",
            tilingData_->tasksPerCore, tilingData_->tailTasks, tilingData_->colsPerChunk, tilingData_->chunkNum);
}

ge::graphStatus ChamferDistanceTiling::Init()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((coreNum_ <= 0), OP_LOGE(context_->GetNodeName(), "GetHardwareInfo failed, aivCoreNum %ld", coreNum_),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    sysWorkspaceSize_ = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    OP_CHECK_IF((ubSize_ <= SIMD_SIMT_DCACHE_SIZE),
                OP_LOGE(context_->GetNodeName(), "GetHardwareInfo failed, ubSize %lu", ubSize_),
                return ge::GRAPH_FAILED);
    ubSize_ -= SIMD_SIMT_DCACHE_SIZE;
    ubBlockSize_ = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    OP_CHECK_IF((ubBlockSize_ <= 0), OP_LOGE(context_->GetNodeName(), "GetUbBlockSize failed"),
                return ge::GRAPH_FAILED);
    vlFp32_ = static_cast<int64_t>(Ops::Base::GetVRegSize(context_)) / DTYPE_LEN_FP32;
    OP_CHECK_IF((vlFp32_ <= 0), OP_LOGE(context_->GetNodeName(), "GetVRegSize failed"), return ge::GRAPH_FAILED);
    // per-Soc 告警(kfix 轮): 下方护栏 K 的包络标定仅覆盖 950PR(SocVersion 实测枚举
    // ASCEND950, 56 AIV / UB 216KB / VL 64, 探针 stderr 证据 socEnum=4)。其他 SocVersion
    // 仍走默认 K(公式含 AIV 线性缩放), 但交叉点包络未在该档实测——告警提示重标定;
    // AIV 核数差异属公式内生的缩放维度, 不告警。
    if (ascendcPlatform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGW(context_->GetNodeName(),
                "ChamferDistance BatchLane guard K calibrated on Ascend950PR(56 AIV) only; current SocVersion=%d "
                "uncalibrated, default K with AIV scaling applies (envelope may differ, recalibrate if perf regresses)",
                static_cast<int>(ascendcPlatform.GetSocVersion()));
    }

    tilingData_ = context_->GetTilingData<ChamferDistanceArch35TilingData>();
    OP_CHECK_IF((tilingData_ == nullptr), OP_LOGE(context_->GetNodeName(), "get tilingdata ptr failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((memset_s(tilingData_, sizeof(ChamferDistanceArch35TilingData), 0,
                          sizeof(ChamferDistanceArch35TilingData)) != EOK),
                OP_LOGE(context_->GetNodeName(), "memset tilingdata failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ChamferDistanceTiling::DoTiling()
{
    OP_CHECK_IF((CheckInput() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CheckInput failed"),
                return ge::GRAPH_FAILED);

    auto xyz1Shape = context_->GetInputShape(INPUT_XYZ1_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, xyz1Shape);
    auto storageShape = xyz1Shape->GetStorageShape();
    tilingData_->b = storageShape.GetDim(DIM_B);
    tilingData_->n = storageShape.GetDim(DIM_N);
    tilingData_->taskNum = tilingData_->b * tilingData_->n;

    CalCoreSplit();
    OP_CHECK_IF((CalUbSplit() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CalUbSplit failed"),
                return ge::GRAPH_FAILED);
    PrintTilingData();

    context_->SetTilingKey(0); // 单一算法路径; dtype 由 def profile 驱动, 不进入 TilingKey
    // 空 tensor 时不进核, 但 blockDim 必须合法
    context_->SetBlockDim(tilingData_->realCoreNum > 0 ? tilingData_->realCoreNum : 1);
    context_->SetLocalMemorySize(ubSize_);
    // 本算子不使用系统 workspace(无跨核同步、无中间落盘), 只按平台要求预留框架自用部分
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = sysWorkspaceSize_;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4ChamferDistance(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ChamferDistanceTiling tilingImpl(context);
    if (tilingImpl.Init() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Tiling4ChamferDistance init failed.");
        return ge::GRAPH_FAILED;
    }
    if (tilingImpl.DoTiling() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Tiling4ChamferDistance do tiling failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParse4ChamferDistance(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE("ChamferDistance", "Tiling parse context is nullptr");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

struct ChamferDistanceCompileInfo {};

IMPL_OP_OPTILING(ChamferDistance)
    .Tiling(Tiling4ChamferDistance)
    .TilingParse<ChamferDistanceCompileInfo>(TilingParse4ChamferDistance);
} // namespace optiling
