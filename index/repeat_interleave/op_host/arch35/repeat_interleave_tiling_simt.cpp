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
 * \file repeat_interleave_tiling_simt.cpp
 * \brief RepeatInterleave SIMT(非连续输入) tiling 模板实现:
 *        RepeatInterleaveTilingKernelSimt 继承 RepeatInterleaveBaseTiling,
 *        与 Norm 模板并列注册, 由注册表按优先级选取(IsCapable 命中视图输入即走本模板, 不判 stride 连续性)
 */

#include "repeat_interleave_tiling_simt.h"
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace optiling {
namespace {
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t INT64_MAX_BOUND = std::numeric_limits<int64_t>::max();
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t THREAD_NUM_MAX = 2048;
constexpr int64_t SIMT_DCACHE_SIZE = 128 * 1024; // SIMT占用UB作DCache
constexpr int64_t CUMSUMUB_REPEATS_THRESHOLD = 8192; // UB 路由性能经验上限: repeats 字节数小于 8K 时冗余扫描更划算
constexpr int64_t CUMSUMUB_UB_RESERVED = 512; // UB 参数区/对齐等固定开销兜底
constexpr int64_t SIMT_UB_PARAM_BUF_NUM = 4;  // outStrides/outMagic/outShift/xStrides 四个参数 buffer
} // namespace

bool RepeatInterleaveTilingKernelSimt::IsCapable()
{
    return isView_ && rank_ >= 1 && rank_ <= REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM;
}

uint64_t RepeatInterleaveTilingKernelSimt::GetTilingKey() const
{
    // key = 宽度(bit0) × 路由(bit1): GM 档 301/302 由 apt 侧 CumSumExclusive 前置前缀和;
    // UB 档 303/304 本核扫描; 标量 repeats 无前缀和, 归入 UB 档(两类 apt 侧都直进主模板)
    if (isRepeatScalar_ != 0 || prefixInUb_ != 0) {
        return static_cast<uint64_t>(useInt64_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB_INT64 :
                                                 REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB);
    }
    return static_cast<uint64_t>(useInt64_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 :
                                             REPEAT_INTERLEAVE_SIMT_TILING_KEY);
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::GetWorkspaceSize()
{
    // 系统区(lib api workspace) + 用户区(32B 对齐; 元素宽度统一随 key: W=8B(key302)/4B(key301)):
    //   tensor repeats GM 路由: [prefix: M×W] [coreSum: cumSumCoreNum×W] [srcRowTab: R×W]
    //   tensor repeats UB 路由: [srcRowTab]  (前缀每核冗余驻 UB)
    //   标量 repeats / M==1: 无用户区(标量源行按 输出行÷r0 直算, 免表免同步; M==1 广播免引用)
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    int64_t repeatAxisDim = repeatAxisSize_;
    int64_t userSize = 0;
    srcRowTabOffset_ = 0;
    // 不变量 M==1 ⟹ isRepeatScalar_(CheckShape 限定 repeats 形状 ∈ {0 维, [1], [M]}),
    // 故 tensor repeats 必然 M>1, 用户区只由 isRepeatScalar_ 区分
    if (isRepeatScalar_ == 0) {
        int64_t idxBytes = useInt64_ ? sizeof(int64_t) : sizeof(int32_t);
        int64_t prefixSize = 0;
        int64_t coreSumSize = 0;
        if (prefixInUb_ == 0) { // GM 路由: CumSumExclusive 落 prefix/coreSum 区, coreSum 由 mergedDims[1]=M
            // 元素定位; DataCopyPad 与 SIMT 标量访存均免 32B 对齐, 与 Norm/Repeat 老路径裸拼接口径一致
            prefixSize = repeatAxisDim * idxBytes;
            coreSumSize = cumSumCoreNum_ * idxBytes;
        }
        // 与 GPU 参考实现对齐: PyTorch CUDA repeat_interleave 同样在 GM 物化"每个输出行的源行 id"表
        // (aten/src/ATen/native/cuda/Repeat.cu::compute_cuda_kernel 写 result_ptr[j] = i)。
        int64_t srcRowTabSize = totalRepeatSum_ * idxBytes;
        srcRowTabOffset_ = prefixSize + coreSumSize;
        userSize = prefixSize + coreSumSize + srcRowTabSize;
    }

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() + static_cast<uint64_t>(userSize);
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelSimt::DumpTilingInfo() { DumpSimtTilingInfo(); }

void RepeatInterleaveTilingKernelSimt::CalcOutStrides()
{
    // 输出行主序 strides: 输出形状 = 输入形状 axis 维替换为 R
    int64_t outDims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    for (int64_t k = 0; k < rank_; k++) {
        outDims[k] = (k == axis_) ? yShape_.GetDim(axis_) : inputShape_.GetDim(k);
    }
    outStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        outStrides_[k] = outStrides_[k + 1] * outDims[k + 1];
    }
}

void RepeatInterleaveTilingKernelSimt::CalcUseInt64()
{
    // 宽度单点决策: 任一可能超 int32 的量命中则整条 SIMT 路径升 int64(key302), V/RowT/IdxT 全宽。
    // 覆盖: 输出元素总数(输出下标; 亦蕴含 R——R 整除 totalOutSize, 其余维为 0 的空输出由 kernel
    // 整核空跑兜底, 前缀不计算)、源视图跨度(主拷贝偏移点积)、M(行表行号, 乘积/span 均不蕴含:
    // stride=0 视图 span 不随 M 增长)、tensor repeats 的 int64 dtype(避免 U=int64/V=int32 反向窄化);
    // int32 repeats 的 cast 场景由 isCumSumCast_ 在调用方按本结果强制(见 DoOpTiling)
    int64_t xSpan = 1;
    for (int64_t k = 0; k < rank_; k++) {
        xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
    }
    useInt64_ = (totalOutSize_ > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND) ||
                (inputShape_.GetDim(axis_) > INT32_MAX_BOUND) || (isRepeatScalar_ == 0 && repeatDtype_ == ge::DT_INT64);
}

void RepeatInterleaveTilingKernelSimt::UseOriginalView()
{
    simtRank_ = rank_;
    simtAxis_ = axis_;
    for (int64_t i = 0; i < REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM; ++i) {
        simtXStrides_[i] = xStrides_[i];
        simtOutStrides_[i] = outStrides_[i];
    }
}

bool RepeatInterleaveTilingKernelSimt::BuildMergedView()
{
    // 把视图折叠成 "axis 左侧块 + axis + axis 右侧块"。
    // 左侧和右侧各自独立合并，互不影响，因此不需要维护/调整 axis 下标。
    if (totalOutSize_ <= 0 || rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        return false;
    }

    struct DimEntry {
        int64_t dim;
        int64_t stride;
    };
    std::vector<DimEntry> leading;
    std::vector<DimEntry> trailing;
    for (int64_t i = 0; i < rank_; ++i) {
        if (i != axis_ && inputShape_.GetDim(i) == 1) {
            continue; // 非 axis 的 size-1 维对地址和元素数都没有贡献
        }
        DimEntry entry{inputShape_.GetDim(i), xStrides_[i]};
        if (i < axis_) {
            leading.push_back(entry);
        } else if (i > axis_) {
            trailing.push_back(entry);
        }
    }

    auto mergeAdjacent = [](std::vector<DimEntry>& dims) {
        std::vector<DimEntry> merged;
        for (const auto& entry : dims) {
            if (!merged.empty()) {
                auto& prev = merged.back();
                if (prev.stride > 0 && entry.stride > 0 && entry.dim > 0 &&
                    entry.stride <= INT64_MAX_BOUND / entry.dim && prev.stride == entry.stride * entry.dim) {
                    prev.dim *= entry.dim;
                    prev.stride = entry.stride;
                    continue;
                }
            }
            merged.push_back(entry);
        }
        dims.swap(merged);
    };
    mergeAdjacent(leading);
    mergeAdjacent(trailing);

    std::vector<DimEntry> entries;
    entries.reserve(leading.size() + 1 + trailing.size());
    entries.insert(entries.end(), leading.begin(), leading.end());
    const int64_t axisIdx = static_cast<int64_t>(entries.size());
    entries.push_back({repeatAxisSize_, xStrides_[axis_]});
    entries.insert(entries.end(), trailing.begin(), trailing.end());
    if (entries.size() > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        return false;
    }

    int64_t outProduct = 1;
    for (size_t i = 0; i < entries.size(); ++i) {
        const int64_t outDim = (static_cast<int64_t>(i) == axisIdx) ? totalRepeatSum_ : entries[i].dim;
        if (outDim <= 0 || outProduct > INT64_MAX_BOUND / outDim) {
            return false;
        }
        outProduct *= outDim;
    }
    if (outProduct != totalOutSize_) {
        return false;
    }

    simtRank_ = static_cast<int64_t>(entries.size());
    simtAxis_ = axisIdx;
    simtOutStrides_[simtRank_ - 1] = 1;
    for (int64_t i = simtRank_ - 2; i >= 0; --i) {
        const int64_t outDim = (i + 1 == axisIdx) ? totalRepeatSum_ : entries[i + 1].dim;
        simtOutStrides_[i] = simtOutStrides_[i + 1] * outDim;
    }
    for (int64_t i = 0; i < simtRank_; ++i) {
        simtXStrides_[i] = entries[i].stride;
    }
    return true;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::DoOpTiling()
{
    // rank 边界防御(aclnn 层已滤); M/R 均无上限(宽度单点决策后由 key301/302 承接)
    OP_CHECK_IF(rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                         "simt path only supports rank in [1, 4]"),
                return ge::GRAPH_FAILED);
    // UB 划分与 kernel SetLocalMemorySize 对齐(前缀和 CumSumExclusive 的 UB 预算取自该值)
    ubSize_ -= SIMT_DCACHE_SIZE;

    // 标量 repeats(0 维/单元素): 前缀和为仿射(本模板自有逻辑), 不走 CumSumExclusive
    isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
    repeatAxisSize_ = inputShape_.GetDim(axis_);
    totalRepeatSum_ = yShape_.GetDim(axis_);
    // 标量 repeats 的重复数由形状推得(R = M × r0, 同 Norm 的 repeatsCount_ 口径), 直接下发
    // tiling data, 免 kernel 每核搬运 repeats[0]; tensor 恒 -1(kernel 不消费)
    repeatsCount_ = (isRepeatScalar_ != 0) ? totalRepeatSum_ / repeatAxisSize_ : -1;

    CalcOutStrides();
    totalOutSize_ = 1;
    for (int64_t k = 0; k < rank_; k++) {
        totalOutSize_ *= yShape_.GetDim(k);
    }
    // threadNum=2048: 小M门控基准与扫描相位线程上限; kernel 侧各相位线程数按工作量自适应
    threadNum_ = THREAD_NUM_MAX;
    if (totalOutSize_ <= 0) {
        // 空输出: 单核空跑, 保证 kernel SyncAll 语义
        usedCoreNum_ = 1;
        formerCoreOutNum_ = 0;
        tailCoreOutNum_ = 0;
    } else {
        formerCoreOutNum_ = Ops::Base::CeilDiv(totalOutSize_, totalCoreNum_);
        usedCoreNum_ = Ops::Base::CeilDiv(totalOutSize_, formerCoreOutNum_);
        tailCoreOutNum_ = totalOutSize_ - formerCoreOutNum_ * (usedCoreNum_ - 1);
    }
    // 定宽先于前缀和 tiling: int32 repeats 命中 int64 宽度时按 cast(U=int32→V=int64)预算 UB
    CalcUseInt64();
    if (isRepeatScalar_ == 0) {
        isCumSumCast_ = (repeatDtype_ == ge::DT_INT32 && useInt64_);
        CumSumTiling(); // 前缀和相位字段(cumSum*) + cast 预算
    }

    // 前缀和 GM/UB 路由(cumsum 同款): 小 repeats 走 UB 每核冗余扫描, 大 repeats 走 CumSumExclusive
    // GM 多核分片; 标量 repeats 为仿射, 两者都不走。UB 门槛取两个上限的较小值:
    //   1) 按剩余 UB 反推的单核前缀容量(换芯片 UB 变小时自动收紧, 保证不越界);
    //   2) 8K 性能经验上限(UB 路线每核冗余扫描全量 M, M 过大不如 GM 多核分片划算)。
    prefixInUb_ = 0;
    maxPrefixByUb_ = 0;
    maxPrefixInUb_ = 0;
    if (isRepeatScalar_ == 0) {
        int64_t uBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
        int64_t vBytes = useInt64_ ? static_cast<int64_t>(sizeof(int64_t)) : static_cast<int64_t>(sizeof(int32_t));
        bool isCast = (repeatDtype_ == ge::DT_INT32 && useInt64_);
        // 每元素: repeats 源(U) + 扫描暂存(V); int32→int64 cast 另有独立前缀缓冲(V)
        int64_t perElemBytes = uBytes + vBytes + (isCast ? vBytes : 0);
        // kernel InitBuffer: 每个数据 buffer = CeilAlign(M * bytes, 32) + 32, 上界为 M * bytes + 63;
        // 4 个参数 buffer 各按 32B 对齐(TPipe InitBuffer 统一按 32B 向上取整)
        int64_t dataBufCnt = isCast ? 3 : 2;
        int64_t fixedUb = dataBufCnt * (ALIGN_32 + ALIGN_32 - 1) + SIMT_UB_PARAM_BUF_NUM * ALIGN_32;
        int64_t availUb = ubSize_ - fixedUb - CUMSUMUB_UB_RESERVED;
        maxPrefixByUb_ = (availUb > 0 && perElemBytes > 0) ? availUb / perElemBytes : 0;
        // -1 保持原 repeatsBytes < 8192 的严格边界
        int64_t maxPrefixByPerf = uBytes > 0 ? (CUMSUMUB_REPEATS_THRESHOLD - 1) / uBytes : 0;
        // 最小值保护: 容量上限与性能上限取 min, 任一不满足即落 GM 档
        maxPrefixInUb_ = std::min(maxPrefixByUb_, maxPrefixByPerf);
        prefixInUb_ = (repeatAxisSize_ <= maxPrefixInUb_) ? 1 : 0;
    }
    // 连续轴合并只改变下发给 kernel 的内部 rank/axis/strides，不改变算子输出 shape/M/R。
    // 合并失败时退回原始视图表示，保证功能不受影响。
    if (!BuildMergedView()) {
        UseOriginalView();
    }
    // CumSumExclusive 约定: coreSum 位于 workspace 元素偏移 mergedDims[1](= M)
    mergedDim_[0] = 0;
    mergedDim_[1] = repeatAxisSize_;
    mergedDim_[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH - 1] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::PostTiling()
{
    // 前缀和相位核数(cumSumCoreNum)可超过主拷贝核数(GM 路由); 多出的扫描核在主拷贝相位空转(见 kernel guard)
    int64_t blockDim = usedCoreNum_;
    if (isRepeatScalar_ == 0 && prefixInUb_ == 0 && cumSumCoreNum_ > blockDim) {
        blockDim = cumSumCoreNum_;
    }
    context_->SetBlockDim(blockDim);
    context_->SetLocalMemorySize(ubSize_);
    RepeatInterleaveTilingKernelDataSimt tilingDataSimt;
    OP_CHECK_IF(tilingDataSimt.GetDataSize() > context_->GetRawTilingData()->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "Tiling data capacity not enough."), return ge::GRAPH_FAILED);
    tilingDataSimt.set_cumSumCoreNum(cumSumCoreNum_);
    tilingDataSimt.set_cumSumNormalCoreRepeatsCount(cumSumNormalCoreRepeatsCount_);
    tilingDataSimt.set_cumSumTailCoreRepeatsCount(cumSumTailCoreRepeatsCount_);
    tilingDataSimt.set_cumSumNormalCoreLoops(cumSumNormalCoreLoops_);
    tilingDataSimt.set_cumSumTailCoreLoops(cumSumTailCoreLoops_);
    tilingDataSimt.set_cumSumNormalUbFactors(cumSumNormalUbFactors_);
    tilingDataSimt.set_cumSumNormalCoreTailUbFactors(cumSumNormalCoreTailUbFactors_);
    tilingDataSimt.set_cumSumTailCoreTailUbFactors(cumSumTailCoreTailUbFactors_);
    tilingDataSimt.set_mergedDims(mergedDim_);
    tilingDataSimt.set_usedCoreNum(usedCoreNum_);
    tilingDataSimt.set_formerCoreOutNum(formerCoreOutNum_);
    tilingDataSimt.set_tailCoreOutNum(tailCoreOutNum_);
    tilingDataSimt.set_threadNum(threadNum_);
    tilingDataSimt.set_rank(simtRank_);
    tilingDataSimt.set_axis(simtAxis_);
    tilingDataSimt.set_repeatAxisSize(repeatAxisSize_);
    tilingDataSimt.set_totalRepeatSum(totalRepeatSum_);
    tilingDataSimt.set_totalOutSize(totalOutSize_);
    tilingDataSimt.set_isRepeatScalar(isRepeatScalar_);
    tilingDataSimt.set_repeatsCount(repeatsCount_);
    tilingDataSimt.set_srcRowTabOffset(srcRowTabOffset_);
    tilingDataSimt.set_outStrides(simtOutStrides_);
    tilingDataSimt.set_xStrides(simtXStrides_);
    tilingDataSimt.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingDataSimt.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelSimt::DumpSimtTilingInfo()
{
    std::ostringstream info;
    info << "simt tiling: usedCoreNum: " << usedCoreNum_;
    info << ", formerCoreOutNum: " << formerCoreOutNum_;
    info << ", tailCoreOutNum: " << tailCoreOutNum_;
    info << ", threadNum: " << threadNum_;
    info << ", origRank: " << rank_;
    info << ", origAxis: " << axis_;
    info << ", rank: " << simtRank_;
    info << ", axis: " << simtAxis_;
    info << ", repeatAxisSize: " << repeatAxisSize_;
    info << ", broadcast: " << (repeatAxisSize_ == 1 ? 1 : 0);
    info << ", totalRepeatSum: " << totalRepeatSum_;
    info << ", totalOutSize: " << totalOutSize_;
    info << ", isRepeatScalar: " << isRepeatScalar_;
    info << ", repeatsCount: " << repeatsCount_;
    info << ", prefixInUb: " << prefixInUb_;
    info << ", maxPrefixByUb: " << maxPrefixByUb_;
    info << ", maxPrefixInUb: " << maxPrefixInUb_;
    info << ", cumSumCoreNum: " << cumSumCoreNum_;
    info << ", srcRowTabOffset: " << srcRowTabOffset_;
    info << ", outStrides: [" << simtOutStrides_[0] << " " << simtOutStrides_[1] << " " << simtOutStrides_[2] << " "
         << simtOutStrides_[3] << "]";
    info << ", xStrides: [" << simtXStrides_[0] << " " << simtXStrides_[1] << " " << simtXStrides_[2] << " "
         << simtXStrides_[3] << "]";
    info << ", origOutStrides: [" << outStrides_[0] << " " << outStrides_[1] << " " << outStrides_[2] << " "
         << outStrides_[3] << "]";
    info << ", origXStrides: [" << xStrides_[0] << " " << xStrides_[1] << " " << xStrides_[2] << " " << xStrides_[3]
         << "]";
    info << ", indexWidth: " << (useInt64_ ? 64 : 32);
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}

// priority 越小优先级越高: SIMT 模板优先匹配非连续视图输入, 未命中落回低优先级 Norm 模板
REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelSimt, 0);
} // namespace optiling
