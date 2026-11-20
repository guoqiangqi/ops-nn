/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * probe_tiling.h — 模板穿刺（probe_highperf_bf16_int64）TilingData
 *
 * 穿刺目标：TilingKey(mode=highPerf, dtype=bf16, idx=int64) 全链
 *   softmaxOptional 直通 → 更新链 → U 物化(bf16) → dgrad=U·weight / wgrad=U^T·input 双 GEMM
 *
 * 设计约束（DESIGN.md Design Contract）：
 *   - 自研 tiling 数据一律 plain struct（禁用 BEGIN_TILING_DATA_DEF / TILING_KEY_IS）；
 *   - 全部 int32 字段（含 2×TCubeTiling 逐字段拷贝），host/kernel 布局一致，字拷贝安全；
 *   - TCubeTiling 为 CANN 自有库结构（AscendC::tiling::TCubeTiling，经 kernel_tiling.h 尾部
 *     using 声明提升至全局），仅消费不自研。
 */

#ifndef PROBE_HIGHPERF_BF16_INT64_TILING_H
#define PROBE_HIGHPERF_BF16_INT64_TILING_H

#include <cstdint>
#include "adv_api/kernel_tiling.h"  // AscendC::tiling::TCubeTiling（文件尾 using 提升至全局 ::TCubeTiling）

struct ProbeTilingData {
    // ── 全局维度（spec.yaml shape 约束：BT ≥ 0、V ≥ 128、H ≥ 0）──
    int32_t bt;           // 样本 token 数
    int32_t v;            // 本卡词表分片大小
    int32_t h;            // 隐藏维
    int32_t maskBytes;    // targetMask 字节数 = ceil(bt/8)
    int32_t paddedBt;     // U/input 的 K 维零填充行数 = alignUp(bt, 128)，缓冲区按此分配
    // ── Vector 段（更新链 → U 物化，UB 单缓冲）──
    int32_t rb;           // 行方向 tile（16）
    int32_t cb;           // 列方向 tile（min(v,512)，保证整除 v 且 8 对齐）
    int32_t vecBlockNum;  // AIV block 数 = ceil(bt/rb)，blockIdx 即行 tile 序号
    // ── 双反向 GEMM 任务映射（blockIdx < dgradBlockCnt 为 dgrad 任务，否则 wgrad）──
    int32_t dgradMCnt;    // dgrad M 方向块数（M=bt）
    int32_t dgradNCnt;    // dgrad N 方向块数（N=h）
    int32_t dgradBlockCnt;
    int32_t wgradMCnt;    // wgrad M 方向块数（M=v）
    int32_t wgradNCnt;    // wgrad N 方向块数（N=h）
    int32_t wgradBlockCnt;
    int32_t rsv;          // 预留对齐
    // ── GEMM tiling（host 侧 matmul_tiling::MultiCoreMatmulTiling 生成 → 序列化拷入）──
    TCubeTiling dgradT;   // dgrad：M=bt N=h K=v（A=U 非转置，B=weight）
    TCubeTiling wgradT;   // wgrad：M=v N=h K=bt（A=U^T，isTransposeA=true 与模板 IS_TRANS 一致）
};

static_assert(sizeof(ProbeTilingData) % sizeof(int32_t) == 0,
    "ProbeTilingData must be int32-field aligned for word copy");

// GM tiling → stack 字拷贝（devkit matmul_high_performance 先例同款）
template <typename TilingType>
__aicore__ inline void ProbeCopyTiling(TilingType* tiling, __gm__ uint8_t* tilingGM)
{
    uint32_t* ptr = reinterpret_cast<uint32_t*>(tiling);
    auto tiling32 = reinterpret_cast<__gm__ uint32_t*>(tilingGM);
    for (uint32_t i = 0; i < sizeof(TilingType) / sizeof(uint32_t); i++, ptr++) {
        *ptr = *(tiling32 + i);
    }
}

#endif  // PROBE_HIGHPERF_BF16_INT64_TILING_H
