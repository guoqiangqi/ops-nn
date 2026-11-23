/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// Conv3Dv2Probe tiling 结构(host 与 kernel 共用, 纯 POD)
// 每核独立数据区(按 blockIdx 切片), 一次 launch 全核并行, host 侧输出逐核健康矩阵.

#ifndef CONV3DV2_PROBE_TILING_H
#define CONV3DV2_PROBE_TILING_H

#include <cstdint>

/* ---------------- 探针 0: DMA 环回 ---------------- */
constexpr uint32_t DMA_TILE_ELEMS = 4096;   // 每核 int8 元素数(4096B, 满足 DataCopyPad 32B 对齐)

/* ---------------- 探针 1: Vector dequant 链 ---------------- */
// 每核 64 行 x 64 列 int32 输入 -> Cast fp32 -> Mul(scale 广播) -> Add(bias) -> Cast fp16
constexpr uint32_t DQ_ROWS = 64;
constexpr uint32_t DQ_COLS = 64;
constexpr uint32_t DQ_TILE_ELEMS = DQ_ROWS * DQ_COLS;  // 4096 个 int32

/* ---------------- 探针 2/3/4: Cube 链(分层观测) ---------------- */
// int8 A[M,K] x B[N,K]^T -> int32 C[M,N], 单分形最小验证: m/n=16(块对齐), k=32(int8 k0 对齐)
// A 区=[m=16][k=32] 行主序, B 区=[n=16][k=32] 行主序(B 以 n x k 存放), C 区=[m=16][n=16] int32
constexpr uint32_t MM_M = 16;
constexpr uint32_t MM_N = 16;
constexpr uint32_t MM_K = 32;

/* 探针分层语义(控制变量, 见 README 诊断矩阵):
 *   case2 cube_mmad     : A/B 均任意 -> 全链(装载+乘累加+搬出), golden = 整数 matmul
 *   case3 cube_load_echo: B=单位矩阵 -> Mmad 退化为恒等读出(C=A), 观测 LoadData 装载+Fixpipe 搬出
 *   case4 nd2nz_load    : 同 case3 但 A 的 GM->L1 改走 Nd2Nz 硬件布局转换, 观测转换电路
 */

/* ---------------- 探针 5: strided NDHWC UB->GM 搬出 ---------------- */
// 复刻 conv3dv2 反量化搬出形态(conv3d_v2_instr_dequant_impl.h:245-288):
//   blockCount=M 行(输出位置), blockLen=nUB*sizeof(half), srcStride=0(UB 行连续),
//   dstStride=(orgCo-nUB)*sizeof(half) —— GM 行宽 32 通道每行只写 16, 行间跳转 32B
constexpr uint32_t SC_ROWS = 16;   // 行数(输出位置, 对齐 16)
constexpr uint32_t SC_COLS = 16;   // 每行写入通道数 nUB(对齐 16, 使 srcStride 归零)
constexpr uint32_t SC_ORG_C = 32;  // GM 行宽 orgCo(> nUB 产生非零 dstStride)

/* ---------------- 探针 6: NCDHW COLUMN_MAJOR Fixpipe 搬出 ---------------- */
// 复刻 conv3dv2 非反量化路径的 NCDHW 输出(conv_instr_m_mode_impl.h:333-348):
//   Fixpipe CFG_COLUMN_MAJOR 直出 GM, dstStride=orgDo*HoWo, 输出布局 [Co][Do*Ho*Wo]
//   最小形状: N=1, Co=16(n=16), Do=1, Ho=4, Wo=4 -> m=16 个位置(与 MM_M/MM_N 对齐)
constexpr uint32_t NC_HO = 4;
constexpr uint32_t NC_WO = 4;
constexpr uint32_t NC_DO = 1;
constexpr uint32_t NC_PLANE = NC_HO * NC_WO;  // 16(Do=1 时即位置数)

/* ---------------- 探针 7/8: conv3d 整算子(int8 反量化) ---------------- */
// 公共最小形状: x (1,32,3,6,6) int8 NCDHW, filter (16,32,3,3,3) int8, bias/scale 16 个 fp32
// stride/pad/dilation = 1/0/1 -> 输出 (1,16,1,4,4), M=16 位置, Co=16
// case7: 直调真实 conv3dv2_template(host 侧 tiling 引擎三件套)
// case8: 自写 MIX 全链 mini kernel(Dn2Nz+Load3D 滑窗+Mmad+FixpipeUB+CrossCore+dequant+strided 搬出)
constexpr uint32_t CV3D_N = 1;
constexpr uint32_t CV3D_CI = 32;
constexpr uint32_t CV3D_DI = 3;
constexpr uint32_t CV3D_HI = 6;
constexpr uint32_t CV3D_WI = 6;
constexpr uint32_t CV3D_CO = 16;
constexpr uint32_t CV3D_KD = 3;
constexpr uint32_t CV3D_KH = 3;
constexpr uint32_t CV3D_KW = 3;
constexpr uint32_t CV3D_DO = 1;
constexpr uint32_t CV3D_HO = 4;
constexpr uint32_t CV3D_WO = 4;
constexpr uint32_t CV3D_ORG_CO = 32;  // case8 strided 搬出行宽(>Co 产生非零 dstStride)

constexpr uint32_t DOUBLE_BUFFER = 2;

// Cube 链实现分支(编译期模板, host --variant 选择 launch 哪个入口, 免重编排障)
// 注: A2 装载原 LoadDataPermuteParam 形态在该 CANN 版本不存在, 已统一为 Load2DBitModeParam
// unitFlag 翻转协议 = Mmad(M)->Fixpipe(FIX) 的硬件同步机制(conv 同款), 是正确性依赖而非可选优化
constexpr int32_t VARIANT_FLIP = 0;    // unitFlag=3(翻转协议, conv 口径, 默认分支)
constexpr int32_t VARIANT_NOFLIP = 1;  // unitFlag=0(关闭翻转, 实验分支: M/FIX 无同步, 可能 hang/错值)

struct ProbeTilingData {
    uint32_t blockNum;         // launch 的核数(blockIdx 维度)
    uint32_t repeat;           // kernel 内部重复次数(压力控制: 小数据量 + 高重复维持满载)
    uint32_t fixDstrideMode;   // Fixpipe dstStride 口径分支: 0=32B 块单位(GM 路径常用), 1=元素单位(UB 口径)
};

#endif  // CONV3DV2_PROBE_TILING_H
