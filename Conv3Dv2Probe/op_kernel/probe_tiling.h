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

/* ---------------- dtype 变体(case2/3/4 --dtype 与 case9/10/11) ---------------- */
// kernel 侧按 DTYPE 模板实例化(参照 VARIANT_FLIP 双入口同款免重编模式), host 侧按参数选入口 launch.
// dtype -> cube 形态映射依据(conv/common/op_kernel/arch35/conv_config.h:113-135 GetDstType):
//   int8 : Mmad<int32_t, int8_t,  int8_t>  (L0C int32) + Fixpipe NoQuant
//   fp16 : Mmad<int32_t, half,    half>    (L0C int32, DAV_35 定点累加) + Fixpipe VDEQF16 + deqScalar
//   bf16 : Mmad<float,   bfloat16_t, bfloat16_t> (L0C float) + Fixpipe F322BF16 + deqScalar
//   fp32 : Mmad<float,   float,   float>   (L0C float) + Fixpipe NoQuant + deqScalar
// Fixpipe quantPre 口径依据(conv/common/op_kernel/arch35/conv_instr_impl.h:250-329):
//   GetQuantPreInt32: L0C int32 -> half = VDEQF16(:253-273); GetQuantPreFp32: fp32->bf16 = F322BF16(:306-307),
//   fp32->fp32 = NoQuant(:304-305); deqScalar 口径 conv_instr_m_mode_impl.h:385-387(hasScale==0 -> DEQ_SCALAR_ONE)
constexpr int32_t PROBE_DTYPE_INT8 = 0;
constexpr int32_t PROBE_DTYPE_FP16 = 1;
constexpr int32_t PROBE_DTYPE_BF16 = 2;
constexpr int32_t PROBE_DTYPE_FP32 = 3;
// DEQ_SCALAR_ONE(conv/common/op_kernel/arch35/conv_util.h:204): 1065353216 = 0x3F800000 = 1.0f 位型
// (m1=1.0, 其余位 0; 本地定义为普通整型, 不引入 conv 头)
constexpr uint64_t PROBE_DEQ_SCALAR_ONE = 1065353216;
// k0 口径(CUBE_MKN_MAP, conv_template_utils.h:181-199 + 295-315):
//   int8 -> 32(INT8_CUBE_UNIT), fp16/bf16 -> 16(FP16_CUBE_UNIT, bf16 复用 fp16 映射 :308),
//   fp32 -> 8(FP32_CUBE_UNIT); kernel 侧同值: SINGLE_BLOCK_SIZE/sizeof(T)(conv_common.h:25, C0_SIZE=32)
constexpr uint32_t PROBE_K0_INT8 = 32;
constexpr uint32_t PROBE_K0_FP16 = 16;
constexpr uint32_t PROBE_K0_BF16 = 16;
constexpr uint32_t PROBE_K0_FP32 = 8;

/* ---------------- 探针 9/10/11: ST 压测形态直调(int8 反量化外的真实暴露形态) ----------------
 * ST 用例画像(已分析定论): fp16/bf16/fp32 通路 + 大形状, NCDHW 进出, 与 case7(int8 反量化小形状)错开.
 * 形状: x [4,64,16,224,224], filter [128,64,3,3,3], y [4,128,16,224,224], stride=1/pad=1/dil=1/groups=1, 无 bias.
 * dtype 通路(证据 conv/common/op_kernel/arch35/conv_config.h:113-135 + conv_instr_impl.h:250-329, 见上):
 *   case9  st_fp16: Mmad<int32,half,half> + Fixpipe VDEQF16(deqScalar 参与)   —— 950 注册行 def.cpp idx1
 *   case10 st_bf16: Mmad<float,bfloat16_t,bfloat16_t> + Fixpipe F322BF16       —— 950 注册行 def.cpp idx0
 *   case11 st_fp32: Mmad<float,float,float> + Fixpipe NoQuant; k0=8 权重 L1 不整载 —— def.cpp idx2
 * 模板组合(推导复核 conv3d_v2_base_tiling_template_tilingkey.cpp:37-191 +
 *   conv_template_utils.h:206-219 数值含义): fp16/bf16 -> Conv3DV2Param<2,0,2,3,1,0,0>
 *   (FMP_OTHER/FULLLOAD_BL1/L1_PB_BL1_OPEN/L0PP_ALL_OPEN/M_MODE), fp32 -> <2,2,3,3,1,0,0>(权重不整载).
 * 装载/搬出: GM->L1 Dn2Nz 布局转换 + 输出 Fixpipe COLUMN_MAJOR 直出 GM(dstStride=orgDo*HoWo)均为
 *   真实 kernel 内部行为(直调整算子自动继承), 探针无需复刻.
 */
constexpr uint32_t ST3D_N = 4;
constexpr uint32_t ST3D_CI = 64;
constexpr uint32_t ST3D_DI = 16;
constexpr uint32_t ST3D_HI = 224;
constexpr uint32_t ST3D_WI = 224;
constexpr uint32_t ST3D_CO = 128;
constexpr uint32_t ST3D_KD = 3;
constexpr uint32_t ST3D_KH = 3;
constexpr uint32_t ST3D_KW = 3;
constexpr uint32_t ST3D_STRIDE = 1;
constexpr uint32_t ST3D_PAD = 1;
constexpr uint32_t ST3D_DIL = 1;
constexpr uint32_t ST3D_DO = 16;   // (16 + 2*1 - 1*(3-1) - 1)/1 + 1 = 16
constexpr uint32_t ST3D_HO = 224;  // (224 + 2*1 - 1*(3-1) - 1)/1 + 1 = 224
constexpr uint32_t ST3D_WO = 224;
// ST 输入规模(内存预算): xElems=205,520,896, yElems=411,041,792, wElems=221,184
constexpr uint64_t ST3D_SAMPLE_WINDOW_BYTES = 65536;  // --sample 模式每窗口 64KB

struct ProbeTilingData {
    uint32_t blockNum;         // launch 的核数(blockIdx 维度)
    uint32_t repeat;           // kernel 内部重复次数(压力控制: 小数据量 + 高重复维持满载)
    uint32_t fixDstrideMode;   // Fixpipe dstStride 口径分支: 0=32B 块单位(GM 路径常用), 1=元素单位(UB 口径)
};

#endif  // CONV3DV2_PROBE_TILING_H
