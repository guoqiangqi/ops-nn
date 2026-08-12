// =============================================================================
// mvn_v2_package/op_kernel/arch35/mvn_v2_tiling_data.h
// =============================================================================
//
// Global TilingData struct for MvnV2 (DESIGN §7「TilingData 汇总结构体」, M1).
//
// Layout: 前半套用 reduction 范式 ReduceGenericTilingData 布局（pattern /
// 多核切分 / UB 切分 / R loop / UB sizes / rGroupCnt），末尾追加 mvn_v2 专属
// 扩展字段（invRTotal + eps）。各分支（§12 tilingKey 0–4）无私有 TilingData
// 字段，全部并入此全局结构体；normal / group / empty 三模板共用同一 layout。
//
// mvn_v2 两次 reduce_mean 共享同一 axes / pattern / UB 切分，故 ONE 套 reduction
// tiling 字段覆盖两次 reduce；mvn_v2 专属扩展仅：
//   - invRTotal：mean post_op 系数 = 1 / R_total（两次 reduce 共享）
//   - eps      ：attr eps（默认 1e-9），加在 std 上（std + eps，非 var + eps），
//                fp32 域计算（防 fp16 下溢，§1.4）
//   ⛔ 无 hasScale / hasBias 字段：mvn_v2 无 scale/bias/affine（§1.2 / §2.1 / §7.5）
//   ⛔ dtype 不进 TilingData：dtype 走 DTYPE_X 编译期实例化（仅 fp16/fp32 两份）
//
// 字段单位约定（除非注释另注）：
//   - axisShape / axisStride / *Factor / *Prod / *LoopCnt / rGroupCnt : 元素数
//   - *UbSize                                                          : 字节
//   - *CoreNum / *CoreCnt / *AxisIdx / axisNum                        : 计数/下标
//   - invRTotal / eps                                                  : float 标量
//
// 参考：DESIGN §7.1（struct 定义）、§7.2（字段表）、§7.3（valid/padded 双字段）、
//       §7.4（空 tensor 字段重映射）、§7.5（范式特有约束）。
// =============================================================================

#ifndef OPS_NORM_MVN_V2_TILING_DATA_H_
#define OPS_NORM_MVN_V2_TILING_DATA_H_

#include <cstdint>

// 通用类别（axes 任意），axisShape/axisStride 定长 9。per DESIGN §6.2 / §7.5。
constexpr int32_t MAX_PATTERN_RANK = 9;

// -----------------------------------------------------------------------------
// MvnV2TilingData — 全局 TilingData（host tiling 填写，kernel 读取）
//
// 字段集与 DESIGN §7.2 字段表逐项一致；各分支无私有字段，全部并入此结构体。
// valid/padded 双字段分离（§7.3）：valid→GM stride/valid 元素数/partial chunk
// 判定/CopyOut blockCount；padded→UB 预算/Reduce srcShape/DataCopyPad srcStride。
// -----------------------------------------------------------------------------
struct MvnV2TilingData {
    // ─── pattern 描述（去 1 / 合轴 / 补 leading A / 补 R 增广之后）───
    int32_t axisNum = 0;                        // 合轴后 pattern 轴数（2~MAX_PATTERN_RANK）
    int64_t axisShape[MAX_PATTERN_RANK] = {0};  // 合轴后每根轴 size（元素数），未用位置填 1
    int64_t axisStride[MAX_PATTERN_RANK] = {0}; // 每根轴 GM stride（按 element），未用位置填 0
    // axisType[i] 由位置 i 奇偶决定：i 偶→A，i 奇→R（A 起头 + 严格交替），不入 tilingdata

    // ─── 多核切分（normal：外层 A loop fuse 成线性计数，按 coreNum 均衡分核）───
    int64_t aLoopCntTotal = 0;     // ∏(outer A 整根) × aSplitChunkCnt（元素数归一化的 loop 计数）
    int64_t aSplitChunkCnt = 0;    // CeilDiv(axisShape[aSplitAxisIdx], aUbFactor)
    int64_t aBigCoreLoopCnt = 0;   // 前 aBigCoreCnt 核处理的 aLoop 数 (= aSmallCoreLoopCnt + 1)
    int64_t aSmallCoreLoopCnt = 0; // 其余核处理的 aLoop 数 (= aLoopCntTotal / coreNum, floor)
    int32_t aBigCoreCnt = 0;       // 大核个数 (= aLoopCntTotal % coreNum)
    int32_t usedCoreNum = 0;       // 实际使用核数 (aSmallCoreLoopCnt>0 ? coreNum : aBigCoreCnt)

    // ─── UB 切分 ───
    int32_t aSplitAxisIdx = 0;   // UB 内被切分的 A 轴下标
    int32_t rSplitAxisIdx = 0;   // UB 内被切分的 R 轴下标
    int64_t aUbFactor = 0;       // valid：A 维实际元素数
    int64_t aUbFactorAlign = 0;  // padded：UB 行 stride（切在 burst tail 时可能 > aUbFactor）
    int64_t rUbFactor = 0;       // valid：R 维实际元素数
    int64_t rUbFactorAlign = 0;  // padded：UB 行 stride
    int64_t innerAProd = 0;      // actual：∏ axisShape[i > aSplit, A 类型]
    int64_t innerAProdAlign = 0; // padded：含最内 burst-tail A 的 CeilAlign
    int64_t innerRProd = 0;      // actual：∏ axisShape[i > rSplit, R 类型]
    int64_t innerRProdAlign = 0; // padded：含最内 burst-tail R 的 CeilAlign

    // ─── 外层 R loop 扁平化 ───
    int64_t rLoopCntTotal = 0; // ∏(外层 R 轴 size) × CeilDiv(axisShape[rSplit], rUbFactor)

    // ─── UB buffer 字节数 ───
    int64_t preReduceUbSize = 0;  // 单路 preIn buffer 大小（字节，blocksize 对齐）
    int64_t postReduceUbSize = 0; // 单路 postIn / outBuf 大小（字节，blocksize 对齐）
    int64_t tmpBufUbSize = 0;     // 单份 tmpBuf 大小（字节，blocksize 对齐）
    int64_t cacheBufUbSize = 0;   // 固定 16 × 1024 = 16KB（范式不变量 #4，二分缓存树专用）

    // ─── group 模板（normal/empty 不读，td->rGroupCnt == 0）───
    int64_t rGroupCnt = 0; // Phase 1 分组数 = Phase 2 workspace R 维大小

    // ─── mvn_v2 专属扩展字段 ───
    float invRTotal = 0.0f; // mean post_op 系数 = 1 / R_total（R_total = ∏ R 轴 size）；
                            //   两次 reduce_mean 共享同一 invRTotal（axes 相同 → R_total 相同）
    float eps = 0.0f;       // attr eps（默认 1e-9），加在 std 上（std + eps，非 var + eps）；
                            //   fp32 域计算（防 fp16 下溢，见 §1.4）
    // ⛔ 无 hasScale / hasBias 字段：mvn_v2 无 scale/bias/affine（见 §1.2 / §2.1 / §7.5）
    // ⛔ 无 dtype 字段：dtype 走 DTYPE_X 编译期实例化（仅 fp16/fp32，§6.4 / §7.5）
};

#endif // OPS_NORM_MVN_V2_TILING_DATA_H_
