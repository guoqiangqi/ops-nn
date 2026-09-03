# Issue: MULTI_SEG 段间累加器 32B 对齐约束（probe_multi_seg 发现）

## 基本信息

| 项目 | 内容 |
|------|------|
| **日期** | 2026-09-03 |
| **发现来源** | l2_normalize 迭代一 穿刺4（probe_multi_seg，MULTI_SEG/7030，float16） |
| **等级** | 中（不阻断 DESIGN 语义，但整合阶段必须落实对齐方案，否则 950 硬件/仿真直接 misalign 崩溃） |
| **状态** | **已采纳于主线（2026-09-03，迭代二 A1-Main 整合）**：`L2NormalizeReductionTilingData` 增设 `accStrides[9]/alignedAcc/accTotal/dimCount/endsWithA` 字段（32B 填充物理布局口径）；Host `FillMultiSegTiling` 按穿刺求解次序推导（A[1] 前置 → accStrides 填充 → 行批/列 tile 8 对齐）；kernel `l2_normalize_regbase_multi_seg.h` 五条对策全量保留；cannsim 冒烟 13/13 PASS（含 bc4 对齐触发 case，两轮独立复跑 bitwise 一致） |

## 问题描述

DESIGN.md §3.5(5)/§3.9 规定 MULTI_SEG 的段间 partial 累加器按"最内 A0 列向量（alignedCols × fp32）"口径分配，
段间/跨批 partial 以逐元素 Add 合并、AR 段行标量写入对应槽位。原实现把累加器当作**密集平坦 fp32 向量**，
合并/分母装载在任意 4B 粒度槽位偏移处发起整 VL 的 `Reg::DataCopy`（RV_VLD/RV_VST）。

DAV_3510（Ascend950）的 RV_VLD/RV_VST 要求 UB 地址 **32 字节对齐**。cannsim（camodel, dav_3510）
直接报错并断言：

```text
[ERROR] rvec_dec.cc:1047 check_addr_aligned ISA: RV_VLD, PC: 0x10d1e414 Address 0x00000AB4 is not aligned to 32 bytes
[ERROR] rvec_dec.cc:1047 check_addr_aligned ISA: RV_VST, PC: 0x10d1e450 Address 0x00000AB4 is not aligned to 32 bytes
Assertion failed: rvec_dec.cc:1051 check_addr_aligned
```

触发场景（示例 [2,3,4,5]×[0,2]，R-A-R-A 前置 A[1] 后 5 维）：段间 A 维 accStride=5，合并起始偏移
= a1×5 → 字节偏移 20/40 —— 4B 对齐但非 32B 对齐。

## 解决方案（穿刺已验证）

累加器物理布局按 32B 粒度填充，保证一切合并/分母向量装载**起始槽位为 8 的倍数**（fp32×8=32B）：

1. **accStrides 填充**：最内 extent 块物理宽度 = `AlignUp(extent, 8)`；外层段间 A 维步进 = 内层物理块宽度
   （递归 8 倍数）。`alignedAcc` 语义改为**物理槽位数**（accBuf/denBuf 宽度口径）。
2. **行批对齐**：AR block 的 `ubFactorN` 收敛到 8 的倍数（行批起点 = k×ubFactorN 恒 8 倍数；
   extent < 8 时单批覆盖起点恒 0）。
3. **列 tile 对齐**：ARA tile 的 `tileA0Len` 收敛到 8 的倍数（列 tile 起点 = k×tileA0Len 恒 8 倍数）。
4. **填充区无害性**：物理填充槽位（extent 尾部 [E, AlignUp(E,8))）恒为零（Duplicate 清零覆盖物理宽度），
   分母计算得到 sqrt(max(0, eps))，不参与任何有效输出。
5. **BRC 例外**：`DataCopy<float, LoadDist::DIST_BRC_B32>`（AR 每行分母标量广播）实测**容忍 4B 对齐**
   （与同族 grad 用法一致），无需对齐处理。

## 验证证据

- 修复后 9 用例（含 bc4 [2,3,4]×[0,2]）cannsim 仿真零 misalign 错误；
- 精度：matched_ratio=1.0000、max_abs_error ≤ 0.000244（fp16 门槛 0.99 / 0.1）；
- 确定性：两轮独立仿真输出 bitwise 一致。

## 对主线整合的要求（迭代二）

1. `L2NormalizeReductionTilingData` 的 `accStrides[]`/`alignedCols` 按"物理填充布局"口径定义
   （DESIGN §3.3 表述需同步澄清：alignedCols 不仅是 buffer 宽度，也是槽位布局的对齐粒度）；
2. Host tiling（op_host/arch35）推导 `ubFactorN`/`tileA0Len`/`rChunk` 时加入 8 元素对齐约束
  （ARA 的 rChunk 无需对齐——R 行批偏移只影响 GM 地址，不触碰累加器槽位）；
3. AR_SPLIT_D/ARA_STRIDED 等单段模板的跨批 Add 合并若存在同类任意偏移整 VL 装载，需同步排查
   （单段 ARA 的 denBuf 向量按列 tile 起始偏移装载时同样受此约束）。

## 关联

- 穿刺工程：`probe/probe_multi_seg/`（op_kernel/l2_normalize_multi_seg_kernel.asc、
  op_host/l2_normalize_multi_seg.asc 中 "32B" 相关注释与对齐代码）
- 仿真日志：`probe/probe_multi_seg/build/sim_run0.log`（修复前 misalign 断言）、
  `sim_run1.log`/`sim_run2.log`（修复后零错误）
