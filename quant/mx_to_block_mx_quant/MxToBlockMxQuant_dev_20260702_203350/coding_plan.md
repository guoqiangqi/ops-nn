# Coding Plan — MxToBlockMxQuant 增量改造

> 文件级编码状态跟踪。`$CODE_PATH` = `/home/p00940163/MxToBlockMxQuant/ops-nn/quant/mx_to_block_mx_quant`。
> 本次为 **host 侧 tiling 改造 + kernel 入口预留 + 文档**，kernel 计算逻辑不实现。
> 状态列：❌ 待开始 / ⏳ 进行中 / ✅ 已完成 / 🔄 需重做。

| 文件 | Sub-stage | 状态 | 备注 |
|------|-----------|------|------|
| op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h | A | ✅ | 追加兜底字段（rowMode/rowNumPerBatch/rowBlockNumPerBatch/colBlockNumPerBatch/rowTailLenPerBatch/colTailLenPerBatch/totalBlockNum/headCoreBlockNum/tailCoreBlockNum/headCoreNum）；保留原字段 | 
| op_host/arch35/mx_to_block_mx_quant_tiling_arch35.h | A+B2 | ❌ | TilingParam struct 追加与 device 同名字段（host 用 int64_t） |
| op_host/mx_to_block_mx_quant_def.cpp | B1 | ✅ | **本次不改**（OpDef 不依赖 64 约束）— 标记 N/A，仅在编译验证时回归 | 
| op_host/mx_to_block_mx_quant_infershape.cpp | B1 | ❌ | **本次不改**（InferShape 用 CeilDiv(.,32) 不依赖 64）— 标记 N/A |
| op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp | B2 | ✅ | **核心改动**：删除 CheckShape 64 约束(V1) + SetTilingKeyParam 动态 mode(V2) + 新增 DoTilingFallback(V3) + Tiling4MxToBlockMxQuant 分支路由 + SetTilingData 填充兜底字段 + PrintTilingData 补充新字段 | 
| op_kernel/mx_to_block_mx_quant.cpp | C.0 | ✅ | kernel 入口预留 rowMode==TPL_ROW_NOT_ALIGNED 分支：`if constexpr` + TODO 注释 + 可选提示日志后 return（V6） | 
| op_kernel/arch35/mx_to_block_mx_quant.h | C.1~C.n | ✅ N/A | **本次不改计算逻辑**（C.1 确认）：Init/Process/CopyIn/Compute/CopyOut 全部保留；rowMode=1 二进制复用现有类框架（Init 会执行 InitBuffer，Process 因入口 `if constexpr return` 不会被调用）；后续迭代再实现兜底 Process |
| op_kernel/arch35/mx_to_block_mx_quant_struct.h | — | ❌ | **不改**（TPL_ROW_ALIGNED/NOT_ALIGNED 已声明） |
| op_kernel/arch35/mx_to_block_mx_quant_common.h | — | ❌ | **不改**（常量定义） |
| CMakeLists.txt | E | ✅ N/A | **本次不改**（E 确认）：无新增源文件，`SUPPORT_TILING_DIR=arch35` 已配置；DCS 能为 rowMode=1 生成二进制（依赖 host tilingKey 正确，已在 Group 1 完成）；Stage 5 编译验证 |
| docs/MxToBlockMxQuant_rowMode_fallback_revision.md | F | ✅ | **新建**：rowMode 兜底模板修订记录文档（V7），含修订概述/背景/变更点清单/兜底切分算法/TilingData 字段映射/tilingKey 路由/兼容性/待办/设计决策 9 章 |

## 备注

- 本次改造**无新源文件**，CMakeLists 预计不变；Stage 5 需验证 DCS 能为 rowMode=1 自动生成二进制。
- TilingParam（host）与 TilingData（device）字段需**一一对应**，SetTilingData 中逐字段赋值，PrintTilingData 同步补充新字段日志。
- DoTilingFallback 内**不复用** CalcAxisSize 的合并 rowNum，独立从 xShape 取 M/B（见 clarification CL-07）。
