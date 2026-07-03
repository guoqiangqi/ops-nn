# Coding Index — MxToBlockMxQuant 增量改造（host tiling + 入口预留）

> 本索引为 Stage 4 步骤级编码导航的唯一入口。本次为**存量增量改造**，核心在 host 侧 tiling，kernel 仅预留入口分支。

## 元信息

- 编程模型: A5 Regbase
- 参考算子来源: 无（同算子内部改造，参考来源即当前 DoTiling/AutoTiling 实现）
- 参考算子路径: —
- 匹配依据: —（用户未指定，S2 评估无需外部参考，改动局限于 host tiling 公式）
- 匹配质量: —
- 前置读取: —（A5 路径，但本次不涉及新 VF 指令，无需额外全局参考文档；编码前仅需读 requirements.md §4 变更点表）

## 编码步骤索引

| 步骤 | 检查点组 | 详设章节 | 参考代码 | 知识/经验 | 关键 API | 自检关注点 | ~行数 |
|------|---------|---------|---------|----------|---------|-----------|-------|
| A | 1 | requirements.md §4-V4/V5；建档§2.4.3 TilingData | op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h:21-41（原 struct） | — | — | 字段追加不破坏原字段顺序；int64_t 类型一致；保留 REGISTER_TILING_DEFAULT 单注册 | ~15 |
| B1 | 1 | requirements.md §4（OpDef/InferShape 不改） | op_host/mx_to_block_mx_quant_def.cpp:34-77；op_host/mx_to_block_mx_quant_infershape.cpp:37-89 | — | — | **本步骤为 N/A 确认**：确认 OpDef/InferShape 不依赖 -2轴%64 约束（CL-05）；不改代码 | ~0 |
| B2.1 | 1 | requirements.md §4-V1；建档§2.4.3 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:153-226 (CheckShape) | tips:OD-02（约束条件） | — | 仅删除 169-172 行的 `secondLastDim % 64` 校验；保留 -1轴偶数/rank/scale shape 校验；scale2 expectedScale2Dim3 公式不动 | ~-4 |
| B2.2 | 1 | requirements.md §4-V2/V3；建档§2.4.3.1 | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:341-393 (DoTiling) + 395-402 (SetTilingKeyParam) | kb:basic_data_api_docs/gert命名空间/（TilingContext SetTilingKey）；tips:SC-01 | PlatformAscendC::GetCoreNumAiv；GET_TPL_TILING_KEY；context->SetTilingKey；context->SetBlockDim | mode 判定用 M=xShape[-2] 非 CalcAxisSize 合并 rowNum（CL-07）；DoTilingFallback 独立取 M/B；totalBlockNum/batchNum 均匀分核公式；headCoreNum=rem 处理 base+1 | ~60 |
| B2.3 | 1 | requirements.md §4-V2（SetTilingData 填充） | op_host/arch35/mx_to_block_mx_quant_tiling_arch35.cpp:404-427 (SetTilingData) + 429-443 (PrintTilingData) + 445-480 (Tiling4MxToBlockMxQuant) | — | — | Tiling4MxToBlockMxQuant 内按 mode 分支调 DoTiling 或 DoTilingFallback；SetTilingData 两套字段填充；PrintTilingData 补新字段；SetBlockDim(usedCoreNum) 兜底/原模板一致 | ~30 |
| C.0 | 2 | requirements.md §4-V6 | op_kernel/mx_to_block_mx_quant.cpp:34-56（入口模板） | — | KERNEL_TASK_TYPE_DEFAULT；REGISTER_TILING_DEFAULT；GET_TILING_DATA_WITH_STRUCT | 预留 `if constexpr (rowMode==TPL_ROW_NOT_ALIGNED)` 分支：TODO 注释 + return；**不实现计算**；rowMode=0 路径完全不变 | ~5 |
| C.1 | 2 | requirements.md §4.3（kernel 计算不在本次） | op_kernel/arch35/mx_to_block_mx_quant.h:29-137（类框架） | — | — | **本步骤为 N/A 确认**：kernel 类 Init/Process/CopyIn/Compute/CopyOut 不改；rowMode=1 二进制 Process 因入口 return 不会被调用 | ~0 |
| E | Last | requirements.md §4-V7；CMakeLists 现状 | CMakeLists.txt:1-15 | — | — | 验证无新增源文件；arch35 tiling dir 已配置；DCS 能为 rowMode=1 生成二进制（依赖 host tilingKey 正确） | ~0 |
| F | Last | requirements.md §4-V7 | docs/aclnnMxToBlockMxQuant.md | — | — | 追加修订记录段：约束放宽、rowMode 路由、兜底模板占位警示 | ~20 |

## 字段映射表（Host → Device）

> 本次新增字段（兜底模板）。原字段映射见建档 §2.4.3，保持不变。

| Host set 方法 / TilingParam 字段 | TilingData 字段 | 类型 | Device 读取 | 详设来源 | 参考代码位置 |
|---------------|----------------|------|-----------|---------|-------------|
| tilingParam.rowMode | tilingData.rowMode | int64_t | tilingData.rowMode（kernel 入口 constexpr 路由） | requirements.md §4-V4 | op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h（新增） |
| tilingParam.rowNumPerBatch | tilingData.rowNumPerBatch | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.rowBlockNumPerBatch | tilingData.rowBlockNumPerBatch | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.colBlockNumPerBatch | tilingData.colBlockNumPerBatch | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.rowTailLenPerBatch | tilingData.rowTailLenPerBatch | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.colTailLenPerBatch | tilingData.colTailLenPerBatch | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.totalBlockNum | tilingData.totalBlockNum | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.headCoreBlockNum | tilingData.headCoreBlockNum | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.tailCoreBlockNum | tilingData.tailCoreBlockNum | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |
| tilingParam.headCoreNum | tilingData.headCoreNum | int64_t | （兜底 kernel 待实现时读取） | requirements.md §4-V4 | 同上 |

> 注意：兜底字段在 device 侧的"Device 读取"列标注"待实现"，因为本次 V6 只预留 kernel 入口分支，不实现兜底 Process。字段仍需正确下发，供后续迭代消费。

## 算法步骤摘要

> 仅列本次涉及步骤。原模板（rowMode=0）算法见建档 §2.4.2，本次不动。

| 步骤 | 公式/操作 | 输入形状 → 输出形状 | 详设来源 |
|------|----------|-------------------|---------|
| Host: CheckShape 放宽 | 删除 `secondLastDim % 64 == 0` 校验 | x: [B,M,K] 或 [M,K]（M 不再要求 64 倍数） | requirements.md §4-V1 |
| Host: mode 判定 | `mode = (xShape[-2] % 64 == 0) ? 0 : 1` | — | requirements.md §4-V2 |
| Host: DoTilingFallback 分核 | `totalBlockNum = B × Ceil(M,64) × Ceil(K,512)`；`usedCoreNum = min(totalCoreNum, totalBlockNum)`；`base=total/usedCoreNum`, `rem=total%usedCoreNum`；头核 rem 个处理 base+1 块，尾核处理 base 块；不跨 batch | — | requirements.md §4-V3 |
| Host: SetTilingKey | `tilingKey = GET_TPL_TILING_KEY(mode)` | — | requirements.md §4-V2 |
| Device: kernel 入口预留 | `if constexpr (rowMode==1) { /*TODO*/ return; }` | 占位，不产出 | requirements.md §4-V6 |
