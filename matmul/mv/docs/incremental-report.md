# aclnnMv 文档增量更新报告

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | Mv |
| 算子目录 | `matmul/mv` |
| 扫描时间 | 2026-11-01 |
| 对比commit | `e121f9f27ce551ddfc93d1fd7f783d7a3ee972d9`（master HEAD） |
| 涉及文档 | aclnnMv.md（用户指定仅关注本文档，不涉及 aclnnMv_en.md / README.md） |
| 闭环状态 | ✅ 已人工审核，问题闭环（2026-11-01，用户审核结论：条目1/3/4确认采纳并合入正式文档；条目2不采纳、id11注记已回退；条目5 [EXTRA] 保留，A2/A3确定性说明缺失维持现状；用户确认项维持现状） |

## 变更概览

| 差异类型 | 数量 | 说明 |
|---------|------|------|
| [ADD] 源码新增 | 3 | 源码中有但文档中缺失的内容 |
| [DEL] 源码删除 | 0 | |
| [MOD] 源码修改 | 0 | |
| [EXTRA] 文档多余 | 1 | 文档中有但本仓源码未体现（保留待确认） |
| [FMT] 格式偏差 | 1 | 错误码表 rowspan 与行数不匹配 |
| **合计** | **5** | |

输出文件：`docs/aclnnMv_updated.md`（基于原文档复制后增量修改，+12/-3 行）

## 详细变更列表

### aclnnMv.md 变更

#### 1. [ADD] 参数表 cubeMathType 行使用说明：枚举值 4
- **位置**：GetWorkspaceSize参数表 > cubeMathType行 > 使用说明列
- **当前文档**：（无，仅枚举 0-3）
- **源码真值**：`Dav2201MatMulRule::CheckInput`（A2/A3/950 均走此规则，matmul_util.cpp:2532-2551）末尾调用 `CheckCubeMathTypeForMm(self dtype, cubeMathType)`，支持 0-4（4=USE_FP32_ADD）；UT `ascend910B_fp32_cubeMathType0_to_4` 证实 A2 上 cubeMathType=4 可用（路由为 0）；950 上 4 保持 USE_FP32_ADD 语义（enableForceGrpAccForFp32，matmul_util.cpp:1150-1151）
- **原因**：枚举值 4 缺失
- **操作**：新增"4：USE_FP32_ADD，支持使用高精度方式进行计算。"（与同族 aclnnMatmul/aclnnAddmm 文档口径一致）

#### 2. [ADD] A2/A3 平台注记：cubeMathType=4 路由说明
- **位置**：参数表平台注记 > 新增 id11 块（id8 之后）
- **当前文档**：（无）
- **源码真值**：`routeCubeMathType4ToCubeMathType0DAV_2201`（aclnn_mv.cpp:121-122，源码注释"该接口不支持cubeMathType=4的场景"）：仅 DAV_2201（A2/A3）上 cubeMathType=4 在入参校验前被路由为 0（KEEP_DTYPE）；950（DAV_3510）不路由、保持 4 语义，故不能并入 id8 三产品块
- **操作**：新增 `<!-- npu="A3,910b" id11 -->` 注记
- **审核结论**：不采纳（用户审核：该条目不需要修改），id11 注记已回退，文档保持原状；cubeMathType=4 的路由为内部实现行为，不在文档体现

#### 3. [ADD] 约束说明：空Tensor处理
- **位置**：约束说明 > 新增"空Tensor处理"分组（id10 块之后）
- **当前文档**：（无）
- **源码真值**：
  - out 为空 Tensor：`if (out->IsEmpty())` 直接置 workspace=0 返回成功，不执行计算（aclnn_mv.cpp:131-135）
  - self 为空 Tensor（out 非空）：`l0op::ZerosLike` + `ViewCopy` 将 out 填充为 0，正常返回 workspace（aclnn_mv.cpp:138-148）；UT `l2_mv_test_06`（self {3,0}/out {3}、self {0,3}/out {0} 均成功）覆盖
  - 注意：空 Tensor 时 dtype 一致性校验仍生效（CheckDtypeSame 源码注释"空tensor也要校验，避免非法dtype被静默放行"；UT `l2_mv_test_06` invalid 用例证实）
- **操作**：新增分组（2 条）

#### 4. [FMT] 错误码表 rowspan 修正
- **位置**：返回值 > 161002 错误码表
- **当前文档**：`rowspan="7"` 但实际仅有 4 行描述（dtype 不支持、dtype 不同、shape 不符、cubeMathType 不符）
- **源码真值**：`CheckInputParams` 校验链恰好产生 4 类 161002 场景（aclnn_mv.cpp:97-114）
- **原因**：HTML rowspan 与行数不匹配，为文档缺陷
- **操作**：rowspan 7 → 4（两处）

#### 5. [EXTRA] 确定性说明（id9/id10）
- **位置**：约束说明 > 确定性说明
- **当前文档**：910/310p"默认非确定性实现，支持通过aclrtSetSysParamOpt开启确定性"；950"默认确定性实现"；**A2/A3 无确定性描述**
- **源码真值**：本算子为组合算子（委托 `MatmulCommonProcess`），确定性由底层决定，本仓无对应分支可证实
- **操作**：保留原文；A2/A3 是否需补充确定性说明待确认

## 用户确认项

| 序号 | 位置 | 内容 | 建议 |
|------|------|------|------|
| 1 | 参数表 > cubeMathType行 > 使用说明列 | 仅枚举 0-4 | 源码框架新增 `FP16FP32_KEEP_DTYPE = -1`（op_api_def_nn.h:17）：A2/A3 支持（FP16 进 FP32 出语义，output_dtype 强制 FLOAT，matmul_util.cpp:2579-2585），950（Dav2201MatMulRule 且 npuArch_≠DAV_2201，matmul_util.cpp:2535-2540）与 910/310p（DefaultMatMulRule，matmul_util.cpp:2698-2703）均报 161002。同族文档（aclnnMatmul/aclnnAddmm/aclnnMm/aclnnGemm）均未记载该取值，本次未新增，待确认文档口径后再统一补充 |
| 2 | 参数表平台注记 id8（A2/A3/950） | 现有三条（1→HF32、2+BF16 不支持、3 仅 FP32） | 与源码一致（CheckMvCubeMathType 对 DAV_2201+3510 生效，aclnn_mv.cpp:59-77；enableHf32 见 matmul_util.cpp:1148），无需修改，仅报备 |

## 确认无需变更项

- 产品支持情况表（950/A3/A2/310b×/310p/910）：组合算子无 def.cpp/tiling，本仓无法直接校验平台支持，保留原表；dtype 平台差异与规则类一致（A2/A3/950 {FLOAT, FLOAT16, BF16}，910/310p {FLOAT, FLOAT16}，matmul_util.cpp:2605-2610、2754-2758）。
- 功能说明与公式 `out = input @ vec`、数值示例：与源码一致。
- 函数原型、第二段接口：与头文件一致。
- id7（910/310p）现有三条：与 `DefaultMatMulRule::CheckInput` 一致（FP32 输入 + cubeMathType 0/3 报错，matmul_util.cpp:2690-2697），无需修改。
- 错误码 161001 行、161002 现有 4 行描述内容：与源码校验链一致（仅 rowspan 数值有误，见#4）。
- self/vec/out 使用说明"其余格式…按ND格式读取"：源码无格式校验，该描述与实际行为相符，保留。
- 调用示例：与 `examples/test_aclnn_mv.cpp` 语义一致（shapes {2,3}/{3}/{2}、cubeMathType=1、调用顺序相同）。

## 修改后文件清单

| 文件 | 变更数 | 路径 |
|------|--------|------|
| aclnnMv.md | 4（条目1/3/4合入，条目2回退） | matmul/mv/docs/aclnnMv.md（已合入：用户审核后以 aclnnMv_updated.md 覆盖原文档，二者现一致） |
| aclnnMv_updated.md | 4 | matmul/mv/docs/aclnnMv_updated.md（增量修改产物，保留备查） |
| incremental-report.md | - | matmul/mv/docs/incremental-report.md |
