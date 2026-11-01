# aclnnGemm 文档增量更新报告

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | Gemm |
| 算子目录 | `matmul/gemm` |
| 扫描时间 | 2026-11-01 |
| 对比commit | `e121f9f27ce551ddfc93d1fd7f783d7a3ee972d9`（master HEAD） |
| 涉及文档 | aclnnGemm.md（用户指定仅关注本文档，不涉及 aclnnGemm_en.md / README.md） |
| 闭环状态 | ✅ 已人工审核，问题闭环（2026-11-01，用户选择"确认闭环，合入原文档"；12 项差异全部确认合入，EXTRA 项#12 确定性说明确认保留，用户确认项 C 维度确认保守保留"1、2"） |

## 变更概览

| 差异类型 | 数量 | 说明 |
|---------|------|------|
| [ADD] 源码新增 | 3 | 源码中有但文档中缺失的内容 |
| [DEL] 源码删除 | 0 | |
| [MOD] 源码修改 | 9 | 源码与文档内容不一致 |
| [EXTRA] 文档多余 | 1 | 文档中有但本仓源码未体现（保留待确认） |
| [FMT] 格式偏差 | 0 | |
| **合计** | **12** | |

输出文件：`docs/aclnnGemm_updated.md`（基于原文档复制后增量修改，+22/-24 行）

## 详细变更列表

### aclnnGemm.md 变更

#### 1. [MOD] 参数表 A 行使用说明
- **位置**：GetWorkspaceSize参数表 > A行 > 使用说明列
- **当前文档**："数据类型需要与C、B构成互相推导关系。"
- **源码真值**：`CheckDtypeValid` 仅要求 A/B/C/out 各自 dtype ∈ {FLOAT, FLOAT16, BF16}（BF16 受平台限制），无任何 PromoteType 推导校验（aclnn_gemm.cpp:74-94）；A/B/C/out 数据类型可任意组合（UT `case_various_dtype_valid`、`gemm_950_route_addmm_fp16_bf16_in_fp32_out` FP16入FP32出均成功）
- **原因**：文档"互推导关系"约束比源码更严，源码无该校验
- **操作**：改为"数据类型无需与其他输入构成互推导关系。"

#### 2. [MOD] 参数表 B 行使用说明
- **位置**：GetWorkspaceSize参数表 > B行 > 使用说明列
- **当前文档**："数据类型需要与C，A构成互相推导关系。"
- **源码真值**：同#1
- **操作**：改为"数据类型无需与其他输入构成互推导关系。"

#### 3. [MOD] 参数表 C 行使用说明
- **位置**：GetWorkspaceSize参数表 > C行 > 使用说明列
- **当前文档**："数据类型需要与AB计算后的结果构成互相推导关系。"
- **源码真值**：同#1
- **操作**：改为"数据类型无需与其他输入构成互推导关系。"

#### 4. [MOD] 参数表 out 行描述
- **位置**：GetWorkspaceSize参数表 > out行 > 描述列
- **当前文档**："数据类型需要与C构成互相推导关系，shape需要与A@B计算后的结果一致。"
- **源码真值**：out dtype 仅需在支持列表内（CheckDtypeValid）；shape 须与 {m,n} 一致（CheckOutShape，aclnn_gemm.cpp:127-141）
- **原因**：out 无推导约束
- **操作**：改为"数据类型无需与其他输入构成互推导关系，shape需要与A@B计算后的结果一致。"

#### 5. [ADD] A2/A3 平台注记：cubeMathType=4 路由说明
- **位置**：参数表平台注记 > id6（Atlas A2/A3系列）块内
- **当前文档**：（无）
- **源码真值**：`routeCubeMathType4ToCubeMathType0DAV_2201`（aclnn_gemm.cpp:250-251，源码注释"该接口不支持cubeMathType=4的场景"）：DAV_2201（A2/A3）上 cubeMathType=4 在入参校验前被路由为 0（KEEP_DTYPE）
- **操作**：id6 块内新增"cubeMathType=4不支持，传入时会自动路由为cubeMathType=0（KEEP_DTYPE）处理。"

#### 6. [MOD] 训练/推理系列注记：FP32 不支持的 cubeMathType 取值
- **位置**：参数表平台注记 > id7（Atlas训练/推理系列）块
- **当前文档**："当输入数据类型为FLOAT32时不支持cubeMathType=0；"
- **源码真值**：`CheckSocSupportDtype(dtype, allowFp32=false)` 对 KEEP_DTYPE(0) 与 USE_FP32_ADD(4) 生效条件相同：非 FP32 Cube 芯片上 FP32 输入 + 取值 0/4 均报 161002（cube_util.cpp:50-60）；与同族 aclnnAddmm/aclnnAddmv 文档口径一致
- **操作**：改为"当输入数据类型为FLOAT32时不支持cubeMathType=0、4；"

#### 7. [MOD] 错误码 161002 第1行：数据类型校验精确化
- **位置**：返回值 > 161002 错误码表第1行
- **当前文档**："数据类型和数据格式不在支持的范围之内。"
- **源码真值**：dtype 校验对象为 A、B、C、out 四参数（aclnn_gemm.cpp:76-79），"数据格式"校验独立（见#8）
- **操作**：改为"A、B、C或out的数据类型不在支持的范围之内。"，数据格式独立成行（见#8）

#### 8. [ADD] 错误码 161002 新行：仅支持 ND 格式
- **位置**：返回值 > 161002 错误码表新增行
- **当前文档**：（无）
- **源码真值**：`CheckFormat` 要求 A、B、C、out 的 StorageFormat 均为 FORMAT_ND，否则 161002（aclnn_gemm.cpp:64-72，报错"Format only support ND"）
- **操作**：新增"A、B、C或out的数据格式不为ND。"

#### 9. [MOD] 错误码 161002 第4行：out shape 例外
- **位置**：返回值 > 161002 错误码表第4行
- **当前文档**："out和AB计算后的shape不一致。"
- **源码真值**：`CheckOutShape`：m轴或n轴为0时不要求 out 与 {m,n} 一致，而要求 out 为空 Tensor（aclnn_gemm.cpp:137-139）；UT `case_empty_tensor_2/3` 覆盖
- **操作**：改为"out和A@B计算后的shape不一致；当m轴或n轴为0时，out须为空Tensor。"

#### 10. [MOD] 错误码 161002 第5行：cubeMathType 组合约束
- **位置**：返回值 > 161002 错误码表第5行
- **当前文档**："cubeMathType为非法值。"
- **源码真值**：`CheckMathType` → `CheckCubeMathTypeForMm`：取值非 0-4 报错；取值与 promote(A,B) 后 dtype 的组合在当前产品不支持（如训练/推理系列 FP32+0/4）时也报 161002
- **操作**：改为"cubeMathType为非法值，或其与输入数据类型的组合在当前产品上不支持。"

#### 11. [ADD] 约束说明：空Tensor处理
- **位置**：约束说明 > 新增"空Tensor处理"分组（id9 块之后）
- **当前文档**：（无）
- **源码真值**：
  - C 为空 Tensor 或 A@B 结果为空（m/n 为 0）：`*workspaceSize = 0` 直接返回成功，不执行计算（aclnn_gemm.cpp:259-264）；m/n 为 0 时 out 须为空 Tensor（CheckOutShape）
  - A 或 B 为空 Tensor 且 m/n 均非 0：`GemmMulEmptyProcess` 不执行 A@B，返回 β·C 并 BroadcastTo 到 out shape，α 不参与（aclnn_gemm.cpp:186-209、286-293）；UT `case_empty_tensor_1/2/3` 覆盖
- **操作**：新增分组（2 条）

#### 12. [MOD] 确定性说明：三平台块合并
- **位置**：约束说明 > 确定性说明
- **当前文档**：id12（950）/id14（A3,A2）/id8（910,310p）三个块，内容完全相同（"aclnnGemm默认确定性实现"）
- **源码真值**：本仓无对应分支可证实（组合算子，行为由底层决定）；按家族惯例各平台一致的确定性行为应合并为统一写法
- **操作**：合并为一个块 `<!-- npu="950,A3,910b,910,310p" id15 -->`（覆盖全部支持平台），[EXTRA] 标记保留：确定性结论无法从本仓源码验证

## 用户确认项

| 序号 | 位置 | 内容 | 建议 |
|------|------|------|------|
| 1 | 参数表 > C行 > 维度(shape)列 | 当前为"1、2" | 源码对 C 无显式维度校验（仅 `CheckBroadcastShape` 广播兼容检查，无 GetDimNum 拦截），0维标量理论上与 {m,n} 广播兼容，但全链路（BroadcastTo/ViewCopy）可用性无法从本仓完全证实；如确认支持可扩展为"0、1、2"，本次保守保留 |

## 确认无需变更项

- 产品支持情况表（950/A3/A2/310b×/310p/910）：组合算子无 def.cpp/tiling，本仓无法直接校验平台支持，保留原表；id6/id7 的 dtype 平台差异与 `CheckSocVersionIsSupportBf16`（DAV_2201|DAV_3510）一致。
- 功能说明与公式 `out = α(A@B) + βC` 及转置公式：与源码计算流程一致（β=0 分支走 α·A@B；β≠0 分支 Axpy 实现 β·C + α·(A@B)）。
- 950 精度说明（id13）：与 950 路由的 `ExecAddmmGraph` 行为一致（gemm 在 950 上与 aclnnAddmm 共用同一计算图，aclnn_addmm.cpp:978；UT `gemm_950_route_addmm_bias/fp16_bf16_in_fp32_out/use_fp32_add` 覆盖 bias 融合、FP32 输出、USE_FP32_ADD 场景）。
- 910/310p FP32 说明（id9）：与 `CheckSocSupportDtype` 行为一致。
- 函数原型、transA/transB 描述（非零转置语义与 `kDimA/kDimB` 计算一致）、第二段接口、错误码 161001 行：与源码一致。
- 调用示例：与 `examples/test_aclnn_gemm.cpp` 语义一致（仅空格级格式差异，不改）。

## 修改后文件清单

| 文件 | 变更数 | 路径 |
|------|--------|------|
| aclnnGemm.md | 12 | matmul/gemm/docs/aclnnGemm.md（已合入：用户确认后以 aclnnGemm_updated.md 覆盖原文档，二者现一致） |
| aclnnGemm_updated.md | 12 | matmul/gemm/docs/aclnnGemm_updated.md（增量修改产物，保留备查） |
| incremental-report.md | - | matmul/gemm/docs/incremental-report.md |
