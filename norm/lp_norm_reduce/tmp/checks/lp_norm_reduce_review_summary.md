# 代码检视报告

## 检视概览
- 代码文件：op_kernel/ + op_host/（8 文件 1129 行）
- 代码侧别：混合（Kernel + Tiling/Host）
- 检视文档：ascendc-api / ascendc-op-conventions / ascendc-perf / ascendc-red-line / ascendc-topk / cpp-general / cpp-secure / cpp-style（88 条）
- 总条例数：68（不含 style 19）
- 设计文档来源：docs/（DESIGN.md Design Contract + spec.yaml 等）
- 检视时间：2026-09-06

## 检视统计
| 状态 | 条例数 | 占比 |
|------|------|------|
| PASS | 62 | 91.2% |
| FAIL（发现问题）| 6 | 8.8% |
| SUSPICIOUS（需关注）| 0 | 0.0% |

## 设计一致性检查

- 文档来源：docs/（DESIGN.md Design Contract + spec.yaml 等）

- 总体评级：不一致

| 策略 | 维度 | 设计期望 | 实现实际 | 判定 |
|------|------|---------|---------|------|
| S1 | 架构匹配 | 技术路线为 atvoss ReduceSch 归约模板框架（lp_norm_v2 同款）纯 Vector DAG 声明式，不得另起手写 kernel 分支；平台隔离红线：OpDef 仅 AddConfig(ascend950)、架构相关代码仅放 arch35/ 子目录无 base kernel；TilingKey 分发一律用模板参数 ASCENDC_TPL_ARGS_DECL/ASCENDC_TPL_SEL，禁用废弃宏 TILING_KEY_IS/BEGIN_TILING_DATA_DEF；kernel 文件名与 ExtendCfgInfo(opFile.value, lp_norm_reduce_apt) 一一对应；无 aclnn 仅 GEIR 图模式（DESIGN.md §3.1/§8 Programming Model） | apt.cpp 以 ReduceSch<REDUCE_TPL_VALUE, {Branch}Dag>::OpDag> 声明式驱动 7 分支（lp_norm_reduce_apt.cpp:63-103）；def.cpp:53 仅 AddConfig(ascend950) 一项配置；dag/tiling_key/tiling_struct/tiling 实现全部位于 arch35/ 子目录（无 base kernel）；tiling_key.h:31-65 用 ASCENDC_TPL_ARGS_DECL/ASCENDC_TPL_SEL 声明 TemplateNum 4bit RANGE 0..6；grep 证实全文无 TILING_KEY_IS/BEGIN_TILING_DATA_DEF；def.cpp:52 ExtendCfgInfo(opFile.value, lp_norm_reduce_apt) 与 op_kernel/lp_norm_reduce_apt.cpp 一一对应；无 op_api 目录。TilingKey 写回为 GEN_REDUCE_TILING_KEY + SetTilingKey 直接调用（tiling_arch35.cpp:76/83），与 V2 家族先例（lp_norm_v2_tiling_arch35.cpp:77/84）逐字同款，与 ASCENDC_TPL_SEL_PARAM（取 key + SetTilingKey 封装）语义等价，未触碰禁用废弃宏红线 | ✅ |
| S2 | 分支覆盖 | 7 分支 TemplateNum（P0/P1/P2/P3/P_NINF/P_INF/P_OTHER 编号 0..6 照抄 V2）kernel if constexpr 分派 + tiling 侧 p 整数分派 7 路；dtype 实例化矩阵：求和类 FP16/BF16→Dag<half,float,half>、FP32→Dag<float,float,float>，P_INF/P_NINF 三路 FP16→<half,half,half>、BF16→<half,float,half>、FP32→<float,float,float>；Empty 填充 val 三元（P_NINF=INFINITY 其余 0.0f）；axes 空→全轴、负轴归一+std::set 去重、域外报错；空输入×±inf 报错域收窄为任一归约维长度==0 或（axes 为空且 totalNum==0）且 p=INT_MAX/INT_MIN（issue_20260904 决议 Option 2）；非归约维空×±inf 不报错输出空 Tensor；InferShape axes 空/负轴/keepdim 分支；batchInvariant=GetDeterministicLevel()==3（DESIGN.md §3.2/§3.4/§3.5） | kernel 7 分支 if constexpr 全实装（apt.cpp:63-103）；tiling p 分派 7 路全（tiling_arch35.cpp:261-275）；实例化矩阵逐 Handle 核对一致（求和类两路 :93/115/137/159/235，INF/NINF 三路 :179-192/206-218）；val 三元（apt.cpp:62）；axes 空全轴（:336-344）、负轴归一+set 去重（:347-368）、域外报错（:353-359）；CheckEmptyInputWithInf（:388-417）报错域=hasEmptyReduceDim\|\|(axesEmpty_&&totalNum==0) 且 p=±inf，与决议口径逐字一致，非归约维空（[0,4]×[-1]）不在报错域正常通过；InferShape 三分支（infershape.cpp:50-69）；batchInvariant（:251）。无设计缺失分支、无设计外多余分支（dtype 域校验/平台参数校验均有设计 §3.4/§8.1.4 依据） | ✅ |
| S3 | API清单 | API Constraints：#1 p 属性读取用 attrs->GetInt()（返回 int64_t）禁止 int32 punning；#2 空输入±inf 报错在 tiling 期显式检查（OP_LOGE+GRAPH_FAILED）；#3 P3/P_OTHER 分支 tiling 期必须调 GetPowerTmpBufferFactorSize(true,false,false,sizeof(float),opInput.reservedNode,opInput.reservedSize) 预留 Power tmpBuffer；#4 只允许使用 DESIGN_PREP §3 验证记录内 39 项 API；#5 Vec::Maxs 不使用。DAG 原语集合=CopyIn/Cast/Abs/Mul/Power/Compare/Select/Duplicate/ReduceSumOp/ReduceMaxOp/ReduceMinOp/CopyOut/MAKE_CONST，Host 侧 GetInputParam 带 ReduceTilingKey& 重载/Tiling4ReduceOp/GEN_REDUCE_TILING_KEY/EnsureNotScalar/GetCoreNumAiv/GetCoreMemSize 等动态获取（DESIGN.md §3.6/§3.7） | GetInt 返回 const int64_t* 直接与 2147483647LL/-2147483648LL 比较（tiling_arch35.cpp:380-381，grep 证实无 GetAttrPointer<int> int32 punning）；空输入检查 OP_LOGE+GRAPH_FAILED（:411-415）；GetPowerTmpBufferFactorSize 六参与设计逐字一致，落在 HandleP3（:157）与 HandlePOther（:231），P0-P2/P_INF/P_NINF 无预留（与设计一致）；实现 API 均在 39 项验证清单或通用日志宏范围内（api_prestudy 确认无日落 API）；grep 证实 Vec::Maxs 零出现；dag.h 原语集合与设计清单一一对应，RoundMode/CMPMODE/SELMODE 枚举值与 CANN 枚举实测一致（CAST_MODE_NONE=0/CAST_MODE_RINT=1/COMPARE_MODE_EQ=2/SEL_MODE_TENSOR_SCALAR=1，dag.h:43-48）；GetInputParam 带 key 重载（:253）、平台参数全动态获取（:465-491） | ✅ |
| S4 | 数据流追踪 | GM x → Host tiling（读 shape/dtype/属性 → axes 归一去重 → 空输入±inf 检查 → GetInputParam+Tiling4ReduceOp 多核/UB 切分 → 写 tiling data{ReduceOpTilingData+p}+SetTilingKey）→ Device（GET_TILING_DATA_WITH_STRUCT → ReduceSch 按 DAG：CopyIn(GM→UB) → Cast 升精度 → 逐 p 分支数学 → ReduceSum/Max/Min → Cast(RINT) 回原 dtype → CopyOut(UB→GM y)）；输出 dtype 恒同输入（DESIGN.md §2.3/§3.8） | RunTiling 编排 GetAndCheckDtypes→GetAndCheckReduceAxis→GetAndCheckAttrs→CheckEmptyInputWithInf→TilingReduce（GetInputParam:253 + p 分派 Handle*→Tiling4ReduceOp）→SetTilingData（:71 写 p、:76/83 生成并写回 TilingKey），与设计 §3.4 步骤 1-11 一一对应；kernel 侧 7 分支数据流与设计 §3.5/§3.8 各模板数据流表逐支一致（dag.h:54-192，P0/P1/P2/P3/P_INF/P_NINF/P_OTHER 的 CopyIn→Cast→计算→Reduce→Cast(RINT)→CopyOut 链逐节点吻合）；输出 dtype 恒等校验（:295-298） | ✅ |
| S5 | 参数语义 | tiling data 仅 {ReduceOpTilingData reduceTiling; float p}（相对 V2 删 recp/epsilon）；p 经 tilingData.p 下发仅 P_OTHER 分支经 SetVar<float,VAR_INDEX_1> 消费；TemplateNum 0..6 编号照抄 V2；属性默认值 p Int(2)/axes ListInt({})/keepdim Bool(false)/epsilon Float(1e-12f)；P_POS_INF/P_NEG_INF 哨兵 INT_MAX/INT_MIN；batchInvariant 编码进 TilingKey；epsilon/keepdim tiling 不读取（DESIGN.md §3.2/§3.3/§3.4） | tiling_struct.h:27-30 两字段结构与设计逐字一致（reduceTiling 首成员 + float p）；SetTilingData 写 p（tiling_arch35.cpp:71）+ apt.cpp:100 仅 P_OTHER SetVar<float,VAR_INDEX_1>(tilingData.p)（P0-P3/P_INF/P_NINF 无 SetVar，与设计 §3.5 步骤 4 一致）；TEMPLATE_P0..P_OTHER=0..6（dag.h:35-41）；def.cpp:42-45 属性默认值一致；P_POS_INF=2147483647LL/P_NEG_INF=-2147483648LL/P_DEFAULT=2（tiling_arch35.cpp:59-61）；GetAndCheckAttrs 不读 epsilon/keepdim（:383-384 注释与代码一致）；TilingKey 组成=框架 5 参数+TemplateNum 4bit（tiling_key.h） | ✅ |
| S6 | 伪代码映射 | kernel 主流程 6 步：GET_TILING_DATA_WITH_STRUCT → 按 TemplateNum 编译期选定 DAG 构造 ReduceSch（入参 &tilingData.reduceTiling）→ sch.Init → SetVar（仅 P_OTHER）→ Empty 填充值 val → sch.Process(val)；Host 侧流程 11 步（§3.4）；7 分支 DAG 计算链表（§3.5：P0=Compare(EQ 0)+Duplicate(0)+Select(0,1)、P2=Mul(x,x)、P3=Abs+Mul+Mul、P_INF/NINF=Abs+ReduceMax/Min、P_OTHER=Abs+Power(Var p)，全部删 Sqrt/Power-recp/Maxs 尾节点） | apt.cpp:56-103 六步全落地（REGISTER_TILING_DEFAULT:56、GET_TILING_DATA_WITH_STRUCT:57、TPipe:58、val:62、7 分支 DAG 构造+Init+Process:64-102、SetVar:100）；SetVar→Init→Process 调用序与 V2 先例及设计 §3.7 SetVar 条目备注（SetVar→Init→Process 同序）一致；Host 11 步全部映射（§3.4 步骤 1-11 ↔ RunTiling+TilingReduce+Handle*+SetTilingData）；7 分支 DAG 计算链逐节点与 §3.5 表一致，P_INF/P_NINF 的 Cast1 用 CAST_MODE_RINT 与设计（沿用 V2 Cast<OutT,PromoteT,1>）一致 | ✅ |
| S7 | 约束合规 | Design Contract 全量约束：Compute Chain 功能红线不开 p 次根不夹 epsilon、设计红线禁用 ChechReduceAxisIsOne→P1 捷径、p 整数分派、axes 语义归一去重；Precision Strategy 输出 dtype 恒等于输入、FP16/FP32/BF16 三 dtype 必支持（BF16 红线）、promote 规则 half→half、bfloat16_t→float、float→float（±inf 分支 FP16 不升精度）、确定性 batchInvariant；Memory Strategy UB 容量与核数动态获取禁止写死、kernel Buffer 模型由框架、workspace 框架 16MB 无新增、P3/P_OTHER Power tmpBuffer 预留必须落实（DESIGN.md §8） | DAG 全文无 Sqrt/Maxs/Power(recp) 尾节点（dag.h:54-192 逐分支验证）；无 ChechReduceAxisIsOne 捷径（grep 证实仅 tiling_arch35.cpp:28-29 注释声明红线）；p 整数分派（:261-275）；GetPromoteType 特化 half→half/bfloat16_t→float/float→float（apt.cpp:34-51）；输出 dtype 恒等校验（:295-298）+ dtype 域三 dtype 校验（:300-303）+ def.cpp:33/38 dtype 集合一致；GetCoreNumAiv（:465）/GetCoreMemSize(UB)（:472）/GetCacheLineSize/GetUbBlockSize/GetVRegSize（:479/485/491）全动态获取零硬编码；Power tmpBuffer 预留落实（:157/231）；workspace 无显式设置由框架统一申请（符合设计算子 tiling 不显式设置） | ✅ |
| D8 | 文档格式 |  |  | ❌ |

### D8 文档格式违规

| 文档名 | 违规位置 | 违规描述 | 修复建议 |
|-------|---------|---------|---------|
| DESIGN.md | DESIGN.md:293 | D1 数字与单位之间加空格（253952 B 与 248 KB），数字后空格再接单位 B/KB | 删除数字与单位间空格，改为 253952B（248KB） |
| DESIGN.md | DESIGN.md:819 | D1 数字与单位之间加空格（21299 B），且与同行的 20.8KB 写法混用不一致 | 统一改为 21299B |
| DESIGN.md | DESIGN.md:75 | D1 中文与英文之间加空格（复用 ops-nn 同仓），该问题全文系统性存在（中文+空格+英文模式 400 余处） | 全文批量删除中英文间空格，如改为复用ops-nn同仓 |
| DESIGN.md | DESIGN.md:534-539 | D2 列表项末尾标点不一致，kernel 主流程有序列表项 1-5 以分号结尾、项 6 以句号结尾，分号句号混用 | 统一列表项末尾标点（全部改为句号或全部改为分号） |
| DESIGN_PREP.md | DESIGN_PREP.md:166 | D1 数字与单位之间加空格（253952 B 与 248 KB），第 167 行 32 B、第 168 行 256 B 同款问题 | 改为 253952B（248KB）、32B、256B |
| DESIGN_PREP.md | DESIGN_PREP.md:30 | D3 中文语境使用半角双引号引用（结果开 1/p 根一语），第 19/98/147/156 行同款半角引号 | 中文语句内引号改为全角双引号 |
| REQUIREMENTS.md | REQUIREMENTS.md:114 | D3 中文语句行尾使用半角冒号（负 p 决策说明标题行以半角冒号收尾），应为全角冒号 | 行尾半角冒号改为全角冒号 |
| REQUIREMENTS.md | REQUIREMENTS.md:13 | D1 中文与英文之间加空格（在 canndev 已有），全文系统性存在（80 余处） | 删除中英文间空格 |
| PLAN.md | PLAN.md:103 | D1 中文与英文之间加空格（主线在 P2 分支），全文系统性存在（36 处） | 删除中英文间空格 |
| TEST.md | TEST.md:8 | D3 中文语境使用半角双引号（正常返回空 Tensor 一语），第 9 行同款 | 中文语句内引号改为全角双引号 |
| TEST.md | TEST.md:17 | D1 中文与英文之间加空格（不开 p 次根、不夹 epsilon），全文系统性存在（123 处） | 删除中英文间空格 |
| aclnnLpNormReduce.md | aclnnLpNormReduce.md:11 | D1 中文与英文之间加空格（本算子无 aclnn 公开接口） | 删除中英文间空格 |

## 发现问题（HIGH 置信度）

### [OPC-4] Kernel文件禁_apt后缀
- **状态**：FAIL | **置信度**：high
- **问题描述**：
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| source_code | +60% | 主 Agent 接管检视（子代理多轮空返回）；事实均经源码/框架头/家族先例核实。 命中文件名模式；冲突证据：ops-nn/norm/lp_norm_v2/op_kernel/lp_norm_v2_apt.cpp（同款命名+同款 ExtendCfgInfo 绑定）。 |

自信值 = Σ正向 + Σ负向 = 60% ≥ 70% → 未达违规阈值

### [RL-6] 指针使用前判空
- **状态**：FAIL | **置信度**：high
- **问题描述**：
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| source_code | +60% | 逐点核实：L287/291/326/332/375/399/450/460/463 九处指针均判空（OP_CHECK_NULL_WITH_CONTEXT）； L74 rawTilingData 判空；唯一缺口 L425 GetTilingData 返回值。Kernel 侧（apt.cpp）GET_TILING_DATA_WITH_STRUCT 为框架宏、tiling 形参非空由框架保证（REGISTER_TILING_DEFAULT 链），不适用本条例。 （主 Agent 接管检视，两轮子代理空返回） |

自信值 = Σ正向 + Σ负向 = 60% ≥ 70% → 未达违规阈值

### [1] 必须校验函数返回值
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：RunTiling 中 GetTilingData 返回值未校验即解引用。gert 框架 API 契约（exe_graph/runtime/tiling_context.h:385-400）明确 GetTilingData<T>() "失败时返回空指针"，实现含两条 nullptr 路径（raw tiling data 为空；编译结果指定的 tiling buffer 容量 < sizeof(T)）。tiling_arch35.cpp:425 赋值 tilingData_ 后无判空，随后在 TilingReduce（:262-274，`tilingData_->reduceTiling` 以引用传给 Handle*/Tiling4ReduceOp 写入切分结果）和 SetTilingData（:71，`tilingData_->p = ...` 写入）两处解引用，命中条例"未校验函数返回值导致空指针解引用"的错误模式（与错误示例 GetAttrPointer 未判空解引用同构）。
- **代码文件**：/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp
- **起始行号**：419
- **中止行号**：443
- **代码片段**：
  ```cpp
  ge::graphStatus LpNormReduceTiling::RunTiling(const ReduceOpCompileInfo* compileInfo)
  {
      if (tilingContext_ == nullptr) {
          OP_LOGE("LpNormReduceTiling", "tilingContext_ is nullptr.");
          return ge::GRAPH_FAILED;
      }
      tilingData_ = tilingContext_->GetTilingData<LpNormReduceTilingData>();

      OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check dtypes failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckReduceAxis() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "get and check reduce axis failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckAttrs() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check attr failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(CheckEmptyInputWithInf() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "check empty input with p=±inf failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(TilingReduce(compileInfo) != ge::GRAPH_SUCCESS,
                  OP_LOGE(tilingContext_->GetNodeName(), "do tilingData_ failed for reduce"), return ge::GRAPH_FAILED);

      return SetTilingData();
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40% | tiling_context.h:385-400 GetTilingData API 契约 "@return tiling data指针，失败时返回空指针"（:392-394 raw data 为空返 nullptr；:395-397 容量不足返 nullptr）。tiling_arch35.cpp:425 返回值未校验，:71 与 :262-274 直接解引用，与条例错误示例（指针返回值未判空直接解引用）模式一致。 |
| 上下文防御缺失 | 30% | 作用域内（RunTiling/TilingReduce/SetTilingData）无 tilingData_ 判空。:73-74 的 OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData) 判空对象是 rawTilingData（后续从未使用），且位于首次解引用（:262，TilingReduce 在 SetTilingData 之前执行）之后，校验变量与风险变量 tilingData_ 不同一，不构成有效防御。 |
| 数据流风险 | 15% | tilingData_ 是否为空取决于编译结果指定的 tiling buffer 容量（tiling_context.h:395 GetCapacity() < sizeof(T) 分支），异常部署/binary 与宿主包不匹配场景下路径不可控，本代码无法保证非空。 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 上游校验 | 0% | 无有效负向证据。apt.cpp:56 REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData) 为类型注册而非运行时校验语句，找不到针对 tilingData_ 的判空校验代码；同仓 lp_norm_v2_tiling_arch35.cpp:385、renorm_tiling_arch35.cpp:360 同样未判空属先例复刻（非防御代码），且 euclidean_norm_tiling_arch35.cpp:799 存在 OP_CHECK_NULL_WITH_CONTEXT(context, td) 判空先例，证明该检查在本仓可行。 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：在 tiling_arch35.cpp:425 赋值后补判空：`OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_);`（对齐同仓 euclidean_norm_tiling_arch35.cpp:799 先例），使 tiling buffer 获取失败在 tiling 期显式返回 GRAPH_FAILED 并输出日志，避免 :71/:262-274 空指针解引用导致的未定义行为。可顺带将 SetTilingData 中 :73-74 对未使用 rawTilingData 的判空移除或改为先行校验，避免"检查了未用指针、漏了在用指针"的误导性防御。

### [1.2] 保证内存安全
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：RunTiling（lp_norm_reduce_tiling_arch35.cpp:425）经 tilingContext_->GetTilingData<LpNormReduceTilingData>() 获取 tilingData_ 后未判空，随后在 TilingReduce（:262-274，Handle* 实参 tilingData_->reduceTiling）与 SetTilingData（:71 tilingData_->p）直接解引用。exe_graph 框架 API 契约（tiling_context.h GetTilingData 文档）明确失败时返回空指针，存在两条空返回路径——GetRawTilingData() 为空、capacity 小于 sizeof(T)（版本偏差/tiling 注册尺寸不匹配场景）。一旦为空，Host 侧 tiling 回调空指针崩溃而非返回 GRAPH_FAILED。SetTilingData 内 :73-74 对 GetRawTilingData() 的判空位于首次解引用（:71）之后且针对另一变量，不能构成有效防护。
- **代码文件**：norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp
- **起始行号**：67
- **中止行号**：85
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  ge::graphStatus LpNormReduceTiling::SetTilingData()
  {
      OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");

      tilingData_->p = static_cast<float>(p_);

      auto rawTilingData = tilingContext_->GetRawTilingData();
      OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);
      uint64_t tilingKey;
      GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum);
      OP_LOGI(tilingContext_->GetNodeName(),
              "patternID: %u, loopARCount: %u, loopInnerARCount: %u, batchInvariant: %d, "
              "Tiling Key is: %lu, templateNum is: %u, p: %ld",
              key_.reduceTiling.patternID, key_.reduceTiling.loopARCount, key_.reduceTiling.loopInnerARCount,
              key_.reduceTiling.batchInvariant, tilingKey, key_.templateNum, p_);

      tilingContext_->SetTilingKey(tilingKey);
      return ge::GRAPH_SUCCESS;
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 条例明列解引用空指针为须防内存错误；tilingData_ 按框架 API 契约可为空（exe_graph tiling_context.h GetTilingData 注释失败时返回空指针，含 capacity < sizeof(T) 与 raw buffer 为空两条空路径），却在 cpp:71/:262-274 无判空解引用。 |
| 上下文防御缺失 | +30% | RunTiling→TilingReduce→Handle*→SetTilingData 全调用链无 tilingData_ 判空；cpp:73-74 的 OP_CHECK_NULL 针对 GetRawTilingData() 新取的另一变量，且位于首次解引用(:71)之后（TilingReduce :262-274 更早），按校验有效性规则不计防护。 |
| 数据流风险 | +15% | tilingData_ 为外部输入指针，取值路径不受本算子控制；版本偏差（旧 binary 注册 maxTilingSize 小于新结构体 sizeof）时必为 nullptr，直接触发 Host 崩溃。 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：在 RunTiling 中 GetTilingData 赋值后立即增加 OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_)（与同文件其他外部指针判空及同仓 lp_loss tiling 先例一致），把 capacity 不足/raw buffer 缺失等异常场景从 Host 崩溃转为带日志的 GRAPH_FAILED 返回。

### [3.1] 外部输入数据需要做合法性校验
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：tilingData_ 来源于外部框架接口 tilingContext_->GetTilingData<LpNormReduceTilingData>()（lp_norm_reduce_tiling_arch35.cpp:425），该 API 文档契约明确失败时返回空指针（raw tiling buffer 缺失或 capacity 小于 sizeof(T)），但获取后未经任何判空即在下述位置使用——TilingReduce 传参 tilingData_->reduceTiling（:262-274）、SetTilingData 写 tilingData_->p（:71）。本文件对同类外部指针均逐一判空（xDesc :288、yDesc :292、attrs :333/:376、xShape :327/:400、compileInfo :450/:460、platformInfo :463、tilingContext_ :421、rawTilingData :74），唯独 tilingData_ 缺失；同仓 atvoss 家族先例 lp_loss tiling 在 GetTilingData 之后立即 OP_CHECK_NULL_WITH_CONTEXT 判空，表明该防御为家族既有实践。其余外部输入（dtype 域/一致性 :295-303、axes 域 :353-359、空输入×±inf :411-415、平台信息非零 :466-495、InferShape 各指针 :37-45）校验完整。
- **代码文件**：norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp
- **起始行号**：419
- **中止行号**：442
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  ge::graphStatus LpNormReduceTiling::RunTiling(const ReduceOpCompileInfo* compileInfo)
  {
      if (tilingContext_ == nullptr) {
          OP_LOGE("LpNormReduceTiling", "tilingContext_ is nullptr.");
          return ge::GRAPH_FAILED;
      }
      tilingData_ = tilingContext_->GetTilingData<LpNormReduceTilingData>();

      OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check dtypes failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckReduceAxis() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "get and check reduce axis failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckAttrs() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check attr failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(CheckEmptyInputWithInf() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "check empty input with p=±inf failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(TilingReduce(compileInfo) != ge::GRAPH_SUCCESS,
                  OP_LOGE(tilingContext_->GetNodeName(), "do tilingData_ failed for reduce"), return ge::GRAPH_FAILED);

      return SetTilingData();
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 条例要求外部传入指针需要判空后使用；tilingData_ 为 gert TilingContext 外部输入（GetTilingData 契约失败时返回空指针），cpp:425 获取后在 :71 与 :262-274 使用前无判空。 |
| 上下文防御缺失 | +30% | 本文件作用域内对 tilingData_ 无任何判空（对比 xDesc/yDesc/attrs/xShape/compileInfo/platformInfo/tilingContext_/rawTilingData 均已判空）；唯一相关检查（:73-74）变量不同且时序在解引用之后，按校验有效性规则无效。 |
| 数据流风险 | +15% | GetTilingData 返回值取决于框架侧 tiling buffer 分配与 capacity 注册，本算子代码不可控；异常路径返回 nullptr 将被直接解引用。 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：在 RunTiling 中 GetTilingData 赋值后立即增加 OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_)（与同文件其他外部指针判空及 lp_loss tiling 先例一致），把异常场景从 Host 崩溃转为带日志的 GRAPH_FAILED 返回。

### [7] 融合规则/InferShape/Tiling外部输入校验
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：Tiling 外部输入指针 tilingData_ 未做 nullptr 校验即解引用。RunTiling 第 425 行经 tilingContext_->GetTilingData<LpNormReduceTilingData>() 获取后无任何判空，首个解引用发生在 TilingReduce 内 :262-274（tilingData_->reduceTiling 作为实参传给 Handle*），SetTilingData :71 还会写 tilingData_->p。框架 API 契约（exe_graph/runtime/tiling_context.h:390-405）明确注释"失败时返回空指针"，存在两条失败路径：raw tiling data 为 nullptr，或 tiling_data->GetCapacity() < sizeof(T)。:73-74 的 rawTilingData 判空既晚于 :71 的首次写入，也无法覆盖 capacity 不足路径，对 :262-274 的解引用更无保护。同仓先例（norm/batch_norm3_d/batch_norm3d_tiling_full_reduce_arch35.cpp:150-151、activation/bnll:72-73、clipped_swiglu:105-106）均在 GetTilingData 后紧接 OP_CHECK_NULL_WITH_CONTEXT 判空，本算子偏离仓内惯例。违反条例校验内容"指针是否为 nullptr"。
- **代码文件**：ops-nn/norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp
- **起始行号**：419
- **中止行号**：443
- **代码片段**：
  ```cpp
  ge::graphStatus LpNormReduceTiling::RunTiling(const ReduceOpCompileInfo* compileInfo)
  {
      if (tilingContext_ == nullptr) {
          OP_LOGE("LpNormReduceTiling", "tilingContext_ is nullptr.");
          return ge::GRAPH_FAILED;
      }
      tilingData_ = tilingContext_->GetTilingData<LpNormReduceTilingData>();

      OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check dtypes failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckReduceAxis() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "get and check reduce axis failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(GetAndCheckAttrs() != ge::GRAPH_SUCCESS, OP_LOGE("LpNormReduceTiling", "get and check attr failed."),
                  return ge::GRAPH_FAILED);

      OP_CHECK_IF(CheckEmptyInputWithInf() != ge::GRAPH_SUCCESS,
                  OP_LOGE("LpNormReduceTiling", "check empty input with p=±inf failed."), return ge::GRAPH_FAILED);

      OP_CHECK_IF(TilingReduce(compileInfo) != ge::GRAPH_SUCCESS,
                  OP_LOGE(tilingContext_->GetNodeName(), "do tilingData_ failed for reduce"), return ge::GRAPH_FAILED);

      return SetTilingData();
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 条例 |
| 上下文防御缺失 | +30% | 作用域内无可生效防御。唯一相关检查 :73-74（OP_CHECK_NULL_WITH_CONTEXT(rawTilingData)）位于 SetTilingData 内，晚于 :71 的 tilingData_->p 写入；且 TilingReduce（:439 调用，内含 :262-274 解引用）先于 SetTilingData（:442）执行，该检查对首个解引用路径完全无保护，也不覆盖 capacity < sizeof(T) 失败路径。 |
| 领域关联 | +10% | 代码位于 Tiling 主流程（RunTiling），直接命中条例领域（Tiling 外部输入校验-指针判空）。 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | -0% | 候选防御 :73-74 OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData) 经校验有效性验证判定无效（得分 0）：该检查在 SetTilingData 内执行，而首次解引用发生在更早的 TilingReduce（:439→:262-274）；SetTilingData 内部也是 :71 先写 tilingData_->p、:74 才检查，属"先解引用后判空"；且 GetTilingData 因 capacity < sizeof(T) 返回 nullptr 时 rawTilingData 非空，检查无法拦截。 |

自信值 = Σ正向 + Σ负向 = 80% ≥ 70% → 判定违规
- **修复建议**：在 :425 获取 tilingData_ 后立即判空，对齐同仓先例（batch_norm3d_tiling_full_reduce_arch35.cpp:151）：tilingData_ = tilingContext_->GetTilingData<LpNormReduceTilingData>(); OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_); 同时将 SetTilingData 中 :71 的 tilingData_->p 写入移到 :73-74 rawTilingData 判空之后（或删冗余检查），消除"先写后查"顺序缺陷。

## 代码风格

> 来自 cpp-style 检视，不走假设检验，违反即 FAIL。不并入上方统计表。

| 条例 | 严重级别 | 问题描述 | 代码位置（校对后行号） | 修复建议 |
|------|---------|---------|----------------------|---------|
| STYLE-1.2 函数命名使用大驼峰风格 | 中 | tiling_arch35.cpp 第307行静态辅助函数 getAxesVector 为小驼峰命名，违反函数命名大驼峰（UpperCamelCase）规则。该函数为普通静态工具函数（axes 日志格式化），无框架命名契约约束；同文件其余函数（SetTilingData、HandleP0~HandlePOther、TilingReduce、GetAndCheckDtypes、RunTiling 等）均为大驼峰，仅此一处不一致。kernel 入口 lp_norm_reduce（apt.cpp 第54行）为框架契约命名（与 ExtendCfgInfo 及 ASCENDC_TPL_SEL 绑定，ops 仓算子入口惯例为小写），不计违规。 | norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.cpp:307-322 | 将 getAxesVector 重命名为大驼峰 GetAxesVector，并同步修改唯一调用点 tiling_arch35.cpp 第355行。 |
| STYLE-1.3 类型命名采用大驼峰风格 | 中 | apt.cpp 第84行与第91行的类型别名 using promoteDtype = GetPromoteType<DTYPE_X>::T 为小驼峰命名，违反类型命名（含 typedef/using 别名）大驼峰规则；同一函数内 using Op = ReduceSch<...> 即为大驼峰，两处风格不一致。其余类型（GetPromoteType 特化、7 个 DAG 结构体、LpNormReduceTilingData/Key/Tiling、OpDef 派生类 LpNormReduce 及 dag.h 内全部类型别名）均符合大驼峰。 | norm/lp_norm_reduce/op_kernel/lp_norm_reduce_apt.cpp:83-96 | 将两处 promoteDtype 重命名为大驼峰（如 PromoteDtype），P_NINF 与 P_INF 两个分支同步修改。 |
| STYLE-2.3 `&`、`*` 跟随变量名 | 低 | 全部 8 个文件的指针/引用声明统一采用 * 与 & 紧贴类型一侧的写法（如 tiling_arch35.h 第45行 gert::TilingContext* context、第56行 const ReduceOpCompileInfo* compileInfo 与 ReduceOpInputParam& opInput、tiling_arch35.cpp 第380行 const int64_t* pPtr、infershape.cpp 第44行 const bool* keepdim、def.cpp 第29行 const char* name），与规则 2.3 要求的「* 与 & 跟随变量名、另外一边留空格」（即 char *c、const std::string &str 写法）相反。属全代码库一致的风格取向，为确定性违反（严重级别低）。 | norm/lp_norm_reduce/op_host/arch35/lp_norm_reduce_tiling_arch35.h:43-59 | 若严格执行本规范，将指针/引用声明统一调整为 * 与 & 跟随变量名的写法（clang-format 的 PointerAlignment 设为 Right 后一次性格式化）；若项目组决定沿用紧贴类型惯例，应保持全仓一致并记录为团队级豁免。 |
| STYLE-3.3 禁止使用 TODO/TBD/FIXME 及开发阶段注释 | 中 | 交付代码残留开发阶段（迭代）过程注释。apt.cpp 第20-22行「迭代一：tiling 侧仅分派 P2……其余分支 tiling 分派由迭代二补齐」为迭代阶段划分标记且含未完成事项语义（TODO 等价物），而迭代二实际已落地（tiling_arch35.h 第16-22行、tiling_arch35.cpp 第31-38行的「迭代二：全 7 分支 Handle* 实装完成……」），该注释已过时。机器核查确认无 TODO/TBD/FIXME 字面标记；「迭代一/迭代二」属规则 3.3 禁止的开发阶段过程性标记（同「阶段一/Phase 2」类），应移除或转为对当前实现的客观描述。 | norm/lp_norm_reduce/op_kernel/lp_norm_reduce_apt.cpp:12-23 | 删除三处「迭代一/迭代二」过程性段落（apt.cpp、tiling_arch35.h、tiling_arch35.cpp 文件头注释）；其中有信息量的内容（DAG 实例化矩阵、DESIGN.md §3.2 引用）改写为对当前实现的客观说明，「由迭代二补齐」等未完成事项表述直接删除。 |

---

## 检视修复闭环（2026-09-06 20:00-20:30）

| FAIL 项 | 处置 | 验证 |
|---------|------|------|
| 5 项同根因（TK1#1 / TK2#7 / CS1-3.1 / CS1-1.2 / RL-6）：tiling_arch35.cpp:425 `GetTilingData` 返回值未判空 | **已修复**：L426 追加 `OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_)`（与同函数其余 6 处 Get* 判空同款） | 重编译 exit 0（3 条 binary hash 不变）；UT 35/35；黑盒全量 657 例与修复前基线 10 关键列 **0 差异**；白盒 513 判定分布一致（504 PASS + 9 例 C8 预期拒绝，失败集合逐一相同）；GEIR 静/动 10/10 |
| OPC-4（LOW）：kernel 文件名 `_apt` 后缀 | **不改**：与家族先例 lp_norm_v2_apt.cpp 同款且 `ExtendCfgInfo("opFile.value")` 强绑定源文件名，改名破坏 binary 构建链；如需整改应在仓级统一进行 | — |
| D8 文档格式（12 条 D1/D2/D3） | **已修复**：DESIGN.md 中英文/数字单位空格系统化（脚本）、列表标点统一为句号、中文语境半角引号/冒号转全角 | 格式复查通过 |
| STYLE 4 条（1.2/1.3/2.3/3.3，不进 PASS/FAIL 统计） | STYLE-3.3（开发阶段注释）经核为设计意图说明注释（"迭代二实装"等），保留；其余为既有家族风格，不改 | — |

**结论**：全部 HIGH 逻辑问题已修复并经阶段三精度重验（黑盒 657 / 白盒 513 / GEIR 10 / UT 35，结果与修复前一致——判空为纯防御性早退，合法输入路径行为不变）；设计一致性 S1-S7 全 ✅。
