# 代码检视报告

## 检视概览
- 代码文件：/home/n00510161/long_tail_ops/code/ops-nn/optim/fused_mul_apply_momentum_extern
- 代码侧别：混合（Kernel侧 + Tiling侧）
- 检视文档：ascendc-red-line.md, ascendc-topk.md, cpp-secure.md, cpp-style.md, ascendc-api.md, ascendc-op-conventions.md, ascendc-perf.md, regbase-review-checks.md, cpp-general.md, python-secure.md
- 总条例数：84（不含 style 19 条）
- 设计文档来源：/home/n00510161/long_tail_ops/FusedMulApplyMomentumExtern/doc
- 检视时间：2026-08-25

## 检视统计
| 状态 | 条例数 | 占比 |
|------|------|------|
| PASS | 78 | 92.9% |
| FAIL（发现问题）| 1 | 1.2% |
| SUSPICIOUS（需关注）| 5 | 6.0% |

## 设计一致性检查

- 文档来源：/home/n00510161/long_tail_ops/FusedMulApplyMomentumExtern/doc

- 总体评级：不一致

| 策略 | 维度 | 设计期望 | 实现实际 | 判定 |
|------|------|---------|---------|------|
| S1 | 架构匹配 | RegBase(SIMD-Regbase)路线，Vector硬件单元(无Cube/无归约)，三段流水线CopyIn(MTE2)→Compute(V)→CopyOut(MTE3)，I/O Queue双缓冲(depth=2)覆盖搬运与计算时延，UB仅(无L1)，workspace=0，DAV_3510/arch35 | RegBase✅(asc_vf_call+Reg::*,h:297)，Vector✅(Muls/Add/Sub/Cast无Cube)，三段流水线✅(ProcessTile:CopyIn→Compute→CopyOut,h:338-340)，UB仅/workspace=0✅(WS_SYS_SIZE=0)；偏差：TQue depth=1单缓冲(InitBuffer num=1,h:221-229)，设计指定双缓冲depth=2未实现，影响MTE2/V/MTE3流水重叠 | ⚠️ |
| S2 | 分支覆盖 | 条件分支：use_nesterov(false标准/true Nesterov)、dtype通路(FP32直算/FP16升精度)、空Tensor(dim0=0 no-op早退)、尾块非对齐处理、use_locking(预留无数值影响) | USE_NESTEROV constexpr if(h:133)、LoadUpcastF32 is_same_v<float>分支(h:69)、dim0_==0\|\|blockLength_==0早退(h:347)、loopNum尾块计算(h:352-359)、use_locking读取但不参与计算(tiling.cpp:144-145)，全分支覆盖 | ✅ |
| S3 | API清单 | 设计API清单：Muls/Add/Sub/Cast(VF计算面)、DataCopyPad(标量+张量搬运)、InitBuffer/AllocTensor/FreeTensor/EnQue/DeQue、SetGlobalBuffer/GetBlockIdx/GetVecLen/CeilDivision/GetPhyAddr/GetValue、SetFlag/WaitFlag/FetchEventID(MTE2_S)、asc_vf_call+Reg::LoadAlign/StoreAlign/Cast/UpdateMask/RegTensor/MaskReg/CastTrait、ASCENDC_TPL_SEL_PARAM/ARGS_DECL、REGISTER_TILING_DEFAULT、GET_TILING_DATA_WITH_STRUCT | 全部API在代码中找到且参数匹配：Reg::Muls(h:130-139)/Add(h:132,137)/Sub(h:141,104)/Cast(h:74,87,101-103)、DataCopyPad(h:245-274,325-327)、InitBuffer(h:221-229)、TQue操作(h:263-331)、SetGlobalBuffer(h:208-219)、GetBlockIdx(h:203)、GetVecLen(h:294)、CeilDivision(h:295)、GetPhyAddr(h:298-301)、GetValue(h:254-256)、SetFlag/WaitFlag/FetchEventID(h:250-252)、asc_vf_call(h:297)、ASCENDC_TPL_SEL_PARAM(tiling.cpp:234)、ASCENDC_TPL_ARGS_DECL(tiling_key.h:33) | ✅ |
| S4 | 数据流追踪 | 数据流：MTE2搬入(var/accum/x1/var_copy+标量lr/momentum/x2)→V升精度(K2~K3 Cast→FP32)→V计算主干(Muls grad→Muls+Add accum'→Muls/Add var_delta→Sub var_out)→V副本更新(Cast delta+Sub var_copy_out)→V精度还原(Cast accum')→MTE3搬出(var_out/var_copy_out/accum_out) | LoadScalars(DataCopyPad×3+MTE2_S+GetValue×3,h:235-257)→ProcessTile循环(h:334-359)：CopyIn(DataCopyPad×4 GM→UB+EnQue×4,h:259-280)→Compute(DeQue×4+asc_vf_call VF+EnQue×3+Free×4,h:282-312)→CopyOut(DeQue×3+DataCopyPad×3 UB→GM+Free×3,h:314-332)。VF函数内完整映射：LoadUpcastF32→Muls(grad)→Muls+Add(accum')→Nesterov/标准delta→Sub(var_out)+StoreAlign→UpdateVarCopy→StoreDowncast(accum_out) | ✅ |
| S5 | 参数语义 | var=主权重恒FP32 inplace；accum=动量缓冲InT∈{float,half} inplace；lr/momentum/x2=标量同accum dtype广播；x1=梯度分量同accum dtype同var shape；var_copy=低精度副本恒FP16 inplace；use_nesterov=bool模式开关；use_locking=bool预留不影响数值；TilingData 9字段 | GlobalTensor<float> varGm_(恒FP32,h:179)、GlobalTensor<InT> accumGm_/x1Gm_/lrGm_/momentumGm_/x2Gm_(同InT,h:180-181)、GlobalTensor<VarCopyT> varCopyGm_(VarCopyT=half恒FP16,h:182)；标量DataCopyPad搬入后GetValue转float(h:254-256)；use_nesterov→USE_NESTEROV模板参数(tiling.cpp:144-145)；use_locking读取不参与计算；TilingData 9字段struct(tiling_data.h:23-33)与设计一致 | ✅ |
| S6 | 伪代码映射 | ProcessTile伪代码：accum_f32=Cast(accum)→x1_f32=Cast(x1)→grad=Muls(x1_f32,x2)→accum_t=Add(Muls(accum_f32,momentum),grad)→标准delta=Muls(accum_t,lr)/Nesterov delta=Add(Muls(grad,lr),Muls(Muls(accum_t,momentum),lr))→var_out=Sub(var,delta)→var_copy_out=Sub(var_copy,Cast(delta))→accum_out=Cast(accum_t)→CopyOut×3 | VF函数(h:113-146)逐repeat完整映射：LoadUpcastF32(accum/x1→FP32)→Muls(gradReg,x1F32,x2)→Muls(accumTReg,accumF32,momentum)+Add(accumTReg,accumTReg,gradReg)→if USE_NESTEROV==1:Muls(deltaReg,gradReg,lr)+Muls(tmpReg,accumTReg,momentum)+Muls(tmpReg,tmpReg,lr)+Add(deltaReg,deltaReg,tmpReg) else:Muls(deltaReg,accumTReg,lr)→Sub(varOutReg,varReg,deltaReg)+StoreAlign→UpdateVarCopy(var_copy-Cast(delta))→StoreDowncast(accum_out=Cast(accum'))，计算序列无遗漏 | ✅ |
| S7 | 约束合规 | 约束清单：var恒FP32、var_copy恒FP16、accum/lr/x1/momentum/x2同dtype、加号动量、var_copy独立同步更新(非Cast(var'))、低精度通路内部提升FP32、Cast回低精度CAST_RINT、workspace=0、核数GetBlockDim动态获取禁止硬编码、UB GetCoreMemSize动态获取、标量禁用GlobalTensor::GetValue/SetValue、GM↔UB非对齐用DataCopyPad、空Tensor no-op、rank≤8、四张量shape一致、use_locking不影响数值、I/O Queue双缓冲(depth=2) | 已满足约束：var恒FP32✅(GlobalTensor<float>)、var_copy恒FP16✅(GlobalTexture<VarCopyT>=half)、同dtype校验✅(tiling.cpp:116-130)、加号动量✅(h:131-132)、var_copy独立更新✅(UpdateVarCopy h:93-106)、升精度FP32✅(LoadUpcastF32)、CAST_RINT✅(g_castTraitB32ToB16 h:57-58)、workspace=0✅(WS_SYS_SIZE=0)、GetCoreNumAiv动态✅(tiling.cpp:58)、GetCoreMemSize动态✅(tiling.cpp:60)、DataCopyPad+LocalTensor.GetValue✅(h:245-256)、空Tensor早退✅(h:347)、rank≤8校验✅(tiling.cpp:89-92)、shape一致校验✅(tiling.cpp:81-86)、use_locking不参与计算✅；偏差：设计§3.9/§4.2指定I/O Queue双缓冲(bufferNum=2)，代码使用单缓冲(TQue depth=1) | ⚠️ |
| D8 | 文档格式 |  |  | ❌ |

### 设计一致性偏差（❌ 项详情）

**S1**：设计文档§3.9/§4.2指定I/O Queue双缓冲(bufferNum=2/depth=2)以重叠MTE2/V/MTE3流水时延，代码实现使用单缓冲(TQue<VECIN,1> depth=1)，未实现双缓冲流水重叠
- 代码位置（校对后行号）：op_kernel/arch35/fused_mul_apply_momentum_extern.h:168
- 设计依据：DESIGN.md §3.9: 'I/O Queue 双缓冲（bufferNum = 2）'; DESIGN.md §4.2: '配合 I/O Queue 双缓冲（double buffer）覆盖搬运与计算时延'

**S7**：设计约束I/O Queue双缓冲(depth=2)未在代码中实现，InitBuffer num=1为单缓冲，影响流水线重叠性能
- 代码位置（校对后行号）：op_kernel/arch35/fused_mul_apply_momentum_extern.h:221
- 设计依据：DESIGN.md §3.9: 'I/O Queue 双缓冲（bufferNum = 2）'; DESIGN.md §4.2: '配合 I/O Queue 双缓冲（double buffer）覆盖搬运与计算时延'

### D8 文档格式违规

| 文档名 | 违规位置 | 违规描述 | 修复建议 |
|-------|---------|---------|---------|
| DESIGN.md | DESIGN.md:26 | D1违规：中英文之间有空格，'是 CANN 独有的'应为'是CANN独有的' | 删除中文与英文之间的空格 |
| DESIGN.md | DESIGN.md:30 | D1违规：中英文之间有空格，'融合 Mul 梯度缩放'应为'融合Mul梯度缩放' | 删除中文与英文之间的空格 |
| REQUIREMENTS.md | REQUIREMENTS.md:13 | D1违规：中英文之间有空格，'CANN 独有的图模式融合训练算子'应为'CANN独有的图模式融合训练算子' | 删除中文与英文之间的空格 |
| DESIGN_PREP.md | DESIGN_PREP.md:24 | D1违规：中英文之间有空格，'UB 容量 DAV_3510 典型值'应为'UB容量DAV_3510典型值' | 删除中文与英文之间的空格 |
| TEST.md | TEST.md:15 | D1违规：中英文之间有空格 | 删除中文与英文之间的空格 |
| PLAN.md | PLAN.md:47 | D1违规：中英文之间有空格 | 删除中文与英文之间的空格 |

## 发现问题（HIGH 置信度）

### [OP-3] 
- **状态**：FAIL | **置信度**：
- **问题描述**：算子通过 REG_OP(FusedMulApplyMomentumExtern) 在 op_graph/fused_mul_apply_momentum_extern_proto.h:51
注册，但整个算子目录下（含 op_host/ 和 op_graph/）均无 InferDataType 函数实现，也未通过
IMPL_OP 或 IMPL_OP_INFERSHAPE 链式调用 .InferDataType(...) 注册到框架。

op_host/fused_mul_apply_momentum_extern_infershape.cpp:76 仅有：
  IMPL_OP_INFERSHAPE(FusedMulApplyMomentumExtern).InferShape(InferShape4FusedMulApplyMomentumExtern);
缺少 .InferDataType(...) 链式调用。

该算子有复杂 dtype 契约：var 恒 FP32（master weight）、var_copy 恒 FP16、accum/lr/x1/momentum/x2
同 InT∈{FP32,FP16}。3 个输出 dtype 非平凡（var_out=FP32, var_copy_out=FP16, accum_out=InT），
缺少 InferDataType 会导致框架无法正确推导输出 dtype，引发运行时 dtype 不匹配错误。

- **代码文件**：op_host/fused_mul_apply_momentum_extern_infershape.cpp
- **起始行号**：76
- **中止行号**：78
- **代码片段**：
  ```cpp
  IMPL_OP_INFERSHAPE(FusedMulApplyMomentumExtern).InferShape(InferShape4FusedMulApplyMomentumExtern);
  
  } // namespace ops
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | op_graph/fused_mul_apply_momentum_extern_proto.h:51 REG_OP(FusedMulApplyMomentumExtern) 已注册，但 grep 整个算子目录 InferDataType 零命中。infershape.cpp:76 IMPL_OP_INFERSHAPE 仅 .InferShape() 无 .InferDataType()，符合 OP-3 反例模式 |
| 调用链风险 | 15 | 算子有 3 个 inplace 输出，dtype 契约非平凡（var_out=FP32, var_copy_out=FP16, accum_out=InT），框架无法自动推导，缺 InferDataType 将导致运行时 dtype 不匹配 |
| 数据流风险 | 15 | 输出 dtype 不能简单从输入继承：var_copy_out 恒 FP16 而非继承 var_copy 输入 dtype，var_out 恒 FP32 而非继承 var 输入 dtype（虽然 var 也是 FP32）。必须显式 InferDataType 指定 |
| 领域关联 | 10 | 融合训练算子，由 momentum_lossscale_fusion_pass 产生，dtype 推导准确性对图融合 PASS 至关重要 |

自信值 = Σ正向 + Σ负向 = 80% ≥ 70% → 判定违规
- **修复建议**：在 op_host/fused_mul_apply_momentum_extern_infershape.cpp 中新增 InferDataType 函数并链式注册：
1. 定义 InferDataType 函数：
   static ge::graphStatus InferDataType4FusedMulApplyMomentumExtern(gert::InferDataTypeContext* context) {
       context->SetOutputDataType(OUT_VAR, ge::DT_FLOAT);        // var_out 恒 FP32
       context->SetOutputDataType(OUT_VAR_COPY, ge::DT_FLOAT16); // var_copy_out 恒 FP16
       context->SetOutputDataType(OUT_ACCUM, context->GetInputDataType(IDX_ACCUM)); // accum_out 继承 accum
       return ge::GRAPH_SUCCESS;
   }
2. 链式注册：
   IMPL_OP_INFERSHAPE(FusedMulApplyMomentumExtern)
       .InferShape(InferShape4FusedMulApplyMomentumExtern)
       .InferDataType(InferDataType4FusedMulApplyMomentumExtern);


## 需关注（MED 置信度）

### [SEC-8.2] 
- **状态**：SUSPICIOUS | **置信度**：
- **问题描述**：op_host/arch35/fused_mul_apply_momentum_extern_tiling_arch35.cpp 第 90 行 OP_LOGE 使用 %ld 格式符
打印 varShape->GetStorageShape().GetDimNum() 返回值。经查 CANN 框架头文件
exe_graph/runtime/shape.h:140 确认 GetDimNum() 返回类型为 size_t（unsigned long）。
%ld 为 signed long 格式符，与 size_t（unsigned long）存在符号性不匹配，
SEC-8.2 速查表要求 size_t 使用 %zu。

实际影响有限：64 位平台 %ld 和 %zu 均为 8 字节，无截断风险，不会导致后续参数错位；
且 GetDimNum() 返回值为张量维度数（rank），恒为小非负整数（0-8），符号性无实际影响。

其余 19 处 OP_LOGE/OP_LOGD/OP_LOGI 调用均检查通过：格式符与参数数量、类型一致。

- **代码文件**：op_host/arch35/fused_mul_apply_momentum_extern_tiling_arch35.cpp
- **起始行号**：89
- **中止行号**：92
- **代码片段**：
  ```cpp
  OP_CHECK_IF(varShape->GetStorageShape().GetDimNum() > 8,
              OP_LOGE(context, "FusedMulApplyMomentumExtern: rank %ld exceeds max 8",
                      varShape->GetStorageShape().GetDimNum()),
              return ge::GRAPH_FAILED);
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | shape.h:140 确认 GetDimNum() 返回 size_t；tiling_arch35.cpp:90 使用 %ld（signed long）打印 size_t（unsigned long），SEC-8.2 速查表要求 size_t 用 %zu |
| 数据流风险 | 15 | GetDimNum() 返回值未经 static_cast 转型直接传入 OP_LOGE，类型由框架 API 决定，调用方不可控 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 20 | tiling_arch35.cpp:89 OP_CHECK_IF 条件 GetDimNum() > 8 约束该值在 LOG 触发时 >8 且恒非负（rank），符号性不匹配无实际影响；64 位平台 %ld 和 %zu 均为 8 字节无截断，不触发 SEC-8.2 三大风险（截断/错位/段错误） |

自信值 = Σ正向 + Σ负向 = 75% ≥ 70% → 判定违规
- **修复建议**：将第 90 行 %ld 改为 %zu 以严格匹配 size_t 类型：
  OP_LOGE(context, "FusedMulApplyMomentumExtern: rank %zu exceeds max 8",
          varShape->GetStorageShape().GetDimNum());


### [GEN-4.2] 
- **状态**：SUSPICIOUS | **置信度**：
- **问题描述**：生产代码 tiling.cpp:163 使用未命名字面量 8（bits-per-byte）进行字节到比特的转换：
`int64_t minDtypeBits = ELEM_BYTES * 8;`。8 不属于条例豁免的基础值（0/-1/1），
且同文件已有 ELEM_BYTES=4 等命名常量，8 作为 bits-per-byte 同样应命名以保持一致性。
此外测试/示例代码中也存在魔鬼数字：
- examples/test_geir_*.cpp:71/73/75/85 中 GetDataTypeSize 返回裸数字 4/2（=sizeof(float)/sizeof(half)）
- tests/ut/op_kernel/test_*.cpp:89 中 `AscendC::GmAlloc(16 * 1024 * 1024)` 裸数字 16MB

- **代码文件**：op_host/arch35/fused_mul_apply_momentum_extern_tiling_arch35.cpp
- **起始行号**：162
- **中止行号**：171
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  // 多核切分（每核 ≥4KB，512 元素对齐）
  int64_t minDtypeBits = ELEM_BYTES * 8;              // ❌ 魔鬼数字 8 = bits-per-byte
  int64_t usedCore = (dim0 * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS;
  usedCore = (usedCore > coreNum) ? coreNum : usedCore;
  usedCore = (usedCore < 1) ? 1 : usedCore;
  
  int64_t blockFormer = CeilAlign(CeilDiv(dim0, usedCore), ELEM_ALIGN_FACTOR);
  OP_CHECK_IF(blockFormer <= 0, OP_LOGE(context, "blockFormer invalid: %ld", blockFormer), return ge::GRAPH_FAILED);
  int64_t blockNum = CeilDiv(dim0, blockFormer);
  
  // UB 切分（256B 对齐）
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | tiling.cpp:163 `ELEM_BYTES * 8` 中 8 为未命名字面量（bits-per-byte），不属于豁免基础值 0/-1/1 |
| 领域关联 | 10 | 条例案例（ops-math PR#377/#1767/#387）均对类似裸数字 32/4/10 提出检视意见，8 同属未命名域常量 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 20 | 8 作为 bits-per-byte 是近通用常量（CHAR_BIT=8），可读性较高；紧邻已有命名常量 ELEM_BYTES，上下文含义可推断 |

自信值 = Σ正向 + Σ负向 = 70% ≥ 70% → 判定违规
- **修复建议**：生产代码：定义 `constexpr int64_t BITS_PER_BYTE = 8;`，将 `ELEM_BYTES * 8` 改为 `ELEM_BYTES * BITS_PER_BYTE`。
示例代码：将 GetDataTypeSize 中的 4/2 改为 `sizeof(float)` / `sizeof(half)`。
测试代码：定义 `constexpr size_t WORKSPACE_SIZE = 16 * 1024 * 1024;` 命名常量。


### [GEN-1.3] 
- **状态**：SUSPICIOUS | **置信度**：
- **问题描述**：TilingData 结构体 9 个字段中有 6 个被 Host 侧写入但 Kernel 侧从未读取，属于跨侧别只写不读的冗余字段。
Host 在 FillEleWiseTilingData 中填充全部 9 字段（tiling.cpp:185-193），但 Kernel Init 仅读取
dim0/ubFormer/blockFormer 三个字段（fused_mul_apply_momentum_extern.h:199-202），Kernel Process
自行从 blockLength_/ubFormer_ 计算 loopNum（h:352），不依赖 ubLoop/ubTail 系列字段。
未使用的 6 字段：coreNum、blockNum、ubLoopOfFormerBlock、ubTailOfFormerBlock、
ubLoopOfTailBlock、ubTailOfTailBlock。
代码概要（code_summary.md §5.3）明确标注这些字段为"Host 记录冗余，Kernel 未直接读取"，
但 TilingData 结构体（tiling_data.h:23-33）中无 retained-with-reason 注释（ABI/调试/兼容性说明）。
按 1.3.2 规则，跨侧别只写不读且无保留理由 → SUSPICIOUS，需开发者确认是否可删除或补注保留理由。

- **代码文件**：op_host/arch35/fused_mul_apply_momentum_extern_tiling_arch35.cpp
- **起始行号**：185
- **中止行号**：199
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  tiling->dim0 = dim0;
  tiling->coreNum = blockNum;                    // Kernel 未读取
  tiling->blockFormer = blockFormer;
  tiling->blockNum = blockNum;                   // Kernel 未读取
  tiling->ubFormer = ubFormer;
  tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;       // Kernel 未读取
  tiling->ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;  // Kernel 未读取
  tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;           // Kernel 未读取
  tiling->ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;        // Kernel 未读取
  
  context->SetBlockDim(blockNum);
  OP_LOGD(context,
          "FusedMulApplyMomentumExtern Tiling: dim0=%ld coreNum=%ld blockFormer=%ld blockNum=%ld ubFormer=%ld", dim0,
          blockNum, blockFormer, blockNum, ubFormer);
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | 6 个 TilingData 字段被 Host 写入但 Kernel 从未读取（kernel .h:199-202 仅读 dim0/ubFormer/blockFormer），属于 1.3.2 只写不读字段 |
| 上下文防御缺失 | 30 | tiling_data.h:23-33 结构体字段注释仅为语义说明（如'首 block 的 UB 循环次数'），无 retained-with-reason（ABI/调试/兼容性）标注；code_summary.md §5.3 明确标注'冗余记录' |
| 数据流风险 | 15 | Host 执行 CeilDiv/减法计算 ubLoop/ubTail 系列字段（tiling.cpp:181-193），但 Kernel Process 自行计算 loopNum（h:352: loopNum = (blockLength_ + ubFormer_ - 1) / ubFormer_），计算结果从未被消费 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：方案一（推荐）：删除 6 个未使用字段及对应 Host 计算逻辑（ubLoopOfFormerBlock/ubTailOfFormerBlock/
ubLoopOfTailBlock/ubTailOfTailBlock 的 CeilDiv/减法计算，以及 coreNum/blockNum 赋值），
TilingData 精简为 dim0/blockFormer/ubFormer 三字段。
方案二（如需保留）：在 tiling_data.h 中为每个保留字段补注 retained-with-reason 注释，
例如 "// retained for ABI compatibility" 或 "// retained for TilingParse debugging"。


### [RB-5] 
- **状态**：SUSPICIOUS | **置信度**：
- **问题描述**：架构约束在代码注释中以自然语言描述了来源（如 dav-3510 RegBase、CANN 9.0.0 SDK reg_compute 头文件、生产算子 fused_mul_add_n_half.h），但未使用 RB-5 检查方法 要求的正式来源标注标签（[RegBase-native] / [compat] / [general]）。具体涉及以下 架构约束：1. dav-3510 RegBase 计算必须走 asc_vf_call 加 AscendC::Reg::* — 主路径 约束未标注 [RegBase-native]；2. 禁止高层 LocalTensor Muls/Add/Sub — 主路径约束 未标注 [RegBase-native]；3. VF API 签名对照 SDK 头文件 — 来源为 SDK 未标注 [RegBase-native]；4. 低精度升精度 idiom 参考生产算子 — 来源为参考实现未标注 [RegBase-native]。RB-5 检查方法步骤2要求每个架构约束使用正式标签标注来源，步骤3 规定未标注来源的架构约束为 SUSPICIOUS。

- **代码文件**：op_kernel/arch35/fused_mul_apply_momentum_extern.h
- **起始行号**：36
- **中止行号**：39
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  * 阻塞级约束：dav-3510 RegBase 计算必须走
  *   asc_vf_call + AscendC::Reg::*（VF 寄存器级）；禁止高层 LocalTensor Muls/Add/Sub
  *   （编译过但 NPU 静默失效）。低精度升精度 idiom 真值参考生产算子 fused_mul_add_n_half.h。
  *   VF API 签名均已对照 CANN 9.0.0 SDK reg_compute/ 头文件核实。
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | RB-5 检查方法步骤2要求使用 [RegBase-native]/[compat]/[general] 正式标签标注架构约束来源，代码注释中未使用任何此类标签 |
| 领域关联 | 10 | 代码使用 RegBase 编程模型（asc_vf_call、Reg::* API），命中 regbase-review-checks 适用域 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 20 | 架构约束已在注释中以自然语言描述来源：fused_mul_apply_momentum_extern.h:36 明确标注 dav-3510 RegBase 主路径；fused_mul_apply_momentum_extern.h:39 标注 SDK 头文件来源；fused_mul_apply_momentum_extern.h:38 标注参考实现来源。来源可追溯仅缺正式标签格式 |

自信值 = Σ正向 + Σ负向 = 70% ≥ 70% → 判定违规
- **修复建议**：在代码注释中为每个架构约束添加正式来源标签，例如将 dav-3510 RegBase 计算必须走 asc_vf_call 加 AscendC::Reg::* 后追加 [RegBase-native] 标签；或在 DESIGN.md 的 架构约束章节统一标注所有约束的来源类别。


### [OP-2] 
- **状态**：SUSPICIOUS | **置信度**：
- **问题描述**：Kernel 入口文件 op_kernel/fused_mul_apply_momentum_extern_arch35.cpp 第 47 行使用了
TILING_KEY_IS(1) 宏进行硬编码 TilingKey 值分支，违反 OP-2「Kernel 代码禁止使用 TILING_KEY_IS 宏」。
该调用出现在 #ifdef __CCE_KT_TEST__ (CPU UT 路径) 中，用于运行期分派 USE_NESTEROV=1/0 模板变体。
NPU 生产路径（#else 分支，第 58-70 行）正确使用 template <int USE_NESTEROV> + REGISTER_TILING_DEFAULT
编译期特化，不含 TILING_KEY_IS。OP-2 条例检查点 1 要求「Kernel .cpp 中是否出现 TILING_KEY_IS(」，
检视方法 grep op_kernel/*.cpp 命中此行，未排除 __CCE_KT_TEST__ 路径。

- **代码文件**：op_kernel/fused_mul_apply_momentum_extern_arch35.cpp
- **起始行号**：39
- **中止行号**：56
- **代码片段**：
  ```cpp
  extern "C" __global__ __aicore__ void fused_mul_apply_momentum_extern(GM_ADDR var, GM_ADDR accum, GM_ADDR lr,
                                                                        GM_ADDR x1, GM_ADDR momentum, GM_ADDR x2,
                                                                        GM_ADDR var_copy, GM_ADDR var_out,
                                                                        GM_ADDR var_copy_out, GM_ADDR accum_out,
                                                                        GM_ADDR workspace, GM_ADDR tiling)
  {
      GET_TILING_DATA_WITH_STRUCT(FusedMulApplyMomentumExternTilingData, tilingData, tiling);
  
      if (TILING_KEY_IS(1)) {
          NsFusedMulApplyMomentumExtern::FusedMulApplyMomentumExtern<DTYPE_ACCUM, DTYPE_VAR_COPY, 1> op;
          op.Init(var, accum, lr, x1, momentum, x2, var_copy, var_out, var_copy_out, accum_out, &tilingData);
          op.Process();
      } else {
          NsFusedMulApplyMomentumExtern::FusedMulApplyMomentumExtern<DTYPE_ACCUM, DTYPE_VAR_COPY, 0> op;
          op.Init(var, accum, lr, x1, momentum, x2, var_copy, var_out, var_copy_out, accum_out, &tilingData);
          op.Process();
      }
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | TILING_KEY_IS(1) 出现在 op_kernel/fused_mul_apply_momentum_extern_arch35.cpp:47，属于 Kernel .cpp 文件，符合 OP-2 检查点1「Kernel .cpp 中是否出现 TILING_KEY_IS(」 |
| 调用链风险 | 15 | TILING_KEY_IS(1) 运行期分派到不同模板变体（USE_NESTEROV=1 vs 0），硬编码数值 1 直接耦合 Kernel 入口与具体 TilingKey 值 |
| 领域关联 | 10 | 代码使用 RegBase 路线 ASCENDC_TPL_ARGS_DECL 模板编程，正是 OP-2 条例 targeting 的 TilingKey 编码场景 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 20 | op_kernel/fused_mul_apply_momentum_extern_arch35.cpp:33 #ifdef __CCE_KT_TEST__ 守卫，TILING_KEY_IS 仅在 CPU UT 路径编译；NPU 生产路径（第58-70行）使用 template <int USE_NESTEROV> + REGISTER_TILING_DEFAULT 正确实现编译期特化，不含 TILING_KEY_IS |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：CPU UT 路径的 TILING_KEY_IS 是 extern "C" 非模板入口的常见分派方式，但 OP-2 条例未显式豁免
__CCE_KT_TEST__ 路径。建议两种修复方向之一：
1. 若团队规范允许 CPU UT 路径例外：在 TILING_KEY_IS 行添加注释标注「仅 CPU UT 路径，NPU 路径
   使用 ASCENDC_TPL 编译期特化」，并在代码检视文档中登记例外。
2. 若严格禁止：将 CPU UT 入口也改为模板特化方式，通过 ICPU_SET_TILING_KEY 配合编译期
   模板参数选择替代运行期 TILING_KEY_IS 分支。


## 代码风格

> 来自 cpp-style 检视，不走假设检验，违反即 FAIL。不并入上方统计表。

| 条例 | 严重级别 | 问题描述 | 代码位置（校对后行号） | 修复建议 |
|------|---------|---------|----------------------|---------|
| 1.4 变量命名采用小驼峰风格 | 中 | examples/arch35/test_geir_fused_mul_apply_momentum_extern.cpp 中多处局部变量使用 snake_case 命名而非小驼峰 | /home/n00510161/long_tail_ops/code/ops-nn/optim/fused_mul_apply_momentum_extern/examples/arch35/test_geir_fused_mul_apply_momentum_extern.cpp:126-161 | 将 snake_case 变量名改为小驼峰：data_len->dataLen, global_options->globalOptions, build_options->buildOptions, graph_options->graphOptions, graph_id->graphId |
| 1.5 宏、枚举值采用全大写下划线连接 | 中 | op_kernel/arch35/fused_mul_apply_momentum_extern.h 的 LoadScalars() 函数内，函数局部 constexpr 常量 SLOT_ELEMS/OFF_LR/OFF_MOM/OFF_X2 使用全大写下划线命名，规范要求函数局部 const 常量使用小驼峰 | /home/n00510161/long_tail_ops/code/ops-nn/optim/fused_mul_apply_momentum_extern/op_kernel/arch35/fused_mul_apply_momentum_extern.h:234-257 | 将函数局部 constexpr 改为小驼峰：SLOT_ELEMS->slotElems, OFF_LR->offLr, OFF_MOM->offMom, OFF_X2->offX2 |
| 2.4 if 语句必须使用大括号 | 中 | tests/ut/op_host/arch35/test_fused_mul_apply_momentum_extern_tiling.cpp 的 ExpectTiling() 中3处 if 语句未使用大括号 | /home/n00510161/long_tail_ops/code/ops-nn/optim/fused_mul_apply_momentum_extern/tests/ut/op_host/arch35/test_fused_mul_apply_momentum_extern_tiling.cpp:127-149 | 为所有 if 语句添加大括号，如 if (usedCore > coreNum) { usedCore = coreNum; } |
| 2.8 多个变量定义不允许写在一行 | 低 | op_kernel/arch35/fused_mul_apply_momentum_extern.h 中多处一行定义多个变量（行98/99/121/179/180/181/182） | /home/n00510161/long_tail_ops/code/ops-nn/optim/fused_mul_apply_momentum_extern/op_kernel/arch35/fused_mul_apply_momentum_extern.h:166-182 | 将每个变量定义独占一行，如 GlobalTensor<float> varGm_; GlobalTensor<float> varOutGm_; |
