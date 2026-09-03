# 代码检视报告

## 检视概览
- 代码文件：{{CODE_FILE}}
- 代码侧别：{{SIDE}}
- 检视文档：{{DOC_LIST}}
- 总条例数：{{TOTAL}}
- 设计文档来源：{{DOCS_INPUT}}
- 检视时间：{{TIMESTAMP}}

## 检视统计
| 状态 | 条例数 | 占比 |
|------|------|------|
| PASS | 68 | 89.5% |
| FAIL（发现问题）| 5 | 6.6% |
| SUSPICIOUS（需关注）| 3 | 3.9% |

## 设计一致性检查

- 文档来源：{{DOCS_INPUT}}

- 总体评级：不一致

| 策略 | 维度 | 设计期望 | 实现实际 | 判定 |
|------|------|---------|---------|------|
| S1 | 架构匹配 | RegBase（SIMD-Regbase）四层模型：Host/tiling层→kernel outer shell（TPipe/TQue/TBuf）→UB层CopyIn→Compute→CopyOut→VF层（__VEC_SCOPE__内RegTensor/MaskReg寄存器计算）；目标DAV_3510/arch35/ascend950；AIV-only纯Vector、无Cube/L1、无workspace；单kernel入口经模板参数编译期分发（DESIGN.md §2/§3.1/§3.5） | op_kernel/l2_normalize.cpp:38-74单入口if constexpr二级分发；:41 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)；:42 REGISTER_NONE_TILING；arch35全部模板__VEC_SCOPE__+RegTensor/MaskReg+TPipe/TQue/TBuf；核数/UB运行时GetCoreNumAiv/GetCoreMemSize（tiling.cpp:99-109），代码无248KB/核数容量字面量；WS_SYS_SIZE=0；无Cube/L1路径 | ✅ |
| S2 | 分支覆盖 | §3.4判定优先级表7条（1 EMPTY/2 ELEWISE/3 AR_FULLLOAD/4 AR_SPLIT_D/5 ARA全载/6 ARA分载/7 MULTI_SEG）+§3.5各模板运行期分支（核裁剪、isLastBlock、尾chunk、首批/后续批、单批/多批、endsWithA、dtype fp16/fp32） | tiling.cpp:793-816七级判定齐全；ARA全载/分载合一经rChunk=min(rSize,rChunkMax)（:510）显式留痕；kernel侧核裁剪（elewise.h:68/full_load.h:62/split_d.h:77/ara_strided.h:82/multi_seg.h:74）、isLastBlock（elewise.h:74-76）、尾chunk（split_d.h:126/177）、b==0/b>0与numBatches==1/>1（ara_strided.h:179-209）、endsWithA（multi_seg.h:117-146/229/428）、dtype分支（common.h:91/104）；无设计缺失分支，无越权新增语义分支（0→1防御clamp仅防御性） | ✅ |
| S3 | API清单 | §3.6/§3.7 API映射表：DataCopyPad（blockLen有效字节+rightPadding补零）、Reg::DataCopy（DIST_BRC_B32/DIST_UNPACK_B16/DIST_PACK_B32）、Cast（b16→b32 widening ZEROING/b32→b16 CAST_RINT）、Mul/Maxs/Sqrt/Div/Add、ReduceSum<AR/RA>显式sharedTmpBuffer重载（srcShape用对齐宽）、Level 2 ReduceSum（count有效长度）、GetValue/SetValue+V_S/S_V事件同步、Duplicate、UpdateMask/CreateMask、TPipe/TQue/TBuf/InitBuffer(que,2)、GetBlockIdx、Host侧PlatformAscendC/ASCENDC_TPL_SEL_PARAM/IMPL_OP_OPTILING、REGISTER_NONE_TILING+GET_TILING_DATA_WITH_STRUCT；黑名单：TILING_KEY_IS/BEGIN_TILING_DATA_DEF全文禁用 | 全部设计API按约定用途与参数形态使用（逐项对照api_prestudy.md与代码API索引一致）：AR/RA归约srcShape[1]用对齐宽（full_load.h:146-147/ara_strided.h:178）、Level 2 count=cnt有效长度（split_d.h:154）、V_S/S_V配对（split_d.h:157-166）、tmpBuf均为UB LocalTensor显式预留；grep确认op_kernel/op_host无TILING_KEY_IS/BEGIN_TILING_DATA_DEF实际使用（仅禁止性注释）；日落API清单0命中 | ✅ |
| S4 | 数据流追踪 | §3.8：GM x→DataCopyPad(MTE2)→UB inQueueX（原生dtype，DB=2）→Reg load+Cast b16→b32→FP32链Mul→ReduceSum→Maxs→Sqrt→Div→Cast收缩/直存→UB outQueueY→DataCopyPad(MTE3)→GM y；FP16中间值全程寄存器不物化FP32 UB buffer；sq归约源fp32物化；无workspace、无跨核同步、零物化广播 | 五模板数据流逐段与设计一致：elewise仅原生dtype双队列、FP32中间不落UB（regbase_elewise.h:84-85/137-157）；归约模板sqBuf fp32物化作ReduceSum src（full_load.h:87等）；LoadAndCast/StoreY寄存器内升降精度（common.h:86-111）；广播走DIST_BRC_B32/分母向量寄存器复用（full_load.h:158、ara_strided.h:249-262）；EnQue/DeQue队列同步+split_d V_S/S_V；workspace=0（tiling.cpp:788）、无SyncAll/Atomic | ✅ |
| S5 | 参数语义 | §3.3/§3.4：eps verbatim无任何值域校验（默认精确1e-4f）；axis负轴按rank转正、[-r,r)越界拒绝、sort+unique等价去重；rank∈[1,8]拒绝；dtype限fp16/fp32且y同dtype；usedCoreNum=SetBlockDim核裁剪界；ubFormer按256B向下对齐（bufferNum=4）；colsAlign2VL=ceil(rSize/128)*128；rChunkMax两步式max(1,min(rSize,255,R_ub))；EMPTY仅填eps与usedCoreNum=1；partition/mode语义值与DECL配对 | tiling.cpp逐项落实：eps无校验（:162）、axis（:141-158）、rank（:776-779）、dtype（:116-122）、ubFormer（:341-343）、colsAlign2VL（:425/470/533）、SolveAraChunkMax（:294-313）、FillEmptyTiling（:369-382）；tiling_key.h:35-44值列表与SEL配对；Reduction struct含MULTI_SEG扩展字段（dimCount/endsWithA/accTotal/alignedAcc/accStrides，tiling_data.h:86-91）为probe增强补充，见映射表⚠️项 | ✅ |
| S6 | 伪代码映射 | §3.5入口伪代码（REGISTER_NONE_TILING+按流GET_TILING_DATA_WITH_STRUCT+6模板分发）与(1)-(6)各模板步骤：ELEWISE Mul→Maxs→Sqrt→Div+MaskReg尾块；ArFullLoad批量行归约+DIST_BRC_B32逐行广播；ArSplitD两遍扫描+rowAcc标量+Level2归约；AraStrided RA列归约+Add跨批合并+分母向量寄存器复用；MultiSeg嵌套展开+段间partial累加+统一Maxs→Sqrt后重扫除法；EMPTY直接return不触GM/UB | 入口逐行对应（l2_normalize.cpp:38-74）；五模板步骤完整实现。两处已记录的结构性等价偏差：①AR_SPLIT_D分母Maxs→Sqrt在Pass2每chunk广播后完成而非Pass1末尾写回tmpSumBuf槽位（split_d.h:33-38头注记录，公式顺序与逐行数值等价）；②EMPTY以no-op类实现而非裸return（l2_normalize_empty.h:30-41，与§2.2交付件清单empty.h一致，均不触GM/UB） | ✅ |
| S7 | 约束合规 | §8 Design Contract：先Maxs后Sqrt（eps位于sqrt内部，禁照抄grad顺序）；FP16强制寄存器升FP32；eps无值域校验；负轴转正越界拒绝；rank∉[1,8]拒绝；输出shape/dtype与输入一致；UB/核数运行时获取禁硬编码；队列DB=2；分母广播零物化；无workspace；repeatTimes≤255；AR行stride 2VL（fp32 128元素）对齐；TilingKey仅ASCENDC_TPL机制禁废弃宏；AR行批≤65535 | Maxs→Sqrt顺序五模板全部正确（elewise.h:152-153、full_load.h:159-160、split_d.h:195-196、ara_strided.h:222-223、multi_seg.h:418-419）；LoadAndCast先升精度再Mul；eps verbatim（tiling.cpp:162）；校验齐全（:145-152/:776-779/:116-122）；infershape一进一出（infershape.cpp:35/43）；InitBuffer(que,2,...)全模板；DIST_BRC_B32/寄存器常驻零物化广播；WS_SYS_SIZE=0；ARA_REPEAT_MAX=MS_RA_REPEAT_LIMIT=255（tiling.cpp:68、multi_seg.h:60）、MS_AR_ROWS_LIMIT=65535；AR_ROW_ALIGN_2VL=128为架构对齐常量非容量字面量；无废弃宏使用 | ✅ |
| D8 | 文档格式 |  |  | ❌ |

### D8 文档格式违规

| 文档名 | 违规位置 | 违规描述 | 修复建议 |
|-------|---------|---------|---------|
| DESIGN.md | DESIGN.md:146 | D1中英文之间加空格：「获取 AIV 核数」「与 UB 容量」。该空格风格全文普遍存在（中英文间空格原始匹配约476处，含代码记号相邻场景），此处为代表性定位 | 删除中文与英文之间的空格，如「获取AIV核数」「与UB容量」，并全文统一执行D1规则 |
| DESIGN.md | DESIGN.md:167 | D1中英文之间加空格：「本算子无 ACLNN 接口参数定义」 | 改为「本算子无ACLNN接口参数定义」 |
| DESIGN.md | DESIGN.md:518 | D1中英文/数字之间加空格：「Group Reduce v1 不采用的依据」 | 改为「Group Reduce v1不采用的依据」 |
| DESIGN.md | DESIGN.md:594 | D1中英文之间加空格：「行内 padding 区经 padParams 补零」 | 改为「行内padding区经padParams补零」 |
| REQUIREMENTS.md | REQUIREMENTS.md:219 | D1中英文/数字与中文之间加空格：「950 纯浮点路径」「x 全/混合 NaN → 输出全 NaN」 | 删除数字/英文与中文之间的空格，如「950纯浮点路径」「x全/混合NaN」 |
| REQUIREMENTS.md | REQUIREMENTS.md:225 | D1英文与中文之间加空格：「真机 GE IR 调用」 | 改为「真机GE IR调用」 |
| REQUIREMENTS.md | REQUIREMENTS.md:122-126 | D2列表项标点混用：前3项（算子名称/算子目录名/仓规划）末尾无句号，第4项（功能）以句号结尾 | 统一列表末尾标点：要么4项均不加句号，要么4项均加句号 |

## 发现问题（HIGH 置信度）

### [TIL-2] 片上缓存容量不溢出（UB/L1/L0A/L0B/L0C）
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：MULTI_SEG 路径的段累加器宽度 alignedAcc 无上界约束，可导致 UB 容量溢出。FillMultiSegTiling Step2（l2_normalize_tiling.cpp:640-655）由折叠序列直接递推 phys[2] = 首 R 段右侧全部 A 维度乘积（最内维 CeilAlign(,8) padding）；Step3 的 UB 预算求解循环只收缩 cols/rowsB/tileA0/rChunk，而成本项 2*(alignedAcc+VL)*4（tiling.cpp:571/589，MsCostArBlock/MsCostAraTile）与这些循环变量完全无关——当该固定项本身超预算时循环耗尽退出且不报错，tiling.cpp:741 仍把 alignedAcc 原样写入 TilingData。kernel 侧 l2_normalize_regbase_multi_seg.h:165-166 按 (alignedAcc_+V_LENGTH)*4 各分配 accBuf/denBuf。触发条件为合法 rank<=8 输入的内层 A 乘积超过约 3 万：如 x=(2,2,40000,2)、axis=(1,3)（fp32/fp16 均触发），collapsed=[A2,R2,A40000,R2]、segCount=2 路由 MULTI_SEG，alignedAcc=40000，accBuf+denBuf=2*(40000+64)*4=320512B，超过 950 整块 UB（248KB，运行时查询）的 1.26 倍，InitBuffer 超限导致 kernel 启动失败/运行时崩溃。其余四条路径（ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED）kernel 分配与 host 预算公式逐项核对均在界内（差额<=1.6KB，由 UB_RESERVED=8KB 覆盖），问题仅限 MULTI_SEG。
- **代码文件**：/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/op_host/arch35/l2_normalize_tiling.cpp
- **起始行号**：657
- **中止行号**：678
- **代码片段**：
  ```cpp
  // ---- Step 3: innermost-segment batch parameters (UB-budget solve, 8-aligned) ----
  const int64_t innerRows = static_cast<int64_t>(norm.shape[dimCount - 2]);
  const int64_t innerCols = static_cast<int64_t>(norm.shape[dimCount - 1]);
  const int64_t accBytes = static_cast<int64_t>(alignedAcc);
  int64_t ubFactorN = 1;
  int64_t chunkCols = 1;
  int64_t rChunkMax = 1;
  int64_t tileA0Len = 1;
  if (!endsWithA) {
      // AR inner block: solve the max chunkCols at the row floor first (avoids
      // over-shrinking the columns when solving with the full row batch), then
      // maximize the row batch; ubFactorN converges to an 8-multiple (issue item 2).
      int64_t rowsFull = std::min(innerRows, MS_AR_ROWS_LIMIT);
      int64_t rowsFloor = std::min(rowsFull, static_cast<int64_t>(FP32_BLOCK));
      int64_t cols = innerCols;
      while (cols > 1 && MsCostArBlock(rowsFloor, cols, accBytes, es) > ubBudget) {
          cols /= 2;
      }
      int64_t rowsB = rowsFull;
      while (rowsB > 1 && MsCostArBlock(rowsB, cols, accBytes, es) > ubBudget) {
          rowsB--;
      }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | TIL-2 检视规则要求向量算子所有 InitBuffer 的 bufferNum*bufferSize 总量小于 UB 容量。multi_seg.h:165-166 分配的 accBuf+denBuf=2*(alignedAcc+64)*4B，alignedAcc 由 shape 递推（tiling.cpp:646-655）无任何上界：内层 A 乘积大于 30656 时仅 acc+den 两项即超过 ubBudget（ubSize-8KB），大于 31680 时超过 950 整块 UB 248KB；x=(2,2,40000,2) axis=(1,3) 时合计 320512B，kernel 侧全部 InitBuffer 总和 327780B，为 UB 的 1.29 倍。 |
| 上下文防御缺失 | +30% | FillMultiSegTiling（tiling.cpp:603-755）无 alignedAcc 可行性校验、无 GRAPH_FAILED 回退；Step3 求解循环（672-678 AR 分支、698-706 ARA 分支）的自变量无法缩减 acc+den 成本项（tiling.cpp:571/589），耗尽后静默退出；L2NormalizeTilingFunc 优先级 7（tiling.cpp:816）无条件路由 MULTI_SEG；grep 全文件确认 alignedAcc 仅在 Step2 赋值、Step3 传参、741 写入 TilingData 三处出现，无 clamp/校验；spec shape_constraints 仅有 rank [1,8]，无内层 A 乘积限制，触发形状在支持域内。 |
| 领域关联 | +10% | 命中 TIL-2 快速索引触发特征（InitBuffer、UB 容量确认）；本算子为纯 AIV 向量算子（KERNEL_TYPE_AIV_ONLY），UB 为唯一相关缓存层级。 |

自信值 = Σ正向 + Σ负向 = 80% ≥ 70% → 判定违规
- **修复建议**：在 FillMultiSegTiling Step2 计算出 alignedAcc 后增加可行性校验：固定项 2*(alignedAcc+VL_FP32)*FLOAT_BYTE 加最小行列批量成本若大于 ubBudget，按公共错误契约返回 GRAPH_FAILED 并 OP_LOGE 提示内层 A 乘积超出片上累加器容量（如 x=(2,2,40000,2) axis=(1,3) 应被拒绝而非崩溃）；长期方案为分段累加器/分块 merge 策略（需保持 determinism.stable_in_axis 的固定合并顺序）。同时建议 MsCost* 求解循环退出后断言最终成本小于等于 ubBudget，防止后续参数调整引入同类静默超限。

### [SEC-8.4] LOG 消息的英语行文应语法正确、表意清晰
- **状态**：SUSPICIOUS | **置信度**：HIGH
- **问题描述**：LOG 消息存在英语语法缺陷（建议级条款，按条例要求仅标记 SUSPICIOUS）：
1. "End to do X" 为非法动词补足结构，共 4 处：l2_normalize_infershape.cpp:36 "End to do InferShape4L2Normalize."、:44 "End to do InferDataType4L2Normalize"、:59 "End to do InferShapeRange4L2Normalize, x shape range is not set."、:71 "End to do InferShapeRange4L2Normalize"。英语中 "end" 接 to-不定式不能表达"完成 X"之义（对比合法的 "Begin to do X"，begin + to-infinitive 成立，二者不对称），与条款提醒示例「Not support BN2S2.」同类的基础语法缺陷。
2. l2_normalize_tiling.cpp:763 "Inputs dtype invalid." 缺系动词，电报体（应为 "Input dtype is invalid."）。
3. l2_normalize_tiling.cpp:769 "GetPlatformInfo error" 为无动词片段（应为 "GetPlatformInfo failed."）。

- **代码文件**：/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/op_host/l2_normalize_infershape.cpp
- **起始行号**：28
- **中止行号**：46
- **代码片段**：
  ```cpp
  static ge::graphStatus InferShape4L2Normalize(gert::InferShapeContext* context)
  {
      OP_LOGD(context, "Begin to do InferShape4L2Normalize.");
      const gert::Shape* x_shape = context->GetInputShape(INPUT_X_IDX);
      OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
      gert::Shape* y_shape = context->GetOutputShape(OUTPUT_Y_IDX);
      OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
      *y_shape = *x_shape;
      OP_LOGD(context, "End to do InferShape4L2Normalize.");
      return ge::GRAPH_SUCCESS;
  }

  static graphStatus InferDataType4L2Normalize(gert::InferDataTypeContext* context)
  {
      OP_LOGD(context, "Begin to do InferDataType4L2Normalize");
      context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(INPUT_X_IDX));
      OP_LOGD(context, "End to do InferDataType4L2Normalize");
      return GRAPH_SUCCESS;
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | "End to do X" 动词补足结构不合法（infershape.cpp:36/44/59/71 共 4 处），命中检视要点"语法正确"；同文件 :42/:44/:50/:71 处合法的 "Begin to do X" 反衬出 end/begin 接 to-不定式的不对称性 |
| 规范违反 | +40% | 电报体缺谓语：tiling.cpp:763 "Inputs dtype invalid."（缺系动词）、tiling.cpp:769 "GetPlatformInfo error"（无动词片段），与条款提醒示例「Not support BN2S2. → BN2S2 is not supported」同类的缺谓语模式 |
| 领域关联 | +10% | Tiling/Host 侧 LOG 消息文本，直接命中条款领域触发特征 |

自信值 = Σ正向 + Σ负向 = 90% ≥ 70% → 判定违规
- **修复建议**：1. "End to do X." → "End X."（如 "End InferShape4L2Normalize."）；如需风格对称可将 "Begin to do X" 一并简化为 "Begin X"。
2. "Inputs dtype invalid." → "Input dtype is invalid."
3. "GetPlatformInfo error" → "GetPlatformInfo failed."


### [RL-9] gm内存偏移或大小必须用int64表示
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：GM 侧搬运 stride（相邻数据块在 GM 中的地址间隔，属 GM 内存偏移）被显式窄化为 uint32_t 后传入 DataCopyExtParams，共 4 处：ara_strided.h:280（CopyIn srcStride = (a0Size_ - tileCols) * sizeof(T_X)）、ara_strided.h:296（CopyOut dstStride 同式）、multi_seg.h:257（CopyInTile srcStride = (innerCols_ - cols) * sizeof(T_X)）、multi_seg.h:540（CopyOutTile dstStride 同式）。arch35（__NPU_ARCH__==3510）上该结构体的 srcStride/dstStride 字段与构造形参均为 int64_t，官方文档规定 950 GM 侧 stride 取值上限为 2^40-1 字节；乘法本身以 int64 计算正确，但 static_cast<uint32_t> 把 GM 偏移重新压回 32 位表示，当行间距超过 4GB（a0Size/innerCols 超过 2^31 个 fp32 元素，张量约 8GB 以上）时发生回绕截断，DMA 以错误间隔读写 GM 造成静默数据损坏，正是本条款防范的大模型大张量场景（条款示例 54GB）。
- **代码文件**：/workspace/cannbot-debug/L2Normalize/ops-nn/norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_ara_strided.h
- **起始行号**：273
- **中止行号**：285
- **代码片段**：
  ```cpp
  __aicore__ inline void CopyIn(int64_t a1Idx, int64_t colStart, int64_t rBase, int64_t rCount, int64_t tileCols)
  {
      LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
      const int64_t base = (a1Idx * rSize_ + rBase) * a0Size_ + colStart;
      DataCopyExtParams copyParams{
          static_cast<uint16_t>(rCount),                             // blockCount: R rows
          static_cast<uint32_t>(tileCols * sizeof(T_X)),             // blockLen: valid bytes
          static_cast<uint32_t>((a0Size_ - tileCols) * sizeof(T_X)), // srcStride: span the remaining A0 cols
          0,                                                         // dstStride: rows land block-aligned
          0};
      DataCopyPad(local, xGm_[base], copyParams, {true, 0, 0, 0});
      inQueueX_.EnQue<T_X>(local);
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | GM 偏移（stride）经 static_cast<uint32_t> 以 32 位表示（ara_strided.h:280/296、multi_seg.h:257/540）；SDK 头文件 kernel_struct_data_copy.h:197-213 与官方文档（GMToUB/UBToGM DataCopyPad 950 约束说明）确认 3510 上 srcStride/dstStride 为 int64_t、GM 侧取值范围达 2^40-1 字节，窄化不必要且有损 |
| 上下文防御缺失 | +30% | kernel 侧与 TilingData 均无 GM stride 或 a0Size/innerCols 的上界校验（Host 仅校验 rank∈[1,8]、axis 越界、dtype 白名单，见代码概要校验策略表），行间距超 4GB 无任何拦截 |
| 数据流风险 | +15% | a0Size_/innerCols_ 由外部输入 shape 经 Tiling 透传（int64_t/uint64_t），值不可控且无元素数上界，超大张量下行间距可超 uint32 表示范围 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：移除 4 处 static_cast<uint32_t> 窄化，把 int64 乘积表达式直接传入 DataCopyExtParams（3510 构造函数形参即 int64_t，直接传合法且无损）：ara_strided.h:280/296 直接传 (a0Size_ - tileCols) * sizeof(T_X)，multi_seg.h:257/540 直接传 (innerCols_ - cols) * sizeof(T_X)；blockLen 的 uint32 窄化不受影响（其值受 UB 容量与 API 上限 2097151 约束）

### [GEN 4.2]
- **状态**：FAIL | **置信度**：80
- **问题描述**：魔鬼数字违反(禁止未经命名的业务字面量; 例外仅 0/-1/1/数组索引 0/true/false/nullptr)。 主证据(op_kernel/arch35/l2_normalize_regbase_common.h:118-119): ComputeReduceBufSize 中 4096UL(x2, ReduceSum sharedTmpBuffer 尺寸下限)与 8(x2, repeat 对齐粒度, 连带 +7 对齐惯用式)未经命名。三个对照强化违规: (a)同文件其他架构常量均已具名 (CHUNK_RESULT_BYTES=32:57, TMP_SUM_BYTES=32:58, VREG_SLACK_BYTES=256:62), 唯独 4096/8 为字面量, 风格不一致; (b)host 侧逐字镜像公式的同值 4096 已具名 REDUCE_TMPBUF_MIN(tiling.cpp:67 定义/:263 使用), kernel 侧未跟进, 两侧命名不对称; (c)该公式刚经历一次修改(issue_20260903_reduce-tmpbuf-formula_01: host 采纳 DESIGN 公式), kernel:118-119 与 host:262-263 共 4 处字面量的同步维护风险已被 issue 实证。 注意 8 不可复用已有 FP32_BLOCK(=8): 语义不同(dtype 32B 块元素数 vs reduce tmpBuf repeat 对齐粒度), 复用会造成常量职责混用, 正确做法是独立具名。 次证据(op_host/arch35/l2_normalize_tiling.cpp:454): 同一表达式内 REDUCE_TMPBUF_MIN 已具名而 32(chunkResultBuf 字节数)/4(tmpSum 行累加器有效字节)仍为字面量; kernel 侧 同语义已具名 CHUNK_RESULT_BYTES=32(regbase_common.h:57)。另: 4*es+4 的常数 4 (in x2 + out x2 buffer 实例数)在 :272/:296/:320/:454 反复出现未具名, 尾项 +4 在 FLOAT_BYTE=4 已存在情况下仍用字面量。
- **代码文件**：op_kernel/arch35/l2_normalize_regbase_common.h
- **起始行号**：113
- **中止行号**：120
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  113 | // ReduceSum sharedTmpBuffer size (DESIGN.md §3.9, ar-fullload.md §2.2):
  114 | // repeats = ceil(rLengthAlign / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096.
  115 | __aicore__ inline uint64_t ComputeReduceBufSize(uint64_t rLengthAlign)
  116 | {
  117 |     uint64_t repeats = (rLengthAlign + V_LENGTH - 1) / V_LENGTH;
  118 |     uint64_t tmpBufSize = ((repeats + 7) / 8) * 8 * sizeof(float); // 7/8/8 未具名
  119 |     return (tmpBufSize < 4096UL) ? 4096UL : tmpBufSize;           // 4096UL x2 未具名
  120 | }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | 4096UL/8/32/4 均为业务字面量且不在例外清单(0/-1/1), 直接命中条款描述与真实案例模式(ops-math PR#377 对齐粒度 32、PR#387 buffer 数量 4/10 同模式被人工采纳整改) |
| 上下文防御缺失 | 30 | 魔鬼数字的唯一防御是具名常量; kernel 侧无 4096/8 具名定义(同文件 32/256 已具名于 regbase_common.h:57-58/62), host 侧 4096 已具名(tiling.cpp:67 REDUCE_TMPBUF_MIN=4096)而 kernel 侧未跟进 |
| 调用链风险 | 15 | ComputeReduceBufSize 被 4 个模板(ArFullLoad/ArSplitD/AraStrided/MultiSeg)的 tmpBuf 预算调用, kernel/host 公式镜像, issue_20260903_reduce-tmpbuf-formula_01 记录该公式刚发生一次双侧同步修改, 字面量散布 4 处(kernel:118-119, host:262-263)的漏改风险已实证 |
| 领域关联 | 10 | 命中条款案例 buffer 尺寸/对齐粒度字面量 领域特征 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 15 | 公式注释完整解释语义(regbase_common.h:113-114 与 tiling.cpp:251-252: repeats = ceil(rLengthAlign / 64); bytes = ceil(repeats / 8) * 8 * 4; floor 4096); 但按条款真实案例 PR#387 标准, 行内注释不构成魔鬼数字豁免(该案例 4/10 有详细注释仍被采纳整改) |

自信值 = Σ正向 + Σ负向 = 110% ≥ 70% → 判定违规
- **修复建议**：(1) regbase_common.h 增加 constexpr uint32_t REDUCE_TMPBUF_MIN = 4096 与 constexpr uint32_t REDUCE_REPEAT_ALIGN = 8(或等价命名), :118-119 改用具名常量; host 侧 tiling.cpp:262 的 8 同步具名化, 保持镜像公式两侧命名一致。 (2) tiling.cpp:454 的 32/4 提取具名常量(如 CHUNK_RESULT_BYTES=32/ROW_ACC_BYTES=4, 与 kernel 侧 CHUNK_RESULT_BYTES 命名对齐); 4*es+4 中 +4 改用 FLOAT_BYTE, AR 族 buffer 实例数另立 constexpr BUFFER_NUM_AR = 4。

### [SEC-1.1] 保证静态类型安全
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：DataCopyExtParams 的 srcStride/dstStride 在 DAV_3510（Ascend950）上为 int64_t 字段（SDK kernel_struct_data_copy.h:197-213，__NPU_ARCH__==3510 分支），且 950 官方文档规定 GM->UB srcStride 支持 [-blockLen, 2^40-1]。但 4 处代码将 int64_t 乘积显式 static_cast<uint32_t> 后再隐式提升回 int64 字段：(1) ara_strided.h:280 CopyIn srcStride = (a0Size_ - tileCols) * sizeof(T_X)；(2) ara_strided.h:296 CopyOut dstStride 同式；(3) multi_seg.h:257 CopyInTile srcStride = (innerCols_ - cols) * sizeof(T_X)；(4) multi_seg.h:540 CopyOutTile dstStride 同式。当单维跨度 (a0Size - tileCols) * es 或 (innerCols - cols) * es >= 2^32 字节（即 A0 方向/最内维跨度 >= 4GB，fp32 需 >2^30 元素）时 uint32 回绕，MTE 块间间隔错误导致 GM 越界读写。Host tiling（CollapseDims/FillAraStridedTiling/FillMultiSegTiling）对 a0Size/innerCols 无上限校验，kernel 侧无 clamp，值域不受控；950 HBM 容量（64GB+）允许构造该量级张量（如 [1, 2^30+8] fp32 走 ARA 路径），数学上可触发。触发场景在 L2Normalize 业务域（feature/hidden 维归一化）极罕见，但缩窄写法本身在 3510 上毫无必要且有害。
- **代码文件**：ops-nn/norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_ara_strided.h
- **起始行号**：273
- **中止行号**：285
- **代码片段**：
  ```cpp
  __aicore__ inline void CopyIn(int64_t a1Idx, int64_t colStart, int64_t rBase, int64_t rCount, int64_t tileCols)
  {
      LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
      const int64_t base = (a1Idx * rSize_ + rBase) * a0Size_ + colStart;
      DataCopyExtParams copyParams{
          static_cast<uint16_t>(rCount),                             // blockCount: R rows
          static_cast<uint32_t>(tileCols * sizeof(T_X)),             // blockLen: valid bytes
          static_cast<uint32_t>((a0Size_ - tileCols) * sizeof(T_X)), // srcStride: span the remaining A0 cols
          0,                                                         // dstStride: rows land block-aligned
          0};
      DataCopyPad(local, xGm_[base], copyParams, {true, 0, 0, 0});
      inQueueX_.EnQue<T_X>(local);
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40% | int64_t 乘积 static_cast<uint32_t> 缩窄后传入 3510 平台 int64_t 的 srcStride/dstStride 字段（SDK /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/x86_64-linux/asc/include/basic_api/kernel_struct_data_copy.h:211-213 已核实 3510 分支为 int64_t），值 >= 2^32 时回绕，属 SEC 1.1 明列的『缩窄转换』未妥善处理 |
| 上下文防御缺失 | 30% | Grep 确认 op_host/arch35/l2_normalize_tiling.cpp 全文与 op_kernel/arch35/ 各头文件均无 a0Size/innerCols 上限校验或 clamp，缩窄值域完全不受控 |
| 数据流风险 | 15% | a0Size/innerCols 来自外部 shape 折叠（CollapseDims），950 HBM 64GB+ 允许单维跨度达 2^33~2^36 字节超 uint32_t 表示范围；触发需 >=4GB 跨度的极端 shape，实际部署罕见 |

自信值 = Σ正向 + Σ负向 = 85% ≥ 70% → 判定违规
- **修复建议**：删除 4 处多余的 uint32_t 缩窄，直接以 int64_t 表达式赋值（3510 字段即 int64_t）：ara_strided.h:280/296 与 multi_seg.h:257/540 的 static_cast<uint32_t>((a0Size_ - tileCols) * sizeof(T_X)) / static_cast<uint32_t>((innerCols_ - cols) * sizeof(T_X)) 改为 (a0Size_ - tileCols) * static_cast<int64_t>(sizeof(T_X)) 等原生 int64 形式。可选加固：Host tiling 对 a0Size/innerCols 派生跨度做 2^40 字节上限校验（对齐 950 srcStride 文档上界）。

### [RL-4] 确保无符号整数运算不回绕
- **状态**：FAIL | **置信度**：HIGH
- **问题描述**：MULTI_SEG 模板中 alignedAcc_（Host 递推的累加器物理槽位数，无任何上界校验）的窄化转换回绕：(1) multi_seg.h:165/166 `pipe_.InitBuffer(accBuf_/denBuf_, (alignedAcc_ + V_LENGTH) * sizeof(float))` — InitBuffer 的 len 形参为 uint32_t（SDK kernel_tpipe.h:463 实证），uint64 乘积在 alignedAcc_ ≥ 2^30-64 时回绕，accBuf/denBuf 被分配成极小 buffer，随后 multi_seg.h:189 `Duplicate(accLocal, 0.0f, static_cast<int32_t>(alignedAcc_))` 仍按未截断的 alignedAcc_ 巨量清零，UB 越界写（把本应显性失败的 InitBuffer 超预算变成静默内存踩踏）；(2) multi_seg.h:412 `vlChunks = static_cast<uint16_t>((alignedAcc_ + V_LENGTH - 1) / V_LENGTH)` 在 alignedAcc_ > 4194240 时回绕，ComputeDenominator 漏算分母。根因：op_host/arch35/l2_normalize_tiling.cpp FillMultiSegTiling 的 UB 求解循环（672-706 行）只能收缩 rowsB/cols/tileA0/rChunk，acc 项 2*(alignedAcc+VL)*4（MsCostArBlock/MsCostAraTile:571/589）不可约减，求解触底后无预算复检，且 segCount≥2 无条件路由 MULTI_SEG（815-816 行）— alignedAcc > 约 3 万（合法输入 [2,4,4096,4,64] axis=[1,3]，仅 33MB）时 kernel InitBuffer 即超 UB 失败，alignedAcc ≥ 2^30 时 uint32 回绕转为越界写。其余 InitBuffer 长度（tileBytes/sqBuf/tmpBuf 等）均由 Host 预算不等式有界，安全。同类窄化点：ara_strided.h:280/296 与 multi_seg.h:257/540 `static_cast<uint32_t>((a0Size_/innerCols_ - cols) * sizeof(T_X))` — 跨 A0 字节 stride ≥ 2^32（a0Size ≥ 2^30，ARA 的 A0-tile 设计明确意图支持大 a0Size）时回绕致 GM 错址/静默错数；3510 的 DataCopyExtParams.srcStride/dstStride 本为 int64_t（SDK kernel_struct_data_copy.h:197-206），先窄化 uint32 再传入 int64 字段既不必要又有损。
- **代码文件**：ops-nn/norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_multi_seg.h
- **起始行号**：160
- **中止行号**：169
- **代码片段**：
  ```cpp
  // partialBuf: RA column partial vector (alignedCols width; 1-element floor when endsWithR)
  uint64_t partialCols = endsWithA_ ? sqColsMax_ : 1;
  pipe_.InitBuffer(partialBuf_, (partialCols + V_LENGTH) * sizeof(float));
  // accBuf / denBuf: segment accumulator + denominator (innermost-A0 column vector,
  // alignedAcc physical slots - the 32B-padded layout)
  pipe_.InitBuffer(accBuf_, (alignedAcc_ + V_LENGTH) * sizeof(float));
  pipe_.InitBuffer(denBuf_, (alignedAcc_ + V_LENGTH) * sizeof(float));
  // tmpBuf: ReduceSum explicit sharedTmpBuffer (reduce.h overload; UB LocalTensor)
  uint64_t tmpBufBytes = ComputeReduceBufSize(rowBatchCap_ * sqColsMax_);
  pipe_.InitBuffer(tmpBuf_, tmpBufBytes);
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 无界 uint64 乘积未经范围检查窄化传入 uint32/uint16 形参，属条例"回绕后再使用，值已经错了"模式：multi_seg.h:165/166 InitBuffer(uint32_t len)（SDK kernel_tpipe.h:463）在 alignedAcc_ ≥ 2^30-64 回绕；multi_seg.h:412 uint16 vlChunks 在 alignedAcc_ > 4194240 回绕；ara_strided.h:280/296、multi_seg.h:257/540 uint32 stride 预窄化在字节 stride ≥ 2^32 回绕（3510 字段实为 int64_t，SDK kernel_struct_data_copy.h:197-206） |
| 上下文防御缺失 | +30% | alignedAcc_ 唯一来源为 Host FillMultiSegTiling 递推 phys[2]（tiling.cpp:644-655），全仓 Grep 无上界校验；Step3 UB 求解循环（tiling.cpp:672-706）无法收缩 acc 项且求解后无预算复检；kernel 侧 multi_seg.h:88-91 的 0→1 clamp 仅覆盖 ubFactorN/chunkCols/rChunkMax/tileA0Len，不覆盖 alignedAcc_ |
| 数据流风险 | +15% | alignedAcc_/a0Size_/innerCols_ 由外部 shape（spec 仅约束 rank∈[1,8]，无 dim 上限）经 TilingData 透传，值域不可控 |
| 领域关联 | +10% | 条例 Kernel 侧说明点名"Kernel 中大量使用 uint32_t 进行 tileLength、blockLength 计算，需防止回绕"，本组站点即 uint32 buffer 长度与 DataCopy stride 计算 |

自信值 = Σ正向 + Σ负向 = 95% ≥ 70% → 判定违规
- **修复建议**：1) Host：FillMultiSegTiling Step3 求解循环结束后复检 MsCostArBlock/MsCostAraTile(最终 rowsB/cols, alignedAcc, es) ≤ ubBudget（acc 项 2*(alignedAcc+64)*4 不可约减，超限即累加器放不下），超限按公共错误契约返回 GRAPH_FAILED；2) Kernel：accBuf/denBuf 长度改由 Host 传入已校验的 uint32 字段（TilingData 承载），multi_seg.h:412 vlChunks 与 :189 Duplicate count 用有界等价重写并加 ASCENDC_ASSERT 界检查；3) ara_strided.h:280/296、multi_seg.h:257/540：去掉 static_cast<uint32_t>，直接以 int64_t 传 stride（3510 DataCopyExtParams 字段本为 int64_t），并在 Host 侧约束 a0Size*es 不超 API 上界 2^40-1。

## 需关注（MED 置信度）

### [GEN 4.3]
- **状态**：SUSPICIOUS | **置信度**：60
- **问题描述**：常量单一职责违反(建议级): host 侧 FP32_BLOCK=8(op_host/arch35/l2_normalize_tiling.cpp:60, 注释 "fp32 elements per 32B block")承担双重职责。职责A(正名使用, dtype 32B 块元素数): :321(SolveAraTileCols FloorAlign 粒度)/:506(numBlockCols 选择)/:561/:579(MsCost* xNumBlock)/:731-732(alignedCols dtype 块对齐)。职责B(越界使用, MULTI_SEG 累加器 8-slot 对齐粒度): :647(累加器最内 extent 物理宽度 CeilAlign(shape[j], FP32_BLOCK))/ :670(rowsFloor = min(rowsFull, FP32_BLOCK))/:680(rowsB AlignDown, 行内注释自证 "AlignDown to 8")/:693(rFloor)/:694(tileA0 8 对齐)/:699(tileA0 递减对齐)。 关键对照: kernel 侧对这两职责已明确拆分为两个独立常量——FP32_BLOCK (regbase_common.h:51)与 MS_ACC_ALIGN_SLOTS=8(regbase_multi_seg.h:62, 注释 "fp32 slots per 32B (accumulator pad granularity)"), 证明设计者已认可两职责应分常量; host 侧未对齐拆分, 同一常量双职责。当前两职责值巧合相等(8==8)无行为差异, 但若任一侧粒度独立演进(如累加器 padding 改 16 slots)将引发跨侧静态不一致, 且阅读者无法从 FP32_BLOCK 名称得知 FillMultiSegTiling 内它表达的是累加器 padding 粒度而非 dtype 数据布局粒度。
- **代码文件**：op_host/arch35/l2_normalize_tiling.cpp
- **起始行号**：665
- **中止行号**：711
- **行号状态**：待确认
- **代码片段**：
  ```cpp
  665 |     if (!endsWithA) {
  666 |         // AR inner block: solve the max chunkCols at the row floor first (avoids
  667 |         // over-shrinking the columns when solving with the full row batch), then
  668 |         // maximize the row batch; ubFactorN converges to an 8-multiple (issue item 2).
  669 |         int64_t rowsFull = std::min(innerRows, MS_AR_ROWS_LIMIT);
  670 |         int64_t rowsFloor = std::min(rowsFull, static_cast<int64_t>(FP32_BLOCK));
  671 |         int64_t cols = innerCols;
  672 |         while (cols > 1 && MsCostArBlock(rowsFloor, cols, accBytes, es) > ubBudget) {
  673 |             cols /= 2;
  674 |         }
  675 |         int64_t rowsB = rowsFull;
  676 |         while (rowsB > 1 && MsCostArBlock(rowsB, cols, accBytes, es) > ubBudget) {
  677 |             rowsB--;
  678 |         }
  679 |         if (rowsB > FP32_BLOCK) {
  680 |             rowsB = (rowsB / FP32_BLOCK) * FP32_BLOCK; // AlignDown to 8 (never breaks the budget)
  681 |             if (rowsB < FP32_BLOCK) {
  682 |                 rowsB = FP32_BLOCK;
  683 |             }
  684 |         }
  ...
  693 |         int64_t rFloor = std::min(rChunk, static_cast<int64_t>(FP32_BLOCK));
  694 |         int64_t tileA0 = (innerCols < FP32_BLOCK) ? innerCols : (innerCols / FP32_BLOCK) * FP32_BLOCK;
  ...
  699 |             tileA0 = (tileA0 / 2 / FP32_BLOCK) * FP32_BLOCK;
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | 40 | FP32_BLOCK 一常量两职责(dtype 32B 块元素数 + 累加器 8-slot 对齐粒度), 命中条款 '每个常量保证单一职责' 字面违反 |
| 上下文防御缺失 | 30 | host 侧不存在累加器对齐粒度的独立常量; kernel 侧对照已证明职责可分且已被设计者拆分(regbase_multi_seg.h:62 MS_ACC_ALIGN_SLOTS=8 专门注释 accumulator pad granularity), host 侧未跟进 |
| 领域关联 | 10 | 累加器 32B padded 布局是本算子 MULTI_SEG 的核心设计约束(issue_20260903_multi-seg-acc-alignment_01 五对策之一), 常量职责混用直接作用于该敏感路径 |

负向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 防御存在 | 20 | 当前两职责值相等(8==8), 行为无差异、无运行期风险; :680 行内注释 'AlignDown to 8' 与 :668 注释 '8-multiple' 部分缓解了语义不自解释问题; FP32_BLOCK 在 dtype 上下文的 5 处使用(:321/:506/:561/:579/:731-732)均为正名职责, 混用仅限 FillMultiSegTiling 内部 6 处 |

自信值 = Σ正向 + Σ负向 = 100% ≥ 70% → 判定违规
- **修复建议**：host 侧 tiling.cpp 增加 constexpr int64_t MS_ACC_ALIGN_SLOTS = 8(与 kernel 侧 regbase_multi_seg.h:62 同名同值, 注释 accumulator pad granularity), 将 :647/:670/ :680/:693/:694/:699 六处累加器对齐场景改用之; FP32_BLOCK 仅保留 dtype 32B 块语义 (:321/:506/:561/:579/:731-732 不变)。

## 疑似（LOW 置信度）

### [RL-3] 确保有符号整数运算不溢出
- **状态**：SUSPICIOUS | **置信度**：LOW
- **问题描述**：唯一存疑站点：l2_normalize_regbase_multi_seg.h:189 `Duplicate(accLocal, 0.0f, static_cast<int32_t>(alignedAcc_))` — alignedAcc_（uint64，Host 递推的累加器物理槽位数，全仓无上界校验）窄化为 int32 作内存填充长度：alignedAcc_ > INT32_MAX（约 2^31 槽位 = 8GiB 累加器）时转换为实现定义的负值传入 Duplicate。触发边界为 B/C 级推测（Grep 无 alignedAcc 代码上界证据，仅依赖"张量需可分配"的物理约束），且被同根因更早触发的失效（accBuf InitBuffer 超 UB，alignedAcc_ > 约 3 万即发生，已按 RL-4 提交 FAIL）遮蔽，需人工确认。条款重点排查项均安全：(1) int64 乘加链 elewise.h:79 coreIdx_*blockFormer_、ar_full_load.h:77 / ar_split_d.h:82 coreIdx_*blockFactor_*rSize_/cols_、ara_strided.h:276 (a1Idx*rSize_+rBase)*a0Size_+colStart 均有代码推导界 < totalNum（SplitRowsByCore 的 CeilDiv 性质 tiling.cpp:406-408 保证 (usedCoreNum-1)*blockFactor < rows，路由条件 a0Size==1 tiling.cpp:802，张量可分配性），工具验证 totalNum*4 ≤ 2^34 对 int64 余量 > 2^29x；(2) uint16 循环变量均预算有界不截断（repeatCount ≤ 约 2048、rCnt ≤ 255、rowsB ≤ 469 由 UB 预算项 rowsB*colsAlign2VL*4 ≤ ubBudget 有界）；(3) 各 Duplicate 的 int32 计数（batch*colsAlign2VL 等）均由 Host 预算不等式有界 ≤ 约 6 万。
- **代码文件**：ops-nn/norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_multi_seg.h
- **起始行号**：183
- **中止行号**：193
- **代码片段**：
  ```cpp
  // One group: Pass 1 segment accumulation -> denominator (RED LINE order) ->
  // Pass 2 same-structure re-scan division and write-back.
  __aicore__ inline void ProcessGroup(uint64_t groupIdx)
  {
      uint64_t base = groupIdx * strides_[0];
      LocalTensor<float> accLocal = accBuf_.Get<float>();
      Duplicate(accLocal, 0.0f, static_cast<int32_t>(alignedAcc_)); // zero incl. the padding slots
      Traverse<1, false>(base, 0);
      ComputeDenominator();
      Traverse<1, true>(base, 0);
  }
  ```
- **假设检验证据**：

正向证据：
| 证据类型 | 分值 | 证据描述 |
|---------|------|---------|
| 规范违反 | +40% | 类型转换截断（工具手动模式判定项"源值域上限 > 目标类型上限 → 溢出"）：alignedAcc_ 为 uint64 无界（合理保守上限 2^32），窄化目标 int32 上限 2^31-1，alignedAcc_ > 2^31-1 时 Duplicate 的 count（内存填充长度场景）为负值 |
| 数据流风险 | +15% | alignedAcc_ 由外部 shape 经 Host 递推（tiling.cpp:644-655 phys[2]）写入 TilingData 透传，spec 仅约束 rank∈[1,8]，无 dim/积上界，运算路径不可控 |

自信值 = Σ正向 + Σ负向 = 55% ≥ 70% → 未达违规阈值
- **修复建议**：与 RL-4 同根因修复：Host FillMultiSegTiling 求解循环结束后复检 MsCostArBlock/MsCostAraTile(最终参数) ≤ ubBudget（含不可约 acc 项 2*(alignedAcc+64)*4），超限返回 GRAPH_FAILED；kernel 侧 multi_seg.h:189 改用与 alignedAcc_ 一致的 int64 安全计数（或先做 ASCENDC_ASSERT(alignedAcc_ <= INT32_MAX) 界检查再窄化）。

## 代码风格

> 来自 cpp-style 检视，不走假设检验，违反即 FAIL。不并入上方统计表。

| 条例 | 严重级别 | 问题描述 | 代码位置（校对后行号） | 修复建议 |
|------|---------|---------|----------------------|---------|
| STYLE-1.4 变量命名采用小驼峰风格 | 中 | op_host/l2_normalize_infershape.cpp 的 InferShape4L2Normalize 使用 snake_case 局部变量 x_shape/y_shape（第31/33/35行），违反小驼峰规则，且与同文件内其余 camelCase 命名（xShapeRange/yShapeRange/xMin/xMax）不一致；其余 13 个文件的局部变量/成员变量（含后下划线成员如 tiling_/eps_）均符合小驼峰 | norm/l2_normalize/op_host/l2_normalize_infershape.cpp:28-38 | 将 x_shape 重命名为 xShape、y_shape 重命名为 yShape（含第35行 *y_shape = *x_shape 的使用处），与同文件 xShapeRange/yShapeRange 的 camelCase 风格保持一致 |
| STYLE-2.3 `&`、`*` 跟随变量名 | 低 | 全部 14 个检视文件中指针/引用声明一律把 * 与 & 紧贴类型左侧而非跟随变量名，如 regbase_common.h:88 的 RegTensor<float>& dstReg 与 __local_mem__ T* srcAddr；同类还包括各模板 Init 形参 const L2NormalizeElewiseTilingData* tilingData（elewise.h:58 等）、局部指针 __local_mem__ T_X* xAddr（elewise.h:134 等）、def.cpp:34 const char* name、infershape.cpp:31/33/56 const gert::Shape* 系列以及 tiling.cpp:101/137/161/345/786 的 fe::PlatFormInfos*/const int64_t*/const float*/GetTilingData<T>*/size_t* 等 | norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_common.h:86-98 | 统一改为 * / & 跟随变量名并两侧留空格：__local_mem__ T *srcAddr、RegTensor<float> &dstReg、const L2NormalizeElewiseTilingData *tilingData、__local_mem__ T_X *xAddr、const char *name、fe::PlatFormInfos *platformInfoPtr 等（注意 C 风格强转 (__gm__ T_X*)x 不受此规则约束，无需修改） |
| STYLE-2.8 多个变量定义不允许写在一行 | 低 | 5 个 kernel 计算模板中共 17 处在单行内声明多个 RegTensor 变量：elewise.h:139（5 个）、full_load.h:130/155、split_d.h:141/189、ara_strided.h:164/193/217/251、multi_seg.h:293/318/361/386/411/466/509；host 侧与 tiling_data.h 无同类问题 | norm/l2_normalize/op_kernel/arch35/l2_normalize_regbase_elewise.h:129-148 | 每行只声明一个变量，逐行拆分（RegTensor<float> xReg; RegTensor<float> sqReg; ...），17 处同批修改 |
| STYLE-3.3 禁止使用 TODO/TBD/FIXME 及开发阶段注释 | 中 | l2_normalize_tiling.cpp 的 FillMultiSegTiling 残留开发阶段步骤标记：第606/637/657/713 行的 '---- Step 1..Step 4 ----' 符合条例明令禁止的 '// Step 1' 过程性注释格式；另有迭代阶段引用残留：tiling.cpp:316-317（v1 conservative stand-in / integrated in iteration 2）、tiling.cpp:490-491（the iteration-2 kernels read these）、tiling.cpp:815（iteration-2 kernel）、multi_seg.h:42-43（dtype generalization (iteration 2)）。无 TODO/TBD/FIXME | norm/l2_normalize/op_host/arch35/l2_normalize_tiling.cpp:606-637 | 移除 Step N / v1 / iteration-2 开发阶段标记：将 '---- Step N: xxx ----' 改为描述性小节注释（如 '// Sequence normalization: prepend A[1] on R-leading sequences'，技术内容保留）或将四个阶段提取为命名辅助函数自解释；删除 v1/iteration-2 过程性引用，开发背景信息保留在设计文档中 |

---

## 修复闭环记录（4.2 第一轮检视后修复，2026-09-03 20:40）

按检视处理规则"有 HIGH（逻辑）→ 修复代码 → 重跑验证"完成以下修复并全部复验通过：

| 问题 | 修复内容 | 复验证据 |
|---|---|---|
| TIL-2 / RL-4 / RL-3（MULTI_SEG alignedAcc 无 UB 可行性校验，合法输入可静默超限） | FillMultiSegTiling 新增 Step 2.5 前置校验（最小布局成本 > ubBudget → GRAPH_FAILED + OP_LOGE）+ Step 3 求解后预算复检（AR/ARA 双分支）；kernel multi_seg.h 增防御 guard | 编译通过；真机触发 case `x=[2,2,40000,2] axis=[1,3]`（原缺陷触发 shape）被正确拒绝：`The inner retained-A product (40000 slots) exceeds the on-chip accumulator budget: minimum layout 327300 bytes > UB budget 245760 bytes` → OPTILING_FAILURE（负向语义成立） |
| RL-9 / SEC-1.1（GM stride 显式 uint32 窄化 4 处，>4GB 回绕风险） | ara_strided.h:280/296、multi_seg.h:263/546 改为 `static_cast<int64_t>(span) * static_cast<int64_t>(sizeof(T_X))` 原生 int64 表达式（arch35 DataCopyExtParams 字段本为 int64_t） | 编译通过；真机回归 18 条（MULTI_SEG+各路由代表）全 PASS |
| GEN 4.2（魔鬼数字：4096/8/32/4 未具名，kernel-host 命名不对称） | kernel regbase_common.h 增 REDUCE_TMPBUF_MIN/REDUCE_REPEAT_ALIGN；host tiling.cpp 增 CHUNK_RESULT_BYTES/ROW_ACC_BYTES/BUFFER_NUM_AR/AR_SPLIT_D_PER_ELEM，全部字面量改用具名常量 | 编译通过；host-kernel 镜像公式两侧命名一致 |
| GEN 4.3（FP32_BLOCK 双职责：dtype 块粒度 vs 累加器对齐粒度） | host 增 MS_ACC_ALIGN_SLOTS=8（对齐 kernel 侧拆分），FillMultiSegTiling 7 处累加器布局职责点改用 | 编译通过；UT 72/72 无回归 |
| SEC-8.4（LOG 语法 "Begin/End to do X"） | infershape.cpp 7 处改为 "Begin/End X" | 编译通过 |
| D8（DESIGN/REQUIREMENTS 中英文空格等文档格式） | 文档类格式问题，不阻塞上库；已在开发总结阶段统一说明，后续文档维护时按 D1 规范执行 | — |

**回归验证**：修复后重新编译部署（ops_group 契约成立）+ UT 72/72 无回归 + 真机 TTK 抽样 18/18 PASS + 触发 case 正确拒绝。全量 601 条真机回归另行执行（结果见 precision-report 更新）。

**修复后判定**：5 FAIL 全部闭环（TIL-2/RL-4/RL-3/RL-9/SEC-1.1/GEN 4.2 代码修复 + GEN 4.3/SEC-8.4 建议项修复 + D8 文档类说明），无 HIGH 级未决问题。
