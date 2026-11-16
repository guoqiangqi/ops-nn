# 代码检视报告

## 检视概览

- 检视文件：16 个
- 代码行数：1596 行
- 发现问题：3 个（高 1 / 中 1 / 低 1）

## 检视意见

### 高（1 个）

#### TOPK-5 必须考虑nan/inf/+0/-0等特殊值和边界值处理

- **严重级别**：高
- **问题描述**：属性 beta/linear_beta 的特殊值处理是完备的：tiling 用 !std::isfinite(beta_) || beta_ == 0.0f 同时拒绝 NaN、±inf、+0/-0 （situ_glu_group_tiling_arch35.cpp:252-255），linear_beta 拒绝非有限值（256-259），kernel 侧 hasLinearBeta_ = (tilingData_->linearBeta > 0.0f) 与文档「linearBeta>0 才变换」及 tiling 判定一致，SafeReciprocal 把 1/subnormal 的 inf 钳到 FLT_MAX 以避免 0*inf 产生 NaN。剩余风险在输入数据 x 的 NaN：VFTanhVf 先用 Mins/Maxs 把 gate/beta、up/linear_beta 钳到 ±TANH_CLAMP(8.8)，再用 Select 在 |x|<5e-3 时选择线性分支；全算子（kernel 与 tiling）无 isnan 判断，也没有文档化「NaN 传播或忽略」规则。gate 路径的 NaN 可经 sigmoid(gate) 继续传播，但 linearBeta>0 的 up 路径（kernel.h:200-204）中 up 的 NaN 只经过 Muls→Mins/Maxs→Exp/Div→Select，若 Mins/Maxs 在 NaN 参与时返回标量（x86 minss/maxss 等常见实现语义），NaN 会被静默 替换为 8.8，最终得到有限值 linearBeta，而 golden（tests/assets/golden.py:139 使用 np.tanh）按 IEEE 传播 NaN；UT/ST 也没有任何 NaN/inf 数据用例，无法证明该路径与契约一致。官方 Mins/Maxs 文档未说明 NaN 语义，需用 NaN 用例实测确认。（疑似，建议人工确认）
- **代码位置**：activation/situ_glu_group/op_kernel/arch35/situ_glu_group_kernel.h:146-163
- **修改建议**：1) 在 kernel 中对 up 路径的 NaN 给出显式规则并在文档/proto 注释中声明（例如与 golden 一致地传播 NaN）：可在 VFTanhVf 之后 用 Compares/Select 把累计的 NaN 掩码重新写回 dst（或对 dst 与输入做一次自比较 IsNan 判断后 Select 回 NaN）；若契约选择忽略 NaN， 则在 docs/aclnnSituGluGroup.md 与 op_graph/situ_glu_group_proto.h 的约束中显式写出"NaN 输入行为"。2) 在 tests/ut/op_kernel 与 tests/st 增加 NaN/±inf 数据用例（linearBeta>0 与 linearBeta=0 各一组），覆盖 gate 与 up 两个位置，用实测结果固定 Mins/Maxs 的 NaN 语义，避免依赖未文档化的硬件行为。

### 中（1 个）

#### ERR-4 失败返回路径需有明确首报责任和可操作诊断

- **严重级别**：中
- **问题描述**：InferShapeForSituGluGroup 的 dim 越界失败出口有明确首报责任（EZ0026，单参数 value 错误 + reason）， 但诊断内容在 0 维输入下自相矛盾，且本层缺少 Tiling 侧已有的 rank 守卫： （1）situ_glu_group_infershape.cpp:49 直接取 xDimNum = xShape->GetDimNum()，本函数内没有任何 xDimNum >= 1 的校验；而 Tiling 侧 situ_glu_group_tiling_arch35.cpp:265 （OP_CHECK_IF(xDims_ < 1 || xDims_ > 8, ... EZ0011，期望 "[1, 8]")）对同一输入做了 rank 校验， 两层对同一根因的判定与码值不一致。 （2）当 x 为 0 维（标量）且沿用默认 dim = -1 时，splitDim = -1 + 0 = -1 满足 splitDim < 0， 代码用 xDimNum 与 xDimNum - 1 拼装期望区间，得到 "The value of dim must be in the range [-0, -1]"——区间为空且前后矛盾， 用户按提示无法构造出合法输入，也不知晓真正原因是 rank 不受支持（What/Why/What Next 三要素中 Why 与 What Next 均失效）。 （3）可达性：OpDef（op_host/situ_glu_group_def.cpp:55-62）未声明 rank 约束， DynamicRankSupportFlag(true)、DynamicShapeSupportFlag(true)，0 维 x 可正常进入 InferShape； torch 路径的 x.dim() > 0 校验（torch_extension/csrc/situ_glu_group.cpp:42）位于另一入口， 不覆盖 aclnn/GE 图路径，故不构成有效上游校验（校验保护对象不同，按方法论记 0 分）。 首报责任本身完备（本层 EZ0026 后 return GRAPH_FAILED，未重复上报），缺的是可操作且正确的诊断。（疑似，建议人工确认）
- **代码位置**：D:\Users\gelei\Documents\workcode\ops-nn-masternew\activation\situ_glu_group\op_host\situ_glu_group_infershape.cpp:43-59
- **修改建议**：选路依据（按 ascendc-error-code.md 替换入口选路表）：属“单参数 shape/rank 约束”，命中第一行 “单参数 shape 约束 → 单参宏（如 OP_LOGE_FOR_INVALID_SHAPE → EZ0008 / OP_LOGE_FOR_INVALID_SHAPEDIM → EZ0011）”，与 Tiling 侧已用的码值对齐。版本可见性前提：目标版本需已注册 EZ0011、头文件 op_common/log/log.h 可见 OP_LOGE_FOR_INVALID_SHAPEDIM 且签名 (entityName, paramName, incorrectDim, correctDim) 匹配——本仓 third_party/opbase/include/op_common/log/log.h:376 可见该宏，目标版本注册项 本次未验证，落地前须复核。 建议改法（不改变公开返回值）：在取到 xDimNum 后先加守卫 if (xDimNum < 1) {
    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(xDimNum), "[1, 8]");
    return GRAPH_FAILED;
} 若需保留 EZ0026 路径，则在 xDimNum == 0 时改用不带区间的 reason（如 "rank of x must be at least 1"）， 避免输出空区间。仍返回 GRAPH_FAILED，公开返回值与 errno 不变。

### 低（1 个）

#### LOG-2 日志中打印算子名称必须从 TilingContext 获取，禁止自定义算子名字符串

- **严重级别**：低
- **问题描述**：主判定合规：本组所有 OP_LOGE/OP_LOGD/OP_LOGE_WITHOUT_REPORT 的第一参数均为 context_->GetNodeName() 或 context->GetNodeName()，唯一的硬编码算子名 "SituGluGroup"（situ_glu_group_tiling_arch35.cpp:716-717）位于 `if (context == nullptr)` 判空保护分支体内，按条款"context 判空分支豁免"不判违规。 需人工确认的可疑点（疑似项，非违规结论）：日志消息体内仍保留算子名字面量，属条款"格式串前缀中的算子名字符串"模式—— (a) arch35/situ_glu_group_tiling_arch35.cpp:664/668/670/673/676/707 六处 OP_LOGD 的格式串以 "SituGluGroupArch35Tiling" 开头（算子名 + Arch35Tiling 的调试标签），与错误示例 2 `OP_LOGE(context, "AddCustom tiling failed, ...")`（context 已自动携带算子标识，手动前缀冗余）结构相同； (b) op_host/situ_glu_group_infershape.cpp:33/60/73 三处 OP_LOGD 消息中手写 "... for SituGluGroup"。 危害：算子改名或复制到新算子时日志与注册名不符、同算子多文件口径不一。 降级理由（负向证据，见 evidence）：第一参数已合规从 context 获取，框架标识不缺失；且参考实现 activation/swiglu_group/op_host/arch35/swiglu_group_tiling.cpp:462-476 与 swiglu_group_infershape.cpp:31/61 采用完全相同的消息前缀写法，属本仓既有约定，故按"疑似算子名但无法与注册名完全吻合"处理为 SUSPICIOUS，交由人工确认。（疑似，建议人工确认）
- **代码位置**：activation/situ_glu_group/op_host/arch35/situ_glu_group_tiling_arch35.cpp:661-678（行号待确认）
- **修改建议**：建议去掉消息内的算子名前缀，让框架自动携带的算子标识唯一提供该信息，例如 OP_LOGD(context_->GetNodeName(), "shape: bs:%ld, d:%ld, splitD:%ld, ...")、 OP_LOGD(context->GetNodeName(), "Start InferShape")；若确需区分 tiling/infershape 阶段，使用阶段名而非算子名 （如 "arch35 tiling shape: ..."）。若仓内约定允许此类调试标签，可保持现状并在团队规范中显式豁免。

## 附录：本次检视任务加载规则集

- **ascendc-error-code.md**（4 条）
  - ERR-1 禁止新增治理废弃错误码及旧宏
  - ERR-2 错误码语义、目标版本注册与 Arglist 必须匹配
  - ERR-3 根因层一次首报，包装层仅日志并透传
  - ERR-4 失败返回路径需有明确首报责任和可操作诊断

- **ascendc-host-rules.md**（4 条）
  - HOST-1 InferDataType 注册与实现必须放置在 op_graph 目录
  - HOST-2 REG_OP 注册的算子必须实现 InferDataType
  - HOST-3 获取的 platform 参数必须校验取值合法性
  - HOST-4 platform 参数须在 Tiling 方法中直接获取，禁止 TilingParse 经 compileInfo 传递

- **ascendc-kernel-rules.md**（13 条）
  - KERNEL-1 推荐使用 DataCopyPad，不推荐使用 DataCopy
  - KERNEL-2 AllocTensor/FreeTensor 必须配对使用
  - KERNEL-3 repeatTime 限制（≤255）
  - KERNEL-4 CrossCoreSetFlag/CrossCoreWaitFlag 必须配对对称
  - KERNEL-5 禁止写死硬件参数
  - KERNEL-6 ASCENDC_TPL_ARGS_DECL 禁止包含算子数据类型
  - KERNEL-7 Kernel 代码禁止使用 TILING_KEY_IS 宏
  - KERNEL-8 Kernel 文件禁止 _apt 后缀
  - KERNEL-9 核内同步推荐使用 Lock/Unlock，SetFlag/WaitFlag 不推荐使用
  - KERNEL-10 SetFlag/WaitFlag 必须配对对称
  - KERNEL-11 禁止使用 PipeBarrier<PIPE_ALL>
  - KERNEL-12 禁止使用 __VEC_SCOPE__，VF 任务必须以具名 VF 函数（__simd_vf__/__simt_vf__）+ asc_vf_call 实现
  - KERNEL-13 向量级 VF 函数实现内部禁止使用 if 分支判断

- **ascendc-log.md**（2 条）
  - LOG-1 语义可映射时核验正式错误上报入口
  - LOG-2 日志中打印算子名称必须从 TilingContext 获取，禁止自定义算子名字符串

- **ascendc-red-line.md**（10 条）
  - RED-1 确保除法和余数运算不会导致除以零的错误
  - RED-2 外部数据作为数组索引时必须确保在数组大小范围内
  - RED-3 确保有符号整数运算不溢出
  - RED-4 确保无符号整数运算不回绕
  - RED-5 禁止使用未初始化的变量
  - RED-6 指针操作，使用前必须要判空
  - RED-7 需要避免数据竞争
  - RED-8 资源泄漏（内存、句柄、锁等）
  - RED-9 gm内存偏移或大小必须用int64表示
  - RED-10 在支持superKernel场景，禁止直接对GM地址进行读写，需要改用GetValue或SetValue

- **ascendc-sunset-api.md**（2 条）
  - SUNSET-1 禁止使用日落（废弃）API
  - SUNSET-2 禁止引用日落头文件/库

- **ascendc-topk.md**（12 条）
  - TOPK-1 必须按语义处理函数返回值
  - TOPK-2 使用GetInputDesc获取Dtype，context获取Shape
  - TOPK-3 生命周期内使用局部变量指针，避免野指针
  - TOPK-4 属性从context获取，禁止CompileInfo传递
  - TOPK-5 必须考虑nan/inf/+0/-0等特殊值和边界值处理
  - TOPK-6 融合规则/InferShape/Tiling外部输入校验
  - TOPK-7 atomic累加需src(ub)与dst(gm)清零处理
  - TOPK-8 可整数计算时不允许无依据地转浮点数计算
  - TOPK-9 宏定义中临时变量命名不能和外部变量冲突
  - TOPK-10 dlopen管理的so禁用thread_local
  - TOPK-11 在使用SyncAll的场景，需要使用SetScheduleMode设置BATCH_MODE_SCHEDULE
  - TOPK-12 调用全核同步API（SyncAll、CrossCoreWaitFlag）时禁止做BlockDim的限制

- **cpp-secure.md**（15 条）
  - SEC-1.2 禁止通过对指针变量进行sizeof操作来获取数组大小
  - SEC-2.1 外部输入作为内存操作相关函数的复制长度时，需要校验其合法性
  - SEC-5.1 禁止通过整对象字节复制或填充绕过非 trivially copyable 对象的构造、赋值语义
  - SEC-6.3 内存中的敏感信息使用完毕后立即清0
  - SEC-1.1 指向资源句柄或描述符的变量，在资源释放后立即赋予新值
  - SEC-1.3 确保字符串存储有足够的空间容纳字符数据和null结束符
  - SEC-3.1 资源申请后必须判断是否成功
  - SEC-3.2 new和delete配对使用，new[]和delete[]配对使用
  - SEC-3.3 使用恰当的方式处理new操作符的内存分配错误
  - SEC-4.1 使用社区提供的安全函数库的安全函数，禁止使用内存操作类危险函数
  - SEC-4.2 正确设置安全函数中的destMax参数
  - SEC-4.3 必须检查安全函数返回值，并进行正确的处理
  - SEC-6.1 禁止从空指针创建std::string
  - SEC-6.2 不要保存std::string类型的c_str和data成员函数返回的指针
  - SEC-7.1 LOG API 参数必须与格式化占位符逐位一致（数量、类型、顺序）
