# API 预研报告

> 算子：lp_norm_reduce（ops-nn/norm/lp_norm_reduce）
> 检视文件（Kernel 侧）：lp_norm_reduce_apt.cpp / arch35/lp_norm_reduce_dag.h / arch35/lp_norm_reduce_tiling_key.h / arch35/lp_norm_reduce_tiling_struct.h
> API 依据：CANN 9.2.0（cann-9.2.0）atvoss 头文件（`ops-nn/third_party/opbase/pkg_inc/op_common/atvoss/`，与 CANN 包 `x86_64-linux/pkg_inc/op_common/atvoss/` 同源）+ `Ascend/cann-9.2.0/x86_64-linux/asc/` 下 AscendC 头文件
> 性质：本算子 Kernel 非手写 AscendC，走 atvoss ReduceSch 归约模板框架（同仓 norm/lp_norm_v2 同款）；Vec:: 原语均在 atvoss 头内逐条映射到 AscendC API，本报告对两层均给出约束。

## 芯片代际

- 分析代际: **Ascend 950 / DAV_3510（arch35）**
- 判定依据:
  1. Kernel 源位于 `op_kernel/arch35/` 目录（archXX = DAV 编号前两位，DAV_3510 → arch35）；
  2. 框架头 `atvoss/reduce/reduce_operator.h:115` 的 `(__NPU_ARCH__ == 3510)` 条件分支、`atvoss/util/vec.h:739` 的 `__DAV_C310__` 宏（构建系统内部宏，等价 NpuArch::DAV_3510）均指向 3510；
  3. npu-arch skill 映射表核对：arch35 = DAV_3510 = Ascend 950 系列。
- 代际特有能力: FP8/MXFP8/MXFP4/HiF8 Cube MMAD、SIMT、SIMD-RegBase（RegTensor/MaskReg/`__simd_vf__`/LoadAlign/StoreAlign）、NDDMA（`DataCopy<T, N, config>` 多维搬运）、BufferID 同步、UB 248KB / L0C 256KB / BT 4KB。atvoss 框架在本代际下：高阶 Reduce 降级为 RegBase 原语（`Reg::ReduceSumWithDataBlock` 等，`asc/impl/adv_api/detail/reduce/reduce_sum/reduce_sum_3510_impl.h`），batch-invariant 归约走 `__simd_vf__` RegBase 路径；RoundMode 额外支持 CAST_HYBRID/CAST_EVEN/CAST_ZERO（2201 无）。

## 数据搬运

### Vec::CopyIn<T>（dag.h 各分支 OpCopyIn0；实现 vec.h:724-734）
- 代际差异: arch35 下框架另有 NDDMA 搬入路径（`ReduceSch::CopyInWithNddma`，reduce_sch.h:407，`DataCopy<T, CONST3/4/5, config>`）与 32B 对齐 DataCopyPad 路径（CopyInWithMoveAlign），由 tiling 的 `useNddma` 与 `view.isBlockAligned` 自动选择；Vec::CopyIn 本体为 DataCopyPad 直搬。
- 映射: `AscendC::DataCopyPad(dst, src, DataCopyExtParams{1, count*sizeof(T), 0, 0, 0}, DataCopyPadExtParams{false, 0, 0, 0})`
- 对齐要求: DataCopyPad 允许非 32B 尾部（pad 关闭时按 blockLen 拷贝）；框架层 CopyInAux 按 `isBlockAligned` 分流，非对齐走 NDDMA
- 同步机制: 框架自管 MTE2/MTE3 BufferID 乒乓（AllocTensorAux 按 bufId 偏移，reduce_sch.h:540）
- 代码中的使用位置: lp_norm_reduce_dag.h:56/80/99/118/139/158/178（7 分支 OpCopyIn0）

### Vec::CopyOut<OutT>（各分支 OpCopyOut；实现 vec.h:769-778）
- 代际差异: 代际无关（DataCopyPad UB→GM）
- 映射: `AscendC::DataCopyPad(dst, src, DataCopyExtParams{1, count*sizeof(T), 0, 0, 0})`
- 对齐要求: blockLen 单位为字节；框架 CopyOutAux（reduce_sch.h:634-645）按 view 轴展开，srcStride 以 UB_BLOCK（32B）为单位换算
- 代码中的使用位置: lp_norm_reduce_dag.h:70/89/108/129/148/167/188

## 向量计算（均为 atvoss Vec 原语 → AscendC API 一层薄封装，vec.h）

### Vec::Cast<R, T, roundMode>（实现 vec.h:198-211）
- 代际差异: arch35（3510/5102/3003/3113）RoundMode 枚举新增 CAST_HYBRID/CAST_EVEN/CAST_ZERO（kernel_utils_mode.h:102-107）；本算子只用 CAST_NONE/CAST_RINT，两代际均可用
- 映射: `AscendC::Cast(dst, src, static_cast<AscendC::RoundMode>(roundMode), count)`
- RoundMode 语义核对: CAST_NONE=0（lp_norm_reduce_dag.h:43）、CAST_RINT=1（:44），与枚举一致；升精度（half/bf16→float）用 CAST_MODE_NONE 无舍入，降精度（float→half/bf16）用 CAST_MODE_RINT（round-to-nearest-even）——用法正确
- 特殊行为: 同 dtype 中间 Cast 被 DAG 层识别为 NoOp 并消除（dag.h GetRealArgs/IsCastNoOp，vec.h:800-808）
- 代码中的使用位置: lp_norm_reduce_dag.h:58/68、82/87、101/106、120/127、141/146、160/165、180/186（Cast0 升精度 / Cast1 RINT 降精度）

### Vec::Abs<PromoteT>（vec.h:188-196）
- 代际差异: 代际无关；`AscendC::Abs(dst, src, count)`
- 代码中的使用位置: lp_norm_reduce_dag.h:83/121/142/161/181

### Vec::Mul<PromoteT>（vec.h:453-461）
- 代际差异: 代际无关；`AscendC::Mul(dst, src1, src2, count)`
- 代码中的使用位置: lp_norm_reduce_dag.h:102（P2: x*x）、122-123（P3: |x|³ Mul 链）

### Vec::Power<PromoteT>（vec.h:631-657）
- 代际差异: **arch35 有专属实现**（`asc/include/adv_api/math/power.h` 走 `power_3510_impl.h`；2201 走 power_common_impl.h 且受 `__ASC_USE_RESERVED_UBUF__` 限制——Power 在 2201 与 `--cce-disable-asc-reserved-ubuf` 编译选项互斥，3510 分支无此限制）
- 映射: `AscendC::Power<T, false, PowerConfig{PowerAlgo::DOUBLE_FLOAT_TECH}>(dst, src0Tensor, src1Scalar, count)`（标量指数重载，power.h:164-169）
- 参数限制: T 仅支持 **half/float**（power.h 注释）；DOUBLE_FLOAT_TECH 双 float 技术提升幂运算精度；需 reserved UBUF 作为中间空间（框架/编译器自动预留）
- 代码中的使用位置: lp_norm_reduce_dag.h:182（P_OTHER: Pow0，PromoteT=float，指数为 SetVar 传入的 tilingData.p）

### Vec::Compare<uint8_t, PromoteT, cmpMode>（vec.h:561-577）
- 代际差异: 代际无关；`AscendC::Compare(dst, src0, src1, static_cast<CMPMODE>(cmpMode), count)`
- 枚举核对: CMPMODE{LT=0, GT=1, **EQ=2**, LE=3, GE=4, NE=5}（kernel_utils_mode.h:111-118）；COMPARE_MODE_EQ=2（lp_norm_reduce_dag.h:45）正确
- 配对要求: 输出 mask dtype 为 uint8_t（逐元素 0xFF/0x00），须与 Select 的 selMask dtype 一致
- 代码中的使用位置: lp_norm_reduce_dag.h:60（P0: x==0 判零）

### Vec::Select<uint8_t, PromoteT, selMode>（vec.h:659-684）
- 代际差异: 代际无关；`AscendC::Select(dst, selMask, src0, src1Scalar, SELMODE, count)`
- 枚举核对: SELMODE{VSEL_CMPMASK_SPR=0, **VSEL_TENSOR_SCALAR=1**, VSEL_TENSOR_TENSOR=2}（kernel_utils_mode.h:120-124）；SEL_MODE_TENSOR_SCALAR=1（lp_norm_reduce_dag.h:46）正确
- 参数限制: TENSOR_SCALAR 模式下三参形态 (mask, tensor, scalar)；P0 用 (OpMask, DupZero, ConstOne) → x==0 时取 0、x!=0 时取 1
- 代码中的使用位置: lp_norm_reduce_dag.h:63-64（P0 非零计数选择）

### Vec::Duplicate<PromoteT>（vec.h:148-156）
- 代际差异: 代际无关；`AscendC::Duplicate(dst, scalar, count)`；注意 dag.h:124 将 Duplicate 归类为非 ScalarOp（需占 UB buffer）
- 代码中的使用位置: lp_norm_reduce_dag.h:62（P0: DupZero 全零张量）

### MAKE_CONST(PromoteT, v)（placeholder.h:31-35）
- 代际差异: 代际无关；编译期常量标量（IsConstValue_），框架 GetScalar 直接 static_cast（reduce_sch.h:593-595）
- 代码中的使用位置: lp_norm_reduce_dag.h:59（ConstZero）/61（ConstOne）

## 归约操作（atvoss reduce_operator.h，DAG 中 ReduceOp0 节点）

### Vec::ReduceSumOp<PromoteT>（reduce_operator.h:1452-1511）
- 代际差异: arch35 底层为 RegBase 原语 `Reg::ReduceSumWithDataBlock`/`Reg::PairReduceSum`（reduce_sum_3510_impl.h:38-52），按 `(srcShape[1]*sizeof(T)) % 32 == 0` 分对齐/非对齐子路径；batch-invariant 路径走 `__simd_vf__` LoadAlign/StoreAlign 实现（reduce_operator.h:1513+）；2201 走 v220_impl
- 映射: `AscendC::ReduceSum<PromteT, AscendC::Pattern::Reduce::AR|RA, /*isReuseSource=*/true>(dst, src, srcShape, /*srcInnerPad=*/false)`
- dtype 约束: adv_api Reduce 注释 **support data type: float/half**（asc/include/adv_api/reduce/reduce.h:109 等）；dst/src prim 类型必须一致（kernel_operator_vec_reduce_intf_impl.h:258-260）→ DAG 必须先 Cast 到 PromoteT 再归约（本算子：half/bf16→float，float→float）
- 参数限制: srcShape 为 2 维且须与 pattern（AR/RA）匹配；isReuseSource=true 允许改写 src UB（框架乒乓管理，安全）
- 精度约束: 无 FP32 强制累加器要求——累加 dtype = PromoteT；half 输入的 P2 在 V2 先例中即 float 升精度累加（GetPromoteType 仅 P_INF/P_NINF 保持 half，因 min/max 无累加）
- pad 语义: 尾部补 0（GetPaddingValue 返回 0，reduce_operator.h:1506-1511）——不污染 sum
- 代码中的使用位置: lp_norm_reduce_dag.h:65（P0）/84（P1）/103（P2）/124（P3）/183（P_OTHER）

### Vec::ReduceMaxOp<PromoteT>（reduce_operator.h:435-505）
- 代际差异: 同 ReduceSum（3510 RegBase 底层）
- 映射: `AscendC::ReduceMax<PromteT, Pattern::Reduce::AR|RA, true>(dst, src, srcShape, false)`
- dtype 约束: float/half（同上）
- pad 语义: 尾部补 **类型最小值**（HALF_MIN_VALUE/FLOAT_MIN_VALUE 等，:483-503）——不污染 max
- 代码中的使用位置: lp_norm_reduce_dag.h:143（P_INF: max|x|，PromoteT=GetPromoteType<DTYPE_X>::T）

### Vec::ReduceMinOp<PromoteT>（reduce_operator.h:508-580）
- 代际差异: 同上
- 映射: `AscendC::ReduceMin<PromteT, Pattern::Reduce::AR|RA, true>(dst, src, srcShape, false)`
- dtype 约束: float/half（同上）
- pad 语义: 尾部补 **类型最大值**（HALF_MAX_VALUE 等，:556-578）——不污染 min
- 代码中的使用位置: lp_norm_reduce_dag.h:162（P_NINF: min|x|）

## 归约调度框架（ReduceSch，reduce_sch.h:40-646；算子入口直接调用）

### ReduceSch<REDUCE_TPL_VALUE, OpDag>::Init / Process / SetVar
- 代际差异: 框架内部按 arch 选择 NDDMA/DataCopyPad 搬运与 RegBase 归约实现；接口代际无关
- 函数签名:
  - `explicit ReduceSch(const ReduceOpTilingData* tiling)`（:178）
  - `Init(TPipe* pipeIn, GM_ADDR x, GM_ADDR y, GM_ADDR workspace)`（:181）：static_assert(BUF_LEVEL != LEVEL_0)；InitBuffer 单块 VECCALC TBuf = preBuf(pre MTE2×2 乒乓 + MTE3/Temp×Ratio) + postBuf + resBuf + 16KB cache（:195-209）
  - `Process(Args... args)`（:288）：Empty→ProcessEmpty / TensorMove→ProcessMove / loopRCount==0→ProcessNormal / 其他→ProcessGroup（两级归约：UB 级 + workspace 跨核级，SyncAll() 分隔，:244-285）
  - `SetVar<T, index>(value)`（:568-574）：写入 OpScalars_（VarTypeStruct），仅含 Var 的 DAG 有效；**P_OTHER 分支须在 Process 前调用**（V2 先例 SetVar→Init→Process，lp_norm_reduce_apt.cpp:100-102 同序；Init 不触碰 OpScalars_，顺序上 Init 前后均可，但须保持与 V2 一致的调用序）
- Buffer 常量: BUF_PING_PONG=2、BUF_MAX_COUNT=32（util/buffer.h:40-41）；static_assert (mte2+mte3)*2+temp ≤ 32（dag.h:398）
- 关键常量: ELEMENT_ONE_REPEAT = GetVRegSize()/sizeof(DataType) = 256B/sizeof（platform_util.h:30-42：UB_BLOCK=32B、VReg=256B）；CACHE_BUF_SIZE=16KB
- 代码中的使用位置: lp_norm_reduce_apt.cpp:63-102（7 分支构造/Init/Process，P_OTHER 另有 SetVar:100）

### Empty 路径（ReduceTensorEmpty，reduce_tensor_empty.h:24-123；Process(val) 的 val 消费方）
- 代际差异: 代际无关
- 行为: `outSize <= 0` 直接 return（:89，不写输出，对应"非归约维空场景框架不写输出"）；否则按 factorACntPerCore 分核，Duplicate(value_) → TQueBind<VECIN,VECOUT,2> EnQue/DeQue → DataCopyPad 填充输出
- **val 的 dtype 转换**: InitValue(T1 value)（:45-65）——T1=float；若 OutT != float，经 UB 临时 buffer Duplicate→Cast（**bfloat16_t 用 CAST_RINT，其余 dtype 用 CAST_NONE**）→ GetValue(0) 取回标量。本算子 val ∈ {0.0f, +INFINITY}：0 与 inf 在 fp16/bf16/fp32 均可精确表示，任何 round mode 无精度损失
- 配对要求: AllocTensor/EnQue/DeQue/FreeTensor 严格配对（:111-121，框架自管）
- 代码中的使用位置: lp_norm_reduce_apt.cpp:62（val = TEMPLATE_P_NINF ? INFINITY : 0.0f）→ :67/72/77/82/89/96/102 Process(val)

## 内存管理（框架内使用，算子侧仅 TPipe 声明）

### TPipe / InitBuffer / TBuf / AllocTensor
- 代际差异: arch35 UB 248KB（2201 为 192KB）；框架 InitBuffer 一次申请 preBuf+postBuf+resBuf+cache（reduce_sch.h:205），buffer 生命周期由 DAG 存活节点分析自动复用（dag.h MaxAliveNode/TempCalcNode）
- 代码中的使用位置: lp_norm_reduce_apt.cpp:58（TPipe pipe）→ op.Init(&pipe, x, y, workspace)
- 约束: preBufSize 与 basicBlock、Ratio()（MaxDtypeBytes/sizeof(InDType)，LEVEL_2 时生效）联动，UB 容量校验依赖 tiling 侧 basicBlock 取值合理（Tiling 侧职责）

## Tiling 数据与模板参数机制

### REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT（lp_norm_reduce_apt.cpp:56-57）
- 代际差异: 代际无关
- 定义: REGISTER_TILING_DEFAULT → kernel_utils_macros.h:385（ENABLE_FEATURE_FOR_TILING）；GET_TILING_DATA_WITH_STRUCT 由构建期 codegen 注入（asc_op_compile_base/get_op_tiling.py:701），`convert_from_bytes<tiling_struct>` 解码 tiling blob
- 代码中的使用位置: lp_norm_reduce_apt.cpp:56-57

### ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_UINT_DECL / ASCENDC_TPL_SEL（lp_norm_reduce_tiling_key.h:31-65）
- 代际差异: 代际无关（CANN 9.x 模板参数机制，tiling/template_argument.h）
- 语义: DECL 声明模板参数（TemplateNum 4bit、ASCENDC_TPL_UI_RANGE 0..6）；SEL 列出 Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA × NORMAL/GROUP × BATCH_INVARIANT 组合，构建系统按 SEL 逐组合实例化 kernel（TemplateNum 0..6 全实例化，**7 分支 dispatch 均参与编译**）
- 约束: ASCENDC_TPL_KERNEL_TYPE_SEL 区分 AIV_ONLY（NORMAL）与 MIX_AIV_1_0（GROUP）；BatchInvariant 位由确定性 level==3 置 1
- 代码中的使用位置: lp_norm_reduce_tiling_key.h:31-65

### ReduceOpTilingData（lp_norm_reduce_tiling_struct.h:28）
- 代际差异: 代际无关
- 定义: reduce_tiling_data.h:22-43（MAX_DIM=9，reduce_util.h:53）；含 basicBlock/resultBlock/coreNum/realCoreNum/useNddma/outSize/groupR 等
- 约束（**结构体布局强依赖**）: lp_norm_reduce_apt.cpp:65 等处 `(ReduceOpTilingData*)&tilingData.reduceTiling` 强转要求 reduceTiling 必须是 LpNormReduceTilingData **首成员**（当前满足，tiling_struct.h:28-29）；若在 reduceTiling 之前插入字段将静默读错 tiling
- 代码中的使用位置: lp_norm_reduce_tiling_struct.h:27-31；lp_norm_reduce_apt.cpp:65/70/75/80/87/93/99

### DAGSch / MemOptCfg<MemLevel::LEVEL_2> / Bind / Elems / Placeholder::In0/Out0/Var（lp_norm_reduce_dag.h 各分支尾）
- 代际差异: 代际无关（编译期类型计算）；MemLevel 语义: LEVEL_2 固定最高复用层级、LEVEL_0 自动降级（buffer 数 >10 时，dag.h:283-294）
- 约束: MemOptCfg 合法值 [0,1,2]（dag.h:165 static_assert）；ReduceSch::Init 禁 LEVEL_0；Placeholder::Var<T, Pos> 的 Pos 在 GetScalar 中按 Vars 列表位置索引（见风险点 1）
- 代码中的使用位置: lp_norm_reduce_dag.h:73/92/111/132/151/170/191（OpDag = DAGSch<Outputs, void, MemCfg>）

## 代际专属 API（arch35 且代码实际使用）

框架内部（非算子代码直接调用，但影响本算子在 3510 上的行为）：
- **RegBase 归约原语**: `Reg::ReduceSumWithDataBlock` / `Reg::PairReduceSum` / `Reg::ReduceMax/MinWithDataBlock`（RegTensor + MaskMergeMode::ZEROING）——3510 高阶 Reduce 的实际底层（reduce_sum_3510_impl.h:38-52）
- **`__simd_vf__` + LoadAlign/StoreAlign**: ReduceSumOp batch-invariant RA 路径（reduce_operator.h:1513-1518）与 ReduceARFoldBase 折叠路径使用
- **NDDMA DataCopy<T, N, config>**: ReduceSch::CopyInWithNddma（reduce_sch.h:407-481），tiling useNddma=1 时启用
- **arch35 扩展 RoundMode**: CAST_HYBRID/CAST_EVEN/CAST_ZERO（本算子未使用，可用）

## 未匹配 API（代码中使用但不在核心清单中的）

- ReduceSch / ReduceSchAux / ReduceTensorEmpty: atvoss 归约调度框架（算子主入口）
- DAGSch / Bind / Elems / MemOptCfg / MemLevel: atvoss DAG 编排与内存复用配置（编译期）
- Placeholder::In0/Out0/Var、MAKE_CONST: DAG 输入/输出/标量占位符
- ASCENDC_TPL_* / REDUCE_TPL_KEY_* / REDUCE_TPL_PARAM / REDUCE_TPL_VALUE: tiling 模板参数声明与选择宏
- GetPromoteType<half/bfloat16_t/float>: 算子自定义的升精度映射（half→half、bf16→float、float→float，仅用于 P_INF/P_NINF）
- REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT: 标准 tiling 注册/解码宏
- INFINITY / constexpr TEMPLATE_* 常量: 标准 C / 算子内部分支编号

## 日落 API

- 未检测到日落 API 使用。比对 CANN 920beta2 日落清单（clause.get_sunset_api.py 动态拉取成功）：4 个 Kernel 侧文件无 `aclrt*` / `aclnn*` / `acl.op.*` 符号、无 `op_proto/inc` 头文件引用、无 `libopapi.so` 链接，均为设备侧 atvoss/AscendC 代码，无命中。

## 风险点摘要（供 Phase 1 clause-review 重点核对）

1. **Var 索引语义（P_OTHER）**: lp_norm_reduce_dag.h:182 `Placeholder::Var<PromoteT, VAR_INDEX_1>`（Pos=1）+ apt.cpp:100 `SetVar<float, VAR_INDEX_1>`——POtherDag 仅含 **1 个** Var，单元素 `VarTypeStruct` 特化的 Get/Set 忽略 offset 参数（placeholder.h:290-304），故 Pos=1 可编译且行为正确；但这依赖"单元素忽略 offset"的框架细节，若未来该 DAG 增加第二个 Var，索引立即变为"Vars 列表位置"语义（V2 三 Var 为连续 0/1/2），VAR_INDEX_1 会错位。检视建议：确认 P_OTHER 确为单 Var；如长期维护考虑可重编号为 0（与 V2 的 p=VAR_INDEX_2 不同属刻意改动，需注释说明）。
2. **reduceTiling 首成员强依赖**: apt.cpp:65/70/75/80/87/93/99 的 `(ReduceOpTilingData*)&tilingData.reduceTiling` 依赖 LpNormReduceTilingData 布局（reduceTiling 必须在偏移 0）。tiling_struct.h 当前满足；上库检视需防止后续在 reduceTiling 前插字段。
3. **Reduce dtype 白名单**: adv_api ReduceSum/Max/Min 注释仅支持 **float/half**；DAG 通过 GetPromoteType（apt.cpp:34-51）保证 PromoteT ∈ {half, float}（bf16 一律升 float、half 仅 P_INF/P_NINF 保持 half、P0-P3/P_OTHER 恒 float）。检视时验证 7 分支 × 3 dtype 组合的 PromoteT 不越白名单。
4. **P0 计数精度**: P0 计数经 float 累加后 Cast1（CAST_RINT）降精度到 OutT——OutT=bfloat16 时尾数仅 8bit，计数值 > 256 产生舍入误差（fp16 精确整数上限 2048）。与 V2 同款已知特征；白盒/ST 大计数用例需按 ops-precision-standard 放宽或用 fp32 输出覆盖。
5. **P_NINF Empty 填充值**: val=+INFINITY（min 空集单位元）——fp16/bf16/fp32 均可精确表示 inf，Cast 无损；注释已明确"非归约维空 outSize==0 框架不写输出，仅为死路径兜底"。数学上 min(空集) 无定义，依赖 tiling 期拦截报错域空输入。
6. **isReuseSource=true 的原地改写**: 归约原语允许改写 src UB buffer；atvoss 框架乒乓 + DAG 存活分析自动管理，算子侧无自定义 CopyIn/Compute 钩子，无风险；但后续若扩展 reduceOp_ 钩子（CheckInit/CheckProcess 分支）需注意。
7. **Power 的 2201 限制不适用**: Power 在 2201 与 `--cce-disable-asc-reserved-ubuf` 互斥，3510 分支（power_3510_impl.h）无此限制；P_OTHER 在 arch35 无影响，但若该 DAG 头被其他代际复用需复查。
8. **TemplateNum 全实例化**: tiling_key.h SEL 声明 TemplateNum RANGE 0..6，构建系统对 7 个值全部实例化 kernel——7 分支编译期均被检查（apt.cpp 注释"已写全，不影响运行"实际意味着 7 分支全部参与编译），P_OTHER 的 Power/Var 路径编译问题会在构建期暴露而非运行期。
9. **SetVar 调用序**: P_OTHER 分支 SetVar 在 Init 前（apt.cpp:100-101），与 V2 先例（SetVar→Init→Process）一致；ReduceSch::Init 不触碰 OpScalars_，机制上顺序不敏感，检视以 V2 一致性为准。
