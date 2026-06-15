# ApplyAdamD 代码检视报告（4.2 代码检视）

> 范围：`experimental/optim/apply_adam_d`（ascend910b / DAV_2201，experimental，registry-invoke，无 aclnn / 图模式算子）。
> 检视对象：op_host（def/infershape/tiling）+ op_kernel（.cpp/.h/tiling_data.h/tiling_key.h）+ op_graph（proto）+ CMakeLists（×3）+ docs（spec/DESIGN/REQUIREMENTS/INTEGRATION/perf/precision/aclnn/README）+ examples。
> 方法：条款级精确检视（假设检验驱动），仅检视不改代码。真值源：`docs/spec.yaml`（数学契约/阈值）、`docs/DESIGN.md`（实现蓝图）、`docs/INTEGRATION_REPORT.md`（实现/偏差实证）。
> 代码侧别：Kernel 侧 + Tiling 侧（Host）混合 → 全条款适用。

**状态**: ⚠️有建议 → ✅ CP5 已处理（M1 补校验落地 + L1/L2/L3 文档对齐，见文末「M1 修复说明」）

> 判定依据：无 HIGH 阻塞问题；存在 1 个 MED「需关注」（文档声称的同形/跨输入 dtype 校验在实现中缺失，依赖外部契约）+ 5 个 LOW 建议（多为文档与实现的陈旧不一致 / 已记录的残余数值约束）。功能/精度/性能/跨组件一致性均通过，可上库；建议按下文修订文档或补轻量校验。
>
> **CP5 决策结果（2026-06）**：采纳「更稳健」分支——op_host 已补轻量输入契约校验（同形 / 标量 size==1 / 跨输入同 dtype），M1 由「文档过度承诺」转为「实现与文档一致」；L1/L2（DESIGN 陈旧描述）、L3（aclnn 示例链接）文档项一并处理；L4/L5 维持现状（已记录外部契约 / 软目标）。全量回归 UT 30/30、Mock ST 515/515、真机 ST 515/515、白盒 73/73、cp2/cp3 PASSED。详见文末 **「M1 修复说明」**。

---

## 0. 检视结论总览

| 维度 | 结论 | 说明 |
|------|------|------|
| 1. 安全编码（边界/越界/空指针/未初始化/整数溢出/除零） | ✅通过（1 LOW） | Host 关键除零/空指针/memset 校验齐全；GM 偏移全 int64 无溢出；残余数值约束（分母零/负 sqrt）为已记录外部契约 |
| 2. AscendC API 正确使用 | ✅通过 | count-based level-2 签名、Cast RoundMode、DataCopyPad 尾块、TQue/TBuf 配对、标量同步均正确；规避 GM GetValue 黑名单 |
| 3. Tiling 设计 | ✅通过 | 多核切分+UB 切分+MIN_ELEM_PER_CORE 限核+空/单元素/大 shape 分支齐全；blockFactor 32B 对齐；workspace=0 |
| 4. 精度 | ✅通过 | FP32 内部计算；fp16/bf16 Cast-up(NONE)/down(RINT)；nesterov 分母用 v_new；588/588 真机用例达阈值 |
| 5. 性能 | ✅通过 | 双缓冲；限核修复小 shape 过切分回归；0.6× 为软目标，已逐例上报 |
| 6. 跨组件一致性 | ✅通过 | OpType `ApplyAdamD` 六处逐字节一致；6 TilingKey 三处一致（DECL↔if constexpr↔SEL，实测 6 二进制） |
| 7. DESIGN/spec 一致性 | ⚠️有建议（1 MED+3 LOW） | spec/DESIGN 错误码 `shape_mismatch` 校验未实现（MED）；DESIGN/aclnn 文档若干处对实现陈旧（LOW） |
| 8. experimental CMakeLists（aclnn_exclude） | ✅通过 | aclnn_exclude + DISABLE_IN_OPP + COMPUTE_UNIT:TILING_DIR 1:1 + op_kernel/op_graph 子目录注册一致 |
| 9. ascendc_config 未改的合理性 | ✅通过 | 共享 config 的 ApplyAdamD 条目（ascend950+atvoss）未改，正确：experimental 构建绕过 config，改之反破坏主仓 |
| 10. 代码规范（clang-format/license header） | ✅通过 | 全源文件含 License + AI 生成声明；4 空格缩进、≤120 列、左指针对齐、双语注释清晰 |

**问题计数**：HIGH = 0，MED = 1，LOW = 5。

---

## 1. 安全编码（边界 / 越界 / 空指针 / 未初始化 / 整数溢出 / 除零）

### 1.1 Host 侧除零与空指针保护 — ✅通过
证据链（`op_host/apply_adam_d_tiling.cpp`）：
- `GetPlatformInfo`：`coreNum==0`(L75)、`ubSize==0`(L77) 均 `OP_CHECK_IF → GRAPH_FAILED`。
- `ComputeMultiCoreSplit`：`wantCore` 经 `if(wantCore<1)wantCore=1`(L146-148) 与 `clamp` 保证 ≥1，`CeilDiv(totalNum, wantCore)` 无除零；`blockFactor = CeilAlign(perCoreRaw, alignElem)` 在 `totalNum>=alignElem` 分支下 ≥ alignElem(≥8) >0，故 `usedCoreNum=CeilDiv(totalNum, blockFactor)`(L154) 无除零；并显式 `usedCoreNum==0` 校验(L156)。
- `ComputeUbSplit`：`availableUb<=0` 校验(L168)；`bytePerElem`/`typeSize` 取值 ∈{64/52}/{4/2}，恒非 0。
- 空指针：`OP_CHECK_NULL_WITH_CONTEXT` 覆盖 `platformInfoPtr`(L72)、`varDesc`(L85)、`varShapePtr`(L95)、`currentWorkspace`(L104)、`tiling`(L112)、`attrs`(L192)。infershape `CopyShapeInput2Output` 对 `inShape`/`outShape` 判空(L41-47)。
- 未初始化：`InitTilingData` 用 `memset_s(...) != EOK` 校验清零(L113-116)；kernel 类标量成员均就地初始化为 0（`apply_adam_d.h` L108-116）。
负向证据充分（防御存在 + 编译期常量），H0（安全）成立。

### 1.2 GM 偏移 / 元素计数整数溢出 — ✅通过（对应 TOPK-3 GM 偏移溢出范式）
`apply_adam_d.h`：`offset = blockFactor*blockIdx`(L138)、`gmOffset = progress*ubLength_`(L246/362) 全程 `int64_t`；`totalNum` 取自 `GetShapeSize()`(int64)。实测最大 shape n=4194304、coreNum≈40，乘积远小于 2^31，且全 int64 无中途 int32 截断。`Compute` 内 `int32_t n = static_cast<int32_t>(currentNum)`(L270) 仅作用于单 tile（≤ubFactor≈2304/2816），不溢出 int32。PASS。

### 1.3 Kernel 边界 / 早退 — ✅通过
`Init`：`blockLength_` 经 `(remainder>blockFactor)?blockFactor:remainder` + `if(<0)=0`(L128-132)；`ubLength_<=0?=1`(L134-136)。`Process`：`if(blockLength_<=0)return`(L375) 处理空 tensor / 越界核。`loopCount`/尾 `currentNum=blockLength_-ubLength_*i`(L378-380) 正确。空 tensor 路径（blockFactor=0, usedCoreNum=1）经 host(L131-135)→kernel 早退闭环，与 spec `boundary_conditions` 空 Tensor `returns_empty` 一致。

### 1.4 标量暂存 buffer 索引 — ✅通过
`scalarBufT` 申请 `SCALAR_NUM*BLOCK_BYTES=192B`(L168)，槽位 `i*ELEMS_PER_SLOT`（fp32: i*8，最大 40<48；fp16: i*16，最大 80<96）均在界内；`scalarBufF` 申请 `6*ELEMS_PER_SLOT*4`(L166)，`Cast` 写 96 floats 恰好匹配(L214)。未初始化槽位被 Cast 读但不被使用，无正确性影响。

### 1.5 残余数值约束（分母零 / 负 sqrt）— LOW（已记录外部契约，建议保留说明）
- `LoadScalars` L232：`lrT_ = lrv * sqrt(1.0f - b2p) / (1.0f - b1p)` — `b1p==1` 时除零、`b2p>1` 时 `sqrt` 负值。
- `Compute` L297/333：`denom = eps + sqrt(v_new)`，`Div`(L299/335) 在 `eps==0 && v_new==0` 时 0/0。
评估：`README.md` §约束（L185）、`DESIGN.md` §5.2、`spec.yaml extreme_inputs`（NaN 传播 / eps 极小）均明确「由调用方保证合法输入，算子不做零分母兜底」，与 golden/arch35/TBE 完全一致；spec 将 NaN 传播列为期望行为。属**设计决策**而非缺陷。**建议**：维持现状即可；若后续转正（去 deprecated），再评估可选 epsilon floor。置信度 LOW（不判违规）。

---

## 2. AscendC API 正确使用 — ✅通过

| 检视点 | 证据 | 结论 |
|--------|------|------|
| count-based level-2 签名 | `Muls/Mul/Add/Sub/Adds/Sqrt/Div(dst,src..,n)`、`Cast(dst,src,RoundMode,n)`（`apply_adam_d.h` L278-341），与 DESIGN §3.6 已取证 API 表一致 | ✅ |
| Cast RoundMode | 升精度 `CAST_NONE`(L308-311)、降精度 `CAST_RINT`(L339-341)，符合 fp16/bf16 精度策略 | ✅ |
| DataCopyPad 非对齐尾块 | 入 4 参 `{1, currentNum*sizeof(T),0,0,0}`+`DataCopyPadExtParams<T>{false,..}`(L243-250)；出 3 参(L361-365)，按字节 blockLen 自动处理非 32B 尾块 | ✅ |
| TQue/TBuf 生命周期 | `InitBuffer`(Init) → `AllocTensor`(CopyIn) → `EnQue`(CopyIn) → `DeQue`(Compute) → `FreeTensor`(Compute) → 出队列 `AllocTensor`→`EnQue`(Compute)→`DeQue`→`FreeTensor`(CopyOut)，4 入 3 出全配对，无泄漏 | ✅ |
| 标量同步 | fp32：`MTE2_S`(L199-201)；fp16/bf16：`MTE2_V`(L210-212)+`V_S`(L215-217)，`FetchEventID`+`SetFlag/WaitFlag` 顺序正确 | ✅ |
| 热路径同步 | Compute 内连续向量算子同 PIPE_V 顺序执行（硬件 in-order），跨段 MTE2↔V↔MTE3 由 TQue 管理；`op_kernel/CMakeLists.txt` AUTO_SYNC 缺省 true，无需手写 PipeBarrier | ✅ |
| API 黑名单 | 规避热路径 `GlobalTensor::GetValue()`；标量仅 Init 一次性 `DataCopyPad`→UB→`LocalTensor::GetValue`（DESIGN §3.4.3） | ✅ |
| 设备标量 sqrt | `sqrt(float)` 设备侧调用，已在主仓 `optim/apply_adam_w_v2/op_kernel/apply_adam_w_v2_fp.h:119`（`1.0f/sqrt(biasCorrection2)`）验证可用；本算子 var max_rel=0（precision-report 用例 5/6） | ✅（偏差已记录于 INTEGRATION_REPORT §6 #1） |

---

## 3. Tiling 设计 — ✅通过

- **多核切分 + 限核**（`ComputeMultiCoreSplit` L121-158）：`alignElem=32B/sizeof(T)`(L128)；`wantCore=clamp(CeilDiv(totalNum,MIN_ELEM_PER_CORE=2048),1,coreNum)`；`blockFactor=CeilAlign(CeilDiv(totalNum,wantCore),alignElem)`；`usedCoreNum=CeilDiv(totalNum,blockFactor)`。据对齐后 blockFactor 回算 usedCoreNum，保证全覆盖、无空尾核（数学验证：`blockFactor*(usedCoreNum-1)<totalNum` ⇒ 每个启动核 blockLength>0）。
- **分支覆盖**：空 tensor `totalNum<=0`→blockFactor=0/usedCoreNum=1(L131-135)；`totalNum<alignElem`→单核(L137-139)；else 多核限核。rank-0 经 `EnsureNotScalar`(L61-67) 视作 [1]。与 spec `boundary_conditions` 5 case 对齐。
- **blockFactor 32B 对齐**：`CeilAlign(perCoreRaw, alignElem)`(L153)；`totalNum<alignElem` 分支 blockFactor=totalNum 不对齐属单核退化，由 DataCopyPad 字节级处理，可接受。
- **UB 切分**（`ComputeUbSplit` L161-177）：`availableUb=ubSize-48KB`，`ubFactor=FloorAlign(availableUb/bytePerElem,256)` 下限 alignElem；`bytePerElem`=64(fp32)/52(fp16/bf16) 与 DESIGN §3.7 预算表一致（峰值 ≤192KB）。
- **workspace**：`GetWorkspaceSizes(1)[0]=0`(L101-107)，对应 spec/REQUIREMENTS §8.2。
- **SetBlockDim(usedCoreNum)**(L227) 动态取核（`GetCoreNumAiv`，禁止写死）。

---

## 4. 精度 — ✅通过

- **FP32 内部计算**：fp32 直算；fp16/bf16 先 `Cast`(NONE) 升 fp32 计算、末尾 `Cast`(RINT) 降回（`Compute` L302-341）。标量 fp16/bf16 经向量 Cast 升 fp32（`LoadScalars` L213-223），与 golden「按 dtype 量化后升 FP32」一致。
- **nesterov 分母用 v_new**（修复 DESIGN §5.3 旧 golden 的 `v_hat` NameError）：两分支均 `Sqrt(tmpB, vOutLocal/castV, n)`（L296/332）后 `Div`，分子 nesterov=`m_new*beta1+(1-beta1)*grad`(L287-291/323-327)。公式逐项匹配 spec `math_semantics.formula` 与 README/DESIGN §1.3。
- **验收**：`precision-report.md` 588/588 真机用例（fp16/fp32/bf16 × nesterov{0,1} × 6 TilingKey 全覆盖）达 spec 组合容差（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3）；近零 fp32 由 atol 项兜底合规。

---

## 5. 性能 — ✅通过

- **双缓冲** BUFFER_NUM=2(`apply_adam_d.h` L46)，CopyIn(MTE2)/Compute(V)/CopyOut(MTE3) 三级流水。
- **限核策略合理性**：MIN_ELEM_PER_CORE=2048 仅作用于 < coreNum×2048 的小 shape，将小 shape device ratio 从 ~1.97-1.99 降到 ~0.99-1.05（追平 builtin，Block Dim 40→2）；大/中 shape 仍满核（perf §0/§8）。理由充分、有真机数据支撑、不改 kernel 语义与精度。
- **软目标**：0.6× 为 REQUIREMENTS §7 软目标，未达标不阻断；perf-report 已 12 组逐例上报 ratio（最接近 0.631-0.652），结构性原因（小 shape overhead-bound、fp16 builtin 专用快路、大 shape HBM 带宽上限）已如实说明。非缺陷。

---

## 6. 跨组件一致性 — ✅通过

- **OpType `ApplyAdamD` 逐字节一致**：def `class ApplyAdamD`+`OP_ADD(ApplyAdamD)`(def L42/126) / tiling `IMPL_OP_OPTILING(ApplyAdamD)`(tiling L241) / infershape `IMPL_OP_INFERSHAPE(ApplyAdamD)`+`IMPL_OP(ApplyAdamD)`(infershape L71-72) / proto `REG_OP(ApplyAdamD)`(proto L65) / TilingData `ApplyAdamDTilingData`（host `GetTilingData<...>` tiling L111 ↔ kernel `REGISTER_TILING_DEFAULT`/`GET_TILING_DATA_WITH_STRUCT` .cpp L40-41）/ geir `op::ApplyAdamD`（example L158）。
  - 注：采用「裸 struct + `REGISTER_TILING_DEFAULT`」而非 `REGISTER_TILING_DATA_CLASS`，与相邻 experimental 算子 apply_adamax/apply_adadelta 模式一致（已核对），非缺陷。
- **kernel 入口 snake_case**：`__global__ __aicore__ void apply_adam_d(...)`(.cpp L33)，`ExtendCfgInfo("opFile.value","apply_adam_d")`(def L121) = 文件名 = 入口名。
- **6 TilingKey 三处一致**：
  - tiling_key.h DECL：`D_T{FLOAT16,BF16,FLOAT}` × `USE_NESTEROV{0,1}`(L28-31)；SEL 列出 3 dtype × {0,1}(L33-46)。
  - kernel：`template<typename D_T,int USE_NESTEROV>`(.cpp L32)；`if constexpr(USE_NESTEROV==1)`(.h L287/323)。
  - host：`SelectTilingKey` 取 dtype→dtypeKey + `GetAttrPointer<bool>(ATTR_USE_NESTEROV=1)` → `ASCENDC_TPL_SEL_PARAM(context,dtypeKey,useNesterov)`(tiling L180-197)。
  - 实测：INTEGRATION_REPORT §2 确认 6 二进制（keys 0/1/27/256/257/283），无遗漏无重叠。

---

## 7. DESIGN / spec 一致性 — ⚠️有建议

### 7.1 spec-owned 字段承接 — ✅通过
DESIGN §8 一致性映射表逐项承接 spec.yaml（category/平台/inputs/attrs/outputs/dtype_policy/broadcast/formula/tolerance/boundary/extreme/determinism），实现与 spec 数学契约一致（见 §3/§4）。

### 7.2 【MED】spec 错误码 `shape_mismatch` 与跨输入 dtype 一致性校验未实现
**假设检验**：
- 规范违反（+40%）：`spec.yaml error_codes` 含 `shape_mismatch`（注释「var/m/v/grad 非同形 或 标量 GetShapeSize()!=1 → tiling 校验失败」）与 `dtype_not_supported`（注释「10 输入/3 输出 dtype 与 var 不一致(CheckDtype)」）；`DESIGN.md` §8 error_codes 行称「§3.3 tiling dtype 校验失败→GRAPH_FAILED、shape 校验」。
- 实现实证（+30% 防御缺失）：`apply_adam_d_tiling.cpp::GetShapeAttrsInfo`(L82-99) **仅**读取 `var`(IDX_VAR=0) 的 dtype 与 `GetShapeSize()`，**仅**校验 `var` dtype ∈{fp32,fp16,bf16}(L88-92)；**未**遍历 m/v/grad 校验同形、**未**校验标量 `GetShapeSize()==1`、**未**校验 10 输入/3 输出 dtype 与 var 一致。`infershape` 仅拷贝 var/m/v 输入 shape 至输出(L52-61)，不做 var↔grad 同形校验。
- 数据流风险（+15%）：kernel `Init` 用 `tilingData->totalNum`（源自 var）为 m/v/grad/输出 GM 设置 `SetGlobalBuffer(..., blockLength_)`(L140-146)；若契约被违反（grad 元素数 < var），`CopyIn` 的 `DataCopyPad(gradLocal, gradGm[...], ...)` 将 OOB 读 grad GM。
- 负向证据（-15% 上游校验）：proto `@attention "The input tensors must have the same shape"`(proto L29) 为文档性约束；GE 图模式由框架/调用方（优化器）保证同形同 dtype；`README.md` §约束(L181-184) **诚实声明**「由调用方保证」；该算子已 DEPRECATED；相邻 experimental 算子同样仅以外部契约约束。588/588 用例全通过。

**自信值**：+40+30+15-15 = **70% → MED（需关注）**。

**结论**：这是**文档（spec/DESIGN §8）声称的校验在实现中缺失**的不一致；契约被违反时存在 kernel OOB 读的潜在安全风险，但在 GE 图模式 + 外部契约 + DEPRECATED + 全量测试通过的语境下不构成 HIGH 阻塞。

**修改建议（供主 Agent 决策，二选一）**：
- (推荐·低成本) 对齐文档：将 `spec.yaml error_codes` 中 `shape_mismatch` 的「→ tiling 校验失败」注释、`DESIGN.md` §8「shape 校验」措辞改为与 `README.md` 一致的「由调用方/框架保证，算子不做同形校验」，消除文档过度承诺。
- (更稳健) 在 `GetShapeAttrsInfo` 增补轻量校验：遍历 m(1)/v(2)/grad(9) 的 `GetInputShape()->GetStorageShape().GetShapeSize()` 与 var 比对、6 个标量 `GetShapeSize()==1`、10 输入 dtype 与 var 一致，不匹配 `OP_LOGE + GRAPH_FAILED`（对应 spec error_code，杜绝 OOB）。

### 7.3 【LOW】DESIGN.md 对实现的若干陈旧描述（已被 INTEGRATION_REPORT §6 调和）
- DESIGN §3.4.3/§5.2：lr_t 的 `sqrt(1-beta2_power)` 建议用「1 元素向量 Sqrt + GetValue」；实现直接用设备标量 `sqrt()`（已在 INTEGRATION_REPORT §6 #1 记录并以主仓先例 + var max_rel=0 佐证）。
- DESIGN §3.4.3：标量读后用 `ToFloat()`；实现改用向量 `Cast`（INTEGRATION_REPORT §6 #2，因 `ToFloat` static_assert 仅支持 bfloat16_t）。
- DESIGN §3.4.2/§3.4.3 类草图标 `scalarBuf`(单个 32B)；实现为 `scalarBufT`(6×32B)+`scalarBufF`（更完备）。
**建议**：在 DESIGN.md 对应小节加一行「实际实现见 INTEGRATION_REPORT §6 偏差表」指针，或刷新草图；不影响功能。

### 7.4 【LOW】aclnnApplyAdamD.md §调用说明陈旧
`docs/aclnnApplyAdamD.md` L208/210 仍写「ascend910b 专属 GE IR 调用示例待开发阶段补充」并链接 arch35 旧示例，但 `examples/test_geir_apply_adam_d.cpp` 已存在且 README §调用说明已正确引用。**建议**：更新 aclnn 文档链接指向本算子 `examples/`。

---

## 8. experimental CMakeLists（aclnn_exclude）— ✅通过

- 顶层 `CMakeLists.txt`：`ACLNNTYPE aclnn_exclude`（图模式无 aclnn）+ `DISABLE_IN_OPP TRUE`（不并入已部署 OPP）+ `COMPUTE_UNIT(ascend910b):TILING_DIR(op_host)` 1:1，与相邻 apply_adamax 模式逐项一致（已核对 L14）。
- `op_kernel/CMakeLists.txt`：`add_kernel_sources(COMPUTE_UNITS ascend910b)`，AUTO_SYNC 缺省 true（标准 AscendC 向量路径，Compute 无手写 PipeBarrier，自洽）。注：apply_adam_d **新增**了 op_kernel/CMakeLists.txt（adamax/adadelta 无），属深思熟虑且经构建验证的选择（INTEGRATION_REPORT §3 构建 SUCCESS + 6 二进制），非缺陷。
- `op_graph/CMakeLists.txt`：`add_graph_plugin_sources()`，承接现有 proto 注册模式。

---

## 9. ascendc_config 未改的合理性 — ✅通过

`scripts/kernel/binary_config/ascendc_config.json` L139 `ApplyAdamD` 条目仍为 `compute_units:["ascend950"]` + atvoss 编译选项，**未为本任务改动**，判定**正确**：
- experimental 构建路径绕过 ascendc_config.json（INTEGRATION_REPORT §5 引 `cmake/gen_ops_info.cmake:173` ENABLE_EXPERIMENTAL=ON 跳过 `gen_compile_option.sh`；op_type 由 `cmake/func.cmake:597` grep `OP_ADD(...)` 取得，不依赖 config 条目）。
- 实测未改 config 即出 6 个 ascend910b 二进制。
- 若强改：主仓（ENABLE_EXPERIMENTAL=OFF）optim/apply_adam_d 仅有 arch35 kernel，全局 config 增 ascend910b 会让主仓 `--soc=ascend910b` 找不到 910b kernel → 破坏主仓构建；且 atvoss 选项为 arch35 专用，标准 910b 路径不得带。
- OpType 共用经 ENABLE_EXPERIMENTAL on/off 互斥构建，无重复注册冲突。

---

## 10. 代码规范（clang-format / license header）— ✅通过

- **License header**：全部 `op_host/*.cpp`、`op_kernel/*.{cpp,h}`、`op_graph/*.h`、`CMakeLists.txt`、`examples/*` 含 CANN Open Software License v2.0 头 + 「Portions of this code were AI-generated」声明。
- **代码风格**：4 空格缩进、行宽 ≤120 列、左指针对齐（`(__gm__ T*)`）、命名规范（PascalCase 类型 / camelCase 成员带 `_` 后缀 / UPPER_SNAKE 常量），注释中英双语清晰，符合仓 `.clang-format`（Google base）观感。未发现显著风格违规。

---

## 11. 检视覆盖与未尽事项

- **已覆盖**：10 个检视维度全部条款级检视，含 file:line 证据；6 TilingKey 三处一致性、跨组件 OpType 一致性、spec 全字段映射、experimental 构建/注册、examples 正确性。
- **未上板复核**：本次为静态代码检视，未重跑 build/UT/ST；功能/精度/性能正确性以 INTEGRATION_REPORT（构建 + 6 二进制 + 真机 smoke）、precision-report（588/588）、performance-report（12 组真机）为据，三者自洽。
- **作用域合规**：仅在当前 worktree 内检视，未读取兄弟 worktree / 其它分支；未改任何代码；未 commit。

---

## 附：问题清单（供主 Agent 决策 / CP5）

| ID | 维度 | 等级 | 位置 | 问题 | 建议 |
|----|------|------|------|------|------|
| M1 | DESIGN/spec 一致性 + 安全 | MED | `op_host/apply_adam_d_tiling.cpp:82-99`；`spec.yaml error_codes`；`DESIGN.md §8` | spec/DESIGN 声称 tiling 做同形(`shape_mismatch`)与跨输入 dtype 一致性校验，实现仅校验 var dtype；契约被违反时 kernel 可能 OOB 读 m/v/grad | 推荐对齐文档（改为「由调用方/框架保证」，与 README 一致）；或在 GetShapeAttrsInfo 增补轻量同形/同 dtype 校验 |
| L1 | DESIGN 一致性 | LOW | `DESIGN.md §3.4.3/§5.2` | lr_t sqrt 实现（标量 sqrt vs 向量 Sqrt）描述陈旧，已由 INTEGRATION_REPORT §6 #1 调和 | DESIGN 加指针或刷新 |
| L2 | DESIGN 一致性 | LOW | `DESIGN.md §3.4.2/§3.4.3` | 标量 buffer 草图（单 scalarBuf）与实现（scalarBufT+scalarBufF）不符 | 刷新草图 |
| L3 | 文档一致性 | LOW | `docs/aclnnApplyAdamD.md:208/210` | 称 ascend910b 示例「待补充」、链接 arch35 旧示例，实际 examples/ 已就绪 | 更新链接指向本算子 examples/ |
| L4 | 安全/精度 | LOW | `apply_adam_d.h:232/297-299/333-335` | 分母 (1-beta1_power)/(eps+sqrt(v_new)) 与 sqrt(1-beta2_power) 无零/负兜底 | 维持现状（已记录外部契约，与 golden/arch35/TBE 一致）；转正时再评估 epsilon floor |
| L5 | 性能 | LOW（说明） | `performance-report.md` | 0.6× 软目标未在任一单组严格达成 | 无需处理（软目标，已逐例上报 + 结构性原因说明） |

---

## M1 修复说明（CP5 决策：补轻量校验，已落地 ✅）

> CP5 决策选「更稳健」分支：在 op_host 补轻量输入契约校验，使实现与 spec.error_codes / DESIGN §8 声称一致，并消除契约被违反时 kernel OOB 读 m/v/grad GM 的潜在风险。**未改 op_kernel（kernel .o 不变）；对合法输入零行为变化。**

### 1. 校验落地（M1）
- **位置**：`op_host/apply_adam_d_tiling.cpp` 新增 `CheckInputContract(context)`，在 `ApplyAdamDTilingFunc` 中于 `GetShapeAttrsInfo` 之后、任何 GM 偏移/TilingData 计算之前调用（DESIGN §8 措辞为「tiling 校验」，故置于 tiling 前置）。
- **校验三项（违反即 `OP_LOGE + GRAPH_FAILED`，对齐 spec.error_codes）**：
  1. **张量同形**：m(1)/v(2)/grad(9) 的 storage shape 与 var 完全相同（同 rank 同各维，`ShapeEqual`）→ `shape_mismatch`。
  2. **标量 size==1**：beta1_power(3)/beta2_power(4)/lr(5)/beta1(6)/beta2(7)/epsilon(8) 的 `GetShapeSize()==1`（兼容 rank-0 `[]` 与 `[1]`）→ `shape_mismatch`。
  3. **同 dtype**：10 个输入 dtype 与 var 一致（var dtype 已在 `GetShapeAttrsInfo` 校验 ∈ {fp32,fp16,bf16}）→ `dtype_not_supported`。
- **零行为变化保证**：纯只读比对（`GetInputShape`/`GetInputDesc` 比较），合法输入返回 `GRAPH_SUCCESS` 且不触碰 `tiling->*`；T001/T010/T012 等合法用例 TilingKey/blockDim/blockFactor/ubFactor 逐字节不变（UT 30/30 验证）。契约被违反时 tiling 失败 → 不下发 kernel → 杜绝 OOB。

### 2. UT 负向覆盖（新增 8 例，UT 22→30 全通过）
`tests/ut/op_host/test_apply_adam_d_tiling.cpp`：
- T015/T016/T017：m / v（同 size 不同 rank）/ grad 与 var 非同形 → 拒绝（`shape_mismatch`）。
- T018/T019：beta1_power [2] / epsilon [3] 标量 size≠1 → 拒绝（`shape_mismatch`）。
- T020/T021：grad（fp16 vs var fp32）/ lr（fp32 vs var fp16）跨输入 dtype 不一致 → 拒绝（`dtype_not_supported`）。
- T022：同辅助器构造的合法基线（同形 + 标量[1] + 同 dtype）→ 通过（确认负向辅助器对合法输入零误伤，等价 T001）。

### 3. 文档对齐（M1 + LOW）
- **M1 文档**：spec.yaml error_codes 注释（shape_mismatch / dtype_not_supported 由 tiling 校验）现已为真，无需改；DESIGN §3.3 新增「步 2.5 CheckInputContract」、§8 映射表三行（shape_constraints / dtype_policy / error_codes）改指步 2.5，与实现对齐。
- **L1/L2**：DESIGN §3.4.2 类草图 + §3.4.3 LoadScalars + §5.2 加「实际实现见 INTEGRATION_REPORT §6 偏差表」指针（lr_t 标量 sqrt / 标量 Cast vs ToFloat / scalarBufT+scalarBufF）。
- **L3**：`docs/aclnnApplyAdamD.md` 调用说明链接改指本算子 `../examples/test_geir_apply_adam_d.cpp`，并将「待开发阶段补充」更新为「已就绪」。

### 4. 全量回归（真实执行，案集计数不变）
| 验证项 | 结果 | 详情 |
|-------|------|------|
| op_host UT | ✅通过 | 30/30（22→30，+8 契约负向/基线；test-report.json status=passed） |
| C++ ST Mock | ✅通过 | 515/515（route=st_cpp；合法 509 + 6 L2 负向被检出） |
| C++ ST 真机 | ✅通过 | 515/515（NPU Atlas 910B3；st_real=509 + st_cpp_neg=6） |
| 白盒真机 | ✅通过 | st_result.json 73/73 + pytest_result.json 73/73（NPU 910B3，kernel 直调） |
| cp2 自检 | ✅PASSED | blackbox 515/515 |
| cp3 自检 | ✅PASSED | blackbox 515/515 + whitebox 73/73（collected/enabled/st/pytest 全 73） |

> 说明：本次仅改 op_host/tiling 的输入契约校验，op_kernel 与 kernel-direct（st/real、whitebox）路径绕过 host tiling，故功能/精度结果与修复前一致；合法用例与 L2 负向用例计数（黑 515 / 白 73）均不变，UT 因新增负向用例增长至 30。
