# ApplyFtrl 代码检视报告（阶段四上库 / 4.2 代码检视）

**状态**: PASS（通过，含 2 项需关注 MED + 若干疑似 LOW；均非上库阻断项，建议 CP5 确认后修订）

| 项 | 内容 |
|----|------|
| 算子 | apply_ftrl（OpType `ApplyFtrl`） |
| 目标芯片 / 架构 | ascend910b / DAV_2201（arch22） |
| 范式 | Elementwise，registry-invoke 自带 kernel/tiling（无 aclnn 部署） |
| 代码侧别 | 混合（Kernel + Host/Tiling） |
| 检视模式 | 全量 + 设计一致性（条款级精确检视） |
| 检视维度 | 安全编码 / AscendC API / 性能 / 精度 / Tiling / 跨组件不变量 / 边界特殊值 / spec·DESIGN 一致性 |
| 检视文件 | op_kernel/{apply_ftrl.cpp,.h, _tiling_data.h, _tiling_key.h}; op_host/{_def,_infershape,_tiling}.cpp; CMakeLists.txt; examples/* |
| 规范来源 | cpp-secure / ascendc-api / ascendc-perf / ascendc-topk / cpp-general / cpp-style（6 份）+ spec.yaml / DESIGN.md / REQUIREMENTS.md |
| API 文档核验 | 已 docs-search 核验 GetValue / Select / CompareScalar / Cast（asc-devkit 官方 8.5.0 文档） |
| 检视人 | AI Reviewer（条款级，假设检验驱动）|

---

## 1. 结论摘要

- **发现问题（HIGH，≥80%，需立即修复）**：**0 项**。
- **需关注（MED，70–80%，建议人工确认）**：**2 项**（均为 DESIGN ↔ 代码值/流程一致性，非代码缺陷）。
- **疑似 / 观察（LOW，<70%，供参考）**：**6 项**（best-practice / 文档 / 风格层面）。

整体评价：实现质量高，算法链与 spec.yaml 公式逐结点一致，两级尾块对齐（507035 根因）、256B 计算对齐（MED-2）、8KB Select 框架 tmp（MED-1）、bf16 标量借道、三输出原地写回 ABI、自适应分核下限均**正确落地**且与官方 API 约束吻合。无安全红线违规、无 API 黑名单使用、无 UB 越界 / 内存泄漏 / 死锁风险。

| 维度 | 条款数（适用） | PASS | 需关注(MED) | 疑似(LOW) |
|------|------|------|------|------|
| cpp-secure（All+Tiling） | 31 | 30 | 0 | 1 |
| ascendc-api（Kernel） | 10 | 9 | 0 | 1 |
| ascendc-perf（PERF/PREC/TIL） | 13 | 13 | 0 | 0 |
| ascendc-topk（All/Host/Kernel） | 14 | 13 | 0 | 1 |
| cpp-general + cpp-style | 40+18 | 56 | 0 | 2 |
| 跨组件不变量 | 6 | 5 | 1 | 0 |
| 设计 / spec 一致性 + 边界 | 18 | 16 | 1 | 1 |

---

## 2. 需关注（MED）

### MED-A：workspace 取值 DESIGN 标注 16MB，代码实现为 0（值不一致）

**自信值过程**：规范/设计违反（DESIGN↔代码不一致）+40%；数据流证据明确 +30%；负向（功能上 0 很可能正确，框架自动追加系统 workspace）−10% → **约 75%（MED）**。

**证据**：

`op_host/apply_ftrl_tiling.cpp:50,158-164`
```cpp
constexpr uint32_t WS_SYS_SIZE = 0U;          // ← 命名暗示“系统 workspace”，值却为 0
...
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;        // ← 实际请求 user workspace = 0
    return ge::GRAPH_SUCCESS;
}
```

设计文档相反：
- DESIGN §3.3 步骤3：「workspace：SYS_WORKSPACE（承接 mainline；GetWorkspaceSizes(1)[0] = WS_SYS_SIZE）」
- DESIGN §3.8：「Workspace：SYS_WORKSPACE（系统 16MB，**SYS_WORKSPACE=16777216**，承接 mainline）」
- REQUIREMENTS §8.2：「workspace: 系统 workspace 16 MB（**SYS_WORKSPACE = 16777216**，承接 mainline tiling）」

**分析**：本算子全程 UB 内计算、kernel 入口 `GM_ADDR workspace` 形参从未被 `Init/Process` 使用（已确认），故**无 user workspace 需求，`currentWorkspace[0]=0` 在功能上很可能正确**（系统 workspace 由 runtime 自动追加，与 user workspace 请求是两个概念）。但：
1. 常量名 `WS_SYS_SIZE`（system size）与取值 0 自相矛盾，易误导；
2. DESIGN/REQUIREMENTS 明确写 16777216，与代码 0 直接冲突，违背"承接 mainline"的表述。

**修改建议（优先级：中）**：二选一并对齐三处文档与代码——
- 若确认 UB-only 算子无需 user workspace（最可能）：将常量改名为 `WS_USER_SIZE`（或直接 `0`）并加注释「本算子无 user workspace，系统 workspace 由 runtime 追加」，同步修订 DESIGN §3.3/§3.8、REQUIREMENTS §8.2 表述为「user workspace = 0」；
- 若 registry-invoke 在 ascend910b 上确需显式预留系统 workspace baseline：按 mainline 设为 16777216。
- 验证手段：`build.sh --pkg --experimental --soc=ascend910b --ops=apply_ftrl` 后跑 `examples` GE 图样例 / ST，确认无 workspace 相关 runtime 报错。

---

### MED-B：ascendc_config.json 的 `ApplyFtrl` 仅含 ascend950，DESIGN §6 所述「三处同步含 ascend910b」与现状/同族模板不符

**自信值过程**：DESIGN §6 与现状不一致 +40%；负向证据强——同族 experimental 模板 `apply_proximal_adagrad` 根本不在该文件中、且向共享文件加 ascend910b 反而可能误触发 mainline 构建 −（多条）→ **约 70%（MED，倾向"DESIGN 文字需修正"而非"代码缺失"）**。

**证据**：

`scripts/kernel/binary_config/ascendc_config.json:18`
```json
{"name":"ApplyFtrl", "compute_units": ["ascend950"], "auto_sync" : false, "compile_options": {"ascend950":["--cce-simd-vf-fusion=true"]}},
```
该条目仅 `ascend950`（mainline arch35 实现），**无 ascend910b**。

DESIGN §6 / §8 称三处同步应含：`ascendc_config.json 的 {"name":"ApplyFtrl","compute_units":[...ascend910b...]}`。

**反向证据（重要）**：
1. 同族 experimental 模板 `experimental/optim/apply_proximal_adagrad`（本算子的布局/模板键真值源）**根本不在 ascendc_config.json 中**（grep 无命中），其 CMakeLists 用 `COMPUTE_UNIT ascend950 ... DISABLE_IN_OPP TRUE` 自成构建闭环；
2. 其他带预编译二进制的 experimental 算子使用**逐算子** `op_host/config/<soc>/<op>_binary.json`（如 `experimental/activation/silu_mul/op_host/config/ascend910b/silu_mul_binary.json`），而非全局 ascendc_config.json；本算子 `op_host/config/` 当前不存在（CLAUDE.md：binary.json「auto-gen if absent」）；
3. `ascendc_config.json[ApplyFtrl]=["ascend950"]` 是 **mainline** 条目；向该共享文件追加 ascend910b，在 `ENABLE_EXPERIMENTAL=OFF`（mainline）构建时反而可能尝试为只有 arch35 kernel 的 mainline 生成 ascend910b 二进制 → **可能破坏 mainline 构建**。

**结论**：本算子的关键构建注册（CMakeLists `COMPUTE_UNIT ascend910b` ↔ def.cpp `AddConfig("ascend910b")` ↔ `opFile.value="apply_ftrl"`）**两两自洽且正确**；experimental 二进制大概率经 `--experimental --opkernel --soc=ascend910b`（auto-gen binary.json）产出，**不依赖 ascendc_config.json**。故这是 **DESIGN §6/§8 的措辞不准确**（把 mainline 黄金路径要求误套到 experimental registry-invoke 路径），而非代码缺失；现状保留 ascendc_config.json 不动**可能是更安全的做法**。

**修改建议（优先级：中）**：
- 作者确认 experimental ascend910b kernel 二进制的实际产出路径（`build.sh --experimental --opkernel --soc=ascend910b --ops=apply_ftrl`，确认生成 `op_host/config/ascend910b/apply_ftrl_binary.json` 或等价产物）；
- 据此**修订 DESIGN §6/§8**：去掉/澄清「ascendc_config.json 加 ascend910b」一条，改为 experimental 实际的二进制注册机制；
- **不建议**向共享 `ascendc_config.json` 追加 ascend910b（防 mainline 构建副作用），除非验证证明确有必要。

---

## 3. 疑似 / 观察（LOW，<70%，不计入阻断）

| 编号 | 条款 | 位置 | 描述 | 处置建议 |
|------|------|------|------|---------|
| LOW-1 | API-1（禁用 GlobalTensor::GetValue） | `apply_ftrl.h:190` `static_cast<float>(gm.GetValue(0))`；`:204` `f32Ub.GetValue(0)` | 静态规则 grep "GetValue" 会命中。分析：仅 Init 期一次性读 4 个标量（非逐元素循环），官方文档（GetValue-1.md）确认 A2/A3 **支持** GlobalTensor::GetValue，cache 一致性 caveat 仅针对「GM 可能被外部改写」——本算子标量为只读输入，不满足该条件；fp32 直调样例已在真实 NPU PASS。**不构成 API-1 违规**（超出该条款"逐元素性能反模式"边界）。 | 保留；如需消除 lint 噪声，可在代码注释引用官方 GetValue 约束。 |
| LOW-2 | cpp-general 1.3 / TilingKey | `apply_ftrl_tiling_key.h`；`apply_ftrl.h:100` | 模板参数 `PAD_TAIL` 在 kernel 内**无任何 `if constexpr` 引用**（kernel 全程 DataCopyPad），12 个 TilingKey 中 PAD_TAIL=0/1 生成**代码完全相同的二进制对**。DESIGN 明确标注为"预留对齐快路 + 判别位"，与 apply_proximal_adagrad 模式一致。 | 可接受的工程预留（条款豁免）。后续迭代可考虑：要么让 PAD_TAIL=0 真正走对齐快路（省 Duplicate 分支判断），要么收敛键空间减少二进制数量。 |
| LOW-3 | spec shape_constraints `rank<=8` | `apply_ftrl_infershape.cpp` / `_tiling.cpp` | infershape/tiling 未显式校验 `rank(var)<=8`。Elementwise 经 `GetShapeSize()` 扁平化，任意 rank 均可正确计算，GE 框架通常已约束 rank 上限。 | 低风险，可不处理；如追求 spec 完备可在 tiling 加 `OP_CHECK_IF(DimNum>8,...)`。 |
| LOW-4 | cpp-style 1.5（常量命名） | kernel `kCmpAlignElemFp32/kUbFp32Slots/kScalarBufBytes/kDmaBlockElem` vs tiling `TYPE_SIZE_FP32/TILE_ELEM_NUM_TARGET/...` | kernel 用 Google 风 `k` 前缀小驼峰常量，tiling 用 CANN 风 ALL_CAPS。cpp-style 1.5 倾向命名空间域 constexpr 用 ALL_CAPS；二者在同算子内不统一。cpp-style 默认未启用、严重级别中。 | 风格层面，可选统一为 ALL_CAPS 或保持现状（clang-format Google base 下 k 前缀常见）。 |
| LOW-5 | TOPK-6 / 精度（-0 符号） | `apply_ftrl.h:455-457` `Adds(out.ReinterpretCast<float>(), b*, 0.0f, n)` | fp32 路径用 `Adds(x,0.0f)` 等价拷贝；`-0.0f + 0.0f = +0.0f` 会翻转负零符号位。对 FTRL 数值语义与社区容差无实质影响。 | 观察项，无需处理（如严格保符号可改 `Muls(x,1.0f)` 或 DataCopy，但收益可忽略）。 |
| LOW-6 | 标量 shape 校验 | `_tiling.cpp` / `_infershape.cpp` | 未校验 lr/l1/l2/lr_power 为 0-D 或 1 元素；kernel `LoadScalar` 仅读 element0（`SetGlobalBuffer(ptr,1)`，广播语义）。DESIGN §8 将该校验归于派生 aclnn 第一段（161002）。 | 与设计一致，可不处理。 |

---

## 4. 逐维度条款结论 + 证据

### 4.1 安全编码（cpp-secure，All + Tiling）—— 全 PASS（1 项 LOW=API-1 见上）

| 条款 | 结论 | 证据 / 说明 |
|------|------|------|
| 1.1 静态类型安全 | PASS | 模板 `<T,PAD_TAIL,HAS_L1>`；half/bf16↔float 经 `Cast` 显式转换；fp32 `ReinterpretCast` 同宽位安全。 |
| 1.2 内存安全 | PASS | UB 全经 `InitBuffer` 静态分配；GM 经 `DataCopyPad` 访问；无越界（见 TIL-2 / API-4）。 |
| 1.3 未定义行为 | PASS | 无 UB 写法；float 除零产 Inf 属 IEEE 良定义（非 UB），且为文档化调用方前置条件。 |
| 2.1 有符号溢出 | PASS | totalElements/blockFactor/ubFactor 全 int64_t；`currentNum*sizeof(T)≤8192` 不溢出 uint32。 |
| 2.2 无符号回绕 | PASS | `(uint32_t)(currentNum*sizeof(T))` 转换前以 int64 计算且值域小；无回绕风险。 |
| 2.3 除零保护 | PASS | Tiling：coreNum（GetCoreNumAiv）有 `OP_CHECK_IF(coreNum==0)`（`:119`）、ubSize 有守卫（`:121`）、ubBlockSize 有守卫（`:205`）；`usedCoreNum=CeilDiv(total,blockFactor)` 的 blockFactor 已 floor 至 ≥512（`:216-218`，且在 `total==0` 短路之后）。Kernel：`loopCount=.../ubFactor_`，ubFactor_ 来自 TilingData（P2，Kernel 侧自动 PASS）且 blockLen_>0 时 ≥64。`1.0f/lrScalar_` 为 float 除法（非整数，IEEE 良定义）且 lr≠0 为文档化前置条件。 |
| 3.1 未初始化变量 | PASS | 成员变量声明即初始化（`=0`/`=0.0f`）；Init 全赋值。LoadScalar bf16 路径读 rawUb[1..7] 未初始化但**在已分配 32B buffer 内且结果丢弃**（仅用 [0]），非越界。 |
| 3.3 数组/索引越界 | PASS | GM 偏移来自 TilingData（P2 排除）；`varGm_[gmOffset]` gmOffset∈[0,blockLen_)；越界核经 `remaining<=0→blockLen_=0` 守卫（`:227-230`）。 |
| 3.4 sizeof 指针 | PASS | 无对指针 sizeof；`sizeof(T)/sizeof(float)` 均对类型。 |
| 3.5 指针判空 | PASS | Tiling/infershape 全部 `OP_CHECK_NULL_WITH_CONTEXT` / nullptr 判断（infershape `:61-64,:73`；tiling `:116,:130-136,:149,:161,:186`）。 |
| 4.1 外部输入校验 | PASS | dtype∈{bf16,fp16,fp32} 校验（`:151`）；四张量 shape 一致校验（MED-3，`:140-144`）；Kernel 入参来自 TilingData/调用者（架构约定排除）。 |
| 4.2 内存操作长度校验 | PASS | `DataCopyPad` blockLen=currentNum*sizeof(T)，nDma/nComp≤ubFactor≤buffer 容量；回写按精确 byte，不踩邻核。 |
| 9.1 逐位操作非 trivially copyable | PASS | `memset_s(tiling,...)` 作用于 POD `ApplyFtrlTilingData`（3×int64_t）。 |
| 10.3 敏感信息清零 | N/A | 无敏感信息。 |
| 10.4 结构体新增字段在末尾 | PASS | TilingData 字段顺序稳定（total/block/ubFactor），host↔kernel 同定义。 |
| 10.5 接口兼容性 | PASS | 复用 mainline OpType/端口结构（§8）。 |
| 3.2/3.6/5.1-5.4（Tiling 资源） | PASS | 无 new/malloc/句柄/文件/socket；无动态资源管理。 |
| 8.1 安全函数替代 | PASS | 使用 `memset_s`（非 memset）。 |
| 8.2 destMax 正确 | PASS | `memset_s(tiling, sizeof(TilingData), 0, sizeof(TilingData))` destMax=count=结构体大小。 |
| 8.3 安全函数返回值检查 | PASS | `OP_CHECK_IF(memset_s(...)!=EOK, ..., return GRAPH_FAILED)`（`:187-188`）。 |
| 10.1/10.2（std::string） | N/A | 无 std::string。 |
| 11.1 LOG 空指针 | PASS | OP_LOGE 的 %s... 无，context->GetNodeName 由框架保证。 |
| 11.2 LOG 占位符一致 | PASS | `"...got %d", (int)dataType`；`"ubBlockSize=%ld", int64_t`；`"...:%ld", usableUb(int64)` —— 类型/数量/顺序均匹配。 |
| 11.3 LOG 野指针 | PASS | 无手工堆内存传入 LOG。 |
| 11.4 LOG 英语 | PASS | 消息语法清晰（"shapes must be identical" / "only bf16/fp16/fp32 supported"）。 |

### 4.2 AscendC API（ascendc-api，Kernel）—— 全 PASS（API-1 见 LOW-1）

| 条款 | 结论 | 证据（已 docs-search 核验） |
|------|------|------|
| API-1 GetValue/SetValue | PASS（LOW-1） | 仅 Init 期标量一次性读取；官方支持；见 LOW-1。 |
| API-2 禁用 std:: 计算函数 | PASS | kernel 仅 `std::is_same`（类型萃取，非运行时计算）；无 std::abs/min/sqrt/exp/log/pow。 |
| API-3 DataCopy 对齐 | PASS | 全程 `DataCopyPad`（对齐容忍），无裸 `DataCopy`。 |
| API-4 Compare 256B 对齐 | PASS | `CompareScalar(mask,...,n)`/`Select(...,n)` 的 `n=nComp=CeilAlign(currentNum,64)`（256B/fp32）；CompareScalar.md「count 个元素所占空间 256 字节对齐」一致；scratch 按 ubFactor(64 倍数) 预留，nComp≤ubFactor 不越读。 |
| API-6 Alloc/Free 配对 | PASS | 每 tile：IN AllocTensor×4→FreeTensor×4（CopyIn/Compute）；OUT AllocTensor×3→FreeTensor×3（Compute/CopyOut）；alloc 与 free 间无提前 return。 |
| API-7 禁动态内存 | PASS | 无 new/malloc/std::vector（已 grep 确认）。 |
| API-8 repeatTimes≤255 | PASS | 未使用高维切分 repeat 接口；count 版 API，无 repeatTimes 溢出。 |
| API-9 Cast RoundMode | PASS | 升精度 half/bf16→float 用 `CAST_NONE`（Cast.md：无舍入问题）；降精度 float→half/bf16 用 `CAST_RINT`（Cast.md 确认 A2/A3 支持，舍入到最近偶数，非截断）。 |
| API-10 blockLen 单位 | PASS | `DataCopyExtParams.blockLen = currentNum*sizeof(T)`（字节，符合 DataCopyPad 约定）；srcStride/dstStride=0。 |
| API-12 核间同步对称 | N/A | 单 vector 核 Elementwise，无 CrossCoreSetFlag/WaitFlag、无 Cube/Vec 跨核同步。 |

### 4.3 性能 + 精度 + Tiling（ascendc-perf）—— 全 PASS

| 条款 | 结论 | 证据 |
|------|------|------|
| PERF-1 循环内逐元素 | PASS | Compute 全批量 API（count=n）；无逐元素 Get/SetValue。 |
| PERF-2 写死硬件参数 | PASS | coreNum=`GetCoreNumAiv()`、ubSize=`GetCoreMemSize(UB)`、ubBlockSize=`GetUbBlockSize`，均运行时获取，无硬编码 24/192KB。 |
| PERF-3 Double Buffer | PASS | IN/OUT 队列 depth=2（`TQue<...,2>`），MTE2/V/MTE3 三级流水重叠。 |
| PERF-4 PipeBarrier 粒度 | PASS | Compute 内连续 V 操作依赖硬件保序，无 Barrier（正确）；LoadScalar 的 `PipeBarrier<PIPE_ALL>` 用于 MTE2→V→Scalar 跨 pipe 标量读，属必要且非循环热路径（Init 一次）。 |
| PERF-5 单次搬运量 | PASS | ubFactor≤2048（fp32 8KB/tensor），4 张量并发；IO-bound 算子，DMA 量合理。 |
| PERF-6 GM 重复读 | PASS | 每 tile 各 GM 仅读一次；accum/linear 读后原地写回同址（语义需要，非重复读）。 |
| PERF-7 尾块处理 | PASS | `currentNum=(i==loopCount-1)?(blockLen_-gmOffset):ubFactor`；DataCopyPad blockLen 用 currentNum（非满块）；两级对齐 nDma/nComp 仅作 UB 内补齐，不落 GM。 |
| PREC-1 流水线同步 | PASS | IN：CopyIn `EnQue`×4 → Compute `DeQue`×4；OUT：Compute `EnQue`×3 → CopyOut `DeQue`×3。DataCopyPad 后均有 EnQue/DeQue 同步点。 |
| PREC-2 除零保护 | PASS | 见 cpp-secure 2.3。 |
| PREC-3 FP16 中间精度 | PASS | bf16/fp16 入口 `Cast`→fp32，全程 fp32 计算（accum_new/幂/sign/quadratic/div），末尾 `CAST_RINT` 回原 dtype（spec accumulator_dtype=float32）。此为 CompareScalar/Select 在 A2 仅支持 half/float 的必要前提。 |
| TIL-1 多核均衡 | PASS | 均分 blockFactor，末核取余；MIN_ELEM_PER_CORE=512 floor 为 PERF 优化（小 shape 降核摊薄头开销，不改数值），大 shape 不触发用满核。 |
| TIL-2 UB 容量 | PASS | 动态：`ubFactor=FloorAlign(min(2048,(ubSize-8192)/(24·4),blockFactor),64)`；先扣 8KB Select tmp（MED-1，Select.md 确认模式2需 8KB），再 24 slot/elem 保守预算（实测 81B/elem）。fp32 最紧 N=2048 → 162KB+8KB=170KB≤192KB（设计保守口径 184KB），余量充足。 |
| TIL-3 Buffer 规划 | PASS | IN×4/OUT×3 depth2 + fp32 源×4(仅 bf16/fp16) + scratch×6 + mask×1 + 标量×2(bf16)，与计算链匹配；host/kernel `UB_FP32_SLOTS==kUbFp32Slots==24` 经 `static_assert` 锁定同步。 |

### 4.4 TOPK 高频问题 —— 全 PASS（API-1 重叠见 LOW-1）

| 条款 | 结论 | 证据 |
|------|------|------|
| 3 野指针 | PASS | LoadScalar 局部 `GlobalTensor gm` 作用域内使用；LocalTensor 经 Que/Buf 管理，Free 后不再用。 |
| 6 nan/inf/±0 特殊值 | PASS | accum pad/缺口填 1.0 避 `Ln(0)=-Inf`；幂底数 a>0、lr≠0 为文档化前置条件；NaN/Inf 传播与 TF 一致（spec extreme_inputs）；缺口 lanes 不落 GM 且逐元素独立不污染真实 lane。 |
| 8 GM 偏移用 int64 | PASS | blockOffset_/gmOffset/blockLen_/ubFactor_ 全 int64_t；`blockFactor*(int64_t)GetBlockIdx()`、`i*ubFactor_` 首操作数已 int64，无 uint32 先溢出。 |
| 10 可整数计算不转浮点 | PASS | totalElements 等用 int64 整数计算；lr/l1/l2 本就是浮点参数，无不必要浮点化。 |
| 12 宏临时变量命名 | PASS | 源码无自定义计算宏；example 的 ADD_INPUT 宏用 `placeholder##idx##_xxx` 拼接，无外部冲突。 |
| 1 校验返回值（Host） | PASS | GetPlatformInfo/GetShapeInfo/GetWorkspaceSize 返回值均 OP_CHECK_IF；memset_s 返回值校验。 |
| 2 GetInputDesc 取 dtype / context 取 shape（Host） | PASS | `GetInputDesc(0)->GetDataType()`（`:148-150`）；`GetInputShape(i)->GetStorageShape()`（`:129-146`）。未用 GetInputTensor。 |
| 4 属性从 context（Host） | N/A | 本算子 tiling/infershape 不读属性（use_locking 仅 proto，无数学作用）。 |
| 5 属性类型一致（Host） | N/A | 同上，无 GetAttr。 |
| 7 InferShape/Tiling 外部输入校验（Host） | PASS | shape 判空 + 四张量一致 + dtype 校验（infershape `:61-70`，tiling `:130-154`）。 |
| 13 dlopen so 禁 thread_local（Host） | PASS | 无 thread_local。 |
| 9 atomic 清零（Kernel） | N/A | 无 atomic 累加（逐元素独立，相邻核 GM 不重叠）。 |
| 11 通信融合核间同步（Kernel） | N/A | 非通信融合算子。 |

### 4.5 通用编码 + 风格（cpp-general / cpp-style）—— 全 PASS（LOW-4 命名）

- **cpp-general**：1.1 外部数据校验 PASS；2.2 无循环依赖 PASS；2.4/2.5 Kernel `extern "C"` 豁免 PASS；2.6 头文件仅 `using AscendC::Xxx` 具名导入（非 using namespace）且在 `NsApplyFtrl` 内，Kernel 豁免 PASS；4.2 魔鬼数字 PASS（常量具名 + `8`/`256` 带注释）；4.3 常量单一职责 PASS；6.1 比较左变右不变 PASS；6.2 括号优先级 PASS（三元/取模均加括号）；8.1 无 switch（N/A）；10.6 const 形参 PASS（`const ApplyFtrlTilingData*`、`const gert::Shape*`）；12.1 断言不用于运行期 PASS（用 OP_CHECK_IF；`static_assert` 为编译期）；14.4 强类型 PASS；15.1/15.2 传参风格统一 PASS；15.5 单参构造 `explicit` —— `ApplyFtrl(){}` 为无参构造，N/A。Tiling 段（智能指针/lambda/虚函数/RAII/移动语义）均 N/A（无相关用法）。
- **cpp-style**：1.1 文件命名小写下划线 PASS；1.2 函数大驼峰 PASS（kernel 入口 `apply_ftrl` 为 snake_case 框架强制，非违规）；1.3 类型大驼峰 PASS；1.4 成员小驼峰+`_` PASS；1.5 常量命名 → LOW-4（k 前缀 vs ALL_CAPS 混用）；2.1 行宽≤120 PASS（已 awk 确认 0 行超限）；2.2 4 空格缩进 PASS；2.4/2.5 大括号 PASS；3.1 版权头 PASS（2026 Huawei + License）；3.3 无 TODO/FIXME PASS（已 grep 确认）；3.5 无注释掉的代码 PASS。

### 4.6 跨组件不变量 —— 5 PASS + 1 MED（=MED-B）

| 不变量 | 结论 | 证据 |
|------|------|------|
| OpType `ApplyFtrl` 字节一致 | PASS | def `OP_ADD(ApplyFtrl)`；tiling `IMPL_OP_OPTILING(ApplyFtrl)`；infershape `IMPL_OP_INFERSHAPE(ApplyFtrl)`；kernel `REGISTER_TILING_DEFAULT(ApplyFtrlTilingData)`；config `"name":"ApplyFtrl"`——全 PascalCase 一致。 |
| TilingData 结构名 host↔kernel | PASS | 双方均 `ApplyFtrlTilingData`（标准 C++ struct，禁用 BEGIN_TILING_DATA_DEF，符合 DESIGN §3.2）；host `GetTilingData<ApplyFtrlTilingData>()` ↔ kernel `GET_TILING_DATA_WITH_STRUCT(ApplyFtrlTilingData,...)`。 |
| kernel 入口 = snake_case(OpType) | PASS | `__global__ void apply_ftrl(...)` = snake_case(`ApplyFtrl`)；def `ExtendCfgInfo("opFile.value","apply_ftrl")` 链接 op_kernel/apply_ftrl.cpp（basename 一致）。 |
| TilingKey 模板键 ↔ kernel if constexpr | PASS | tiling_key.h 声明 `D_T_VAR(3)×PAD_TAIL(2)×HAS_L1(2)=12`；kernel 模板 `<D_T_VAR,PAD_TAIL,HAS_L1>` → `ApplyFtrl<D_T_VAR,(PAD_TAIL!=0),(HAS_L1!=0)>`；kernel `if constexpr(IS_FLOAT)`（由 T 推导）、`if constexpr(HAS_L1)` 分派一致；host `ASCENDC_TPL_SEL_PARAM(ctx,dTypeVar,padTail,hasL1)` 顺序与 DECL 一致；hasL1 恒 1（运行时 `l1Scalar_==0` 快路），HAS_L1=0 binary 仅供 UT 直驱——与 DESIGN §3.1/§3.3 一致。 |
| CMakeLists COMPUTE_UNIT ↔ def AddConfig | PASS | CMakeLists `SUPPORT_COMPUTE_UNIT "ascend910b"` + `TILING_DIR op_host`（FLAT）↔ def `AddConfig("ascend910b")`，1:1 匹配。 |
| 第三处同步：ascendc_config.json | **MED-B** | 见 §2 MED-B（DESIGN §6 措辞 vs experimental 实际机制）。 |

### 4.7 设计 / spec 一致性 + 边界特殊值 —— 16 PASS + 1 MED(MED-A) + 1 LOW(LOW-3)

**算法链逐结点核验（kernel Compute vs spec.formula vs DESIGN §1.3/§3.7）—— 完全一致**：
- S1 `accum_new=accum+grad²`（`Mul`+`Add`，`:392-393`）✓
- S2/S3 幂分解 `Exp(Muls(Ln(a),-lr_power))`（`:396-403`）= canndev `_pow=exp(index·ln)` ✓（不使用高阶 Power，UB 预算确定）
- S4/S5 `linear_t=linear+grad-((pow_new-pow_old)/lr)·var`（`:406-412`，`/lr→*invLr_` 预计算）✓
- S6 `quadratic=pow_new/lr+2·l2`（`Muls`+`Adds`，`:415-416`）✓
- S7-S9 `var=(|linear_t|>l1)?(sign(linear_t)·l1-linear_t)/quadratic:0`：sign 经 `CompareScalar(GE)+Select`（`:431-435`），gate 经 `Abs+CompareScalar(GT)+Select`（`:441-444`）；linear_t=0 时 posVal=l1 被 gate 置 0，与 sign(0)·l1=0 一致（代码注释佐证）✓
- buffer 复用无读后覆盖冲突（bTmpB 在 S4 消费 pow_old 后复用；bPowNew 在 Div 读 x_res 后才 Duplicate 清零）✓

| spec / DESIGN 项 | 结论 | 证据 |
|------|------|------|
| 公式 / math_semantics | PASS | 见上逐结点；fp32 直调样例 CPU golden 同公式（test_kernel_direct `:93-114`）。 |
| dtype（8 入=输出，bf16/fp16/fp32） | PASS | def 三 dtype；tiling dtype 校验；内部 fp32（accumulator_dtype=float32）。 |
| shape（四张量一致 + 标量广播） | PASS | infershape/tiling 双重 ShapeEqual 校验（MED-3）；标量按 1 元素读广播。 |
| outputs（var→var_out；accum/linear 原地 ref） | PASS | def 1 输出 var；kernel `accumGm_/linearGm_` 读后 DataCopyPad 原地回写（`:493-494`），var→varOutGm_（`:495`），与 arch35 `sch.Init(...,var_out,accum,linear)` 一致。 |
| invariant accum_out_nonneg | PASS | `accum_new=accum+grad²`，前置 accum≥0 ⇒ 非负。 |
| tolerance（fp32 1.22e-4 / fp16 9.77e-4 / bf16 7.81e-3） | PASS | 全程 fp32 内算 + CAST_RINT 回写；样例 Compare 用 2^-13 + 近零绝对容差。 |
| 两级尾块对齐（507035 根因） | PASS | DMA 级 nDma=CeilAlign(currentNum,32B/sizeof(T))，rightPad≤kDmaBlockElem-1（单 32B block 内，硬件可行，`:307`）；计算级 nComp=CeilAlign(currentNum,64)，缺口 `[nDma,nComp)` 经 `Duplicate`（accum=1.0/其余 0）填（fp32 `:365-371`，bf16/fp16 先 Duplicate 整段再 Cast 覆盖 `:379-388`）。 |
| 256B 计算对齐（MED-2） | PASS | 计算全程 n=nComp；CompareScalar/Select count 256B 对齐（docs 核验）。 |
| 8KB Select 框架 tmp（MED-1） | PASS | tiling 先扣 SELECT_TMP_BYTES=8192（`:223`）；Select.md 确认模式2需 8KB；kernel 显式 InitBuffer 之外留足空间供框架。 |
| bf16 标量借道 Cast | PASS | LoadScalar `DIRECT_SCALAR=false`（bf16）走 DataCopyPad+`Cast(CAST_NONE,8)`+GetValue（`:191-205`），规避 bisheng bf16 scalar static_cast。 |
| 自适应分核 MIN_ELEM_PER_CORE=512 | PASS | `if(blockFactor<CeilAlign(512,ubBlockSize)) blockFactor=...`（`:215-218`），仅抬高 blockFactor（降核数），纯分核决策不改数值；大 shape 不触发。 |
| 12 TilingKey | PASS | 见 §4.6；HAS_L1=0 binary 供 UT 直驱。 |
| HAS_L1 编译期快路 + l1==0 运行期快路 | PASS | `if constexpr(HAS_L1)` 内 `if(l1Scalar_==0.0f)` 运行时快路 `var=-linear_t/quadratic`（`:421-424`）；HAS_L1=0 编译期裁掉 sign+gate（`:447-449`），与化简推导一致。 |
| 空 Tensor 直通 | PASS | tiling totalElements==0 → blockFactor/ubFactor=0、SetBlockDim(1)、选最简 binary（`:192-201`）；kernel Init `totalElements==0||blockFactor==0→blockLen_=0`，Process `blockLen_<=0 return`（不计算不越界）。 |
| 边界：lr=0 / accum_new=0 / quadratic=0 | PASS | 产 Inf/NaN，与 TF/spec extreme_inputs 一致（调用方规避，算子内不校验，符合设计）。 |
| 边界：NaN grad 传播 | PASS | 逐元素 fp32 传播至 accum/linear/var 输出。 |
| determinism（bitwise 可复现） | PASS | Elementwise 逐元素独立、无跨核/跨元素归约（accumulation_order=none）。 |
| workspace（16MB vs 0） | **MED-A** | 见 §2 MED-A。 |
| rank≤8 校验 | LOW-3 | 见 §3 LOW-3。 |

---

## 5. 修改建议汇总（供 CP5 确认）

| 优先级 | 编号 | 建议 | 类型 |
|------|------|------|------|
| 中 | MED-A | 确认 UB-only 算子 user workspace 应为 0（最可能）→ 改注释/常量名 `WS_SYS_SIZE`→`WS_USER_SIZE`，并修订 DESIGN §3.3/§3.8、REQUIREMENTS §8.2 的「16MB」表述；或若框架确需 baseline 则设 16777216。 | 文档+代码命名 |
| 中 | MED-B | 确认 experimental ascend910b kernel 二进制实际产出路径（`--experimental --opkernel --soc=ascend910b`，auto-gen binary.json）；据此修订 DESIGN §6/§8「ascendc_config.json 加 ascend910b」措辞；**不建议**改共享 ascendc_config.json。 | 文档+构建验证 |
| 低 | LOW-2 | 评估 PAD_TAIL 是否真正驱动对齐快路，或收敛 TilingKey 键空间减少重复二进制（与 apply_proximal_adagrad 一并）。 | 优化（可延后） |
| 低 | LOW-3 | 可选在 tiling 加 `rank<=8` 校验以完备 spec（功能非必需）。 | 完备性（可选） |
| 低 | LOW-4 | 可选统一常量命名风格（kernel k 前缀 vs tiling ALL_CAPS）。 | 风格（可选） |
| 低 | LOW-1/5/6 | 保留现状（已分析为正确/可忽略）；如消除 lint 噪声可加注释。 | 观察（无需改） |

---

## 6. 上库结论

**建议结论：通过（PASS），可上库。** 无 HIGH 级阻断问题；2 项 MED 均为 DESIGN ↔ 代码的**值/措辞一致性**问题（代码侧功能大概率正确），建议在 CP5 与作者确认后做**文档修订 + 1 项构建验证**，不阻断本次上库。算法正确性、安全编码、API 用法、性能/精度策略、Tiling 设计、跨组件不变量、边界与特殊值处理、spec/DESIGN 一致性均满足要求，且关键 API 约束（CompareScalar/Select 256B+8KB、Cast RINT、GetValue）已对照 asc-devkit 官方文档核验通过。
