## 3. 实现方案

### 3.1 技术路径决策

技术路径选型直接承接 DESIGN_PREP.md §1.5 的路线结论（目标架构、触发条件、最终路线、选择依据），本节不重新决策。

| 项 | 结论 | 依据 |
|---|---|---|
| 目标架构 | Ascend 950PR / Ascend 950DT（目标设备实测 `Ascend950PR_958b`），编译宏架构 **DAV_3510**（`__NPU_ARCH__=3510`，构建短名 `ascend950`） | DESIGN_PREP §1.1；REQUIREMENTS §2 |
| 触发条件 | 目标架构为 DAV_3510 × 算子类型为 MatMul 类融合算子（Contraction 主导，非 vector 类）× 目标环境与构建体系均无 Blaze 源 | DESIGN_PREP §1.2/§1.3 |
| **最终路线（GEMM 段）** | **标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 路由 KFC 路径：`matmul_intf.h` L17-21 实测 `__NPU_ARCH__==3510 → impl/adv_api/detail/kfc/kernel_kfc.h`）承载全部 3 个 GEMM** | DESIGN_PREP §1.3 路线 C（证据 A-3/A-4/A-5） |
| **最终路线（Vector 段）** | **经典 MemBase 兼容 API（`AscendC::Exp`/`Div`/`Mul`/`Sub`/`DataCopy` 族）承载非 GEMM 链路**（softmax 重建、广播乘、逐行 one-hot 散射减、U 舍入物化）；RegBase/`__VEC_SCOPE__` 为性能优化备选 | DESIGN_PREP §1.4（npu-arch：DAV_3510 兼容 MemBase 风格；V-7/V-8/V-9 已验证存在） |
| 编排形态 | 单一 kernel 入口（`__global__ __aicore__`），内部三段编排（省显存 prologue → Vector 段 → 双反向 GEMM），段间/stripe 间同步原语由 P-3 POC 定稿 | DESIGN_PREP §2.2 |
| Host 侧 | `matmul_tiling::MatmulApiTiling` ×3 + 自研 vector/stripe tiling 组合，plain struct 输出 | DESIGN_PREP §2.4（V-4/V-5 已验证） |
| 后备路线 | 直调 MMAD（`kernel_operator_mm_intf.h`，容器实测存在）：POC 失败或性能不达标时按迭代升级 | DESIGN_PREP §1.3 路线 B（V-11） |

**候选路线评估摘要**（完整证据链见 DESIGN_PREP §1.3 附录 A）：

| 路线 | 结论 | 关键依据 |
|---|---|---|
| A. Blaze/tensor_api | **不采纳（不可达）** | 容器 CANN 9.0.1 全树 `find *blaze*/*tensor_api*` 无结果；ops-nn-a5 构建体系 grep 零引用；Blaze 合同要求 `<project-root>/ops-tensor/` 源码根，工程与容器均不存在 |
| B. 直调 MMAD（CMCT 手写） | 后备 | 容器 `asc/include/basic_api/kernel_operator_mm_intf.h` 存在；仓内 950 纯 GEMM 旗舰算子走此路线；3 个 GEMM 全手写 + 确定性/尾块自管，工作量为路线 C 数倍 |
| C. 标准 `AscendC::Matmul` KFC + `MatmulApiTiling` | **最终路线** | 3510 明确路由 KFC；`SetTensorA(gm, isTransposeA)` 实测支持转置表达（wgrad 的 `U^T·input` 免物化转置）；K 维单 tile 固定序 FP32 L0C 累加天然满足 spec determinism |

**与 paradigm 路由表的关系说明**：`ascendc-tiling-design` 的 matmul 路由表对 DAV_3510 默认指向 Blaze/tensor_api 路径；但该路由的前提是目标环境存在 Blaze 源码/资产（Blaze skill 的 tiling-selection 合同亦要求以 Blaze 源码或 tiling 资产为起点，无源即 Blocking）。本算子目标环境（容器 CANN 9.0.1）与仓构建体系均无 Blaze 源，DESIGN_PREP 已按证据认识论否决；依据本节承接原则，未选择路线仅作备选说明，不覆盖最终路线。

**架构约束（路线落地的硬性前提）**：

- 确定性（spec `determinism` required）：两个反向 GEMM **只按 M/N 切多核、K 维不跨核切分**，单核内 K 循环固定序 FP32 L0C 累加；**禁用 `IterateAll/GetTensorC` 的 enAtomic 原子写回**（`enAtomic=0`）。M/N 切分下每个输出分片由唯一核计算，无跨核合并，确定性结构成立。
- 精度（spec `numerical_stability`）：省显存模式 exp 前减**给定的**全局行最大 `logitsMaxOptional`（all-reduce 结果，AP-004 禁止本地重算 max）；归一化除**给定的**全局行和 `sumExpLogitsOptional`（禁止本地重算 sum）；重建链全 FP32；GEMM 以 `accumulator_dtype=float32` 累加。
- 待验证前提（POC 闭合，DESIGN_PREP §1.6）：P-1（Matmul KFC 用法组合与 asc_opc 编译）、P-2（def 950 `ExtendCfgInfo` softsync 语义）、P-3（段间同步编排）。POC 失败即启动后备路线 B。

### 3.2 模板划分总览

依据 `dtype_policy`（4 组有效组合 = input_/weight/两输出 ∈ {FP16, BF16} × maskedTarget ∈ {INT64, INT32}）、双模式（`softmaxOptional` 判空分派）、`broadcast: none`（输入间无 shape 对齐广播，固定接口契约；算子内部的列方向扩展为 formula 内部行为，属纵向融合 Broadcast 范式的算子内部行广播——其合轴（DimensionCollapse）推导、场景判定与广播方式决策链留痕见 §3.5「行广播范式推导」，不构成输入间广播契约、不进入 TilingKey 维度）与边界条件规划模板划分。

spec `op.paradigm_groups` 仅含一条 `kind: fusion`（无 combination 分区），无 `op.paradigm_routing`，故不设范式路由分区列；模式分支即 FusedComposite 的语义分支（`semantic_cases: highPerformance / memorySaving`，对应省显存 prologue 的编译期裁剪）。

**TilingKey 划分（基线 8 = mode(2) × input dtype(2) × maskedTarget dtype(2)）**，KEY = mode×4 + inDtype×2 + idxDtype：

| TilingKey | 语义分支 | 触发条件（host tiling 判定） | dtype 覆盖 | shape 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- | --- |
| 0 | 高性能 | softmaxOptional 非空 | fp16 + int64 | 全部（BT≥0、V≥128、H≥0，运行期 tiling 参数处理尾块） | 见下述"维度依据" |
| 1 | 高性能 | softmaxOptional 非空 | fp16 + int32 | 同上 | 同上 |
| 2 | 高性能 | softmaxOptional 非空 | bf16 + int64 | 同上 | 同上 |
| 3 | 高性能 | softmaxOptional 非空 | bf16 + int32 | 同上 | 同上 |
| 4 | 省显存 | softmaxOptional 为空（logitsMax/sumExp 必填） | fp16 + int64 | 同上 | 同上 |
| 5 | 省显存 | softmaxOptional 为空 | fp16 + int32 | 同上 | 同上 |
| 6 | 省显存 | softmaxOptional 为空 | bf16 + int64 | 同上 | 同上 |
| 7 | 省显存 | softmaxOptional 为空 | bf16 + int32 | 同上 | 同上 |

各维度说明：所有模板中 grad/logitsMax/sumExp/softmax 恒为 FP32、targetMask 恒为 UINT8（或 BOOL，见下）、labelSmoothing 恒为 host 标量（仅 0），不构成模板维度。

**维度依据**：

| 维度 | 取值 | 模板化 | 原因 |
| --- | --- | --- | --- |
| mode | highPerf / memSave | 是（2） | 省显存模式多 fwdGemm + softmax 重建 prologue；`if constexpr` 编译期裁剪，两模式模板二进制隔离（R-5 分支正确性） |
| input dtype | fp16 / bf16 | 是（2） | `Matmul<A_TYPE,B_TYPE,C_TYPE>` 与 U 物化 dtype 编译期确定（V-1）；输出跟随输入（spec `dtype_rule`） |
| maskedTarget dtype | int64 / int32 | 是（2） | `LocalTensor<TIdx>` 类型编译期确定；两 dtype 算术语义无差异（仅位宽读取与标量提取） |
| targetMask dtype | uint8 / bool | 否 | 同为 1 字节位图（LSB-first bit 解包），运行期统一处理；A2/3 binary.json 为 bool+uint8 双签名并存（8 bin），A5 def 950 块声明同集（D-3），kernel 不分模板 |
| 尾块/非对齐（V%vecVTile、BT%vecBtTile、stripe 尾、GEMM M/N 尾、维非 16 对齐） | — | 否 | 运行期 tiling 参数 + Matmul 内部 ND 对齐（`SetOrgShape`）+ `DataCopyPad` 字节粒度处理 |
| BT=0 / H=0 / V<128 / labelSmoothing≠0 / 可选输入组合非法 | — | 否 | BT=0、H=0 为 kernel 运行期短路路径；V<128 与 labelSmoothing≠0、可选输入组合非法由共享 op_api 参数校验拦截（161002/161001，A2/3 既有逻辑零改动，A5 自动继承） |

**TilingKey 数量定稿口径**：本节维持 DESIGN_PREP 基线 8。收敛选项（maskedTarget 统一按 int64 语义读取、int32 输入先零开销扩展，可降为 4）保留至 1.3R 评审裁定；若采纳收敛，TilingKey=4，PLAN.md `iteration_count` 由 3 同步调整为 2。本节后续内容按 8 规划。

模板分发机制：`ASCENDC_TPL_ARGS_DECL`（模板入参组合声明）+ 模板选择参数（`ASCENDC_TPL_SEL_PARAM`/`ASCENDC_TPL_SEL`/`ASCENDC_TPL_ARGS_SEL` 选择器族，`utils/tiling/template_argument.h`，V-6 已验证，仓 arch35 先例用法见 A-9），kernel 入口按选择器实例化 8 组模板并 `if constexpr` 分派；**全文禁用废弃宏 `TILING_KEY_IS` 与 `BEGIN_TILING_DATA_DEF`**（自研 tiling 数据一律 plain struct）。

### 3.3 TilingData 结构体

自研 tiling 数据为 plain struct（`alignas(8)`，仓 arch35 先例口径），组合引用 CANN 自有库结构 `optiling::TCubeTiling`（其 `BEGIN_TILING_DATA_DEF` 定义属 CANN 基建，仅消费不自研）：

```cpp
// op_kernel/arch35/flceg_tiling_data.h（自研 plain struct，禁用 BEGIN_TILING_DATA_DEF）
#pragma pack(push, 8)
struct alignas(8) FlcegTilingData {
    // ── 全局维度与模式 ──
    int64_t  bt;                // 样本数（spec BT ∈ [0, 2^63-1]，支持 BT=0 空 tensor）
    int64_t  v;                 // 本卡词表分片（spec V ≥ 128）
    int64_t  h;                 // 隐藏维（spec H ∈ [0, 2^63-1]，支持 H=0 空输出）
    uint32_t tilingKey;         // mode×inDtype×idxDtype（与模板选择一致）
    uint32_t mode;              // 0=高性能 1=省显存（运行期镜像）
    uint32_t blockDim;          // 实际参与核数（运行期动态获取，禁硬编码）
    // ── 段1：fwdGemm（省显存模式；stripe 局部 tiling）──
    optiling::TCubeTiling fwdT;  // SetShape(R, V, H)，transB=true；host 保证 singleCoreN % vecVTile == 0
    uint32_t stripeRows;        // R：stripe 行数（16 对齐、≥ vecBtTile 且为其整数倍，默认 128）
    uint32_t stripeCnt;         // ceil(BT / R)
    uint32_t stripeTailRows;    // 尾 stripe 行数
    uint32_t fwdMBlocksPerStripe; // ceil(R / fwdT.singleCoreM)
    // ── 段2：Vector ──
    uint32_t vecBtTile;          // 行方向 tile rb（默认 16；≤32：DAV_3510 2D strided 搬运 blockCount 隐式上限）
    uint32_t vecVTile;           // 列方向 tile cb（默认 512，host 自适应缩小；8/16 对齐保证 UB 行 32B 对齐）
    uint32_t vecColCnt;          // ceil(V / cb)
    uint32_t vecColTail;         // 尾列块有效长度
    // ── 段3：双反向 GEMM（全问题 tiling）──
    optiling::TCubeTiling dgradT; // SetShape(BT, H, V)：A=U(transA=false)、B=weight
    optiling::TCubeTiling wgradT; // SetShape(V, H, BT)：A=U(transA=true)、B=input
    uint32_t dgradBlockCnt;       // ceil(BT/dgradT.singleCoreM) × ceil(H/dgradT.singleCoreN)
    uint32_t wgradBlockCnt;       // ceil(V/wgradT.singleCoreM) × ceil(H/wgradT.singleCoreN)
    int32_t  dgradTailM, dgradTailN;
    int32_t  wgradTailM, wgradTailN;
    // ── workspace 布局 ──
    int64_t  wsUSize;             // U：BT×V×sizeof(inDtype)，32B 对齐
    int64_t  wsLogitsSize;        // 省显存：2×R×V×4B（stripe 双缓冲槽）；高性能模式为 0
};
#pragma pack(pop)
```

- 字段支撑能力覆盖：模板选择（tilingKey）、shape 推导（bt/v/h + 各 tile 计数）、tile 大小（R/rb/cb）、循环次数（stripeCnt/vecColCnt/blockCnt）、边界处理（stripeTailRows/vecColTail/TailM/TailN）、workspace/UB 规划（wsUSize/wsLogitsSize + tiling 内 depth/db 字段）。
- 尺寸预算：3×TCubeTiling（每份约 45 个 int32 字段 ≈ 190B，DESIGN_PREP §2.4 实测口径）≈ 570B + 标量区 ≈ 150B ≈ **720B ≤ 2048B**（共享注册 `max_tiling_data_size` 默认值；若 POC/构建发现注册值更小，按 DESIGN_PREP D-2 在同一注册语句调整 size，属最小注册修改口径）。
- kernel 侧加载：`GET_TILING_DATA` 宏（仓 arch35 先例 A-8 同款）加载到 stack-resident 变量；TCubeTiling 子结构以 stack 指针传给 `Matmul::Init`（api-matmul 反模式：TilingHeader 严禁经 UB/L1，否则 MPU address access invalid）。

### 3.4 Host 侧 Tiling 方案

Host tiling 实现位于新文件 `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp`（A5 独立目录，物理隔离）；共享 `op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp` 仅含运行期 soc 分发桩（`GetPlatformInfo→GetCurNpuArch()==DAV_3510 → return A5 入口`，非 #ifdef，D-1 决策点）。流程：

1. **输入读取（对应 spec.yaml 规则）**：从 `TilingContext` 读取输入 desc：`grad.shape[0]=BT`、`input.shape=[BT,H]`、`weight.shape=[V,H]`、`maskedTarget.shape[0]=BT`、`targetMask.numel×8≥BT`；dtype 组合校验对应 spec `dtype_policy`（4 组，op_api 已拦截非法组合）；属性 `labelSmoothing` 仅 0（op_api 已拦 161002）。
2. **模式判定**：依据 `TilingContext` 可选输入判空信息：`softmaxOptional` 非空 → highPerf（KEY 高 4 位 mode=0；此时 logitsMax/sumExp 被忽略，spec `composition` 注释口径）；为空 → memSave（mode=1，要求 logitsMax/sumExp 同时有效，op_api 已拦 161001 组合）。
3. **TilingKey 计算**：KEY = mode×4 + inDtype×2 + idxDtype（fp16=0/bf16=1；int64=0/int32=1），`SetTilingKey(KEY)`，与 kernel 侧 `ASCENDC_TPL_ARGS_DECL` 模板组合一一对应。
4. **平台参数获取（禁硬编码）**：`TilingContext::GetPlatformInfo()`（V-10）→ `platform_ascendc::PlatformAscendC` 获取 AIC/AIV 核数、`GetCoreMemSize(UB/L0C)`。核配比与 blockDim 组成按所选 KFC/MIX 组合要求（如 `KERNEL_TYPE_MIX_AIC_1_2`）由 P-1 POC 定稿，取值一律运行期获取。
5. **GEMM tiling ×3（`MatmulApiTiling`，V-4/V-5）**：
   - fwdT（仅 memSave）：`SetShape(R, V, H)` + 转置/精度配置（transB=true，A/B=input dtype，C=FP32）→ `GetTiling(fwdT)`；随后强制覆写 M/N/Ka/Kb（api-matmul 检查清单）；host 调整 `singleCoreN` 为 `vecVTile` 整数倍（多核切分扩展的收缩循环中保持 `ALIGNED_H=16` 对齐且不小于 `baseN`）。
   - dgradT：`SetShape(BT, H, V)`（transA=false，C=input dtype）；wgradT：`SetShape(V, H, BT)`（**transA=true**：A 逻辑形状 [V,BT]、物理存储为 U [BT,V]，`SetTensorA(gm, isTransposeA=true)` 直接表达，免物化转置）。
   - 每份 tiling 独立执行多核切分扩展：`totalBlock < AIC 核数` 时交替对半缩小 `singleCoreM/N`（保持 16 对齐、≥ baseM/baseN），同步刷新 `dgrad/wgradBlockCnt` 与尾块字段；`enAtomic` 路径不使用（确定性）。
6. **Vector/stripe tiling（自研）**：`cb` 默认 512（V 小于 512 时取 `alignUp(min(V,512),16)` 自适应，保证 FP32 行 8 元素/FP16 行 16 元素的 32B 对齐）；`rb=16`（≤32 约束）；`R` 默认 128（16 对齐、≥ rb 且为 rb 整数倍、满足 `2×R×V×4B` workspace 预算；可按 `max(fwdT.baseM,128)` 对齐上调）。推导 `vecColCnt/vecColTail/stripeCnt/stripeTailRows/fwdMBlocksPerStripe`。**对齐分级对照（BC-7）**：Broadcast 范式按合轴后维数分级——OneDim 128B (CACHE_LINE) / 多维 256B (REPEAT)；本算子行广播合轴后为 2 维（§3.5「行广播范式推导」），分级取**多维档 256B (REPEAT)**，OneDim 128B 档不适用（无 OneDim 分支；行系数 1D 搬入为辅助数据路径，rbe×4B 以 32B 硬对齐保证即可）。32B 对齐是 DataCopy/UB 起址的硬约束下限（正确性边界），256B 分级是向量运算 REPEAT 满载的性能准则：主路径 `cb=512` 下 FP32 行 2048B / FP16-BF16 行 1024B，均为 256B 整数倍，满足 REPEAT 分级；自适应缩小（V<512，如 V=144 时 FP32 行 576B）与列尾块（cbe<cb，行 pitch pad 到 32B）为尾部路径，可能低于 256B——每问题至多一个尾列块，且以 32B 硬对齐保证搬运正确性，REPEAT 满载损失仅限尾部，按「主路径走 256B 性能分级、尾块走 32B 正确性下限」取舍，不在尾块强求 256B。
7. **多核任务映射（负载均衡）**：核心组（1 AIC + 若干 AIV，配比 P-1 定稿）为最小编排单元。省显存模式按**列方向切片**到核心组（组 g 的列区间 = 其 fwdT nBlock 覆盖范围，保证生产-消费局部性）；高性能模式 vector 任务按总 tile 数在全部 AIV 间连续分块；段3 任务 = `dgradBlockCnt + wgradBlockCnt` 的并集在全部 AIC 间连续分块（每任务归属与 mIdx/nIdx 由 kernel 侧按计数推导，TilingData 只存计数与尾块）。
8. **workspace 计算**：`wsUSize = alignUp(BT×V×sizeof(inDtype), 32)`；`wsLogitsSize = mode==memSave ? alignUp(2×R×V×4B, 32) : 0`。BT=0 时两者为 0（走清零短路路径）。
9. **序列化与下发**：`FlcegTilingData` 序列化到 device tiling buffer（blocking copy），校验 `sizeof(FlcegTilingData) ≤ max_tiling_data_size`（D-2）。
10. **注册与返回**：`SetTilingKey(KEY)`、`SetBlockDim(按核配比动态计算)`、`SetWorkspaceSize`；返回 tiling 成功。V<128/labelSmoothing≠0/可选输入组合非法不进入 tiling（共享 op_api 已拦截）。

**与 spec 的 shape/dtype 对应关系**：BT/V/H 全部取自输入 desc（不重新推导）；`inputGradOut.shape=(BT,H)`、`weightGradOut.shape=(V,H)`、两输出 dtype=input dtype 由 op_api infershape 保证（共享层零改动），tiling/kernel 不重复校验。非连续 Tensor：全部输入基线声明支持非连续（REQUIREMENTS §4.3.2），本设计按"GM 输入为连续 ND 布局"实现，非连续规整由共享 op_api 层承接（与 A2/3 行为一致、零改动继承）；共享层的具体规整策略（规整为连续 or 直传）列为待确认项（见完成报告），确认动作不改其行为。

### 3.5 Kernel 侧计算方案

kernel 入口与模板实例化（`op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp`）：

```cpp
// TilingKey/TPL 声明（op_kernel/arch35/flceg_tiling_key.h，引用 ascendc/host_api/tiling/template_argument.h）
ASCENDC_TPL_UINT_DECL(...)            // mode × inDtype × idxDtype 组合声明（8 组，A-9 先例形态）
ASCENDC_TPL_ARGS_DECL(FlcegKernel, MODE, T_IN, T_IDX, ...)  // 编译期 if constexpr 分派

__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(
    GM_ADDR grad, GM_ADDR input, GM_ADDR weight, GM_ADDR targetMask, GM_ADDR maskedTarget,
    GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR softmaxOptional,
    GM_ADDR inputGradOut, GM_ADDR weightGradOut, GM_ADDR workspace, GM_ADDR tiling)
```

参数序与 def/共享 op_api 声明一致（labelSmoothing 为 host 标量属性，不进 kernel 参数）。

**边界短路（与 spec `shape_constraints`/边界情况逐项一致）**：

| case | 判定 | 处理 |
| --- | --- | --- |
| H == 0 | input 第 2 维为 0 | inputGradOut `[BT,0]`、weightGradOut `[V,0]` 均无元素，两角色直接 return |
| BT == 0 | grad 第 1 维为 0 | inputGradOut `[0,H]` 空；weightGradOut `[V,H]` 为对 0 行求和 = **全 0**：全部 AIV 分块清零 weightGradOut（`Duplicate(0)` + `DataCopyPad` 循环写出）后 return，GEMM/Vector 段全部跳过 |
| V < 128 / labelSmoothing≠0 / 可选输入组合非法 | — | 共享 op_api 已拦（161002/161001），kernel 不再处理（防御性 assert 可选） |
| BT 非 8 倍数 | 位图打包 | targetMask 为 LSB-first 位图、尾部 padding bit 置 1（上游契约）；kernel **只读取前 BT 个 bit**（行索引 i<BT 才访问），padding bit 永不读取 |
| NaN 传播 | 输入含 NaN | FP 运算自然传播，不做任何抑制/特判（spec extreme_inputs 口径，ST 覆盖） |

**角色与段编排**：kernel 以 Mix 形态在同一二进制内含 AIC（Cube）与 AIV（Vector）角色，编译期 `ASCEND_IS_AIC`/`ASCEND_IS_AIV` 分支隔离（api-crosscore-sync 口径；核配比与 KFC 类选择为 P-1 项）。同步设计：

- **省显存 stripe 流水**：核心组内生产者-消费者计数式握手（`CrossCoreSetFlag`/`CrossCoreWaitFlag`，无模板 Wait 形态为官方配对惯例），双缓冲槽（slot = s%2）；组内 AIC 产出 stripe s 后 Set（pipe 覆盖产出路径 `PIPE_FIX`，AIC fixpipe 写出），组内 AIV Wait 后消费、写完置回压 flag；**stripe 循环内无全核 SyncAll**（性能纪律）。
- **段2→段3 唯一一次全参与屏障**：U 全量物化完成后、段3 读 U 前，一次 `SyncAll<false>()`（AIC+AIV 全参与；950 支持 SyncAllConfig 变体）或 def 级 softsync（P-2/P-3 定稿，见 §3.7 待验证项）。
- flagId 分配：自定义通道取 {8,9,10}（避开 SyncAll 保留区 [11,14] 与 Matmul mode-4 占用区 [0,2N-1]∪{15}；实际保留范围以 P-1 对所用 KFC 实现 grep `CrossCore` 结果为准）。

**段1：省显存 prologue（仅 mode=memSave，AIC 角色）**——`logits = input·weight^T` 重算，按 stripe 流式产出、**不物化全量 [BT,V] logits**：

对每个 stripe s（行区间 `[s·R, min((s+1)·R, BT))`，尾 stripe 行数 stripeTailRows）：

1. 若 s≥2：Wait 回压 flag（slot s%2 可复用）。
2. 组内本核的 fwd 块任务（stripe 内 `fwdMBlocksPerStripe × 本组 nBlock 份额`，连续分块）逐块执行：`SetSingleShape(curM, curN, H)`（尾块用 stripeTailRows / nBaseTail）→ `SetTensorA(inputGm + 行偏移, false)` → `SetTensorB(weightGm, true)`（transB=true 表达 `weight^T`，`SetOrgShape` 使用对齐后维度）→ `IterateAll(logitsSlot[s%2] + 列偏移, /*enAtomic=*/0)`（C=FP32 直写 GM workspace）。
3. 全部本组 stripe-s 块完成后 Set ready flag（`PIPE_FIX`）。

**行广播范式推导（Broadcast 范式公共前置：BC-2 合轴（DimensionCollapse）→ BC-3 场景判定 → BC-4 广播方式决策链）**：

本算子 `broadcast: none` 仅约束输入间无 shape 对齐广播契约（§3.2）；Vector 段公式内含算子内部行广播对（广播轴均为轴 1/V 维）：两模式公共 2 处——`P[BT,V] × grad[:,None]`、`onehot[BT,V] × (1−maskBit)[:,None]`（spec composition `updateScale` 原语）；省显存模式另有 2 处——`logitsR[BT,V] − logitsMax[:,None]`（`shiftSub`）、`expLogits[BT,V] ÷ sumExp[:,None]`（`normDiv`）。4 处广播对同构（满维侧 [BT,V] × 行系数侧 [BT,1]），按 broadcast/patterns.md「合轴（DimensionCollapse）」执行公共前置推导：

① **补维**：行系数物理输入 rank=1（[BT]），spec formula 显式以 `reshape(BT, 1)` / `unsqueeze(-1)` 在**末位（轴 1）补 1**（`grad.reshape(BT,1)`、`logitsMaxOptional.reshape(BT,1)`、`sumExpLogitsOptional.reshape(BT,1)`、`(1.0 − maskBit).reshape(BT,1)`），补维方向由公式语义锁定（区别于 broadcast 输入对齐场景"维度不足左侧补 1"的默认规则），广播轴即补出的末维；满维侧不补维。

② **标记广播轴 flag**（记号沿 patterns.md：2 输入，bit0=y 行系数侧、bit1=x 满维侧，输入在该轴 dim=1 → 对应 bit 置 1）：轴 0：x=BT≠1、y=BT≠1 → flag=00；轴 1：x=V≠1（V≥128 恒成立）、y=1 → flag=01（y 需要广播）。（BT=1 时轴 0 双侧 dim=1、BT=0 走短路路径，均不改变下方 stride 表结论。）

③ **合并相邻同 flag 轴**：轴 0 flag=00 ≠ 轴 1 flag=01 → 不合并，合轴后保持 2 维 [BT,V]。

④ **计算 stride**（从右到左累乘，广播轴 stride 置 0）：满维侧与输出按连续 [BT,V] 布局 strides=[V,1]；行系数侧物理数据为 BT 个连续元素，补维后 [BT,1]：最内轴 strides[1]=1，因轴 1 广播（dim=1 而输出 dim=V>1）置 0；strides[0]=物理内层乘积=1 → 行系数 strides=**[1, 0]**（y[i,j] = data[i·1 + j·0] = data[i]，行 i 全列共享第 i 个系数，与公式语义一致）。

**合轴后输入输出 shape/stride 表**（4 处广播对共用，行系数侧完全一致）：

| 角色 | 张量 | 合轴后 shape | strides | 广播轴 |
| --- | --- | --- | --- | --- |
| 满维侧 x | P（softmaxOptional 或 pRebuilt）/ logitsR / expLogits / onehot | [BT, V] | [V, 1] | 无 |
| 行系数侧 y | grad / logitsMaxOptional / sumExpLogitsOptional / (1−maskBit) | [BT, 1] | **[1, 0]** | 轴 1（stride=0） |
| 输出 | logitsShifted / pRebuilt / u | [BT, V] | [V, 1] | 无 |

该表即 §3.5 步骤 4 / §3.6 中「stride-0 广播形态」的推导来源（轴 1 stride=0 为合轴规则 ④ 的产物）；onehot 满维侧在实现中不物化构造（以逐行 1 元素散射减等价落地，见步骤 5），不改变本推导结论。

**场景判定流程（BC-3 Step 0/Step 1）落地结论**：

- **Step 0**（合轴后维数判定）：合轴后 dims=2（[BT,V]）≠ 1 维 → **非 OneDim 分支**（多维分支）。
- **Step 1**（DAV_3510 → 广播发生阶段判定）：
  - **GM→UB 搬入阶段？否（基线）**：行系数以真实 [BT] 数据按 tile 行区间批量搬入 UB（下文段 2 步骤 2 的 1D `DataCopyPad`，每批 rbe 个元素），搬入过程不做 stride=0 硬件广播展开；满维侧（softmax/logits tile）亦为真实数据 2D 搬入。
  - **UB 内部广播？是（基线）**：行系数在 UB 内逐行标量读取（`LocalTensor::GetValue`，每行 1 次）后作为标量系数参与行宽 cbe 的向量运算，广播扩展发生在 **UB 内部计算阶段**（标量读取后沿行展开）。
  - **判定结论**：基线广播发生阶段 = **UB 内部**，承载机制 = 标量变体（无数据广播物化展开）；范式为该阶段指向的动态 UB Broadcast 动态接口（rank 1~9，本算子合轴后 2 维满足 rank 约束），仅当优化迭代将行系数物化为广播数据时启用（§3.7 待验证条目）。

**DAV_3510 广播方式决策链（BC-4）逐级套用**——判定对象为「需要广播的输入」= 行系数（grad/logitsMax/sumExp/(1−maskBit)，dtype=FP32，广播轴=尾轴/轴 1）：

| 优先级 | 决策链条件 | 本算子套用 | 结论 |
| --- | --- | --- | --- |
| 1 | 用户强制指定 NDDMA 或 UB BRC | REQUIREMENTS/spec 均无广播机制强制约束 | 不触发 |
| 2 | NLast 场景（尾轴不需广播 stride≠0、非尾轴需广播 stride=0）且尾轴 ≥ dcache/2 → UB BRC | 本算子恰好相反：**广播轴=尾轴**（轴 1，stride=0），非尾轴（轴 0）不需广播 → 非 NLast | 不命中 |
| 3 | dtype INT8/FP16/BF16 且尾轴 32B 对齐 → UB BRC | 行系数 dtype=FP32（spec dtype_policy：grad/logitsMax/sumExp 恒 FP32），不满足 BRC dtype 前置 | 不命中 |
| 4 | 其他 → NDDMA | 形式落入本级；但 NDDMA 为 GM→UB 搬入阶段硬件广播，与 Step 1 阶段判定（UB 内部）不符，且基线每行仅 1 个系数、无数据展开需求 | 基线 **N/A** |

**决策链路由结论留痕**：基线 = 标量变体（下文段 2 步骤 3/4），逐级套用后**不触发任何硬件广播路径**——优先级 2/3 前置不满足（非 NLast、dtype FP32），优先级 4 的 NDDMA 与阶段判定（UB 内部）不符且无数据展开需求，基线按标量变体承载（标量访问频率符合 scalar-access 白名单：每 512 元素行 1 次、<2%）。优化候选启用时的决策链定位：若以 GM→UB 阶段 stride=0 广播搬入行系数 → 按链落**优先级 4 → NDDMA**（`MultiCopyParams`/`DataCopy<T,5,config>`，§3.7 待验证）；若在 UB 内部将行系数物化为广播数据 → **BC-3 阶段判定直接指向动态 UB Broadcast**（rank 1~9，不经决策链）。两者均维持「待验证/优化候选」状态，不改变基线实现选型。

**段2：Vector 段（两模式共享，AIV 角色）**——产出 `U = P·grad[:,None] − (1−maskBit)[:,None]·onehot(maskedTarget)` 并物化到 GM workspace U（dtype = input dtype）：

对组内本核的每个 vector tile（行块 `[r0, r0+rbe)`（rbe = rb 或行尾）、列块 `[c0, c0+cbe)`（cbe = cb 或 vecColTail））：

1. **stripe 门控**（memSave）：本 tile 所属 stripe 的 ready flag 未消费则 Wait（每 stripe 一次，非每 tile）。
2. **批量搬入**（多行一次 2D `DataCopyPad`，blockCount=rbe≤32，遵守 DAV_3510 2D strided 搬运行数隐式上限）：
   - in tile（FP32）：memSave ← workspace logits slot（行距 `(V−cbe)×4B` 字节 srcStride）；highPerf ← `softmaxOptional` GM 直读（同款行距）。blockLen = `cbe×4B` 字节粒度；UB 侧行 pitch 对齐到 32B（尾块 pad），dstStride 为 pad 差的 32B 块数。**GM 侧仅要求元素类型对齐**，任意 V 的行起点合法（api-datacopy 实测口径）。
   - 行向量辅助（每 tile 各一次 1D 搬入）：`grad[r0..r0+rbe)`、（memSave）`logitsMax`/`sumExpLogits`、`maskedTarget[r0..)`、`targetMask` 覆盖行区间所需字节段。
3. **P 来源**：
   - memSave（FP32 重建链，逐行执行）：`shifted_i = Sub(logits行_i, max_i)`（减**给定**全局行最大，AP-004）→ `e_i = Exp(shifted_i)`（max-shift 后 ≤0，结果 ∈ (0,1]）→ `p_i = Div(e_i, sum_i)`（除**给定**全局行和）。行系数（max_i/sum_i/grad_i）为每行一次的 UB 标量读取（`LocalTensor::GetValue`）：访问频率为每 512 元素行 1 次，占向量工作量 <2%，符合 scalar-access 白名单的频率判据（数据已批量搬入 UB，规避 GM 侧 GetValue 黑名单）——「标量读取后在 UB 内沿行广播」即 BC-3 场景判定的基线承载形态（见本节「行广播范式推导」）。
   - highPerf：`p_i = softmax行_i` **按值原样消费**（不再归一化/再稳定化，spec 消费语义注意）。
4. **公共更新**：逐行 `u_i = Mul(p_i, grad_i)`（FP32；行系数侧合轴后 strides=[1,0]——「stride-0 广播形态」即合轴规则 ④ 广播轴 stride 置 0 的产物，推导见本节「行广播范式推导」；基线以标量变体向量算子承载，数据广播形态与 BC-4 决策链路由结论见 §3.6）。
5. **one-hot 行散射减（每行 1 元素）**：逐行 i：`idx_i = clamp(GetValue(idxUB,i), 0, V−1)`（与 formula 的 `np.clip` 对齐；上游契约保证 ∈[0,V)）→ `bit_i = (GetValue(maskUB, i>>3) >> (i&7)) & 1`（LSB-first 解包，spec §11 位图口径）→ `upd_i = 1.0f − bit_i`（范围内 bit=0 → upd=1 在目标位减 1；越界 bit=1 → upd=0 本卡不减）→ 若 `idx_i ∈ [c0, c0+cbe)`：对 UB 上 FP32 u tile 的 `i×pitch + (idx_i−c0)` 位置做 1 元素减写（`SetValue`）。**1 元素定位写为结构性例外**：one-hot 位置由运行期索引决定，无等价向量化路径（构造 one-hot 需 arange+compare+select 全新 API 链，pass 数更多；同 api-scalar-access #16 的"无向量化路径"论证），每行仅 1 次、非逐元素。
6. **U 舍入物化**：整块向量 `Cast`（FP32→input dtype，就近舍入）→ out tile；2D `DataCopyPad` 写出 U 分片（GM dstStride=`(V−cbe)×2B` 字节，UB 侧 pad 差/32B 块；UB 写出侧起址 32B 对齐由行 pitch 保证）。
7. （memSave）本 stripe 组内全部 tile 完成、slot 数据读毕后 Set 回压 flag。

**段3：双反向 GEMM（AIC 角色）**——U 全量物化后（全参与屏障放行）执行统一任务映射（`dgradBlockCnt + wgradBlockCnt` 并集，连续分块，无跨核依赖）：

- dgrad 任务（t < dgradBlockCnt，mIdx/nIdx 由计数推导）：`SetSingleShape(curM_d, curN_d, V)` → `SetTensorA(uGm + mIdx 行偏移, false)` → `SetTensorB(weightGm, false)` → `IterateAll(inputGradGm + 偏移, 0)`。
- wgrad 任务：`SetSingleShape(curM_w, curN_w, BT)` → `SetTensorA(uGm, /*isTransposeA=*/true)`（物理 U [BT,V] 上表达逻辑 `U^T` [V,BT]）→ `SetTensorB(inputGm, false)` → `IterateAll(weightGradGm + 偏移, 0)`。K=BT 大 K 规约在单核内以固定序 FP32 L0C 累加完成。
- 尾块：`curM/curN` 按尾核尾块规则取 `dgradTailM/N`、`wgradTailM/N`；K 维不跨核，无 K 尾合并。
- 两 GEMM 的 `isTrans` 标志与 `MatmulType<..., IS_TRANS>` 模板参数严格一致（api-matmul 转置一致性检查项）；`End()` 收尾。

**数值语义合规点（对照 spec `numerical_stability`/`math_semantics`）**：

1. 重建链（logits 重算 C=FP32、max-shift 减、exp、除）全 FP32 ✓；高性能模式 P 直通 ✓。
2. 两个 GEMM 以 FP32（`accumulator_dtype`）在 L0C 累加，输出 fixpipe 到 FP16/BF16 **单次舍入** ✓。
3. **U 物化舍入声明**：U 物化为 input dtype（FP16/BF16）相对 spec formula 的 FP32 `u` 引入一次中间舍入。依据：DAV_3510 Cube 原生 MMAD 仅支持 FP16/BF16 操作数（FP32 累加），FP32 的 U 无法直接进入 Cube（硬件实在论）；该舍入发生在 FP32 计算链之后、FP32 GEMM 累加之前，单元素相对误差 ~2^-11 量级（BF16）/~2^-11（FP16 尾数 10bit），处于 ops-precision-standard 混合容差（REQUIREMENTS §4.5：bf16 atol 1.0 / fp16 atol 0.1 量级）内；A2/3 基线同等硬件约束下口径一致。**该点提请 1.3R 评审裁定**：若评审判定违反 AP-007"输出前仅做一次舍入"的字面口径，需回 spec-generation 修订该条（现路线内无消除手段；FP32 操作数路径不存在，hi/lo 拆分双 GEMM 被评估为容差体制下不必要且成本翻倍，不采纳）。
4. FP16 U 的值域上界：|u| ≤ max|grad|+1（p ≤ 1、one-hot 项 ≤ 1），|grad|+1 ≲ 65504 时 FP16 可精确表达；超界 grad 的边界行为由 ST 按 spec extreme_inputs 用例对齐（风险 R-2 承接，见 §5）。

**尾块/边界汇总**：stripe 尾（stripeTailRows）、vector 行尾（rbe<rb）、vector 列尾（cbe<cb，UB 行 pitch pad 到 32B）、GEMM M/N 尾（SetSingleShape + mBaseTail/nBaseTail 规则）、维非 16 对齐（Matmul `SetOrgShape` 内部 ND 对齐 + DataCopyPad 字节粒度，3510 KFC 非对齐支持面并入 P-1，ST 覆盖非对齐 V/BT/H 用例）。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名（要点） | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| TilingKey 模板分发 | `ASCENDC_TPL_ARGS_DECL` + 模板选择器（`ASCENDC_TPL_SEL_PARAM`/`ASCENDC_TPL_SEL` 族） | 选择器组合实例化 + `if constexpr` | 已验证（V-6，3510 容器头文件实测） | — | 禁用 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`；仓先例 A-9 | 无（机制唯一） |
| Host GEMM tiling ×3 | `matmul_tiling::MatmulApiTiling` | `SetShape(m,n,k)`、`GetTiling(TCubeTiling&)`、`SetMatmulConfigParams` | 已验证（V-4/V-5） | A/B fp16/bf16 | GetTiling 后强制覆写 M/N/Ka/Kb；totalBlock<核数时按 ALIGNED_H=16 缩 singleCoreM/N 且 ≥ baseM/baseN；fwdT.singleCoreN 对齐 vecVTile | 自研 tiling（不采纳，违反复用原则） |
| fwdGemm（logits 重算） | `AscendC::Matmul`：`SetTensorA(gm,false)`/`SetTensorB(gm,true)`/`SetSingleShape`/`IterateAll(gm,0)`/`End` | 转置经 isTranspose 标志表达 | KFC 路由已验证（A-3）；用法组合待验证（P-1） | A/B=fp16/bf16，**C=fp32**（POC 确认支持面） | enAtomic=0；`SetOrgShape` 用对齐后维度；C=FP32 直写 workspace | 直调 MMAD（路线 B 备份，V-11） |
| dgradGemm | 同上（`SetTensorA(U,false)`+`SetTensorB(weight,false)`） | M=BT,N=H,K=V | 同上 | C=fp16/bf16 | K=V 单核固定序累加 | 同上 |
| wgradGemm | 同上（`SetTensorA(U,true)`+`SetTensorB(input,false)`） | M=V,N=H,K=BT，isTransposeA=true | SetTensorA 转置签名已验证（A-4） | 同上 | K=BT 大 K：K 维不跨核、固定序 FP32 L0C 累加；转置标志与 `MatmulType::IS_TRANS` 模板参数一致 | 同上 |
| softmax 重建 exp | `AscendC::Exp(dst, src, mask, ...)` | LocalTensor 系，mask 形态 | 已验证（V-7） | fp32 | exp 前已减给定全局 max（AP-004：禁本地重算） | 无 |
| 归一化除 | `AscendC::Div` | 二元向量除（含标量变体族） | 已验证（V-8） | fp32 | 除给定全局 sum（禁本地重算 sum） | 无 |
| 行广播乘/减 | `AscendC::Mul`/`Sub`（标量变体或 stride-0 广播形态） | LocalTensor 系 | 族已验证存在（V-9）；标量变体/stride-0 形态**待验证** | fp32 | 每行 1 次标量系数（频率判据见 §3.5）；合轴/场景判定/BC-4 决策链结论见 §3.5「行广播范式推导」（基线不触发硬件广播路径：非 NLast、系数 FP32 不满足 BRC dtype 前置、广播在 UB 内部由标量变体承载） | 动态 UB `Broadcast`（待验证，优化；BC-3 阶段判定指向的 UB 内部分支）/ NDDMA stride=0 搬入广播（待验证，优化；BC-4 优先级 4 路由落点）/ RegBase `DIST_BRC`（迭代优化） |
| U 舍入物化 | `AscendC::Cast`（FP32→FP16/BF16 向量舍入） | 整块向量转换 | **待验证**（新 API，basic_api 层） | fp32→fp16/bf16 | AR-4：禁元素级标量 cast 漏斗，一律 vector Cast | 无（必需步骤） |
| one-hot 散射修正 | `LocalTensor::GetValue`/`SetValue`（1 元素定位减写）+ 位图标量读取 | 行内偏移写 | **待验证**（新 API，basic_api 层） | fp32/int64/int32/uint8 | GM 侧 GetValue 黑名单已规避（先批量搬 UB）；1 元素定位写为结构性例外（§3.5 论证） | compare+select 全向量化 one-hot（需 arange/compare/select 新 API 链，pass 更多，不采纳） |
| GM↔UB 搬运 | `DataCopy(dst,src,count)` / `DataCopyPad`（`DataCopyExtParams` 2D blockCount+stride，统一 Ext 版本） | blockLen 字节粒度；GM 侧 stride 字节、UB 侧 stride 32B 块 | 族已验证存在（V-9）；具体形态随 POC | fp32/fp16/bf16/int64/int32/uint8 | `DataCopy(count)` 需 32B 对齐否则静默截断；UB 侧起址必须 32B 对齐（GM 侧元素对齐即可）；blockCount≤4095；**DAV_3510 2D strided 搬运 blockCount 隐式上限 ~29-32 行（静默丢行）→ rb=16 且 host 钳制**；逐 tile 批量一次 flag 配对 | NDDMA 5 维搬运（待验证，优化） |
| 行向量批搬入 | `DataCopyPad` blockCount 模式（grad/max/sum/idx/mask） | 一批多行一次搬运 | 同上 | 同上 | 遵守"多行一次 2D 搬运、一批一次 Set/Wait flag"纪律（api-datacopy） | 无 |
| 段间/stripe 同步 | `CrossCoreSetFlag<mode,pipe>`/`CrossCoreWaitFlag`（无模板形态）/`SyncAll<false>` | 计数式配对 Set/Wait | **待验证（P-3）**；skill 参考 api-crosscore-sync（950 规则+官方 arch35 仓示例） | — | Set pipe 覆盖产出路径（`PIPE_FIX`）；Wait 无模板形态（官方配对）；flagId ∈ {8,9,10}（避 [11,14]/[0,2N-1]/15）；SyncAll 不进 stripe 热路径 | def 级 `softsync.flag`（P-2 先例：gemm_v3 950） |
| BT=0 清零路径 | `AscendC::Duplicate(0)` + `DataCopyPad` | 分块清零写出 | Duplicate **待验证**（新 API） | fp16/bf16 | weightGradOut 全量清零；分块循环 | 向量全零构造 + 写出 |
| Host 平台参数 | `TilingContext::GetPlatformInfo()` → `PlatformAscendC`（`GetCoreNumAiv/Aic`、`GetCoreMemSize`） | 运行期获取 | 已验证（V-10） | — | 核数/UB/L0C 禁硬编码（950PR 形态差异 28/32 核） | 无 |
| tiling 加载 | `GET_TILING_DATA` | GM→stack | 已验证存在（仓 arch35 先例 A-8） | — | tiling 元数据严禁经 UB/L1（api-matmul 反模式） | 手写 GM→stack 循环（同语义，先例已含宏） |

### 3.7 API 验证记录

本表全部"已验证"条目来自 DESIGN_PREP.md §3 API 验证记录（容器 w30038782 / CANN 9.0.1 实测，附录 A 摘录）；"待验证"条目为本节 API 映射缺口，已在完成报告中上报，**禁止在验证闭合前按已验证使用**。

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `AscendC::Matmul`（matmul_intf.h） | `$CANN/x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h` | 存在；L17-21：`__NPU_ARCH__==2201\|\|3510 → kfc/kernel_kfc.h` | 已验证存在；**用法组合待验证（P-1 POC）** | SPLIT_CORE_CUBE/SPLIT_CORE_VEC/ASCENDC_MATMUL_AICORE 宏组合 → MatmulImpl/MatmulClient/MatmulServiceAux 选择（L28-120） |
| `SetTensorA`/`SetTensorB` | `asc/impl/adv_api/detail/matmul/matmul_impl_base.h` L103-115 | `SetTensorA(const GlobalTensor<SrcAT>&, bool isTransposeA=false)` 及 LocalTensor/标量重载 | **已验证** | wgrad 转置表达依据（A-4） |
| `IterateAll`/`Iterate`/`SetBias`/`End` | 同上 impl 目录（matmul_impl.h L61-130） | 存在 | 已验证存在；细粒度 Iterate 调用面待 POC | **enAtomic 禁用**（确定性） |
| `matmul_tiling::MatmulApiTiling` | `asc/include/tiling/matrix/matmul_tiling(.h/_base.h)` | `SetShape(m,n,k)`/`GetTiling(TCubeTiling&)`/`SetMatmulConfigParams`/`SetFinalTiling` | **已验证** | CANN 9.x 形态，无 8.x 的 SetATile/SetBTile（A-5） |
| `optiling::TCubeTiling` | `asc/include/tiling/matrix/matmul_tilingdata.h` | 字段 M/N/Ka/Kb/singleCore*/base*/depthA1,B1/step*/dbL0*/share*（CANN 自有基建，我方仅消费） | **已验证** | — |
| `ASCENDC_TPL_*` 模板参数机制 | `asc/include/utils/tiling/template_argument.h` | UINT/FORMAT/BOOL/TILING_STRUCT/KERNEL_TYPE/DETERMINISTIC/SHARED_KERNEL_TYPE 选择器族 | **已验证** | 仓先例 `loss/cross_entropy_loss_grad/op_kernel/arch35/*_tiling_key.h`（A-9） |
| `AscendC::Exp` | `asc/include/basic_api/kernel_operator_vec_unary_intf.h` L86 | `Exp(const LocalTensor<T>&, const LocalTensor<T>&, uint64_t mask[], ...)` | **已验证** | — |
| `AscendC::Div` | `asc/include/basic_api/kernel_operator_vec_binary_intf.h` | 二元向量除；`kernel_operator_vec_binary_scalar_intf.h`（标量变体族文件）存在 | **已验证**（Div 主体）；标量变体族中 Mul/Sub 待确认 | — |
| `AscendC::Mul`/`Sub` 及 DataCopy 族 | `kernel_operator_vec_binary_intf.h` 等 basic_api 层 | 存在（仓 arch35 kernel 普遍使用） | **已验证存在**（族） | 广播经行向量复制/标量系数形态实现（本节 §3.5 细化） |
| `TilingContext::GetPlatformInfo` | `$CANN/include/exe_graph/runtime/tiling_context.h` L438 | `fe::PlatFormInfos* GetPlatformInfo() const` | **已验证** | 平台参数运行期获取（A-10） |
| `kernel_operator_mm_intf.h`（直调 MMAD） | `asc/include/basic_api/` | 存在 | 已验证存在 | 后备路线 B 专用（V-11） |
| `__VEC_SCOPE__`（RegBase 域） | 仓内 `loss/cross_entropy_loss_grad/op_kernel/arch35/*.h` | 存在 | 已验证存在 | Vector 段性能备选（V-12） |
| Softmax 归约类高阶 API | `asc/include/adv_api/softmax/` | 存在 | 不需要 | max/sum 由上游给定，AP-004 禁本地重算（V-13） |
| `AscendC::Cast`（FP32→FP16/BF16） | basic_api 向量类型转换层 | 未单独实测 | **待验证** | U 物化必需；随 P-1 POC 批次容器实测签名与 round mode |
| `LocalTensor::GetValue`/`SetValue` | basic_api 通用 tensor 层 | 未单独实测 | **待验证** | 行系数读取 + 1 元素定位写；GM 侧同名接口为黑名单（已规避） |
| `AscendC::Duplicate` | basic_api 向量填充层 | 未单独实测 | **待验证** | BT=0 清零路径 |
| `Mul`/`Sub`/`Div` 标量变体 | `kernel_operator_vec_binary_scalar_intf.h` | 文件存在（A-7 备注）；逐 op 待确认 | **待验证** | 行广播乘/减基线机制之一 |
| 动态 UB `Broadcast`/`GetBroadcastTilingInfo` | skill 参考 `ascendc-tiling-design/references/broadcast/dynamic-ub-broadcast.md`（DAV_3510 专用，rank 1~9，无对齐限制） | skill 文档有 API 语义；容器实测未做 | **待验证** | 行广播优化候选；BC-3 阶段判定（§3.5）指向的 UB 内部广播分支（合轴后 2 维 ⊆ rank 1~9） |
| NDDMA `MultiCopyParams`/`DataCopy<T,5,config>` | skill 参考 `.../broadcast/nddma-broadcast.md`（DAV_3510，GM→UB stride=0 硬件广播，最大 5 维） | 同上 | **待验证** | 广播/多维搬运优化候选；BC-4 决策链（§3.5）优先级 4 路由落点（行系数 FP32、非 NLast，形式落「其他→NDDMA」级；仅当优化启用 GM→UB 阶段 stride=0 广播搬入时生效） |
| `CrossCoreSetFlag`/`CrossCoreWaitFlag`/`SyncAll<false>` | skill 参考 `ascendc-api-best-practices/references/api-crosscore-sync.md`（头文件 `basic_api/kernel_operator_block_sync_intf.h`；950 官方 arch35 仓示例：chunk_gated_delta_rule、matmul_reduce_scatter_v2） | skill 文档有签名/规则/示例 | **待验证（P-3）** | flagId 保留区规则、Wait 形态选择、SyncAll 保留区 [11,14] 均按该参考执行；本算子编排下 POC 验证 |
| `GET_TILING_DATA` | 仓 arch35 先例（transpose_batch_mat_mul） | `GET_TILING_DATA(tilingData, tilingGM)` 实际使用 | 已验证存在（先例） | tiling GM→stack 加载 |

未验证清单（全部纳入 POC/开发迭代闭合，与 DESIGN_PREP §1.6 一致）：P-1（Matmul KFC 用法组合、C=FP32 支持面、非对齐维支持面、多 Matmul 对象共存 Init 的 L1/UB 行为、asc_opc 编译）、P-2（def 950 `ExtendCfgInfo` softsync 语义）、P-3（段间同步编排）、V-3 细粒度 Iterate 尾块调用面，以及本节新增待验证 API（Cast/GetValue/SetValue/Duplicate/标量变体/Broadcast/NDDMA/CrossCore 族）。除此之外无待验证 API。

### 3.8 数据流设计

**workspace 布局（GM，host 计算，32B 对齐）**：

```
workspace:
├─ U   [BT, V] × sizeof(inDtype)   ← 段2 写入，段3 双 GEMM 共读（单一物化两用，零二次转置）
└─ logits 槽 ×2（仅 memSave）[R, V] × FP32 ×2  ← 段1 双缓冲产出，段2 消费（不物化全量 [BT,V]）
```

**省显存模式（mode=memSave）**：

1. （各核心组并行）段1 AIC 按 stripe 流水产出 logits：stripe s 的 `[R_tail, V]` FP32 分片 → 槽 s%2；组内计数式 flag 握手（ready → 消费 → 回压）。
2. 段2 AIV（与段1 组内流水重叠，滞后一个 stripe）按 `[rb, cb]` tile 从槽 s%2 读 logits 分片 → UB inDB（双缓冲 TQue）；同批搬入 grad/max/sum/idx/mask 行向量。
3. UB 计算链（FP32）：减给定行 max → Exp → 除给定行和 → 乘 grad（行系数）→ one-hot 行散射减（LSB-first 位图解码）→ 向量 Cast 舍入为 input dtype → outDB。
4. outDB → 2D `DataCopyPad` 写出 U 分片（GM）。
5. 末 stripe 消费完成 → **全参与屏障**（每 kernel 一次）。
6. 段3 AIC 统一任务映射：dgrad `U·weight`（K=V）写 `inputGradOut [BT,H]`；wgrad `U^T·input`（K=BT，isTransposeA）写 `weightGradOut [V,H]`；FP32 L0C 累加、fixpipe 单次舍入直写 GM 输出。
7. `End`，kernel 返回。

**高性能模式（mode=highPerf）**：无段1/无 logits 槽（workspace 仅 U）。段2 直接从 `softmaxOptional` GM 按 tile 读入（原样消费，不写回）；其余与省显存模式步骤 3-7 相同。

**数据流要点**：`softmaxOptional` 只读（workspace 中转语义，零输入写回，spec §4.3.2/疑点 5 设计自由度）；U 单一物化被 dgrad/wgrad 共读（对 U 的读覆盖 ≥2 遍 + 写 1 遍，带宽画像见 REQUIREMENTS §10.1，由 §4/§7 性能迭代 profiling 复核）；两输出互不依赖、与 U 只读依赖，段3 内任务无跨核依赖。

### 3.9 内存管理

**UB（AIV，Vector 段，TBuf 池复用：三段 UB 生命周期互斥，复用同一池）**：

| Buffer | 公式（字节） | 说明 |
| --- | --- | --- |
| inDB（logits/softmax tile，FP32） | 2 × rb × alignUp(cb,8) × 4 | 双缓冲（TQue bufferNum=2）；尾块行 pitch 按 32B 对齐 |
| outDB（U tile，FP16/BF16） | 2 × rb × alignUp(cb,16) × 2 | 双缓冲；写出前 Cast 完成 |
| 行向量辅助 | grad: rbe×4；max/sum: rbe×4×2（memSave）；idx: rbe×8（int64）；mask: ceil(rbe/8)+pad | 每 buffer 32B 对齐分配，合计 < 1KB |
| 标量/临时 | — | 行系数寄存器化；Div/Exp 内部 tmp 由 API 语义管理，预留余量 |

dtype 对 element size 的影响：FP32=4B（32B 对齐 = 8 元素）、FP16/BF16=2B（= 16 元素）、INT64=8B、INT32=4B、UINT8=1B；`cb` 的 8/16 整数倍约束即由 UB 侧行 32B 对齐推导（32B 为 DataCopy/UB 起址的硬对齐下限）。**与 BC-7 对齐分级的关系**：本算子行广播合轴后为 2 维（§3.5「行广播范式推导」），Broadcast 范式对齐分级取多维档 256B (REPEAT)（OneDim 128B/CACHE_LINE 档不适用）；32B 硬对齐为正确性下限，256B 分级为主路径性能准则——`cb=512` 主路径 FP32 行 2048B、FP16/BF16 行 1024B 均满足 256B 整数倍，尾列块与小 V 自适应块以 32B 下限承载（取舍论证见 §3.4 步骤 6）。AIC 侧（GEMM 段）UB 由 Matmul KFC 自管（tiling 内 `shareUbSize` 等，P-1 确认）；GEMM 段与 Vector 段生命周期互斥，共享同一 TBuf 池不冲突。

**L1 / L0A / L0B / L0C（AIC，Matmul 自管）**：`depthA1/depthB1`、`dbL0A/dbL0B/dbL0C`、`shareL1Size` 由 `MatmulApiTiling` 给出（`TCubeTiling` 字段）；L0C 为 C 累加面，约束 `baseM×baseN×4B ≤ 256KB`（如 128×256 FP32=128KB），由 GetTiling 保证，无需手工规划。3 个 Matmul 对象（fwd/dgrad/wgrad）在同核上的使用生命周期互斥（fwd 与 dgrad/wgrad 不同段），顺序 Init/复用，资源行为 P-1 确认。

**workspace（GM）**：`U = alignUp(BT×V×2, 32)`（inDtype 2B）；`logits 槽 = alignUp(2×R×V×4, 32)`（仅 memSave）。典型形态（BT=8192, V=16384）：U ≈ 256MB，logits 槽 ≈ 16MB（R=128），与 DESIGN_PREP §2.2 预算一致。U 无需清零（段3 读前全量写满；BT=0 路径不使用 U）。

**stack（标量元数据）**：`FlcegTilingData`（≈720B）经 `GET_TILING_DATA` 加载为 stack-resident；TCubeTiling 子结构以 stack 指针供 `Matmul::Init`（api-matmul 反模式：严禁 UB/L1 中转，否则 MPU 507015 异常）。

**double buffer 决策**：Vector 段 in/out 双缓冲（tile 间搬运-计算流水，TQue 自动事件配对，一批一 flag）；省显存 logits 槽 stripe 级双缓冲（段1/段2 组内流水衔接）；GEMM 段内部 dbL0* 由 GetTiling 给出。事件/flag 纪律：批量数据一次 Set/Wait，逐行/逐 tile 配对为性能反模式（api-datacopy 纪律）。

### 3.10 UB 容量验证

目标架构 UB 预算：DAV_3510 总 UB 248KB/核，向量可用按 248KB 估算（运行期经 `PlatformAscendC::GetCoreMemSize(CoreMemType::UB)` 动态获取，禁硬编码）。

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510（Ascend 950PR/950DT） | 248KB/核（动态获取） | 峰值（memSave，FP32 in + FP16 out 双缓冲）：2×16×512×4 + 2×16×512×2 + 行辅助(<1KB) + 余量 = 64KB + 32KB + ~1KB ≈ **97KB** | **97KB ≤ 248KB ✓**（余量 151KB） |
| DAV_3510（tile 扩满上限探测） | 248KB/核 | cb=1024：2×16×1024×4 + 2×16×1024×2 + ~1KB = 128KB + 64KB + ~1KB ≈ **193KB** | 193KB ≤ 248KB ✓（tile 扩满空间成立，性能迭代采用） |
| DAV_3510（AIC 侧 GEMM 段） | 248KB/核（段间复用同池） | Matmul KFC 自管（TCubeTiling `shareUbSize`/内部深度字段） | 与 Vector 段生命周期互斥、复用同池；**内部占用需 P-1 POC 确认**（KFC split-core 模式下 AIV 侧占用若存在，同池互斥仍成立） |

L0C 旁证：wgrad/fwd 的 base tile 面 `baseM×baseN×4B ≤ 256KB`（L0C 256KB/核）由 `MatmulApiTiling` 内建保证（tile 可缩：128×128 FP32=64KB 起，R-3 缓解项）。

核数：`GetBlockDim()`/平台接口动态获取（950PR PCIE 28 核 / Server 32 核，形态可变，禁写死）；段间任务映射按运行期核数分块。

若需更精确预算（KFC 模式下 Matmul 对 UB/L1 的实际占用、L2 行为），须通过平台文档或运行环境（容器 w30038782）在 P-1 POC 中实测确认，本节不引未经证实数字。
