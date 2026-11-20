# fused_linear_cross_entropy_loss_grad — 设计准备结论（DESIGN_PREP.md）

| 项 | 内容 |
|---|---|
| 版本 | v1.0（2026-11-20） |
| 任务 | A5（Ascend 950PR/950DT，DAV_3510）独立重新开发 · 场景一 design-prepare |
| 仓库/分支 | `/home/m00813309/gitcode/ops-nn-a5`，分支 `flceg-a5-redev`（HEAD 3aae9e08f，基于 master e03c2c959） |
| 事实来源 | `docs/REQUIREMENTS.md`（v1.0）、`docs/spec.yaml`（11-stage PASS，1.2.5R 通过）、容器 w30038782（Ascend950PR_958b，CANN 9.0.1 x86_64）头文件实测、ops-nn-a5 构建系统（build.sh/cmake/，只读）、仓内其他算子 arch35 接入先例（只读，非本算子）、`npu-arch` / `ascendc-tiling-design` / `ascendc-blaze-best-practice` skill |
| 信息边界声明 | **未读取本算子任何 op_kernel/op_host/op_api 实现代码**（REQUIREMENTS §9.4 硬约束）。仅提取了注册元数据（`IMPL_OP_OPTILING` 所在文件、def.cpp 的 AddConfig soc 列表、binary.json dtype 签名）用于工程接入设计。所有框架结论来自 CANN 头文件实测与仓内构建系统/其他算子先例。 |
| 供后续分段生成消费 | §1 路线结论（填写 DESIGN.md 1.1/3.1）、§2 模板选型与 TilingKey 基线（§3.2/§7/PLAN）、§3 API 表（§3.6/3.7）、§4 UB 预算（§3.10）、§5 工程接入（开发落地）、§6 风险（§5） |

---

## 1. 路线决策

### 1.1 目标架构（硬件实在论事实）

| 项 | 结论 | 证据 |
|---|---|---|
| 芯片号 | Ascend 950PR / Ascend 950DT（目标设备实测 `Ascend950PR_958b`） | REQUIREMENTS §2、LOG.md |
| 编译宏架构 | **DAV_3510**（`__NPU_ARCH__=3510`；构建系统 `SOC_TO_ARCH[ascend950]=3510`；仓目录简称 arch35；`__DAV_C310__` ≡ `NpuArch::DAV_3510`，不可按数值推断） | 仓库 build.sh L22-23、npu-arch skill |
| 构建短名 | `ascend950`（`bash build.sh --soc=ascend950`）；构建内部 SocVersion 值 `ascend950pr_9599` | build.sh、cmake/func.cmake L646-647 |
| 关键 Buffer | UB 248KB/核、L0C 256KB/核、BT 4KB（相对 A2：192/128/1KB 增强） | npu-arch skill（950 白皮书） |
| Cube/Vector | Cube 原生 FP16/BF16 MMAD（FP32 累加）；Vector = **SIMD-Regbase + SIMT**（MemBase 风格代码可兼容编译） | npu-arch skill |
| 运行环境 | docker 容器 w30038782（cann:9.0.1-950-ubuntu22.04-x86_64），访问 `bash /tmp/opencode/npu_ssh.sh -e "docker exec w30038782 bash -c '...'"`，容器内先 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` | REQUIREMENTS §2 |

### 1.2 算子计算形态判定

- spec `op.paradigms = [Contraction, Broadcast, ScatterUpdate, MaskPredicate, NumericalStable, FusedComposite]`，`paradigm_groups` 仅含一条 `kind: fusion`（无 combination 分区）。
- 主计算形态：**MatMul 类融合算子（Contraction 主导）** —— 省显存模式 3 个 GEMM（fwdGemm `input·weight^T`、dgradGemm `U·weight`、wgradGemm `U^T·input`）+ Vector 链（max-shift exp / 归一化 / 广播乘 / 逐行 one-hot 散射减）；高性能模式无 fwdGemm（P 直通）。
- 按 designer 路线决策树：目标架构 DAV_3510 但算子类型为 MatMul 类（非 vector 类）→ GEMM 段默认非 RegBase 路线；Vector 段按通用 SIMD/MemBase 兼容路线（RegBase 优化备选）。

### 1.3 候选路线评估（GEMM 段）

| 路线 | 可达性证据 | 结论 |
|---|---|---|
| **A. Blaze/tensor_api（ops-tensor）** | ① 容器 CANN 9.0.1 全树 `find *blaze* / *tensor_api*` 无结果（见附录 A-1）；② ops-nn-a5 构建体系（build.sh/cmake/）grep `blaze/tensor_api/ops-tensor` 零引用；③ Blaze skill 合同要求 `<project-root>/ops-tensor/` 源码根，本工程与容器均不存在 | **不可达，不采纳**（引入需自行 vendor 源码 + 构建接入，无仓内先例，风险与工作量不可控；不满足证据认识论） |
| **B. 直调 MMAD（`kernel_operator_mm_intf.h`，CMCT 手写）** | 容器内 `asc/include/basic_api/kernel_operator_mm_intf.h` 存在（附录 A-2）；仓内 950 纯 GEMM 旗舰算子（mat_mul_v3/gemm_v3/transpose_batch_mat_mul）全走此路线（arch35 手写 kernel + `matmul/common/cmct/` 基建） | **后备路线**（性能上限最高，但 3 个 GEMM 全手写 + 确定性/尾块自管，工作量为路线 C 的数倍；首版不采用，性能不达标时按迭代升级） |
| **C. 标准 `AscendC::Matmul` 高阶 API（KFC 路径）+ `MatmulApiTiling`（选定）** | ① 容器 `asc/include/adv_api/matmul/matmul_intf.h` L17-21：`__NPU_ARCH__ == 2201 \|\| 3510` 明确路由 KFC（`impl/adv_api/detail/kfc/kernel_kfc.h`，附录 A-3）；② `SetTensorA(gm, isTransposeA)` / `SetTensorB(gm, isTransposeB)` 签名实测（`matmul_impl_base.h` L103-115，附录 A-4）——wgrad 的 `U^T·input` 直接用 `isTransposeA=true` 表达，无需物化转置；③ host 侧 `matmul_tiling` 命名空间 `MatmulApiTiling::SetShape(m,n,k) + GetTiling(TCubeTiling&)` 实测（附录 A-5）；④ K 维单 tile 固定序 FP32 L0C 累加，天然满足 spec determinism（无原子归约） | **最终路线（GEMM 段）** |

### 1.4 Vector 段路线

- **基线：经典 MemBase 兼容 API**（`AscendC::Exp` / `AscendC::Div` / `DataCopy` 等，容器内实测存在，附录 A-6/A-7）。依据：DAV_3510 兼容 MemBase 风格（npu-arch）；本算子 Vector 段为带宽型负载（`[BT,V]` 流式 elementwise + 每行 1 元素标量修正），API 风格对带宽影响小。
- **性能优化备选：RegBase/`__VEC_SCOPE__`**（仓内 arch35 向量算子先例：`loss/cross_entropy_loss_grad/op_kernel/arch35/*` 使用 `__VEC_SCOPE__` + `ascendc/host_api/tiling/template_argument.h`）。逐行 one-hot 散射修正（每行仅 1 个位置减 update）在 RegBase/SIMT 下以标量寻址实现成本最低；MemBase 兼容层同样可实现（行内偏移写）。§3 设计时定，基线不阻塞。
- 省显存模式 softmax 重建为**逐元素 + 行广播**（max/sum 由上游 all-reduce 给定，spec anti_pattern 明确禁止本地重算 max/sum），**不需要** Softmax 归约类高阶 API。

### 1.5 最终路线结论（供 DESIGN.md §3.1 直接承接）

> **A5 实现路线 = 标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 KFC 路径）承载全部 3 个 GEMM + 经典 MemBase 兼容 Vector API（Exp/Div/标量修正）承载非 GEMM 链路；单 kernel 入口内部三段编排；host 侧 `MatmulApiTiling` + 自研 vector tiling 组合。Blaze/tensor_api 因目标环境与构建体系均无源不可达（不采纳）；直调 MMAD 为后备性能升级路线。未选择路线仅作备选说明，不得覆盖最终路线。**

### 1.6 关键待验证项（POC，进入 §3 前必须闭合）

| # | 项 | 验证方式 |
|---|---|---|
| P-1 | `AscendC::Matmul` 在 3510 KFC 路径下的 kernel 侧用法组合（`SPLIT_CORE_CUBE/SPLIT_CORE_VEC/ASCENDC_MATMUL_AICORE` 宏组合 → `MatmulImpl/MatmulClient/MatmulServiceAux` 的选择逻辑，见 `matmul_intf.h` L28-120）：最小 GEMM kernel 在 ops-nn 构建体系（asc_opc）下编译通过 + 单测跑通 | 容器内最小 POC kernel + `build.sh --soc=ascend950` |
| P-2 | def 950 配置的 `ExtendCfgInfo`（`opFile.value`/`softsync.flag`，仓先例：transpose_batch_mat_mul 950 用 `opFile.value`，gemm_v3 用 `softsync.flag=true`）对 950 kernel 装载/同步的实际要求 | POC 构建 + aclnn 运行 |
| P-3 | KFC 模式下 Cube/Vector 协同（softsync）与本算子"GEMM→Vector→GEMM"段间全核同步的编排方式 | POC + 仓先例走查 |

---

## 2. Kernel 模板选型与 TilingKey 划分基线

### 2.1 命中范式与模板路由

- 命中 `ascendc-tiling-design` 分类体系：**MatMul 矩阵乘类**（融合变体：GEMM + elementwise/broadcast prologue/epilogue + 逐行 scatter 更新）。§3 生成时**必须先读** `references/matmul/patterns.md`（平台路由）；Vector 子段参照 Broadcast/Elementwise 通用要素。
- spec `composition.primitives` 全链（省显存模式 7 个 primitive，高性能模式 3 个）为设计分解的唯一真值；`fusable_groups` 声明全链可纵向融合。

### 2.2 Kernel 组织形态（基线）

- **单一 kernel 入口**（registry-invoke 每次调用一个 kernel）：`__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(...)`，仓先例形态（transpose_batch_mat_mul arch35 入口，附录 A-8）。
- **内部三段编排（段间全核同步，softsync/SyncAll 由 §3 + POC 定）**：
  1. 省显存模式 prologue：fwdGemm（`input[BT,H]·weight^T[H,V] → logits[BT,V]`，C=FP32）——**按 BT-tile 分块产出，不物化全量 logits**，tile 级双缓冲 workspace；
  2. Vector 段（两模式共享）：读 softmax（高性能）或 logits tile（省显存）→ 行广播乘 grad → one-hot 行散射减 → **U 物化为 GM `[BT,V]`，dtype=input dtype（FP16/BF16）**；
  3. 双反向 GEMM：dgradGemm `U[BT,V]·weight[V,H]`（K=V）与 wgradGemm `U^T[V,BT]·input[BT,H]`（**K=BT 大 K 规约**，`SetTensorA(U, isTransposeA=true)` 直接表达转置，U 单一物化两用，零额外转置搬运）。
- **确定性策略（spec determinism）**：两 GEMM 均只按 M/N 切多核、**K 维不跨核切分**（单 tile 内 K 循环固定序 FP32 L0C 累加，`accumulation_order: tree` 的固定切分+固定序实现；禁用 enAtomic 原子归约）；输出前仅一次 FP32→FP16/BF16 舍入（spec `fp32_intermediate_and_accumulator`）。
- **workspace 模型**：U 全量 `2·BT·V` 字节（FP16/BF16）+ logits tile 双缓冲 + 少量辅助；host `GetWorkspaceSize` 动态计算。典型形态（BT=8192, V=16384）：U ≈ 256MB，logits 双缓冲按 tile（如 16×V）仅 ~MB 级。
- Tiling 通用四要素（多核切分/UB 切分/Buffer 规划/分支覆盖）与 **UB 复用与扩满原则**（生命周期不重叠的 buffer 复用同一 TBuf、tile size 在 UB 上限内尽量用满）由 §3 按 `ascendc-tiling-design` 展开核算。

### 2.3 TilingKey 划分基线（数量 + 维度）

模板参数机制：**`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL`**（`utils/tiling/template_argument.h`，容器实测存在；仓 arch35 先例用法见 `loss/cross_entropy_loss_grad/op_kernel/arch35/cross_entropy_loss_grad_tiling_key.h`：`ASCENDC_TPL_UINT_DECL/UINT_SEL/ARGS_DECL/ARGS_SEL/SEL`）。**禁止** `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`（自研 tiling 数据一律 plain struct，仓 arch35 先例：`alignas(8) struct {...}`；CANN 自有的 `TCubeTiling`（BEGIN_TILING_DATA_DEF 定义）仅作为被消费的库结构组合引用，不属于自研代码使用废弃宏）。

| TilingKey 维度 | 取值 | 是否模板化 | 依据 |
|---|---|---|---|
| mode | highPerf / memSave | **是（2）** | 省显存模式多 fwdGemm+重建 prologue，`if constexpr` 分支；host tiling func 按 softmaxOptional 是否为空设置 |
| input dtype | fp16 / bf16 | **是（2）** | `Matmul<A_TYPE,B_TYPE,C_TYPE>` 模板参数必须编译期确定；U 物化 dtype 随之 |
| maskedTarget dtype | int64 / int32 | **是（2）** | LocalTensor<T> 类型编译期确定；两 dtype kernel 侧无算术差异（仅位宽读取） |
| targetMask dtype | bool / uint8 | 否 | 同为 1 字节位图（LSB-first bit 解包），运行时统一处理；A2/3 binary.json 双签名并存（8 bin），A5 def 声明保持同集 |
| 尾块/非对齐（V%H、BT%tile、H<16） | - | 否 | 运行时 tiling 参数 + matmul API 尾块能力 |
| BT=0 空 tensor / V<128 / labelSmoothing≠0 | - | 否 | BT=0：tiling/kernel 跳过直写 weightGradOut=0；V<128 与 labelSmoothing≠0 由 op_api 参数校验拦截（161002，A2/3 既有逻辑不动，A5 自动继承） |

**TilingKey 基线 = 2 × 2 × 2 = 8**（mode × input-dtype × maskedTarget-dtype）。收敛空间：若 §3 将 maskedTarget 统一按 int64 语义读取（int32 输入先零开销扩展），可降为 4；基线按 8 规划，§3 评审定稿。
**iteration_count 推演**：TilingKey=8 ≥ 7 → **iteration_count = 3**（PLAN.md 按此划分，与 DESIGN.md §7 一致）；若收敛为 4 → iteration_count=2。

### 2.4 host tiling 计算基线

- GEMM 段：`matmul_tiling::MatmulApiTiling`（`SetShape(m,n,k)` + `GetTiling(TCubeTiling&)`）逐 GEMM 计算（dgrad/wgrad/fwd 共 3 份 TCubeTiling）；平台参数（核数/UB/L0C）经 `platform_ascendc::PlatformAscendC`（`TilingContext::GetPlatformInfo()`，容器实测 tiling_context.h L438）获取，**禁止硬编码**。
- Vector 段与全局编排（U tile 尺寸、核间任务映射、mode/key 设置、workspace 尺寸）自研，plain struct 输出。
- A5 tiling 数据总预算估算：3×TCubeTiling（每份约 45 个 int32 字段 ≈ 190B）+ vector/编排参数 ≈ **700B 级**，须 ≤ 共享注册的 `max_tiling_data_size`（默认 2048B；见 §5.3 决策点 D-2）。

---

## 3. API 验证记录

> 验证环境：容器 w30038782（CANN 9.0.1，x86_64），路径前缀 `$CANN = /usr/local/Ascend/cann-9.0.1`；头文件路径 `x86_64-linux/asc/include/...` 与 `asc/include/...`（符号链接树，编译器内置解析，见附录 A-0）。逐项命令与输出摘录见附录 A。

| # | API / 机制 | 状态 | 容器路径（相对 $CANN） | 关键签名 / 约束（实测） | 用途 |
|---|---|---|---|---|---|
| V-1 | `AscendC::Matmul`（matmul_intf.h） | **已验证存在**；用法组合 **待验证（P-1 POC）** | `x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h` | 3510 路由 KFC（L17-21 条件编译）；模板 `Matmul<A_TYPE,B_TYPE,C_TYPE,BIAS_TYPE,MM_CFG,MM_CB,MATMUL_POLICY>` → `MatmulImpl/MatmulClient/MatmulServiceAux` 按宏组合选择 | 3 个 GEMM |
| V-2 | `SetTensorA/B`（transpose 支持） | **已验证** | `x86_64-linux/asc/impl/adv_api/detail/matmul/matmul_impl_base.h` L103-115 | `SetTensorA(const GlobalTensor<SrcAT>&, bool isTransposeA=false)`；`SetTensorB` 同构；另有 LocalTensor/标量重载 | wgrad `U^T·input` 转置表达 |
| V-3 | `SetBias` / `Iterate` / `IterateAll` / `End` | **已验证存在**（IterateAll 见 matmul_impl.h L61-130；细粒度 Iterate 调用面 POC 确认） | 同上 impl 目录 | `IterateAll(gm, enAtomic=0,...)` / `(ubCmatrix,...)`；**禁用 enAtomic**（确定性） | GEMM 迭代 |
| V-4 | `matmul_tiling::MatmulApiTiling` | **已验证** | `x86_64-linux/asc/include/tiling/matrix/matmul_tiling.h` + `matmul_tiling_base.h` | `SetShape(m,n,k)`、`GetTiling(optiling::TCubeTiling&)`、`SetMatmulConfigParams(...)`、`SetFinalTiling(...)`（CANN 9.x 新 API 形态，无 8.x 的 SetATile/SetBTile） | host GEMM tiling |
| V-5 | `optiling::TCubeTiling` | **已验证** | `x86_64-linux/asc/include/tiling/matrix/matmul_tilingdata.h` | 字段：M/N/Ka/Kb/singleCoreM,N,K/baseM,N,K/depthA1,B1/stepM,N/isBias/iterateOrder/shareMode,Size/dbL0A,B,C/LayoutInfo*（CANN 自有 BEGIN_TILING_DATA_DEF 基建，我方仅消费） | GEMM tiling 数据 |
| V-6 | `ASCENDC_TPL_ARGS_DECL/SEL`、`ASCENDC_TPL_UINT_DECL/SEL` 等 | **已验证** | `x86_64-linux/asc/include/utils/tiling/template_argument.h`（`ascendc/host_api/tiling/template_argument.h` 同源） | 支持 UINT/FORMAT/BOOL/TILING_STRUCT/KERNEL_TYPE/DETERMINISTIC/SHARED_KERNEL_TYPE 选择器；仓先例用法完备 | TilingKey 模板分发 |
| V-7 | `AscendC::Exp` | **已验证** | `x86_64-linux/asc/include/basic_api/kernel_operator_vec_unary_intf.h` L86 | `Exp(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint64_t mask[], ...)`，模板 `isSetMask/ExpConfig` | 省显存模式 softmax 重建 |
| V-8 | `AscendC::Div` | **已验证** | `x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h` | 二元向量除（LocalTensor 系） | softmax 归一化（÷sumExp） |
| V-9 | `AscendC::Mul/Sub` 及 DataCopy 族 | **已验证存在**（basic_api 通用接口层，仓 arch35 kernel 普遍使用） | `x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h` 等 | 通用；广播经行向量复制/broadcast 布局实现（§3 细化） | 广播乘/减 |
| V-10 | `TilingContext::GetPlatformInfo()` | **已验证** | `$CANN/include/exe_graph/runtime/tiling_context.h` L438 | 返回 `fe::PlatFormInfos*` → `platform_ascendc::PlatformAscendC` → `GetCurNpuArch()`/`GetCoreNumAiv()`/`GetCoreMemSize()` | host 运行期 soc 分发 + 平台参数 |
| V-11 | `kernel_operator_mm_intf.h`（直调 MMAD） | **已验证存在** | `x86_64-linux/asc/include/basic_api/kernel_operator_mm_intf.h` | 仅列后备路线可用性 | 路线 B 备选 |
| V-12 | `__VEC_SCOPE__` / RegBase 向量域 | **已验证存在**（仓先例普遍使用） | 仓内 `loss/cross_entropy_loss_grad/op_kernel/arch35/*.h` | RegBase/SIMT 编程域 | Vector 段优化备选 |
| V-13 | Softmax 高阶 API | 不需要 | `x86_64-linux/asc/include/adv_api/softmax/` | max/sum 由上游给定，重建为逐元素+行广播（spec AP-004 禁本地重算 max），不引入归约类 Softmax | — |

**未验证清单（全部纳入 POC/开发迭代）**：P-1（Matmul KFC 用法组合与 asc_opc 编译）、P-2（def 950 ExtendCfgInfo 语义）、P-3（段间同步编排）、V-3 细粒度 Iterate 尾块调用面。除此之外无待验证 API。

---

## 4. UB 预算依据

### 4.1 硬件事实（DAV_3510，运行时必须动态获取，禁止硬编码）

| Buffer | 容量 | 获取方式 |
|---|---|---|
| UB | **248KB/核** | `PlatformAscendC::GetCoreMemSize(CoreMemType::UB)` |
| L0C | **256KB/核**（GEMM C 累加面：如 128×256 FP32=128KB / 256×128 FP32=128KB；wgrad tile 面积受此约束） | 同上（L0C） |
| L1 | matmul tiling 自管（depthA1/depthB1/shareL1Size） | TCubeTiling 字段 |
| BT buffer | 4KB | — |
| 对齐 | 32 字节对齐惯例（CANN 通用约定，REQUIREMENTS §8.2） | — |

### 4.2 Vector 段块预算示意（§3.10 逐项核算的基线输入）

以 softmax 读块 `[BT_tile=16, V_tile=512]` FP32 双缓冲 + U 写块 FP16 双缓冲估算：
- inUB（softmax/logits FP32）：2 × 16×512×4B = 64KB
- outUB（U FP16/BF16）：2 × 16×512×2B = 32KB
- 辅助（grad/max/sum/mask/target 行向量 + one-hot 标量修正）：<8KB
- 合计 ≈ 104KB ≤ 248KB ✓（余量供 tile 扩满，UB 复用与扩满原则：阶段 1/2/3 的 UB buffer 生命周期不重叠，复用同一 TBuf 池）

### 4.3 性能优化基线（分段生成必须承接）

- 核数动态获取（`GetBlockDim()` / 平台接口），**禁止写死核数**（950PR PCIE 28 核 / Server 32 核，形态可变）；
- 内存层次利用：GM↔UB 分块流式、L0C FP32 累加、U 单一物化双 GEMM 复用（避免 `[BT,V]` 二次物化）；
- 流水线：段间/tile 间双缓冲（DB）、事件同步（softsync/SyncAll/BufferID 机制），fwdGemm→Vector 按 BT-title 流水衔接（省显存模式不物化全量 logits 即由此而来）；
- 两 GEMM（dgrad `[BT,H]` 与 wgrad `[V,H]`）任务形状不同，多核任务映射需负载均衡核算（§3.2/§3.4）。

---

## 5. 工程接入方案（ascend950 构建接入 + 代码隔离）

### 5.1 框架机制结论（证据链）

1. **kernel 按 soc 分发源码**：`op_kernel/CMakeLists.txt` 中 `add_kernel_sources(KERNEL_SRC arch35/{op}.cpp COMPUTE_UNITS ascend950 ...)`；无匹配块的 soc 走默认源（`{op_name}.cpp`）。仓先例：gemm_v3 / mat_mul_v3 / batch_mat_mul_v3 / quant_batch_matmul_v3（apt 整改 commit 312374c87 统一为 `op_kernel/arch35/{op}.cpp` 命名）。
2. **host tiling 按 soc 分发源目录**：`op_host/CMakeLists.txt` 的 `add_modules_sources(... COMPUTE_UNIT <cu-list> TILING_DIR <dir-list>)` 按当前构建 soc 经 `find_value_by_key` 选取 tiling 目录（cmake/func.cmake L437-474）：`TILING_DIR=""` 仅编译 `op_host/*_tiling*.cpp`（根目录，A2/3）；`TILING_DIR=arch35` 同时编译根目录与 `op_host/arch35/*_tiling*.cpp`（**注意：根目录 A2/3 tiling 在 950 构建中也会被编译**，见 5.3 D-1）。
3. **tiling 注册唯一性（硬约束）**：`IMPL_OP_OPTILING(op_type)`（`register/op_impl_registry.h` L158-159）每算子全局注册**一个** tiling func，**框架无 per-soc tiling 注册 API**（头文件全文实测）；且 tiling 目标库 `ophost_${PKG_NAME}_tiling_obj` 为整包单库（非 per-soc）。仓内多 soc 算子（mat_mul_v3）均以"单一注册 tiling func 内部运行期 soc 分支 + op_tiling/arch35 分类实现"承载。
4. **def 注册 per-soc**：def.cpp 中 `this->AICore().AddConfig("ascend950", aicConfig)` 逐 soc 注册（本算子现状仅 ascend910b/ascend910_93，实测）。
5. **binary.json 生成闭环**：`--soc=ascend950` 构建按 def（无 config 时）或既有 binary.json（self config）生成 kernel 二进制与 `build/binary/ascend950/gen/{op}/{op}_binary.json`，拷贝至发布目录（gen_ops_info.cmake L362）；A2/3 的 8 个 dtype 签名 bin（fp16/bf16 × int32/int64 × bool/uint8，实测 ascend910b binary.json）即由该流程产出后入库。
6. **op_api/aclnn 层与 soc 无关**：`ACLNNTYPE aclnn_exclude` 模式下 op_api（两段式接口 + 参数校验）为通用层，**零改动自动覆盖 950**。

### 5.2 文件布局（三类边界：新增独立 / 最小注册修改 / 完全不动）

| 类别 | 文件 | 内容 |
|---|---|---|
| **新增（A5 独立，全新设计）** | `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp` | kernel 入口（`__global__ __aicore__`）+ TPL 模板实例化（ASCENDC_TPL_SEL） |
| | `op_kernel/arch35/flceg_tiling_key.h`（或按仓命名 `{op}_tiling_key.h`） | TilingKey/TPL 声明（ASCENDC_TPL_ARGS_DECL，引用 `ascendc/host_api/tiling/template_argument.h`） |
| | `op_kernel/arch35/flceg_tiling_data.h` | plain struct tiling 数据（含 3×TCubeTiling 组合 + vector/编排参数） |
| | `op_kernel/arch35/flceg_stage_*.h`（fwd_gemm / vector / dgrad_wgrad，§3 定稿拆分） | 三段实现（Matmul 对象、Vector 链、同步），全部新文件 |
| | `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp/.h` | A5 tiling 实现（MatmulApiTiling ×3 + vector tiling + workspace 计算 + SetTilingKey/SetBlockDim） |
| | `op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json` | 950 构建产物入库（构建后提交） |
| | `tests/ut/...`（A5 UT，测试阶段规划） | arch35 tiling/kernel UT |
| **最小注册修改（共享文件，非实现逻辑）** | `op_host/fused_linear_cross_entropy_loss_grad_def.cpp` | 仅新增一个 `OpAICoreConfig aic950` 块 + `AddConfig("ascend950", aic950)`（含 950 先例所需的 `ExtendCfgInfo("opFile.value"/"softsync.flag")`，P-2 定稿）；**不触碰既有 910b/910_93 注册与任何 Attr/IO 声明** |
| | `op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp` | **仅**在已注册 tiling 入口函数开头加运行期分发（`GetPlatformInfo→GetCurNpuArch()==DAV_3510 → return A5 入口`，非 #ifdef、非编译分支；A2/3 路径零改动）——见 D-1 决策点 |
| | `op_host/CMakeLists.txt` | 增加 `COMPUTE_UNIT/TILING_DIR` 配对（"ascend910b;ascend910_93"→"" 与 "ascend950"→"arch35"） |
| | `op_kernel/CMakeLists.txt`（新建） | 块1：`add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93)`（缺省参数=现状默认，SIMPLIFIED_KEY 缺省 "0"）；块2：`add_kernel_sources(KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp COMPUTE_UNITS ascend950 SIMPLIFIED_KEY None AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")`（选项对齐仓 950 GEMM 先例；ENABLE_CV_COMM_VIA_SSBUF 按 P-3 结论决定） |
| **完全不动** | `op_host/op_api/*`（aclnn 两段式、参数校验、错误码）、`op_host/fused_linear_cross_entropy_loss_grad_tiling.h`（A2/3 tiling 结构）、`op_kernel/fused_linear_cross_entropy_loss_grad*.cpp/.h`（A2/3 kernel 全部）、`op_host/config/ascend910b/*`、`op_host/config/ascend910_93/*`、`examples/*`、A2/3 UT | 能力一致性由共享 op_api 层保证 |

### 5.3 决策点（需主 Agent/用户确认）

| # | 决策点 | 方案与依据 |
|---|---|---|
| D-1 | **A2/3 tiling.cpp 的 3 行运行期分发 vs 严格零触碰** | 框架证据（5.1-3）表明：单注册约束下，A5 tiling 要被调用，唯一确定性机制是已注册入口内部的运行期 soc 分支（mat_mul_v3 同款模式）。**推荐：接受最小运行期分发修改**（非 #ifdef，A2/3 行为零变化，满足 §9.3 字面与隔离精神；REQUIREMENTS §9.1 "不修改 A2/3 既有实现文件"按"实现逻辑零改动+最小分发桩"口径豁免）。**备选（严格零触碰）**：不可行——重复 IMPL_OP_OPTILING 的胜负由链接序决定（非确定性），必须放弃。若主 Agent 不接受分发桩，则需将本算子改为"def 级双算子注册"（改变对外契约，违反任务约束 3），同样不可行。 |
| D-2 | 共享 tiling 注册的 `max_tiling_data_size` | A2/3 注册值未知（不可读实现），默认 2048B。A5 tiling 数据估算 ≈700B，基线假设成立；若 POC/构建发现注册值 < A5 需求，需在同一注册语句调整 size（同属最小注册修改口径），在 §3 核算后回填。 |
| D-3 | def 950 块的 dtype 声明集 | A2/3 binary.json 实测含 targetMask `bool`+`uint8` 双签名（8 bin）。A5 def 950 块须声明**同集**（bool+uint8、int32+int64、fp16+bf16），保证 aclnn 层能力与 A2/3 完全一致；kernel 侧统一按 1 字节位图处理不分模板。 |

### 5.4 构建与验证命令（容器内）

```bash
# 0) 仓库同步至容器可达路径（主 Agent/dev 阶段落实；容器 /home/w30038782 已挂载）
# 1) A5 构建（生成 950 kernel 二进制 + binary.json）
bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad
# 2) binary.json 入库：拷贝 build 产物至 op_host/config/ascend950/
# 3) A2/3 回归（隔离性验收）：910b/910_93 构建前后 kernel 二进制与 binary.json diff 为空
bash build.sh --pkg --soc=ascend910b,ascend910_93 --ops=fused_linear_cross_entropy_loss_grad
# 4) POC（P-1~P-3）先行：最小 GEMM kernel 走通 asc_opc 编译 + aclnn 运行
```

### 5.5 host 层边界结论（回答任务 5 的"tiling/def 隔离 or 复用"）

- **op_api/aclnn/infershape/参数校验**：完全复用（共享通用层，零改动），950 能力自动继承；
- **def**：共享文件最小注册修改（AddConfig 950 块）；
- **tiling**：A2/3 实现（根目录文件）零逻辑改动 + 3 行运行期分发桩；A5 tiling 全部在新目录 `op_host/arch35/`（复用 CANN `MatmulApiTiling` 库——库结构非 A2/3 实现文件，无隔离冲突；不依赖 mat_mul_v3 的 tiling 模块，A2/3 的 `DEPENDENCIES mat_mul_v3` 声明保持不动仅供其自身使用）；
- **kernel**：物理隔离 `op_kernel/arch35/`，与 A2/3 文件零共享、零 #ifdef。

---

## 6. 关键风险与缓解

| # | 风险 | 等级 | 缓解 |
|---|---|---|---|
| R-1 | `AscendC::Matmul` KFC 路径在 ops-nn 构建体系下的用法组合未验证（P-1/P-2/P-3） | **高** | 进入 §3 前强制 POC 闭合；POC 失败即启动后备路线 B（直调 MMAD，`kernel_operator_mm_intf.h` 已验证存在）；DESIGN.md §3.7 中相关 API 保持"待验证"状态直至 POC 通过 |
| R-2 | grad_weight 大 BT（万级 K）规约精度：FP32 累加误差随 K 线性累积 + 输出单次舍入，须满足 bf16 容差（max_abs 1.0 / ratio 0.99，fp16 0.1/0.99） | 高 | K 维不跨核切分 + L0C FP32 固定序累加 + 单次舍入（§2.2）；ST 覆盖 BT=8192+（spec boundary 已含）+ spec §4.5 大 BT 用例；若超限按 ops-precision-standard 流程上报，不得擅放宽 |
| R-3 | L0C/UB 资源约束：wgrad tile 面（L0C 256KB）与 vector 块（UB 248KB）竞争 | 中 | §3.10 逐项核算表（UB 预算 ≤248KB、L0C tile 面 ≤256KB）；tile 可缩（128×128 FP32=64KB 起）；MatmulApiTiling 自动适配单核 tile |
| R-4 | 超长 V 维（128K 级词表分片）下 dgrad GEMM K=V 大 K 与 U 物化访存（`[BT,V]` 读写 ≥3 遍） | 中 | U 单一物化双 GEMM 复用（无二次物化）；分块流式 + DB；HBM 带宽 1.6/1.4TB/s 承载（§10.1 画像）；§7 性能迭代中 profiling 复核 |
| R-5 | 两模式分支正确性（softmaxOptional 极性/AP-004 禁本地 max 重算/mask 位图 LSB-first 语义） | 中 | TilingKey mode 维度模板隔离（`if constexpr`）；spec extreme_inputs（targetMask 全 0/全 1、NaN 传播、fp16 上溢边界）逐条落 ST；§12 疑点 3 极性结论为准 |
| R-6 | 与 A2/3 共用层的隔离回归：新增 CMakeLists/def 修改影响 910b/910_93 构建 | 中 | 5.4-3) 双 soc 回归构建 + binary diff 为空作为隔离验收项；块1 缺省参数与现状默认严格一致 |
| R-7 | host 分发决策点 D-1/D-2/D-3 未确认前推进 | 中 | 本文档上报主 Agent；D-1 分发桩方案为框架唯一确定性机制（证据见 5.1-3），建议随 CP 评审一并确认 |
| R-8 | 空 tensor（BT=0）：weightGradOut `[V,H]` 须全 0（对 0 行求和），inputGradOut `[0,H]` 空 | 低 | tiling 拦截短路：kernel 直写 0（或 Vector 清零路径）；ST boundary 用例（spec 已含） |
| R-9 | 确定性（spec determinism required）：任何隐式原子/乱序合并 | 低 | 设计级排除（禁 enAtomic、K 不跨核、固定序合并）；UT/ST 双跑一致性抽查 |

---

## 7. 难度评估

- **级别：Level 4（复杂计算流水线）**，预估开发周期 **5-8 天**（不含 POC 与 ST）。
- 依据：① 3 个 GEMM + 多段 Vector 纵向融合（spec FusedComposite 全链 7 primitive）；② 双模式（语义分叉）；③ 大 K 规约 + 确定性约束；④ host 框架分发改造（本仓首例"共享 tiling + 隔离分发"，无现成先例，需 POC 铺垫）；⑤ 精度风险面（规约型输出）。
- 迭代划分：**iteration_count = 3**（TilingKey 基线 8 ≥ 7，按规则强制），建议：迭代1 = POC + 单模式（高性能）单 dtype 链路打通；迭代2 = 省显存模式 + 全 dtype/maskedTarget 组合 + 双 GEMM 完整；迭代3 = 精度大 BT 用例 + 性能（tile 扩满/流水/RegBase 优化）+ A2/3 回归与入库。与 DESIGN.md §7 保持同一划分。

---

## 附录 A：API 验证证据日志（容器 w30038782 / CANN 9.0.1 实测）

> 访问方式：`bash /tmp/opencode/npu_ssh.sh -e "docker exec w30038782 bash -c '...'"`，容器内 source `/usr/local/Ascend/ascend-toolkit/set_env.sh`。

**A-0 头文件树结构**
```
$CANN/x86_64-linux/asc/include/{adv_api, basic_api, tiling, utils, ...}   # 设备侧实现树（impl/ 位于同根）
$CANN/x86_64-linux/asc/impl/adv_api/detail/{matmul, kfc}/...             # Matmul 实现（KFC）
$CANN/asc/include/... -> 与 x86_64-linux/asc/include 同构符号链接树（无 impl/）
$CANN/include/{exe_graph, register, graph, ...}                          # host 侧框架头
```

**A-1 Blaze/tensor_api 不可达**
```
$ find $CANN -maxdepth 4/5 -iname "*blaze*" -o -iname "*tensor_api*"   →  无结果
$ grep -ri "blaze|tensor_api|ops-tensor" ops-nn-a5/{build.sh,cmake/,CMakeLists.txt}  →  无匹配
```

**A-2 直调 MMAD 存在**
```
$ ls $CANN/x86_64-linux/asc/include/basic_api/  →  kernel_operator_mm_intf.h（及 gemm/fixpipe/data_copy 等）
```

**A-3 Matmul 3510 → KFC 路由（matmul_intf.h L17-21）**
```
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201 || __NPU_ARCH__ == 3510)
#include "../../impl/adv_api/detail/kfc/kernel_kfc.h"
#else
#include "include/adv_api/matmul/matmul.h"
#endif
```

**A-4 SetTensorA/B transpose 签名（matmul_impl_base.h L103-115）**
```
__aicore__ inline void SetTensorA(const GlobalTensor<SrcAT>& gm, bool isTransposeA = false);
__aicore__ inline void SetTensorB(const GlobalTensor<SrcBT>& gm, bool isTransposeB = false);
template <class T> __aicore__ inline void SetTensorA(const LocalTensor<SrcAT>& leftMatrix, bool isTransposeA = false);
__aicore__ inline void SetTensorB(const LocalTensor<SrcBT>& rightMatrix, bool isTransposeB = false);
（另有 SetBias / SetTensorA(标量) 重载；IterateAll 见 matmul_impl.h L61-130）
```

**A-5 MatmulApiTiling（tiling/matrix/matmul_tiling.h / matmul_tiling_base.h）**
```
class MatmulApiTiling : public MatmulApiTilingBase {
    int64_t GetTiling(optiling::TCubeTiling &tiling) override;   // host 侧 tiling 结构
    int64_t GetTiling(AscendC::tiling::TCubeTiling &tiling) override;
};
# 基类：virtual int32_t SetShape(int32_t m, int32_t n, int32_t k)；void SetMatmulConfigParams(...); void SetFinalTiling(...)
# TCubeTiling 字段（matmul_tilingdata.h）：M/N/Ka/Kb/singleCoreM,N,K/baseM,N,K/depthA1,B1/stepM,N/isBias/iterateOrder/shareMode,Size/dbL0A,B,C/LayoutInfo*
```

**A-6 Exp（basic_api/kernel_operator_vec_unary_intf.h L72-87）**
```
/* Exp Level 0 */
template <typename T, bool isSetMask = true, const ExpConfig& config = DEFAULT_EXP_CONFIG>
__aicore__ inline void Exp(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint64_t mask[], ...)
```

**A-7 Div（basic_api/kernel_operator_vec_binary_intf.h）**
```
$ grep -l "__aicore__ inline void Div" basic_api/  →  kernel_operator_vec_binary_intf.h（含 scalar 变体 kernel_operator_vec_binary_scalar_intf.h）
```

**A-8 仓内 arch35 kernel 入口先例（其他算子）**
```
matmul/transpose_batch_mat_mul/op_kernel/arch35/transpose_batch_mat_mul.cpp L54-63:
  __global__ __aicore__ void transpose_batch_mat_mul(GM_ADDR aGM, ...) { GET_TILING_DATA(tilingData, tilingGM); ... }
其 op_host def：aicConfig.ExtendCfgInfo("opFile.value", "transpose_batch_mat_mul"); AddConfig("ascend950", aicConfig);
```

**A-9 TPL 模板参数机制（utils/tiling/template_argument.h）+ 仓先例**
```
#define ASCENDC_TPL_ARGS_DECL(x, ...) @@ASCENDC_TPL_ARGS_DECL_##x@@ = {__VA_ARGS__}
#define ASCENDC_TPL_ARGS_SEL(...) @@{__VA_ARGS__}
#define ASCENDC_TPL_SEL(...) @@ASCENDC_TPL_LISTS@@ = {__VA_ARGS__}
选择器：ASCENDC_TPL_UINT/FORMAT/BOOL/TILING_STRUCT/KERNEL_TYPE/DETERMINISTIC/SHARED_KERNEL_TYPE _DECL/_SEL
仓先例用法：loss/cross_entropy_loss_grad/op_kernel/arch35/cross_entropy_loss_grad_tiling_key.h
（ASCENDC_TPL_UINT_DECL + ASCENDC_TPL_ARGS_DECL(CrossEntropyLossGrad, ...) + ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(...), ...)）
```

**A-10 TilingContext 平台信息（include/exe_graph/runtime/tiling_context.h L438）**
```
fe::PlatFormInfos *GetPlatformInfo() const;
```

**A-11 tiling 单注册约束（register/op_impl_registry.h L158-159，全文无 per-soc 注册 API）**
```
#define IMPL_OP_OPTILING(op_type) \
  gert::OpImplRegisterV2 VAR_UNUSED op_impl_register_optiling_##op_type = gert::OpImplRegisterV2(#op_type)
# OpImplRegisterV2：Tiling(TilingKernelFunc, max_tiling_data_size=2048) / TilingParse<T>(func) / GenSimplifiedKey(...) —— 无 soc 维度
```

**A-12 构建系统 soc 分发（ops-nn-a5）**
```
build.sh: SUPPORT_COMPUTE_UNIT_SHORT 含 "ascend950"；SOC_TO_ARCH[ascend950]=3510
cmake/func.cmake L437-474: find_value_by_key(COMPUTE_UNIT↔TILING_DIR) + add_tiling_sources（tiling_dir 空→仅根目录 *_tiling*.cpp；非空→根目录+子目录）
cmake/func.cmake L621+: add_kernel_sources(KERNEL_SRC 缺省={op_name}.cpp；COMPUTE_UNITS 缺省=ALL)
cmake/gen_ops_info.cmake L89/L280/L362: binary.json 驱动 kernel 编译；产物拷贝至 ${COMPUTE_UNIT}/ 目录
本算子实测元数据：IMPL_OP_OPTILING 位于 op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp；
  def 现注册 soc = {ascend910b, ascend910_93}；ascend910b binary.json = 8 bin（fp16/bf16 × int32/int64 × bool/uint8）
```
