## 4. 性能优化

### 4.1 并行策略

本算子为 MatMul 主导的纵向融合算子，采用**单 kernel 入口、内部三段编排**（省显存模式：fwdGemm → Vector 段 → 双反向 GEMM；高性能模式：Vector 段 → 双反向 GEMM），段间全核同步、段内多核并行。并行策略要点如下：

| 并行维度 | 策略 | 依据 |
| --- | --- | --- |
| GEMM 段核间切分 | 两个反向 GEMM（dgrad `[BT,H]`、K=V；wgrad `[V,H]`、K=BT）与省显存模式 fwdGemm（`[BT,V]`、K=H）均**只按 M/N 方向切分多核，K 维不跨核切分**；单核 tile 由 host 侧 `matmul_tiling::MatmulApiTiling::SetShape(m,n,k) + GetTiling(TCubeTiling&)` 逐 GEMM 计算（共 3 份 TCubeTiling） | spec `determinism`（固定累加顺序）；DESIGN_PREP §2.2/§2.4 |
| K 维累加 | 单 tile 内 K 循环**固定序 FP32 L0C 累加**，输出前仅一次 FP32→FP16/BF16 舍入；不引入跨核原子归约（`enAtomic` 禁用） | spec `numerical_stability.fp32_intermediate_and_accumulator`（AP-007）、`determinism.accumulation_order: tree` |
| 多核利用率扩展 | 当 GEMM 总块数 `< 核数`（小 BT/小 V 场景，如 BT=1、V=128 边界）时，缩小 `singleCoreM/singleCoreN` 扩充并行块数（保持 tile 对齐约束、不低于 baseM/baseN，并同步更新尾块派生字段）；tile 对齐与 base 参数以容器 CANN 9.0.1 实测 `MatmulApiTiling` 输出为准，POC（P-1）复核 | MatMul 高阶 API 方法论（ascendc-api-matmul-tiling.md「多核切分扩展」）；DESIGN_PREP V-4/V-5 |
| Vector 段核间切分 | `[BT,V]` 流式 elementwise + 行广播乘 + 每行 1 元素 one-hot 散射修正，按 BT-tile 任务映射到多核（带宽型负载，核间均分 tile 数） | DESIGN_PREP §1.4/§4.2 |
| 负载均衡 | dgrad 与 wgrad 任务形状不同（M=BT vs M=V），需分别核算 `usedCoreNum` 与整核/尾核分配（核间 base 块数差 ≤ 1）；段间全核同步保证两段任务映射互不干扰 | REQUIREMENTS §10.2 风险 4；DESIGN_PREP §4.3 |
| 核数获取 | 核数经 `GetBlockDim()` / `TilingContext::GetPlatformInfo() → PlatformAscendC` **运行期动态获取，禁止硬编码**（950PR Cube 核数 28（PCIE 形态）/32（Server 形态），形态可变） | DESIGN_PREP §4.3 性能优化基线、V-10 |
| 内存层次利用 | GM↔UB 分块流式搬运；L0C 承载 GEMM FP32 累加面；**U 中间量 `[BT,V]` 单一物化、双 GEMM 复用**（wgrad 经 `SetTensorA(U, isTransposeA=true)` 直接表达转置，零额外转置搬运、无二次物化） | DESIGN_PREP §2.2/§4.3 |

### 4.2 流水线设计

| 流水环节 | 设计 | 说明 |
| --- | --- | --- |
| Vector 段双缓冲 | softmax/logits 搬入块与 U 写出块均按 tile 双缓冲（预算示意：inUB 2×16×512×4B=64KB，outUB 2×16×512×2B=32KB），CopyIn/Compute/CopyOut 三段重叠 | tile 尺寸在 UB 上限内扩满（UB 复用与扩满原则），最终由 §3.10 逐项核算 |
| 行向量常驻复用 | `grad`/`logitsMaxOptional`/`sumExpLogitsOptional`/targetMask 位图/`maskedTarget` 等行级小向量每核一次读入 UB 常驻，主循环内复用，消除冗余 GM 读 | 带宽型负载下冗余读是首要退化源（broadcast 性能方法论：源常驻化） |
| fwdGemm→Vector 流水衔接 | 省显存模式 fwdGemm **按 BT-tile 分块产出 logits tile（tile 级双缓冲 workspace），不物化全量 `[BT,V]` logits**；Vector 段逐 tile 消费并写 U 至 GM | `[BT,V]` FP32 全量（典型 512MB）远超 UB/L2，必须分块流式（REQUIREMENTS §10.1/§10.2） |
| GEMM 段内流水 | L1（depthA1/depthB1）与 L0（dbL0A/dbL0B/dbL0C）双缓冲由 `MatmulApiTiling` 输出的 TCubeTiling 字段承载 | 高阶 API 自管，参数以 CANN 9.0.1 实测为准 |
| 段间同步 | GEMM→Vector→GEMM 段间**全核同步**（softsync/SyncAll 机制，具体机制与 def 950 `ExtendCfgInfo` 配套由 POC P-2/P-3 定稿）；tile 间以事件/BufferID 机制同步 | KFC 路径 Cube/Vector 协同为 DESIGN_PREP 关键待验证项 P-3 |
| one-hot 行散射修正 | 每行仅 1 个位置减 update（每行 1 元素标量修正），以行内偏移写/标量寻址实现，成本可忽略；RegBase/`__VEC_SCOPE__`（SIMT）标量寻址为性能优化备选 | DESIGN_PREP §1.4、V-12 |
| 精度贯穿 | 流水设计不得改变累加顺序：GEMM K 循环 FP32 L0C 固定序累加、输出单次舍入在任意 tile/双缓冲配置下保持不变（确定性约束优先于流水优化） | spec `determinism`；DESIGN_PREP §2.2 |

### 4.3 性能目标与基线

**需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点。**

承接 REQUIREMENTS §7 与 §10 的性能口径：

| 项 | 内容 |
| --- | --- |
| 量化指标 | 基线 aclnn 文档与开发日志均未设定量化性能指标；如后续需要量化验收（利用率/带宽/延迟基线），由主 Agent 在性能验收阶段补充设定，本设计不自行编造指标 |
| 定性目标 | 合理利用 DAV_3510 的 Cube（GEMM）与 Vector（更新/exp/除法）能力，整体效率与 A2/3 版本相当或更优，不引入明显性能回退 |
| 负载画像（典型形态 BT=8192、V=16384（128K 词表/8 卡）、H=4096） | 高性能模式 2 个 GEMM ≈ 4·BT·V·H ≈ 2.2 TFLOP，softmax `[BT,V]` FP32 ≈ 512MB（读 1~2 次）、weight/input FP16 ≈ 128MB/64MB、输出 ≈ 192MB；省显存模式另加前向重算 GEMM ≈ 6·BT·V·H ≈ 3.3 TFLOP 与 logits 生成/消费访存 |
| 平台带宽/算力参考 | 950PR Cube 核数 28（PCIE）/32（Server）、频率 1.65GHz；HBM 带宽 1.6/1.4 TB/s（PCIE/Server）；相对 A2 的 Buffer 增强（L0C 128→256KB、UB 192→248KB）有利于更大 tile 与更少搬运轮次 |
| 验收起点 | 功能正确（§5.2 精度口径全量通过）+ 基础带宽利用率（大 shape 用例按输出/访存字节折算带宽，方法：同环境 A/B 对比、多轮取 min 排除抖动、改 kernel 必须先重建再测） |

## 5. 风险评估

### 5.1 API 风险

API 状态全部引自 DESIGN_PREP.md §3「API 验证记录」；「待验证」项与 DESIGN_PREP §1.6/§6 保持一致。

| # | 风险 | 状态（DESIGN_PREP） | 影响 | 缓解 |
| --- | --- | --- | --- | --- |
| A-1 | `AscendC::Matmul` 在 DAV_3510 KFC 路径（`matmul_intf.h` 条件编译路由 `impl/adv_api/detail/kfc/`）下的用法组合（`SPLIT_CORE_CUBE/SPLIT_CORE_VEC/ASCENDC_MATMUL_AICORE` 宏组合 → `MatmulImpl/MatmulClient/MatmulServiceAux` 选择）未在 ops-nn 构建体系（asc_opc）下验证 | V-1 **已验证存在，用法组合待验证（P-1）** —— **高** | 3 个 GEMM 的主路线不可用即阻塞开发 | 容器内最小 POC kernel 强制先行（P-1：编译 + 单测跑通）；POC 失败即切换后备路线 B（直调 MMAD `kernel_operator_mm_intf.h`，V-11 已验证存在） |
| A-2 | def 950 配置的 `ExtendCfgInfo`（`opFile.value` / `softsync.flag`，仓先例两种形态）对 kernel 装载/同步的实际要求未定 | P-2 **待验证** | 影响构建产物装载与段间同步 | POC 构建 + aclnn 运行验证；结论回填 §3.6/§3.7 与 DESIGN_PREP |
| A-3 | KFC 模式下 Cube/Vector 协同（softsync）与「GEMM→Vector→GEMM」段间全核同步的编排方式未定 | P-3 **待验证** | 段间数据依赖不成立会导致结果错误或卡死 | POC + 仓内 arch35 先例走查；机制定稿前 §3.8 数据流标注依赖 |
| A-4 | `Iterate`/`IterateAll` 细粒度调用面（尾块、非整 tile 迭代）未逐一确认 | V-3 **已验证存在，调用面待 POC** | M/N 尾块、BT 非 8 倍数场景迭代出错 | POC 覆盖尾块用例；不确定处按「待验证」标注，禁止凭记忆补验证结论 |
| A-5 | 平台实现路径差异：DAV_3510 的 `AscendC::Matmul` 走 KFC 实现树，与 A2/3（DAV_2201 走 `matmul.h` 路径）不同；MatMul 高阶 API tiling 方法论文档标注「不适用 950」 | V-1 路由已实测（`matmul_intf.h` L17-21）；方法论参数需 9.0.1 实测替换 | 方法论经验值（baseM/baseN 对齐等）不能直接照搬 | 参数以容器 CANN 9.0.1 头文件实测（V-4/V-5）与 POC 输出为准；方法论仅作策略参照 |
| A-6 | 通用范式路由表对 DAV_3510 MatMul 类推荐 Blaze/tensor_api 路线，与本项目选定路线不一致 | DESIGN_PREP §1.3 路线 A **不可达，不采纳**（容器 CANN 9.0.1 全树无 blaze/tensor_api 源、构建体系零引用，附录 A-1） | 路线偏差需在评审中显式说明，避免后续被误改回 Blaze | 设计全程按 DESIGN_PREP §1.5 最终路线执行；Blaze 仅作为「环境不可达」的备选说明出现，不得覆盖最终路线 |
| A-7 | dtype/参数约束：Matmul 模板参数（A/B/C dtype）须编译期确定；`SetTensorA/B` transpose 重载、`Exp`/`Div`（FP32）、TPL 模板分发机制均已实测存在 | V-2/V-6/V-7/V-8 **已验证** | 低 | 已验证项按 §3.7 记录直接使用；`enAtomic` 参数禁用（确定性） |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism` 与 `boundary_conditions`。

| # | 风险 | spec 依据 | 应对 |
| --- | --- | --- | --- |
| P-1 | **grad_weight 大 BT 规约误差累积**：wgrad K=BT（万级 token）FP32 累加误差随 K 近似线性累积，输出单次舍入后须满足 dtype 硬上限 | `numerical_tolerance.per_dtype`：fp16 rtol/atol=2^-9、max_abs_error_limit=0.1；bf16 rtol/atol=2^-6、max_abs_error_limit=1.0；required_matched_ratio=0.99；notes 明确「绝对误差随 BT 近似线性累积，ST 必须覆盖大 BT（万级 token）」 | K 维不跨核切分 + L0C FP32 固定序累加 + 单次舍入（§4.1）；ST 强制覆盖 BT=8192+ 大 BT 用例（boundary 已含）；若超限按 ops-precision-standard 流程上报，不得擅自放宽 |
| P-2 | **exp 溢出 / 数值稳定**：大 logits 下 exp 溢出；省显存模式若本地重算 max 会破坏全局语义 | `numerical_stability.given_max_subtraction`（AP-004）：exp 前必须减**给定的**全局行最大值 `logitsMaxOptional`（all-reduce 结果），禁止本地重算 max/sum 替代给定值；shifted ≤ 0 → exp ∈ (0,1] | 省显存模式统一消费 `logitsMaxOptional/sumExpLogitsOptional` 给定值；extreme 用例「input_=6e4 → logits=2.4e5 超 fp16 上限 65504，max-shift 后 exp(0)=1 无溢出」验证 AP-004 生效 |
| P-3 | **中间量精度**：FP16/BF16 中间量溢出与规约累加精度损失 | `numerical_stability.fp32_intermediate_and_accumulator`（AP-007）：logits 重算/softmax 重建/除法走 FP32 语义；两 GEMM 与 BT 维规约 FP32 累加（`dtype_policy.accumulator_dtype: float32`）；输出前仅一次舍入 | Vector 段 exp/除法以 FP32 语义执行；U 物化 dtype 为 input dtype（FP16/BF16，GEMM 输入面），但两 GEMM 累加面 FP32 |
| P-4 | **两模式输出等价性**：高性能模式 P=softmaxOptional 直通、省显存模式 P=重建，两模式在相同数学输入下必须等价 | `math_semantics.formula` 注释：高性能模式按值原样消费（不重新归一化/再稳定化）；省显存模式必须用给定全局 max/sum | golden 按 REQUIREMENTS §4.2.3 统一语义以 CPU 高精度实现（FP64/FP32 累加，§4.5 比对口径）构造，**两模式分别取 P 的来源**；ST 双模式交叉比对（同输入两模式输出均须过容差） |
| P-5 | **掩码极性语义**：targetMask bit=1 ⟺ 越出本卡分片范围（update=0 不减 1）；bit=0 ⟺ 范围内（maskedTarget 位置减 1）；极性接反属高危缺陷 | spec `extreme_inputs`：targetMask 全 0（标准 one-hot 减法）/全 1（U=P·grad）；「grad 全零且 targetMask 全 1 → U≡0 两输出全零（对掩码极性接反、更新项缺失类缺陷敏感）」；boundary：BT 非 8 倍数时尾部 padding bit 置 1、仅读前 BT bit | spec extreme/boundary 用例逐条落 ST；位图 LSB-first 解包按 REQUIREMENTS §11 生产语义（`alignNum=(BT+7)/8*8`，padding bit 置 1） |
| P-6 | **NaN 传播语义**：grad/logitsMaxOptional/input_ 注入 NaN 须按行传播到两输出，不得被掩码/饱和逻辑吞掉 | spec `extreme_inputs` 前三条（`nan_propagates`：grad NaN → 行梯度 NaN；logitsMax NaN → softmax 重建 NaN；input_ NaN → logits 行 NaN） | NaN 注入用例落 ST，机器判定 nan_propagates |
| P-7 | **确定性**：任何隐式原子累加/乱序合并都会破坏「相同输入必产生相同输出」 | spec `determinism`：required=true，accumulation_order=tree，bitwise_reproducible=false（跨 tiling 配置不保证 bitwise，同配置固定序必须成立） | 设计级排除（禁 enAtomic、K 不跨核、固定切分+固定序合并）；UT/ST 同配置双跑一致性抽查；跨 tiling 配置不作为验收口径 |
| P-8 | **BT=0 空 tensor**：inputGradOut `[0,H]` 为空、weightGradOut `[V,H]` 必须全 0（对 0 行求和） | spec `boundary_conditions` 首条（`returns_empty`）；REQUIREMENTS §4.3.3 | tiling 拦截短路：kernel 直写 0（或清零路径）；ST 断言 weightGradOut 全 0 |

### 5.3 性能风险

| # | 风险 | 依据 | 影响 |
| --- | --- | --- | --- |
| F-1 | `[BT,V]` 中间量访存：softmax FP32（典型 512MB）读 1~2 次 + U 物化 `[BT,V]` 读写 ≥ 3 遍（Vector 写 1、dgrad 读 1、wgrad 读 1） | REQUIREMENTS §10.1/§10.2；DESIGN_PREP R-4 | 带宽为主要瓶颈；超长 V（128K 级词表分片）下 dgrad K=V 大 K 访存进一步放大 |
| F-2 | UB/L0C 资源约束：Vector 块（248KB/核）与 wgrad tile 累加面（L0C 256KB/核）竞争 | DESIGN_PREP §4.1/§4.2、R-3 | tile 过大导致编译失败或越界；tile 过小导致搬运轮次增多 |
| F-3 | workspace 尺寸：U 全量 `2·BT·V` 字节（典型 BT=8192、V=16384 ≈ 256MB）+ logits tile 双缓冲（tile 级，~MB 级）+ 辅助；随 BT×V 线性增长 | DESIGN_PREP §2.2 workspace 模型 | 大 shape 下 workspace 申请失败风险；host `GetWorkspaceSize` 必须动态计算 |
| F-4 | broadcast/行散射对性能的影响：`[BT,V]` 行广播乘（grad 列扩展）、max/sum 行广播为带宽型负载；每行 1 元素散射修正成本可忽略；列广播展开方式（行向量复制 vs Broadcast API）影响 Vector 段指令效率 | spec `broadcast.kind: none`（输入间无广播契约，广播均为 formula 内部行为）；broadcast 范式方法论（DAV_3510 UB 内广播可走动态 Broadcast API，无 32B 对齐限制） | 广展开开选择不当会引入冗余读或矢量指令开销 |
| F-5 | 尾块与非对齐：BT 非 8 倍数（位图 padding）、GEMM M/N 尾块、V%H、H<16 等场景 tiling 分支增多 | spec `boundary_conditions`（BT=13、V=128、BT=1）；DESIGN_PREP §2.3（尾块不模板化，运行时处理） | 尾块路径性能低于主路径；非 32B 对齐搬运需 DataCopyPad 单块模式兜底 |
| F-6 | 多 dtype 影响：8 个 TilingKey 模板实例（mode×input dtype×maskedTarget dtype）编译与装载体积；bf16 容差宽但 exp/除法仍须 FP32 语义 | DESIGN_PREP §2.3；spec `dtype_policy`（4 组有效组合） | 模板实例增多拖慢构建；运行期按 TilingKey 精确分发，无额外开销 |
| F-7 | 两 GEMM 任务形状不同（`[BT,H]` vs `[V,H]`）造成的核间负载不均 | REQUIREMENTS §10.2 风险 4 | wgrad M=V 大、dgrad M=BT 大时各自核算，避免一段饿核 |
| F-8 | 确定性约束限制自由归约：wgrad K=BT 大 K 禁原子累加，只能单核 K 固定序或确定性两阶段 split-K（固定顺序合并） | spec `determinism`；REQUIREMENTS §8.3 | 放弃部分并行度换取确定性；两阶段 split-K 增加 workspace 与一次合并访存 |

### 5.4 应对措施

1. **POC 先行（阻塞级）**：进入 §3 定稿与开发前，容器 w30038782 内完成 P-1~P-3 POC（最小 GEMM kernel 走通 `build.sh --soc=ascend950` 编译 + aclnn 单测运行）；P-1 失败即启动后备路线 B（直调 MMAD），并在 §3.1/§3.7/DESIGN_PREP 同步修订；POC 闭合前相关 API 在 §3.7 保持「待验证」。
2. **ST 全覆盖**：spec 15 条 `boundary_conditions`（含 5 条参数校验报错、BT=0/BT=1/V=128/BT=13/BT=8192）与 7 条 `extreme_inputs`（NaN×3、fp16 上溢边界、targetMask 全 0/全 1、grad 全零+全越界）逐条落 ST；两模式 × 4 组 dtype 组合全覆盖；golden 按 §5.2 P-4 口径分别构造。
3. **大 BT 精度专项**：BT=8192+ 用例验证 grad_weight `max_abs_error` 不越过 dtype 硬上限（fp16 0.1 / bf16 1.0）；超限按 ops-precision-standard 流程上报，不得擅自放宽容差。
4. **资源核算门禁**：§3.10 逐项核算 Vector 段 UB 预算（≤ 可用 248KB/核）与 wgrad L0C tile 面（≤ 256KB/核）；tile 具备可缩能力（FP32 累加面 128×128=64KB 起）；生命周期不重叠的 buffer 复用同一 TBuf 池。
5. **A2/3 隔离回归（硬性验收）**：910b/910_93 双 soc 构建前后 kernel 二进制与 binary.json **diff 为空**作为隔离验收项；def/CMakeLists 修改保持「最小注册修改」口径（A2/3 注册与逻辑零改动）。
6. **确定性抽查**：同配置 UT/ST 双跑输出一致性抽查（同配置必须 bitwise 一致）；跨 tiling 配置不纳入确定性验收（`bitwise_reproducible: false`）。
7. **性能验证方法**：同环境 A/B 对比、多轮取 min 排除抖动、改 kernel 必须先重建再测；大 shape 用例按输出/访存字节折算带宽对照 HBM 参考（1.6/1.4 TB/s）；迭代三以 profiling 复核 `[BT,V]` 访存与两 GEMM 负载均衡（§7）。
8. **决策点闭环**：D-1（A2/3 tiling.cpp 3 行运行期分发桩 vs 严格零触碰）、D-2（共享注册 `max_tiling_data_size` 与 A5 tiling 数据 ≈700B 预算匹配）、D-3（def 950 dtype 声明集与 A2/3 binary.json 8 签名同集）三项由主 Agent/用户确认后方可冻结 host 接入；确认前相关条目按「待确认」标注。
9. **参数校验继承**：161001（空指针）/161002（shape/dtype/属性越界）由共享 op_api 层既有校验拦截，A5 自动继承，A5 侧不新增、不改动校验逻辑。

## 6. 交付件清单

| 交付件 | A5 侧交付内容 | 验收口径 |
| --- | --- | --- |
| `op_api/` | **零改动**（A2/3 共享通用层，`ACLNNTYPE aclnn_exclude` 两段式接口 + 参数校验 + 错误码自动覆盖 950） | A2/3 既有文件不动；对外接口、dtype、shape 约束、两种模式、错误码与基线完全一致 |
| `op_host/` | 新增 `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp/.h`（MatmulApiTiling×3 + vector tiling + workspace 计算 + SetTilingKey/SetBlockDim）；最小注册修改：`_def.cpp` 新增 950 `AddConfig` 块（含 `ExtendCfgInfo`，P-2 定稿）、`_tiling.cpp` 3 行运行期 soc 分发桩（D-1 待确认）、`op_host/CMakeLists.txt` COMPUTE_UNIT/TILING_DIR 配对；`op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json`（构建产物入库） | A2/3 既有注册与 IO/Attr 声明零触碰；binary.json dtype 签名集与 A2/3 同集（8 bin） |
| `op_kernel/` | 新增 `op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp`（kernel 入口 + TPL 实例化）、`flceg_tiling_key.h`（ASCENDC_TPL_ARGS_DECL）、`flceg_tiling_data.h`（plain struct，含 3×TCubeTiling 组合引用）、`flceg_stage_*.h`（fwd_gemm/vector/dgrad_wgrad 三段实现，§3 定稿拆分）；新建 `op_kernel/CMakeLists.txt`（块1：A2/3 缺省源；块2：950 arch35 源 + 仓先例编译选项） | 与 A2/3 kernel 文件零共享、零 `#ifdef`；不参考/不复制仓内已有实现（含历史分支） |
| `op_graph/` | 无独立 IR 交付（REQUIREMENTS §6：基线无独立 IR 定义，GE 图模式随 registry 注册默认支持，不自行定义） | 不适用 |
| `tests/ut/` | A5 UT：arch35 tiling（键值/shape 映射/workspace 尺寸/3 份 TCubeTiling）+ kernel（mode/dtype/maskedTarget 分支、尾块、BT=0 短路） | 覆盖 §3.2 全部 TilingKey 分支 |
| `tests/st/` | ST 用例：两模式 × 4 组 dtype 组合；15 条 boundary + 7 条 extreme 全落例；大 BT（8192+）精度专项；BT=0 断言 weightGradOut 全 0 | golden 按 §5.2 P-4 口径构造；容差按 spec `numerical_tolerance`（fp16 2^-9 / bf16 2^-6，ratio 0.99，max_abs 0.1/1.0） |
| `CMakeLists.txt` | 同 `op_host/`、`op_kernel/` 行（`op_kernel/CMakeLists.txt` 为新建，属新增交付件而非修改） | 双 soc 回归构建 diff 为空 |
| `README.md` | 算子说明文档（A5 平台支持情况更新；能力口径与 A2/3 基线一致，不增不减不改） | 与 master 基线文档口径一致 |
| `docs/TEST.md` | 测试说明（UT/ST 范围、golden 构造口径、运行方式） | 与 §5 风险应对项对齐 |
| `docs/PLAN.md` | 迭代执行计划（本流程 05 分段生成，与 §7 迭代规划保持同一划分，iteration_count=3） | 与 PLAN.md frontmatter 一致 |

> 隔离硬性验收（贯穿全部交付件）：A2/3 双 soc（ascend910b/ascend910_93）构建前后 kernel 二进制与 binary.json diff 为空；A2/3 的 op_api/op_host/op_kernel/config 既有文件零改动（REQUIREMENTS §9、DESIGN_PREP §5.4）。

## 7. 迭代规划

iteration_count = 3。依据：DESIGN_PREP 模板选型 TilingKey 基线 = 8（mode 2 × input dtype 2 × maskedTarget dtype 2）≥ 7，按规则强制 3 个迭代；与 PLAN.md 保持同一划分。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建（POC 闭合 + 高性能模式链路打通） | POC 闭合 P-1~P-3；单 TilingKey（highPerf × fp16 × int64）+ 核心路径（updateScale → dgradGemm/wgradGemm，U 物化 + `isTransposeA` 复用）+ 工程接入（arch35 新文件、950 构建、binary.json 入库、双 soc 回归基线建立） | 核心路径用例（arch35 tiling 键值/shape 映射、kernel 主循环/尾块） | L0 基础用例（高性能模式 fp16×int64 基础 shape，含 BT=1） |
| 迭代二 | 策略完善（省显存模式 + TilingKey 组合扩展） | 多 TilingKey 穿刺：省显存模式（fwdGemm 重算 + softmax 重建 prologue：shiftSub/expOp/normDiv）+ maskedTarget int32 扩展 + bf16（全 dtype 组合）；双 GEMM 完整（wgrad 大 K 固定序、M/N 尾块） | Tiling 分支覆盖（mode × input dtype × maskedTarget dtype 组合分支） | 多 shape 用例（两模式对照、BT 非 8 倍数（BT=13）、V=128 下界、H 非对齐） |
| 迭代三 | 规格完整（全组合定稿 + 精度/性能 + 回归入库） | 全 8 TilingKey 定稿 + BT=0 空直写 + 性能优化（tile 扩满、fwdGemm→Vector 流水细化、两 GEMM 负载均衡核算；RegBase/`__VEC_SCOPE__` Vector 段优化按需启用） | 全覆盖用例（8 TilingKey 全分支 + workspace/BT=0 短路） | 全 dtype × 边界 × 极端输入（15 boundary + 7 extreme）+ 大 BT（8192+）精度专项 + NaN 传播 + A2/3 隔离回归构建（diff 为空验收） |

说明：

- 本算子输入间无广播契约（spec `broadcast.kind: none`，`input_alignment: fixed_contract`），模板行中的「广播」项由计算内部固定列方向扩展（grad 列广播、one-hot 行散射）在迭代二/三的 Vector 段用例中承接。
- 若 §3 定稿将 maskedTarget 统一按 int64 语义读取使 TilingKey 收敛为 4，须同步修订本表与 PLAN.md 的迭代划分（iteration_count 变为 2），保持两文档一致；基线按 8 规划。
- 穿刺任务 TilingKey/dtype 组合取自 DESIGN_PREP §2.3 与 spec `dtype_policy.supported_combinations`（4 组），与 PLAN.md 一致。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 | 强制约束（逐条可追溯） |
| --- | --- | --- |
| Programming Model | §3.1 | ① GEMM 段走标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 KFC 路径），Vector 段走经典 MemBase 兼容 API（Exp/Div/Mul/Sub/DataCopy），单 kernel 入口内部三段编排（DESIGN_PREP §1.5）；② 禁止引入 Blaze/tensor_api（目标环境无源，不可达）；直调 MMAD 仅作后备性能升级路线，首版不采用；③ A5 代码物理隔离：实现全部位于 `op_kernel/arch35/`、`op_host/arch35/` 新文件 + `config/ascend950/` 独立目录，禁止在 A2/3 现有文件添加 `#ifdef`，禁止参考/复制仓内已有实现（含历史分支）（REQUIREMENTS §9）；④ 对外能力与 A2/3 基线一致，不增不减不改 |
| Compute Chain | §3.5, §3.6 | ① 计算分解以 spec `composition.primitives` 为唯一真值：省显存模式 7 primitive（fwdGemm→shiftSub→expOp→normDiv→updateScale→dgradGemm→wgradGemm）、高性能模式 3 primitive（updateScale→dgradGemm→wgradGemm）；中间量（logitsR/logitsShifted/expLogits/pRebuilt/u）不外漏（`no_leak`）；② P 来源分派：高性能模式 softmaxOptional 按值原样消费（不重新归一化/再稳定化）；省显存模式 P=exp(input·weight^T − logitsMaxOptional)/sumExpLogitsOptional，必须使用给定全局 max/sum，禁止本地重算（AP-004）；③ U 物化为 GM `[BT,V]`（dtype=input dtype）单一物化双 GEMM 复用；wgrad 经 `SetTensorA(U, isTransposeA=true)` 表达转置，不物化转置（DESIGN_PREP §2.2）；④ targetMask bit=1 ⟺ 越出本卡分片范围（softmax_update=0，不减 1），bit=0 在 maskedTarget 位置减 1；LSB-first 解包，仅读前 BT bit（spec formula 注释、REQUIREMENTS §11） |
| API Constraints | §3.6, §3.7 | ① API 结论只引用 §3.7 验证记录；「待验证」项（P-1 KFC 用法组合、P-2 def 950 `ExtendCfgInfo`、P-3 段间同步编排、V-3 细粒度 Iterate 尾块调用面）在 POC 闭合前不得当作已验证使用；② `Iterate`/`IterateAll` 的 `enAtomic` 原子归约参数一律禁用（spec `determinism`）；③ TilingKey 分发仅用模板参数 `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`），全文禁用废弃宏 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`；自研 tiling 数据一律 plain struct（`alignas(8)`），CANN 自有 `TCubeTiling` 仅作为被消费的库结构组合引用（DESIGN_PREP §2.3）；④ 核数/UB/L0C 等平台参数运行期经 `TilingContext::GetPlatformInfo() → PlatformAscendC` 动态获取，禁止硬编码（DESIGN_PREP §4.3） |
| Precision Strategy | §4.2, §5.2 | ① `accumulator_dtype=FP32`：两 GEMM K 维与 grad_weight BT 规约 FP32 累加，logits 重算/softmax 重建/除法走 FP32 语义，输出前仅一次 FP32→FP16/BF16 舍入（AP-007）；② exp 前减给定的全局行最大值（all-reduce 结果），禁止本地重算 max/sum（AP-004）；③ determinism required：K 维不跨核切分、固定切分+固定序累加（tree 口径）、split-K 仅允许确定性两阶段固定顺序合并；同配置双跑必须一致，跨 tiling 配置不保证 bitwise（`bitwise_reproducible: false`）；④ 容差与判定：fp16 atol/rtol=2^-9、bf16=2^-6，required_matched_ratio=0.99，max_abs_error_limit=0.1/1.0；ST 必须覆盖万级 BT 验证线性累积不越限；⑤ BT=0：inputGradOut `[0,H]` 空、weightGradOut `[V,H]` 必须全 0；⑥ NaN 按 `nan_propagates` 语义传播，不得被吞没 |
| Memory Strategy | §3.9, §3.10 | ① UB 248KB/核、L0C 256KB/核运行期动态获取；Vector 段 UB 预算逐项列表核算且 ≤ 可用 UB（§3.10），生命周期不重叠的 buffer 复用同一 TBuf 池、tile 在 UB 上限内扩满（DESIGN_PREP §4.1/§4.2）；② wgrad tile 累加面 ≤ L0C 256KB（tile 可缩，FP32 面 128×128=64KB 起）；③ workspace：U 全量 `2·BT·V` 字节 + logits tile 双缓冲（不物化全量 logits）+ 少量辅助，host `GetWorkspaceSize` 动态计算，不设固定上限假设（DESIGN_PREP §2.2）；④ 遵循 32 字节对齐惯例（REQUIREMENTS §8.2，CANN 通用约定） |
