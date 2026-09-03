## 4. 性能优化

### 4.1 并行策略

**总原则**：核数一律运行时动态获取，禁止写死——Host 侧 `platform_ascendc::PlatformAscendC` 的 `GetCoreNumAiv()` 计算实际使用核数并 `SetBlockDim(usedCoreNum)`；Kernel 侧 `GetBlockIdx()` 与 tiling 中的 `usedCoreNum` 比较做核裁剪（超出部分直接返回）。全设计不出现任何 DAV_3510 核数字面量（950PR PCIE 典型 28 仅作容量级参考）。

按 TilingKey 模板分别给出核间切分策略（模板划分见 §3.2）：

| 模板（TilingKey） | 核间切分 | 论证 |
|---|---|---|
| ELEWISE（axis=[]） | 展平 dim0 一维线性：先按"每核至少 4KB"（`MIN_TILING_BITS = 32768` bits）约束核数并取可用核数下限；`blockFormer = CeilAlign(ceil(dim0 / coreNum), 512)`（ELEM_ALIGN_FACTOR=512），`blockNum = ceil(dim0 / blockFormer)`，跨核 GM 偏移 = `blockFormer × GetBlockIdx()` | 逐元素计算无跨元素依赖，均匀切分即负载均衡；512 元素对齐保证每核 GM 访问段对齐；4KB 最小粒度避免小 shape 开多核的反优化；首/尾 block 数据量不同（尾 block 可能不足 `blockFormer`），循环次数与尾部大小分别计算 |
| AR_FULLLOAD / AR_SPLIT_D | 按行（A1 维）切分：`rowsPerCore = ceil(A1 / blockDim)`，`usedCoreNum = ceil(A1 / rowsPerCore)`，尾核行数单独记录 | 行间无依赖（每行独立归约出分母再归一化），天然并行；行内 R 由单核完整累加，直接保障 `determinism.accumulation_order = stable_in_axis`（相同 tiling 下累加次序稳定） |
| ARA_STRIDED | 按 `A1 × a0Outer` 的 tile 总数均分：`tilesPerCore = ceil(totalTiles / blockDim)`；`tileA0Len` 由三约束取最小（UB 容量限制、A0 维度限制、多核负载均衡限制） | tile 是最小独立工作单元（每 tile 独立完成 RA 归约 → 分母广播 → Div），tile 均分即负载均衡；三约束取最小保证 tileA0Len 不超 UB 且核间工作量近似相等 |
| MULTI_SEG | 按外层保留维（分组）切分多核，各分组独立完成嵌套 R 段展开 | 分组间相互独立；段间 partial 累加到分组累加器在核内完成，不引入跨核合并（与 §4.2 "无 workspace" 一致） |
| EMPTY | 不切分、不分配计算 buffer | `totalNum == 0` 时仅保证 Host tiling 与 Kernel 不越界返回，无计算量（行为属 `pending_device_probe`，不对外承诺语义） |

### 4.2 流水线设计

- **双缓冲流水**：输入/输出队列 `InitBuffer(que, 2, tileBytes)` 开启 double buffer，CopyIn（MTE2 搬入）→ Compute（VF 寄存器计算）→ CopyOut（MTE3 写回）三段使用不同硬件单元，buffer 数为 2 使第 N 块计算与第 N+1 块搬入重叠，隐藏搬运延迟；tile 粒度由 tiling 的 `ubFactor` 控制。
- **同步策略**：依赖 TPipe/TQue 队列机制的隐式同步（tensor 申领/释放配对），MTE 与 VEC 按队列水位自动交错；本算子各模板均核内独立完成计算，**无 workspace、无跨核同步原语**（不使用 SyncAll/Atomic），从结构上消除核间同步开销。
- **归约 buffer 预清零**：AR_SPLIT_D 行累加器等归约相关 buffer 用 `Duplicate` 清零，保证非 VL 对齐 D 的尾 lane 不污染归约结果（正确性前提）。
- **广播零物化**：分母广播不申请广播 buffer——AR 每行场景用 `DataCopy<float, LoadDist::DIST_BRC_B32>` 标量→全 lane 寄存器广播；ARA/多段场景用 repeat 形态 `src1RepStride=0` 一次调用完成所有行。相比先物化广播分母再逐元素除，省一次 UB 写+读。
- **FP16→FP32 寄存器内 Cast**：升精度在 VF 寄存器完成（LoadAndCast 模式），UB 只保存 FP16 原生数据、不物化 FP32 中间 buffer；对比在 UB 物化 FP32 中间值的方案，UB 占用近似减半，tile 可以加大、搬运次数减少。
- **AR_SPLIT_D 两遍扫描的流水补偿**：Pass1 分块累加平方和、Pass2 重读 x 按完整分母 Div 写 y；行间与遍间用双缓冲重叠，缓解两遍读 GM 的带宽压力（残余风险见 §5.3）。

### 4.3 性能目标与基线

需求未给出明确性能基线（REQUIREMENTS §7：用户未提供延迟、带宽、利用率或对标加速比等硬指标），后续以功能正确和基础带宽利用率为验收起点。

- **优先级**：先满足完整功能、语义和精度契约，再谈优化；不得以牺牲公开支持面或改变 `eps` 语义换取性能。
- **基线建立**：功能验收后在 Ascend950PR_9579 实机采集真实性能数据，再建立量化基线。
- **采集覆盖矩阵**：单轴/多轴 × 连续归约轴/非连续归约轴 × 短轴/长轴 × FP16/FP32。

## 5. 风险评估

### 5.1 API 风险

DESIGN_PREP §3 API 验证记录结论：全部候选 API（VF 层 `AscendC::Reg::*`、kernel shell 层、Host 层）均通过 CANN 9.2.0 SDK header + RegBase API 白名单双源验证，**无待验证 API**。残余风险来自已验证 API 的使用约束：

| 风险项 | 约束来源 | 风险描述 | 等级 |
|---|---|---|---|
| `ReduceSum<Pattern::Reduce::AR>` 行 stride 需 2VL（fp32 128 元素）对齐 | DESIGN_PREP §3.2 / §4.1 | `colsAlign2VL` 推导或 `srcInnerPad` 取值错误导致行间数据错位、归约结果错误；具体参数组合需随实现 UT 覆盖 | 中 |
| `ReduceSum` 文档 dtype 为 float | DESIGN_PREP §3.2 | FP16 输入直接归约不被支持；本设计 FP16 先升 FP32（寄存器 Cast）天然规避，若实现跳过升精度则编译/精度双重失败 | 中 |
| repeat 形态 `repeatTimes`（uint8）≤ 255 | DESIGN_PREP §4.1 | ARA 分母广播 `src1RepStride=0` 的 repeat 次数随行数增长，超大 tile 未拆分会溢出 | 中 |
| `DataCopyPad` `blockLen` 用有效字节数、`rightPadding=true` 补零 | DESIGN_PREP §3.2 | `blockLen` 误填对齐后长度会搬运越界/引入脏数据；非对齐尾块不补零可能触发 VEC_ERROR | 中 |
| 废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF` | DESIGN_PREP §2.2 | 同族 grad kernel 入口为旧式 `TILING_KEY_IS` 分发，照抄会引入废弃机制且与 `ASCENDC_TPL` 新机制不可混用 | 高（已规避，见 §5.4） |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism`：

| 风险项 | spec 来源 | 风险描述与应对 |
|---|---|---|
| FP16 平方上溢 | `extreme_inputs` fp16_overflow_boundary（x=60000.0） | FP16 上限 65504，x² 直接溢出；必须先升 FP32 再平方（`fp16_upcast_to_fp32`）。升精度在 VF 寄存器完成；若在 UB 物化 FP16 平方则必然溢出 |
| 公式顺序（eps 位置） | `numerical_stability.square_sum_floor_before_sqrt` | 契约为 `sqrt(max(sum, eps))`（eps 位于 sqrt 内部）；同族 grad 为 `max(sqrt(sum), eps)`——**顺序相反**，照抄 grad 即语义错误。以 spec `math_semantics.formula` 为唯一真值 |
| 归约累加精度 | `numerical_tolerance`（FP32 atol 2^-16 ≈ 1.5e-5 较紧） | 大 R 的 FP32 顺序累加存在舍入误差；Golden 采用 FP64 oracle（tensorflow cast float64 → `tf.math.l2_normalize`），不复刻被测 Kernel 的低精度误差；AR_SPLIT_D 跨 chunk 合并次序固定 |
| 确定性 | `determinism.stable_in_axis` / `bitwise_reproducible: true` | 相同 input/attribute/shape/tiling/环境下累加次序必须稳定：行内 R 单核完整累加、chunk 合并次序固定；不同合法 tiling 之间不要求 bitwise 一致，但都必须通过容差门槛 |
| 亚正常值/极值交替 | `extreme_inputs` subnormal_only、min_max_alternate | subnormal 与最大/最小值交替场景对 FP32 中间计算路径敏感；按 `matches_oracle` 与 FP64 oracle 比对，在锁定 Golden 域内（有限值输入）必须过容差 |
| 双门槛验收 | `numerical_tolerance.per_dtype` | 混合容差（`|actual-golden| ≤ atol + rtol×|golden|`）+ `required_matched_ratio ≥ 0.99` + `max_abs_error_limit`（FP16 0.1 / FP32 0.01）三重门槛；FP16：rtol=atol=2^-9；FP32：rtol=2^-10、atol=2^-16 |
| NaN/Inf/零分母行为 | `pending_device_probes`（8 个 cases：input_nan、input_pos_inf、input_neg_inf、eps_nan、eps_pos_inf、eps_neg_inf、eps_nonpositive_zero_denominator） | 设备分类与传播 **pending_device_probe**：实现走纯浮点指令路径（Maxs/Sqrt/Div 不加拦截），结果待 Ascend950 实测锁定；锁定 Golden 域外禁止自动生成 Golden 断言 |
| 空 Tensor | `pending_device_probes` empty_tensor | `[0,4]` 等空 shape 行为待设备 probe；EMPTY 分支仅作 Host tiling 不越界的保护分支，不对外承诺语义，README 不得宣称支持 |

### 5.3 性能风险

| 风险项 | 影响场景 | 说明 |
|---|---|---|
| AR_SPLIT_D 两遍扫描 | R 超全载阈值的尾轴归约 | Pass1+Pass2 读 x 两遍，GM 带宽近似翻倍；UB 富余时应优先全载（全载阈值尽量取大） |
| MULTI_SEG 多遍扫描 | 非连续归约轴（合轴后 R 段数 ≥ 2） | 嵌套展开每段 R 独立搬入计算，遍数多；该分支正确性优先，性能次优属已知取舍 |
| sqBuf 物化 + 2VL 对齐 padding | AR_FULLLOAD | x² 以 FP32 物化且行 stride 按 2VL（fp32 128 元素）对齐，列数非 2VL 倍数时 padding 浪费 UB 有效容量 |
| 尾块/非对齐行 | 任意非 32B 对齐 shape | DataCopyPad + MaskReg 掩码路径的指令效率低于全对齐主路径；短 R 多行场景行归约固定开销占比大 |
| 无性能基线 | 全局 | 需求无硬指标、无对标对象，优化缺乏量化锚点；先保契约后建基线（§4.3） |
| 双 dtype binary | 编译/部署侧 | float16/float32 双 binary 变体使编译产物数量翻倍（运行时无影响，属工程耗时） |
| 上板环境 | 性能采集 | 当前实机健康状态 Alarm（REQUIREMENTS §2.2），真实上板采集基线前必须先处理 |

### 5.4 应对措施

1. **2VL 对齐专项 UT**：tiling 公式显式给出 `colsAlign2VL` 推导；UT 覆盖非 2VL 对齐 D（列数非 128 倍数）与非 32B 对齐行，防止 §5.1 首条风险落地为缺陷。
2. **设备 probe 计划**：空 Tensor 与 7 类 NaN/Inf/零分母 case 在 Ascend950PR/DT 实测；结论按 spec `completion_gate`（"设备实测结论写回 REQUIREMENTS 并复审 spec"）闭环；域外在此之前禁止自动生成 Golden 断言。
3. **公式顺序红线**：开发与代码检视阶段强制核对 `Maxs → Sqrt` 顺序（先 max 后 sqrt），与同族 grad 的 `Sqrt → Maxs` 明确区分；以 spec `math_semantics.formula` 为唯一真值。
4. **机制防呆**：TilingKey 全部经 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM` 模板参数机制（编译期 `if constexpr` 分发）实现，代码检视清单加入"禁用 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`"检查项。
5. **性能基线采集**：上板前先处理设备 Alarm；功能验收后按 §4.3 覆盖矩阵实测采集，建立基线后再评估优化项（全载阈值调优、chunk 大小优化等）。
6. **FP16 升精度不可绕过**：FP16 路径强制寄存器 Cast 升 FP32（`numerical_stability` 锁定）；UT 保留 60000.0 上溢边界用例兜底。

## 6. 交付件清单

按 ops-nn registry-invoke 工程形态（目录结构对齐同族 `l2_normalize_grad`，详见 DESIGN_PREP §2.3）：

| 交付件 | 内容 | 状态/说明 |
|---|---|---|
| `op_graph/` | `l2_normalize_proto.h`：REG_OP 与 canndev 权威基线逐 token 一致（x/y、`axis` ListInt 默认 `{}`、`eps` Float 默认 `1e-4f`） | 必交付 |
| `op_host/` | `l2_normalize_def.cpp`（OpDef + AICore `AddConfig("ascend950")` + 动态 shape flag）、`l2_normalize_infershape.cpp`（一进一出 shape/shape range/dtype 传播）、`arch35/l2_normalize_tiling.{h,cpp}`（TilingFunc/TilingParse，`PlatformAscendC` 动态取核数/UB）、`config/ascend950/l2_normalize_binary.json`（float16/float32 双 binary） | 必交付 |
| `op_kernel/` | `l2_normalize.cpp`（模板参数分发入口）、`arch35/` 下 `l2_normalize_tiling_key.h`、`l2_normalize_regbase_common.h`（LoadAndCast/StoreY）、`l2_normalize_regbase_elewise.h`、`l2_normalize_regbase_ar_full_load.h`、`l2_normalize_regbase_ar_split_d.h`、`l2_normalize_regbase_ara_strided.h`、`l2_normalize_regbase_multi_seg.h`、`l2_normalize_empty.h`、`l2_normalize_tiling_data.h` | 必交付 |
| `op_api/` | 不适用 | 本需求不新增 aclnn（无 `aclnnL2Normalize*` 实现或伪接口）；`docs/aclnnL2Normalize.md` 仅记录"不适用"审计结论，不代表接口存在、计划新增或可被调用 |
| `tests/ut/` | op_host tiling UT（合轴、TilingKey 选择、全载阈值、对齐推导、axis 越界拒绝）+ infershape UT（shape/range/dtype 传播） | 必交付 |
| `tests/st/` | `st/arch35/ttk_kernel_l2_normalize_st.csv`：覆盖 spec `boundary_conditions` 全部 case、`extreme_inputs` 全部 case、FP16/FP32 双 dtype | 必交付 |
| `CMakeLists.txt` | `SUPPORT_COMPUTE_UNIT=ascend950`、`SUPPORT_TILING_DIR=arch35`、`ACLNNTYPE=aclnn_exclude` | 必交付 |
| `README.md` | 支持面如实描述；不得宣称空 Tensor、重复轴为公开能力 | 必交付 |
| `docs/TEST.md` | 测试方案与用例说明 | 必交付 |
| `docs/PLAN.md` | 迭代执行计划（与 §7 一致，iteration_count=2） | 必交付 |

## 7. 迭代规划

TilingKey 数量 = 6（EMPTY / ELEWISE / AR_FULLLOAD / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG，见 DESIGN_PREP §2.2），落入 4~6 区间 → **iteration_count = 2，必须穿刺**。本表与 `docs/PLAN.md`（iteration_count=2）保持同一划分；UT 排期以 PLAN.md frontmatter 实际编排为准——迭代一 a2 仅核心路径 tiling UT，**infershape UT 排迭代二 a2**（"全 TilingKey 分支 UT + infershape UT（无回归）"）。

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建与关键 TilingKey 穿刺 | 主线 `AR_FULLLOAD` + 单 dtype（float16，全链含 VF 寄存器 Cast 链 b16→b32→b16）：工程骨架（REG_OP / OpDef / Infershape / CMake）+ 合轴 → 平方 → AR 行归约 → `Maxs(eps)` → `Sqrt` → 分母广播（`DIST_BRC_B32`）→ `Div` → 写回完整链路；并行穿刺 `ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG` 4 个 TilingKey（均 float16，在 4 个模板上下文中验证 Cast 公共组件，与 PLAN.md 迭代一穿刺列表同一划分） | 核心路径用例：tiling 合轴/全载阈值/2VL 对齐推导 | L0 基础用例（FP16、单轴尾轴归约；FP64 golden 混合容差，验收 = float16 L0 核心用例通过） |
| 迭代二 | 整合 + 全功能 | 整合穿刺：迭代一 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`）结果整合进主线 + 补齐 `EMPTY` 兜底，经统一模板参数入口分发贯通全部 6 个 TilingKey + dtype 扩展为 float16/float32 双 binary（`L2Normalize_float16` / `L2Normalize_float32`；FP32 路径无 Cast 直算，FP16 路径保留寄存器 Cast 升 FP32）+ 边界（axis=[] 逐元素、负轴转正、多轴、eps=0/负、axis 越界与 rank 越界拒绝）+ 内部广播路径（keepdims 分母 → x.shape） | 全覆盖用例：全 TilingKey 分支 + infershape 一进一出传播（无回归）+ 非对齐 D/行 + FP16 上溢边界 + 确定性（同 tiling 复跑 bitwise 一致） | L0+L1 全覆盖：spec boundary 全部 case + extreme 全部 case + FP16/FP32 × 单轴/多轴/非连续轴场景矩阵 |

**穿刺说明**（iteration_count=2 强制要求）：迭代一以 float16 单 dtype 完成 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`，见 PLAN.md 迭代一穿刺列表），迭代二完成整合穿刺——在单一 kernel 入口下以统一 `ASCENDC_TPL` 模板参数贯通全部 6 个 TilingKey 的分发与执行，验证 Host tiling 编码与 kernel 编译期分支一一对应；dtype 不进 TilingKey DECL，经 `binary.json` 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）+ 框架按输入 dtype 选择变体、以编译期 `DTYPE_X` 实例化区分。

**迭代一选型依据**：`AR_FULLLOAD` 是分区 B 最典型路径（单段 R 尾轴全载），一遍跑通"归约 → 广播 → 逐元素"完整复合链；dtype 取 float16：迭代一即验证 VF 寄存器 Cast 链 b16→b32→b16（`LoadAndCast` 升精度 + `CAST_RINT` 收缩）这一最难路径，且 4 项穿刺（`ELEWISE` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG`）在 4 个模板上下文中验证同一 Cast 公共组件（`l2_normalize_regbase_common.h` 的 `LoadAndCast`/`StoreY`）；迭代二扩展 float32 为纯子集（无 Cast 直算、UB 预算系数更宽），属低风险增量。与 `docs/PLAN.md` 迭代一口径一致（单 dtype float16、验收 float16 L0 核心用例，迭代二扩展双 binary）。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |

各类别强制约束条目（均可追溯至 spec.yaml 切片或 DESIGN_PREP.md，不引入新事实）：

- **Programming Model（§3.1）**：RegBase（SIMD-Regbase）四层模型——Host tiling → kernel outer shell（TPipe/TQue/TBuf）→ UB 层 CopyIn/Compute/CopyOut → VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算）；目标 DAV_3510 / arch35 / ascend950，只新增 arch35 代码，不修改 A2/A3 任何代码路径与配置。
- **Compute Chain（§3.5, §3.6）**：`y = x / sqrt(max(sum(x², axis, keepdims), eps))`；`axis=[]` 时 `s = x²` 不归约（禁止隐式替换为全轴归约或默认轴 1）；**先 `Maxs` 后 `Sqrt`**（eps 位于 sqrt 内部，与同族 grad 顺序相反，禁止照抄）；负轴按 rank 转正，越界报 `attribute_value_out_of_range`；`eps` 不做任何值域校验（默认精确 `1e-4f`）；rank ∉ [1,8] 拒绝；输出 shape/dtype 与输入完全一致。
- **API Constraints（§3.6, §3.7）**：只允许使用 DESIGN_PREP §3 验证记录中"已验证"的 API（SDK header + RegBase 白名单双源）；`ReduceSum<Pattern::Reduce::AR/RA>` 的 `srcShape` 用对齐后列数、AR 行 stride 按 2VL（fp32 128 元素）对齐；repeat 形态 `repeatTimes` ≤ 255，超大 tile 先拆分；TilingKey 分发仅用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`（编译期 `if constexpr`），全文禁用 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。
- **Precision Strategy（§4.2, §5.2）**：FP16 输入强制升 FP32 中间计算（VF 寄存器 Cast，不物化 FP32 中间 buffer），输出前 Cast 回 FP16（RoundMode `CAST_RINT`）；Golden 采用 FP64 oracle（tensorflow cast float64 → `tf.math.l2_normalize`），禁止用 PyTorch `F.normalize` 充当 Golden；验收按混合容差 + `required_matched_ratio ≥ 0.99` + `max_abs_error_limit` 双门槛（FP16：rtol=atol=2^-9、limit 0.1；FP32：rtol=2^-10、atol=2^-16、limit 0.01）；NaN/Inf/零分母/空 Tensor 行为在设备 probe 结论回写前不生成 Golden 断言。
- **Memory Strategy（§3.9, §3.10）**：UB 容量与核数运行时获取（`GetCoreMemSize(CoreMemType::UB, ...)` / `GetCoreNumAiv()`），禁止硬编码 248KB 或核数；输入/输出队列双缓冲（`InitBuffer(que, 2, size)`）；分母广播零物化（`DIST_BRC_B32` / repeat `src1RepStride=0`）；各模板核内独立完成、无 workspace；UB 预算按模板逐项核算且 ≤ 运行时可用 UB。
