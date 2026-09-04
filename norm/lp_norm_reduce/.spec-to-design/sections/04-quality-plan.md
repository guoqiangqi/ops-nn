## 4. 性能优化

### 4.1 并行策略

本算子复用 atvoss `ReduceSch` 归约模板框架（lp_norm_v2 同款，见 §3.1），多核切分与负载均衡由框架内建，算子侧只提供 axes/shape/dtype 输入参数，**不手工编写切分逻辑**。

| 并行维度 | 策略 | 依据 |
|---|---|---|
| 核间切分 | tiling 侧 `Tiling4ReduceOp<Dag>` 按 axes/shape 生成 `ReduceOpTilingData`（factorA/RCntPerCore、ubFactorA/R、basicBlock、resultBlock 等），kernel 侧框架按 tiling data 执行多核切分 | DESIGN_PREP §3.1-#8/#11 |
| 核数获取 | tiling 期 `TilingPrepare` 经 `PlatformAscendC::GetCoreNumAiv()` **动态获取**（950z=8 / 9599=72 / 950x=16，按 SKU 变化），**禁止写死核数** | DESIGN_PREP §2.4 / §4.1 |
| Pattern 判定 | Reduction 方法论（A/R 标记合轴 → 消除冗余维 → 合并相邻同类型轴 → AR/ARA/多轴 ARAR 判定 → 全载/分载）由框架 `DoReduceTiling` 内建实现，PatternID（Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA）编码进 TilingKey | DESIGN_PREP §2.1 |
| 负载均衡 | AR 模式（尾轴归约）按行 A1 均分到核；ARA 模式（非尾轴归约）按 `[R, tileA0Len]` tile 切分，tile 大小三约束取最小（UB 容量 / A0 维度 / 多核均衡）；多轴场景逐层 R 轴独立判定后展开为嵌套循环 | reduction/patterns.md 场景判定流程（框架内建） |
| tile 粒度 | basicBlock/resultBlock 由 tiling 按 UB 容量反推（`BASIC_BLOCK=64KB` 上限）；ubFactorA/ubFactorR 决定 UB 内 A/R 轴切片大小 | DESIGN_PREP §4.2 |
| 确定性档位 | `batchInvariant = (GetDeterministicLevel() == 3)`（V2 先例）：确定性 level==3 时 BatchInvariant 置 1，切分策略切换为 batch 不变式，满足 spec `determinism.bitwise_reproducible` | DESIGN_PREP §7.3 |
| 分支与切分正交 | 7 档 TemplateNum（p 分支）与 Pattern 维度正交编码，p 分支不影响切分；dtype 不进 TilingKey，由 per-dtype binary（3 条 x≡y）在 binary 匹配阶段分派 | DESIGN_PREP §2.2 / §3.5(c) |

### 4.2 流水线设计

| 流水线要素 | 设计 | 依据 |
|---|---|---|
| double buffer | **框架内建 ping-pong 双缓冲**（`reduce_sch.h` PRE_MTE2_NUM_TOTAL ×2 乒乓结构，`dag.h` `BUF_PING_PONG`），算子侧无需手工编排 InitBuffer/队列配对 | DESIGN_PREP §2.4 |
| CopyIn/Compute/CopyOut 流水 | 框架统一编排：GM → UB（`Vec::CopyIn`，DataCopyPad 封装；非连续多轴由框架按 `useNddma` 决定 NDDMA 多维搬运）→ 计算（Cast → Abs/Mul/Compare+Select/Power → Reduce{Sum/Max/Min}）→ Cast(out) → GM（`Vec::CopyOut`） | DESIGN_PREP §2.4 / §3.2 |
| 同步策略 | 框架内建事件同步；group 归约模式两阶段合并间使用核间同步（各核 partial → workspace → 合并） | DESIGN_PREP §2.4；reduction/patterns.md S5 |
| 全载/分载 | 由 tiling 按行数据量与 UB 容量判定：全载（整行/整块驻留 UB，中间结果直接复用，CopyIn 一次）与分载（分 chunk 搬入、跨 chunk 合并：Sum 累加 / Max·Min 取极值）均由框架 ReduceOp 内建 | reduction/patterns.md S1/S2；DESIGN_PREP §3.2-#23 |
| 尾块处理 | `ReduceSumOp/ReduceMaxOp/ReduceMinOp` 内建尾部对齐 padding（Sum 填充值=0、Max/Min 填充值=极值单位元，非空输入语义不受影响） | DESIGN_PREP §3.2-#23 |
| 空 Tensor 短路 | Empty pattern 走 `ReduceTensorEmpty` 填充路径，无数据搬运与计算开销；`outSize<=0`（非归约维为 0）直接返回不写 | DESIGN_PREP §3.1-#12 |
| workspace | 框架固定 16MB（`reduce_tiling.h` WORKSPACE_SIZE），仅 group 归约模式（R 太大单核处理不完、A 太小不足以多核并行，groupR>1 触发 `ProcessGroup`）使用，无新增资源需求 | DESIGN_PREP §2.4 / §4.3 |

### 4.3 性能目标与基线

- REQUIREMENTS §7 **未设定硬性性能指标**（性能达标验收为可选项）。需求未给出明确性能基线，后续以功能正确和基础带宽利用率为验收起点。
- **定性基线**（REQUIREMENTS §7）：参照同仓 `norm/lp_norm_v2`（atvoss ReduceSch 框架，arch35）的实现水平；本算子 DAG 为 V2 各分支去掉开根与 epsilon 夹紧尾节点的**前缀子集**，节点数 ≤ V2 同分支，同 shape/dtype 下 reduce 部分性能**不应劣于 V2**。
- 具体量化目标（如 AI Core 利用率、带宽利用率）由 3.2 验收阶段确定，并与 V2 同 shape/dtype 取数对标。

## 5. 风险评估

### 5.1 API 风险

DESIGN_PREP §3 API 验证记录 39 项**全部为"✅已验证"**（含真实路径+行号），无"待验证"项；下表为残留的执行期风险（与 DESIGN_PREP §6 风险表对应）：

| # | 风险项 | 等级 | 现状与处置 | 依据 |
|---|---|---|---|---|
| 1 | `Vec::Cast` 对 bf16 升/降精度语义（V2 tiling 对 BF16 复用 `Dag<half,float,half>` 实例化） | 中→**低** | 设计准备期已白盒闭环：升精度 `Tuple<float, bfloat16_t>` ∈ cast_none、降精度 `Tuple<bfloat16_t, float>` ∈ cast_round_all（CAST_RINT）均支持；tiling 侧实例化仅依赖 dtype 字节大小（sizeof(half)==sizeof(bfloat16_t)==2），结构等价。残留：ST 用 bf16×{P0, P_OTHER, P_INF} 实测回归 | DESIGN_PREP §3.5(a) / §6-#1 |
| 2 | INT_MIN 读 Int 属性的符号与宽度（int32 溢出风险） | 低，**已闭环** | 规范用法 `attrs->GetInt()` 返回 `const int64_t*`（Int 属性底层 int64_t），与 `2147483647LL / -2147483648LL` 直接比较，全域安全；不用 lp_norm_update 的 `GetAttrPointer<int>` int32 punning | DESIGN_PREP §3.5(d) / §6-#2 |
| 3 | `GET_TILING_DATA_WITH_STRUCT` 宏定义未随 toolkit 头文件发布（CCE 编译环境内置） | 低 | 按同包同编译环境家族先例采信（atvoss broadcast_sch.h 与 lp_norm_v2 kernel 均直接使用）；若编译期未定义属环境问题而非设计问题 | DESIGN_PREP §3.4-#36 / §6-#5 |
| 4 | `Vec::Power` 为高阶 API，需要 tmpBuffer | 低，**已闭环** | tiling 期按 V2 先例调 `GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)` 填充 reservedNode/reservedSize，框架据此从 UB 切分预留 | DESIGN_PREP §3.2-#18 / §3.4-#33 / §4.3 |
| 5 | `Cast` 在 3510 标记 `__ASC_USE_RESERVED_UBUF__`（编译器保留 UB 机制） | 低 | 家族 binary 默认配置可用，照抄 V2 无需额外处理；仅当 `--cce-disable-asc-reserved-ubuf` 编译开关时受影响 | DESIGN_PREP §3.5(a) 附带发现 |
| 6 | binary json（`op_host/config/ascend950/`，3 条 x≡y dtype 条目）是否随仓提交 | 低（开放） | lp_norm_update 不带 `op_host/config/`，V2 带；实现期按仓门禁决定（默认照 lp_norm_update 由构建生成，需要预编译 binary 再补 3 条） | DESIGN_PREP §6-#7 |

### 5.2 精度风险

承接 spec `numerical_tolerance`、`numerical_stability`、`extreme_inputs`、`determinism` 四要素：

**（1）容差口径**（spec `numerical_tolerance.per_dtype`，判定 `|actual-golden| ≤ atol + rtol×|golden|` 且 matched_ratio ≥ 0.99、max_abs_error ≤ 1e-3；来源：家族先例 lp_norm_v2 arch35 ST 实测口径，严于 ops-precision-standard 浮点计算类基线）：

| 输出 dtype | rtol | atol | metric |
|---|---|---|---|
| float16 | 1.0e-3 | 1.0e-3 | max_relative |
| bfloat16 | 5.0e-3 | 5.0e-3 | max_relative |
| float32 | 1.0e-4 | 1.0e-4 | max_relative |

**（2）数值稳定性**：FP16/BF16 输入内部升 FP32 计算累加（Abs/Mul/Power/Reduce 均在 FP32 域），最终 cast 回原 dtype（RINT）；误差主导项为最终一次输出 cast 舍入（FP16 尾数 10bit、BF16 尾数 7bit 量级），上表口径充分覆盖（spec `numerical_stability.techniques.promote_to_fp32_accumulation`）。

**（3）分支特殊风险**：

| 分支/场景 | 风险 | 应对锚点 |
|---|---|---|
| P0（非零计数） | 输出为精确非负整数，要求逐位一致（bitwise） | spec extreme_inputs `p=0` equals 4.0；ST 按精确值断言 |
| P_INF/P_NINF（±inf） | max/min 选择语义无累加误差，误差仅来自升精度与输出 cast 舍入 | spec boundary `p=INT_MAX/INT_MIN` equals 2.5 |
| P_OTHER（含负 p） | `Vec::Power` 路径固有精度损失（arch35 V2 同款）；p 转 float 后 \|p\|>2^24 有表示误差 | README 保留"负 p 时可能有精度差"caveat；ST 覆盖 p=-1/-2，超差 case 单独评估；验收按容差口径 |
| 负 p + 输入含 0 元素 | Σ\|x\|^p = inf（0 的负幂），输出 inf 不报错 | spec extreme_inputs equals "+inf" |
| fp16 上溢边界 | 输入 60000 内部 FP32 平方累加无中间溢出，Σ=1.44e10 超出 fp16 表示域，cast 回 fp16 输出 +inf | spec extreme_inputs fp16 equals "+inf" |
| NaN 传播 | sum/max/min 均传播 NaN | spec extreme_inputs `produces_nan`（整张量） |
| axes 含 shape=1 维 | canndev 契约原文注明的已知精度差，属契约内行为 | spec boundary `reduce_axis_size_1` matches_oracle；验收口径不变 |
| 重复 axes（[-1,1]/[1,1]） | 归一+保序去重语义；实测 torch 2.7.1 对重复 dim 抛 RuntimeError，与 canndev 行为分歧 | spec extreme_inputs equals 12.0：golden **不能用 matches_oracle**，期望值取去重后归约结果，由 golden.py 独立实现锚定 |

**（4）确定性**（spec `determinism`：required=true、accumulation_order=stable_in_axis、bitwise_reproducible=true）：并行 reduce 的切分与累加顺序由框架 tiling 固定（同族 V2 已验证），不在运行期随机化；P0/P_INF/P_NINF 分支天然确定；求和类分支同一 tiling 下结果可复现；确定性 level==3 时 batchInvariant 置 1 切换 batch 不变式切分。

### 5.3 性能风险

| 风险源 | 影响与评估 |
|---|---|
| 多 dtype × 多分支 | 3 dtype（x≡y）× 7 TemplateNum 分支：dtype 不进 TilingKey，由 3 条 per-dtype binary 在匹配阶段分派，运行时无分支开销；代价是 binary 数量与编译维护成本（照 V2 的 5 条 → 本算子 3 条，更少） |
| UB 容量 | 各分支 DAG 均为 V2 对应分支前缀子集（节点数 ≤ V2），UB 用量 ≤ V2 同分支同 dtype；V2 的三 dtype binary 已在 950 验证可编译运行，UB 预算由家族先例保证（DESIGN_PREP §4.3） |
| workspace | 固定 16MB 仅 group 归约模式（R 大 A 小）使用；两阶段合并（各核 partial → workspace → 合并）带来额外 GM 往返，由框架 groupR 阈值控制触发 |
| 尾块 | 非对齐尾块由框架 DataCopyPad padding + ReduceOp 尾部对齐处理，小 shape 场景存在 padding 开销（框架统一行为，非本算子特有） |
| broadcast | 无影响——spec `broadcast.kind: none`，本算子无广播语义 |
| 空 Tensor / Empty pattern | 短路填充路径，无计算开销；`outSize<=0` 不写，无性能风险 |

### 5.4 应对措施

| # | 风险 | 可执行动作 | 验证载体 |
|---|---|---|---|
| 1 | bf16 Cast 语义（5.1-#1） | ST 用 bf16×{P0, P_OTHER, P_INF} 三分支实测回归；失败则改为显式 `Dag<bfloat16_t, float, bfloat16_t>` 实例化 | TTK CSV（tests/ttk）bf16 用例 |
| 2 | INT_MAX/INT_MIN 边界（5.1-#2） | UT 覆盖 p=2147483647 / p=-2147483648 读取与分派断言 | arch35 tiling UT |
| 3 | 空输入 ±inf 报错（spec boundary 空 Tensor/空归约维 case） | tiling 期显式检查（totalNum==0 或任一归约维长度==0 且 p=±inf → `OP_LOGE` + `GRAPH_FAILED`）；UT 断言报错路径；ST 覆盖 spec 全部 raises_error case（空 Tensor×p=±inf、归约维长度 0×p=+inf） | arch35 tiling UT + TTK CSV |
| 4 | 负 p / 大 \|p\| 精度（5.2-（3）） | README caveat（V2 同款口径）；ST 覆盖 p=-1/-2；超差 case 单独评估（容差口径 spec numerical_tolerance） | README + TTK CSV |
| 5 | `GET_TILING_DATA_WITH_STRUCT`（5.1-#3） | 照家族先例使用；编译期未定义按环境问题上报处理，不改设计 | 编译验证（迭代一） |
| 6 | binary json 策略（5.1-#6） | 实现期按仓门禁决定：默认照 lp_norm_update 由构建生成，需要预编译 binary 时补 3 条 x≡y dtype 条目 | 仓门禁 / 构建产物 |
| 7 | 重复 axes golden 分歧（5.2-（3）） | golden.py 按 7 分支语义独立实现（含负轴归一 + 保序去重），期望值用 equals 锚定（如 [-1,1]→12.0），不用 matches_oracle | tests/assets/golden.py + TTK CSV |
| 8 | 性能基线缺失（4.3） | 3.2 验收阶段与 lp_norm_v2 同 shape/dtype 取数对标，以"不劣于 V2 reduce 部分"为验收起点 | 性能取数（后续阶段） |

## 6. 交付件清单

按 ops-nn 仓测试基建组织（UT：tests/ut/op_host + arch35 tiling UT；TTK：tests/ttk CSV + golden.py；GEIR example：examples/test_geir_*.cpp）。**本算子无 aclnn 接口**（REQUIREMENTS §3/§5），不交付 `op_api/`、无 aclnn 级测试；目录结构与文件清单依据 DESIGN_PREP §7.5：

- `CMakeLists.txt`：`SUPPORT_COMPUTE_UNIT=ascend950`、`TILING_DIR=arch35`、`ACLNNTYPE aclnn_exclude`（照 lp_norm_update；不采用 V2 的 DISABLE_IN_OPP TRUE）
- `op_graph/`：`lp_norm_reduce_proto.h`（与 `op_nn_proto_extend.h` L2332 REG_OP 逐字一致，**复用不新增不修改**）+ `lp_norm_reduce_graph_infer.cpp` + `CMakeLists.txt`（`add_graph_plugin_sources()`，两兄弟算子同款）
- `op_host/`：`lp_norm_reduce_def.cpp`（属性 Int(2)/ListInt({})/Bool(false)/Float(1e-12f)；仅 `AddConfig("ascend950")`；`ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")`）+ `lp_norm_reduce_infershape.cpp`（InferShape：axes 空→全轴/负轴归一/keepdim + InferDataType）+ `arch35/lp_norm_reduce_tiling_arch35.{h,cpp}`（含空输入 ±inf 报错检查）
- `op_kernel/`：`lp_norm_reduce_apt.cpp`（REDUCE_TPL_PARAM + TemplateNum 7 分支 kernel）+ `arch35/lp_norm_reduce_dag.h`（7 分支 DAG）+ `arch35/lp_norm_reduce_tiling_key.h`（TemplateNum 4bit，0..6）+ `arch35/lp_norm_reduce_tiling_struct.h`（`{ReduceOpTilingData reduceTiling; float p;}`）
- `op_api/`：**不适用**——本算子无 aclnn 公开接口（REQUIREMENTS §3），不交付
- `tests/ut/`：`op_host/test_lp_norm_reduce_infershape.cpp`（InferShape/InferDataType UT）+ `op_host/arch35/test_lp_norm_reduce_tiling_arch35.cpp`（tiling UT 全矩阵，照 V2 UT，含 ±inf 空输入报错断言与 INT_MAX/INT_MIN 边界）
- `tests/st/`：ST 用例（对齐 lp_norm_update ST 形态）；TTK kernel 级用例 `tests/ttk/ttk_kernel_lp_norm_reduce.csv`（覆盖 7 分支 × 3 dtype × spec boundary_conditions / extreme_inputs 锚定 case）+ golden `tests/assets/golden.py`（7 分支语义 golden，numpy 实现，含负 p / ±inf / 非零计数 / 负轴归一去重）
- `examples/`：`test_geir_lp_norm_reduce.cpp` + `arch35/test_geir_lp_norm_reduce.cpp`（GEIR 图模式样例，照 test_geir_lp_norm_update.cpp 形态；静态图 + 动态图，动态图看护 InferShape/InferDataType）
- `README.md`：算子说明 + 负 p / axes 含 shape=1 维精度差 caveat（V2 同款口径）
- `docs/TEST.md`：测试执行说明与结果记录（UT / TTK / GEIR 样例三层）
- `docs/PLAN.md`：迭代执行计划（本设计流程 §7 的独立承接文档，与下表保持一致）

## 7. 迭代规划

TilingKey 数量 = 7 档 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER，DESIGN_PREP §2.2）≥ 7 → **iteration_count = 3**（必须穿刺）。摘要表如下（与独立 `PLAN.md` 保持同一划分，承接 DESIGN_PREP §8 迭代基线）：

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 骨架搭建 | 工程骨架（CMakeLists/def/infershape/proto/graph_infer）+ P2 主路径（单 TemplateNum 档位，fp16/fp32 per-dtype binary） | 核心路径用例：infershape UT（axes 空/负轴/keepdim） | L0 基础用例（TTK 冒烟：P2 × fp32/fp16，axes=空/内层） |
| 迭代二 | 策略完善 | 全 7 TemplateNum 分支 + bf16 dtype + 空 Tensor/负 p/重复 axes 边界处理（含 tiling 期空输入 ±inf 报错） | Tiling 分支覆盖：arch35 tiling UT 全矩阵（7 分支分派、INT_MAX/INT_MIN、±inf 空输入报错断言） | 多 shape/边界用例（穿刺：P0/P_INF/P_NINF/P_OTHER × bf16，p=INT_MAX/INT_MIN/-1） |
| 迭代三 | 规格完整 | GEIR 静/动态图样例 + 全 dtype × 全分支 × 全边界 + README/交付收尾 | 全覆盖用例 | ST 全量（spec boundary_conditions 17 case + extreme_inputs 5 case 全覆盖）+ GEIR 动态图 InferShape/InferDataType 看护 |

> 本算子无广播（spec `broadcast.kind: none`），迭代三的规格完整项为"全 dtype + 全边界"，无广播项。

## 8. Design Contract

> 以下章节为开发阶段的强制约束，Developer 实现必须逐条符合。

| 约束类别 | DESIGN.md 来源 |
|---------|---------------|
| Programming Model | §3.1 |
| Compute Chain | §3.5, §3.6 |
| API Constraints | §3.6, §3.7 |
| Precision Strategy | §4.2, §5.2 |
| Memory Strategy | §3.9, §3.10 |

各类别强制约束（逐条可追溯 spec 切片或 DESIGN_PREP）：

**Programming Model（§3.1）**

1. 技术路线为 atvoss `ReduceSch` 归约模板框架（lp_norm_v2 同款，用户已批准），不得另起手写 kernel 分支（DESIGN_PREP §1）。
2. 平台隔离红线：OpDef 仅 `AddConfig("ascend950")`；kernel/tiling 代码仅放 `arch35/` 子目录，无 base（A2A3）kernel，不影响 A2/A3 行为（REQUIREMENTS §8.2）。
3. TilingKey 分发一律用模板参数 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL`（kernel 侧编译期展开）+ `ASCENDC_TPL_SEL_PARAM`（host 侧取 key 并 SetTilingKey）；**禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**（Agent 公共约束；DESIGN_PREP §2.2）。
4. kernel 文件名与 `ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")` 一一对应（DESIGN_PREP §3.5(b)）。
5. 调用形态仅 GEIR 图模式；无 aclnn（`ACLNNTYPE aclnn_exclude`），不提供 torch_npu 单算子 / torch.compile 入图支持（REQUIREMENTS §3/§8.4）。

**Compute Chain（§3.5, §3.6）**

1. 7 分支 TemplateNum（P0/P1/P2/P3/P_INF/P_NINF/P_OTHER，编号 0..6 照抄 V2），各分支 DAG = V2 对应分支删尾节点（Sqrt / Power-recp / Maxs）（DESIGN_PREP §7.1）。
2. 功能红线：不开 p 次根、不夹 epsilon——输出即 Σ|x|^p（spec `op.description`；REQUIREMENTS §8.1.1）。
3. 设计红线：**禁用** V2 的 `ChechReduceAxisIsOne→P1` 捷径（该优化依赖"结果开 1/p 根"，V1 输出 Σ|x|^p ≠ |x|，照抄会算错）（REQUIREMENTS §8.1.2；DESIGN_PREP §1）。
4. p 分派为整数比较：`p==2147483647→P_INF`、`p==-2147483648→P_NINF`、`0/1/2/3→P0/P1/P2/P3`、其他（含负 p）→`P_OTHER`；负 p 统一走 `Vec::Power`，数学正确（用户已批准）（DESIGN_PREP §7.3；REQUIREMENTS §4.5）。
5. tiling data 仅 `{ ReduceOpTilingData reduceTiling; float p; }`，相对 V2 删去 recp/epsilon 字段（DESIGN_PREP §7.4）。
6. axes 语义：空→全轴归约；负轴按 axis+rank 归一；计算语义按归一+保序去重消费（spec `attributes.axes`；tiling 层照 V2 std::set 去重先例）。

**API Constraints（§3.6, §3.7）**

1. p 属性读取用 `attrs->GetInt()`（返回 int64_t），禁止 int32 punning（DESIGN_PREP §3.5(d)）。
2. 空输入 ±inf 报错在 tiling 期显式检查：`(totalNum==0 || 任一归约维长度==0) && (p==INT_MAX || p==INT_MIN)` → `OP_LOGE` + `GRAPH_FAILED`；sum 类分支空输入由 kernel `Process(0.0f)` 填 0；非归约维为 0 由框架 outSize==0 不写（DESIGN_PREP §3.5(e)；spec boundary 4 个空 Tensor case）。
3. P3/P_OTHER 分支 tiling 期必须调 `GetPowerTmpBufferFactorSize` 预留 Power tmpBuffer（DESIGN_PREP §3.4-#33 / §4.3）。
4. 实现只允许使用 DESIGN_PREP §3 验证记录内的 API（39 项全部已验证）；如需记录外 API，必须先回到设计阶段补充验证，禁止现场凭记忆采信。
5. `Vec::Maxs` 不使用（epsilon 夹紧是 LpNormUpdate 职责）（DESIGN_PREP §3.2-#22）。

**Precision Strategy（§4.2, §5.2）**

1. FP16/BF16 输入升 FP32 计算累加，最终 cast 回原 dtype（RINT）；±inf 分支 promote 规则照 V2 `GetPromoteType`（half→half、bfloat16_t→float、float→float）（spec `dtype_policy.accumulator_dtype`；DESIGN_PREP §2.3）。
2. 输出 dtype 恒等于输入（契约红线，无 V2 的 x=FP16→y=FP32 组合）（spec `outputs[].dtype_rule`；REQUIREMENTS §8.1.3）。
3. dtype 支持面不得窄于 canndev 公开契约：FP16/FP32/BF16 三种必须支持（BF16 为红线项），同时不做契约外功能（REQUIREMENTS §8.1.4）。
4. P0 分支输出为精确非负整数，逐位一致（bitwise）（REQUIREMENTS §4.6）。
5. 验收容差按 spec `numerical_tolerance.per_dtype`：FP16 (1e-3, 1e-3)、BF16 (5e-3, 5e-3)、FP32 (1e-4, 1e-4)，matched_ratio ≥ 0.99、max_abs_error ≤ 1e-3；P_OTHER（含负 p）超差 case 单独评估，README 保留 caveat（spec `numerical_tolerance`；REQUIREMENTS §4.6）。
6. 确定性：切分与累加顺序由框架 tiling 固定，同一 tiling 下 bitwise 可复现；确定性 level==3 时 batchInvariant 置 1（spec `determinism`；REQUIREMENTS §8.3）。

**Memory Strategy（§3.9, §3.10）**

1. UB 容量 tiling 期经 `GetCoreMemSize(CoreMemType::UB)` 动态获取（950PR/950DT 实测 253952B/248KB），禁止写死（DESIGN_PREP §4.1）。
2. 核数经 `GetCoreNumAiv()` 动态获取，禁止写死（DESIGN_PREP §2.4）。
3. kernel 侧 Buffer 模型按框架：UB 总占用 = preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16KB)，basicBlock/resultBlock 由 tiling 按 UB 容量反推（BASIC_BLOCK=64KB 上限）（DESIGN_PREP §4.2）。
4. workspace 固定 16MB（框架常量），仅 group 归约模式使用，不新增超出框架的资源需求（DESIGN_PREP §4.3；REQUIREMENTS §8.2）。
5. UB 预算由家族先例保证（各分支 DAG ≤ V2 同分支同 dtype），无需独立推导上界；P3/P_OTHER 的 Power tmpBuffer 额外预留必须落实（DESIGN_PREP §4.3）。
