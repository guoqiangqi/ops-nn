# FakeQuantWithMinMaxVarsPerChannel 迭代执行计划

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（单阶段 A1-Main，以编译通过为目标） | 2026-05-21 | tianye |
| v1.1 | 与 DESIGN.md v1.1 / REQUIREMENTS.md v1.1 联动：任务 4 Host Tiling 补充 `kCmax = 4096` 校验；风险表追加 BROADCAST_MODE / Cmax / Compare 256B 对齐 / Select 不重叠等承接项 | 2026-05-21 | tianye |
| v1.2 | 与 DESIGN.md v1.2 / REQUIREMENTS.md v1.2 联动：移除 `kCmax = 4096` 校验，引入 (tileN × tileC) 二维切分；TilingData 新增 tileC / cTileNum / cTileTail | 2026-05-21 | tianye |
| v2.0 | 与 DESIGN.md v2.0 / REQUIREMENTS.md v2.0 联动：(1) 任务 4 Host Tiling 全面重写：拆分为 SelectMode + MergeInputShape + CalcNativePCBlock（二路竞争）+ CalcNativePCUB（行相关 / 行无关字节模型 + 多行 / 单行二路决策）+ WriteTilingData + TilingResult；(2) 任务 5 TilingData 对齐 skill QuantizeTilingData 通用结构；(3) 任务 6 TilingKey 重写为 4 维 `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)`；(4) 任务 8 Kernel 主类全面重写：三层嵌套 + PrepareChannelScalarsForSegment + VF Compute；(5) 新增任务 9 CastTrait base.h | 2026-05-21 | tianye |
| **v2.2** | **与 DESIGN.md v2.2 方案 A 联动（PrepareChannelScalarsForSegment 完全下沉 VF）**：(1) 任务 4 Host Tiling 微调：UB 字节模型重算 —— 行无关字节仅 `(min+max)×BUF_NUM×align_up(L,64) = 16L`（删除 channelBytes/floorTmpBytes/scratchBytes/oneVecBytes），RESERVED_UB 回调到 1 KB；可选优化 TilingData 增加 invQuantRange 字段 host 算好下发（本版本由 kernel Init 计算，TilingData 字段集不变）；(2) **任务 8 Kernel 主类精简**：删除 7 个行无关 TBuf（scaleBuf_/nudgedMinBuf_/nudgedMaxBuf_/boolBothZeroBuf_/scratchBuf_/oneVecBuf_/floorTmpBuf_）；删除 PrepareChannelScalarsForSegment 私有方法；新增 `invQuantRange_` float 成员；ProcessSegment 精简为 `CopyIn → DeQue → for baseN { CopyInX → Compute(minSeg,maxSeg) → CopyOut } → FreeTensor`；(3) **VF Compute 三阶段重构**：阶段 1 Load → 阶段 2 在 RegTensor 内重算 scale/nudgedMin/nudgedMax/bothZero/zpFromMin/nudgedZp 全链路 → 阶段 3 主公式；使用 Reg::Sub/Muls/Abs/Add/Compares<T,CMPMODE>/Select(三 RegTensor)/Maxs/Mins/Adds/Cast/Div/Mul；构造 vregZero/One 常量寄存器（Sub(min,min) / Adds(zero,1.0f)）；(4) **任务 9 CastTrait base.h 保持不变**（v2.1 已锁定）；(5) **新增寄存器压力评估子任务**（任务 8.5）：编译产物生成后用 objdump 验证 VF iter 内 RegTensor 活跃数 ≤ 32（构建检验环节）；(6) 风险表追加 VF 域 vs kernel-side API 签名差异行 + 寄存器压力评估行 | **2026-05-21** | **tianye** |

---

## ⚠️ 范围限制（精简为单阶段）

本算子开发**严格对齐 REQUIREMENTS.md / DESIGN.md「以编译通过为目标」**：

| 类别 | 范围 |
|------|------|
| ✅ **包含** | A1-Main 主线代码开发（op_host 算子定义 / Tiling + op_kernel Kernel 实现 + CastTrait base.h + 构建脚本），自定义算子包编译通过、Kernel 二进制生成 |
| ❌ **不做** | 阶段二 B 轨道 ST 用例开发、A2 轨道 UT 开发、汇合验证、测试工程师验收、阶段三性能验收、阶段四上库（README / 调用示例 / 代码检视 / 开发总结）|

> **不分迭代一 / 二 / 三**：本次只规划一个唯一阶段。

---

## 单阶段：A1-Main 代码开发（编译通过）

### 目标

完成 fake_quant_with_min_max_vars_per_channel 自定义算子的 **op_host + op_kernel 主线代码开发**（v2.2 方案 A：PrepareChannelScalarsForSegment 完全下沉到 VF Compute，消除 7 个行无关 UB TBuf），使自定义算子包 `build.sh` 全程编译通过，生成 op_host 共享库与 Kernel 二进制。

### 任务清单（v2.2 方案 A）

| 序号 | 任务 | 输入参考 | 输出产物 |
|-----|------|---------|---------|
| 1 | 创建算子工程目录骨架（CMakeLists、build.sh）| add_example/build.sh、add_example/CMakeLists.txt | `fake_quant_with_min_max_vars_per_channel/CMakeLists.txt`、`fake_quant_with_min_max_vars_per_channel/build.sh` |
| 2 | 算子定义（op_host_def）| add_example_def.cpp + DESIGN v2.2 §6 OpDef 配置 + REQUIREMENTS §4 | `op_host/fake_quant_with_min_max_vars_per_channel_def.cpp` |
| 3 | Shape 推导（op_host_infershape）| add_example_infershape.cpp + DESIGN v2.2 §3.4.3 SelectMode 校验 | `op_host/fake_quant_with_min_max_vars_per_channel_infershape.cpp` |
| 4 | **Host Tiling（v2.2 字节模型重算）**| DESIGN v2.2 §3.4 全章节，**关键变更**：§3.4.6 CalcNativePCUB 字节模型重算 —— 行无关字节仅 `(min+max)×BUF_NUM×align_up(L,64) = 16L`（删除 5 个 channel TBuf 字节、Floor tmp 16 KB、scratch mask 段）；RESERVED_UB 回调到 1 KB | `op_host/arch35/fake_quant_with_min_max_vars_per_channel_tiling.cpp` |
| 5 | TilingData 结构体（保持不变）| DESIGN v2.2 §3.2 + skill QuantizeTilingData 通用结构；字段集与 v2.1 完全一致 | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_data.h` |
| 6 | TilingKey 模板参数（保持不变）| DESIGN v2.2 §3.3 + add_example_tiling_key.h；维度 `(D_T_X, MODE=2, HAS_ZP=0, ROUND_MODE=0)` | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_tiling_key.h` |
| 7 | Kernel 入口（arch35）| add_example_arch35.cpp + DESIGN v2.2 §3.5.2 | `op_kernel/fake_quant_with_min_max_vars_per_channel_arch35.cpp` |
| **8** | **Kernel 主类（v2.2 方案 A 重构）**：删除 7 个行无关 TBuf；删除 PrepareChannelScalarsForSegment 私有方法；新增 invQuantRange_ float 成员；ProcessSegment 精简为 `CopyIn → DeQue → for baseN { CopyInX → Compute(minSeg,maxSeg) → CopyOut } → FreeTensor`；**Compute 全量重构**为 `__VEC_SCOPE__` 三阶段（Load / prepare RegTensor 重算 / 主公式），全部使用 Reg::* MicroAPI（Sub/Muls/Abs/Add/Compares<T,CMPMODE>/Select 三 RegTensor/Maxs/Mins/Adds/Cast/Div<float,ZEROING>/Mul）；构造 vregZero/One 常量寄存器（Sub(min,min) + Adds(zero,1.0f)）| add_example.h + DESIGN v2.2 §3.5.3 + §3.5.4 + §3.5.5 + §3.5.6 + `ascendc-regbase-best-practice` skill `regbase_api_whitelist.md` | `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel.h` |
| 8.5 | **寄存器压力验证（新增）**：编译后用 objdump 或 RegBase 调试工具验证 VF iter 内 fp32 RegTensor 活跃 ≤ 16（理论 21，编译器收缩后），int32 ≤ 2；如超 32 fp32 vec reg → 拆分 VF iter 或降级回 v2.1 行无关常驻路径 | DESIGN v2.2 §3.5.5 寄存器压力分析 | 编译日志 + objdump 摘要（LOG.md 备注）|
| 9 | CastTrait base.h（保持不变）| DESIGN v2.2 §3.5.1（v2.1 已锁定）| `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_base.h` |
| 10 | 编译验证（`bash build.sh`） | 全部上述源码 | 编译日志（无错误）、`build/` 下 op_host 共享库、Kernel 二进制 |

### 依赖关系（v2.2）

```
任务 1（工程骨架）
   ├── 任务 2 算子定义
   ├── 任务 5 TilingData ─┐
   ├── 任务 6 TilingKey ──┼─── 任务 4 Host Tiling ─┐
   ├── 任务 3 InferShape  │                          │
   ├── 任务 9 CastTrait base.h ──┐                   │
   ├── 任务 8 Kernel 主体 (v2.2 重构) ─┤              ├── 任务 7 Kernel 入口 ── 任务 10 编译 ── 任务 8.5 寄存器压力验证
   │                                    │              │
   └────────────────────────────────────────────────┘
```

> 实操可一次性发起 1-9 全部代码，最后跑 10 编译 → 8.5 验证；编译失败按错误信息回到对应任务定位。

### 验收标准（编译通过判定）

**编译通过的"成功"条件**：

1. ✅ `build.sh` 执行结束 `exit code == 0`
2. ✅ 编译日志无 `error:` 行（warning 允许，但需记录在 LOG.md 备注）
3. ✅ 产物生成：
   - op_host 共享库（`build/op_host/libfake_quant_with_min_max_vars_per_channel.so` 或类似名）
   - Kernel 二进制（`build/op_kernel/...` 或 `build/_CPack_Packages/...` 下的 `.json` + `.o`）
4. ✅ Tiling 注册成功（`build/autogen/` 下生成 `op_proto.h` 或类似元数据，不报"Tiling not found"）

**判定规则**：

| 状态 | 判定 | 处理 |
|------|------|------|
| ✅ 全部 4 项达成 | **A1-Main 通过** | 更新 LOG.md，标记单阶段完成；本次开发结束 |
| ⚠️ Step 1-3 达成、Step 4 失败 | **部分通过** | 检查 OpDef `AddConfig("ascend950", ...)` 与 TilingKey 注册一致性 |
| ❌ Step 1 失败（编译报错） | **未通过** | 按编译报错回归到具体任务（任务 2-9），定位错误并修复 |

---

## 不在范围内（明确禁止启动的任务）

为避免范围扩散，以下任务**本次开发明令禁止启动**：

| 禁止启动任务 | 理由 |
|-------------|------|
| 测试工程师 B 轨道 ST 用例（包括 CPU Golden、aclnn 调用脚本）| 用户明确"不拓展通路和验证" |
| A2 轨道 op_host UT / op_api UT | 同上 |
| 汇合验证 / 联调（NPU 上跑 ST） | 当前环境无 NPU 设备 + 范围限定 |
| 测试工程师验收（iter*-acceptance-report.md）| 同上 |
| 性能验收（profiling + 性能对比）| 用户明确"不做性能验收" |
| 代码检视（4.2 阶段）| 用户明确"不上库" |
| 文档与示例（4.1 阶段：README、test_aclnn_fake_quant_*.cpp）| 同上 |
| 开发总结（4.3 阶段）| 同上 |
| op_api 通路（aclnn_*.cpp / aclnn_*.h / *.cpp / *.h L0+L2）| 用户明确"不实现 op_api 通路" |
| op_graph 通路（_proto.h / _graph_infer.cpp）| 用户明确"不实现图模式" |

---

## 关键风险与应对（v2.2 方案 A）

| 风险 | 应对 |
|------|------|
| **VF 域 vs kernel-side API 签名差异（任务 8 核心）**| `Reg::Compares<T, CMPMODE>` 模板参数包含 CMPMODE（与 kernel-side 相反）；`Reg::Select(dst, src0, src1, mask)` 三 RegTensor + MaskReg（与 kernel-side 双模式完全不同）；**禁止把 kernel-side 写法直接搬到 `__VEC_SCOPE__` 内**。开发时严格对照 DESIGN v2.2 §3.6 验证表的 VF 行 |
| **VF 域 Select 无标量参数版** | 必须构造 vregZero（`Sub(vregMin, vregMin)`）和 vregOne（`Adds(vregZero, 1.0f, mask)`），作为 Select 的 src0/src1 RegTensor 入参；**不要尝试传标量** |
| **寄存器压力（任务 8.5 验证项）** | DESIGN v2.2 §3.5.5 分析：fp32 RegTensor 活跃峰值 ~21，编译器收缩后 ≤ 16，安全。开发后用 objdump 验证 vec reg 使用数 ≤ 32；如超限：(a) 用 `Reg::Sub(scaleSafe, scaleSafe, scaleSafe) + Adds(1.0f)` 在阶段 3 重新构造 vregOne 而非整 iter 持活，(b) 把 prepare 阶段拆为前后两个 `__VEC_SCOPE__`，(c) 必要时回退到 v2.1 行无关常驻 |
| **prepare 在 VF iter 重复执行的性能开销** | 设计预估 < 5% wall-clock；理由：(1) 全寄存器，无 UB 读写；(2) 与 Div 主瓶颈并行；(3) UB 释放带来 baseN 翻倍。开发完成后 profile 验证；若实测 > 10% → 评估 (a) 部分 prepare 落回 UB（混合方案）或 (b) host 提前算 invQuantRange、bothZero mask（部分常量化）|
| **Cast 链路（任务 8 + 任务 9）**| CastTrait 在 base.h（v2.1 已锁定）；VF 内 `Reg::Cast<int32_t, float, kCastFp32ToInt32Floor>` + 反 Cast 等价 floor 语义；不切 CAST_RINT（TF 兼容） |
| **dav_3510 无 Reciprocal**| fp32 除法走 `Reg::Div<float, ZEROING>`；不要试图用 `Reg::Reciprocal` 或 `Muls(x, 1.0f/scale)` 替代 |
| **VF LoadAlign 32B 对齐**| baseLen 按 VL=64 (256B) 对齐自然满足；inQueueMin_/Max_ Init 申请 `BUF_NUM × align_up(baseLen,64) × 4B` |
| **TilingData 字段保持不变**| v2.2 方案 A 不动 TilingData 字段集，避免 ABI 破坏（即使 invQuantRange 是 host 可算项也由 kernel Init 内算）|
| **Round 语义保留 floor+0.5（TF 兼容）**| 不切到 `CAST_RINT`；DESIGN v2.2 §1.3.3 / §3.5.5 多处强调 |
| `kernel *_regbase.h` 不 include `*_tiling_key.h` | skill §10 反模式；强制每份 kernel 头都 include |
| `Ops::Base::*` Tiling 工具函数路径变更 | 完全沿用 add_example_tiling.cpp 的 include 路径 |
| CMakeLists 中 ascend950 编译选项缺失 | 参考 add_example/CMakeLists.txt 的 arch35 配置 |
| OpDef `Attr` 默认值语法 | 参考 add_example_def.cpp |
| ascend950 配置缺失 | `OpAICoreConfig.AddConfig("ascend950", ...)` 必须配置 |

---

## 后续计划（非本次范围，仅作记录）

如需扩展开发，按工作流标准流程推进：

1. 迭代二：增加 BUFFER_MODE TilingKey 维度（双缓冲优化）+ 多 shape ST 用例
2. 迭代三：op_api L0/L2 接口实现 + ST 全覆盖 + 多 PER_MODE 扩展（PT / TPC / PH）
3. 阶段三：性能验收（与 TBE 基线对比，profile UB 利用率与 cube 使用率）
4. 阶段四：文档 / 示例 / 代码检视 / 上库

详见 DESIGN.md v2.0 §9「后续可演进方向」。
