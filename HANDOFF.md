# HANDOFF 文档：matmul 9201/9202 归一项目完整上下文

> 最后更新：2026-10-18 21:00（第5次更新：PreSmoke qbmm 崩溃分析 + 对照实验）
> 项目：ops-nn (cann/ops-nn fork) + ops-tensor (cann/ops-tensor fork)
> PR：cann/ops-nn #11691、cann/ops-tensor PR#438

---

## 〇、最新状态（2026-10-18 21:00 快照）

### ops-nn
- **最新提交**：`dd34a646d`（qbmm workspace 修复恢复 upstream，qbmm/gemm_v3 与 upstream 零差异，82 文件变更）
- **基座**：upstream/master `92cea9c38`
- **工作区**：干净
- **PR**：https://gitcode.com/cann/ops-nn/merge_requests/11691
- **PR 标题已更新**：`feat(matmul): 9201/9202与3510架构归一，streamK workspace对齐修复`（git credential API PATCH）
- **OPTENSOR_TAG_ID** = `8855ca67d`（fork master = preAllocation 完整特性提交，⚠️ 不是"基线+尾参"！）

### 当前等待
- CI on `dd34a646d`（**对照实验**：qbmm 与 upstream 逐字节一致后重跑 PreSmoke_A2，验证 15 例 double free 崩溃是否复现）
- 判读：仍崩=环境/叠加问题（找 CI 团队跑 upstream master 基线）；过了=那 4 行有未知执行路径

---

## 〇b、旧状态（2026-10-17，已被上面取代）

### ops-nn
- **最新提交**：`dd1e8cac8`（gemm_v3 完全恢复 upstream + qbmm 全部恢复 upstream 仅保留 workspace 修复 + ascendc_config.json 恢复 upstream）
- **基座**：upstream/master `92cea9c38`
- **工作区**：干净
- **PR**：https://gitcode.com/cann/ops-nn/merge_requests/11691
- **OPTENSOR_TAG_ID** = `cae560e`（fork master，URL 已改指 fork）

### ops-tensor（master 分支）
- **最新提交**：`cae560e`（:92 加 `false` 尾参）
- **submodule**：`include/tensor_api` = `fd575d8`（官方特性分支 pin）
- **.gitmodules URL**：`cann/asc-devkit.git`（官方，已从 hyolee fork 回退）
- **工作区**：干净

### 当前 PR 变更文件清单（vs upstream `92cea9c38`，共约 88 文件）

| 目录 | 文件数 | 内容 |
|---|---|---|
| matmul/mat_mul_v3 | 29 | 9201/9202 归一 + streamK workspace + windowLen + UT 金标 |
| matmul/fused_mat_mul | 18 | 9201 适配 + review fix + UT 金标 |
| matmul/batch_mat_mul_v3 | 17 | 9201/9202 归一 + iterbatch TENSOR 注册 + UT 金标 |
| matmul/common/cmct | 11 | 7 处 9201 守卫 + workspace 修复 |
| matmul/common/op_api | 1 | cube_util.h (IsNpuArch3510Series) |
| matmul/quant_batch_matmul_v3 | 1 | 仅 qbmm_streamk_tiling.cpp workspace 修复 |
| matmul/quant_batch_matmul_v4 | 1 | 仅末尾换行（钩子加的，忽略） |
| matmul/weight_quant_batch_matmul_v2 | 2 | 仅末尾换行（钩子加的，忽略） |
| matmul/transpose_batch_mat_mul | 1 | 9201 守护 |
| cmake/third_party | 1 | ops-tensor.cmake pin 指向 fork |
| tests/ut/common | 1 | test_cube_util.cpp |

### ⚠️ 关键发现（2026-10-17 晚）

**upstream `92cea9c38` 已经有 qbmm 960dt/pr 全套支持**（CMakeLists + def.cpp + binary config 全在）！之前的"回退"其实是在删 upstream 的东西。现已完全恢复 upstream 原状，仅保留我们的 workspace 精度修复。

**gemm_v3 也已完全恢复 upstream**（PR 中不再显示 gemm_v3 修改）。用户计划单独提 gemm_v3 适配代码。

---

## 九、2026-10-18 PreSmoke_A2 qbmm 崩溃分析（run#12541，重要！）

### 事件
- CI run#12541（提交 dd1e8cac8）：PreSmoke_A2（910B4）上 **quant_batch_matmul_v3 全部 15 个 eager example 崩溃**（double free or corruption (!prev) → SIGABRT），每个启动 ~6.4s 后崩，崩溃前零运行时日志
- CI 报告定界为"qbmm_streamk_tiling.cpp workspace 公式收窄"——**经分析该定界基本错误**

### 已排除（证据链完整）
1. **streamK tiling 在 910B4 不可达**：tiling 分发 `quant_batch_matmul_v3_tiling.cpp:1567-1577`——910B4 走 legacy registry {0,1,2} 或 s8s4→DAV_RESV 策略链 {ITER_BATCH, CUBE_BASIC_API_ASW, CUBE_ASW}，均不含 MX_STREAMK；`tiling_templates_registry.h:178` DoTilingImpl 只遍历 priorities 列表；legacy DoOpTiling 不委托 streamK
2. **910B qbmm 执行链路 = upstream 原版**：910B kernel = 根目录老 kernel（CMakeLists 无 KERNEL_SRC，不引 blaze/cmct）；qbmm 已恢复 upstream
3. **ops-tensor fork（pin 8855ca6）对 910B 编译惰性**：fork 的 16 文件全是 blaze 头，只被 arch35 kernel（950/960/mc62）引用；全仓扫描（排除 tests/examples/arch35/third_party）零引用
4. **tensor_api 子模块 pin 与官方相同**（fd51475d8，.gitmodules URL=cann/asc-devkit.git 官方）
5. **TCubeTiling/kernel_tiling.h 来自 CANN 工具链**（cann-x.x.x/ascendc/include/highlevel_api/tiling），不在我们仓库，共享结构错位理论不成立
6. **aswWindowLen 无跨算子污染**：加在各 op 自己的 arch35 tiling data 结构里（mat_mul_tiling_data.h 等），qbmm 的结构没动
7. **qbmm 组合 op_api（quant_matmul_v4_process.cpp）= upstream 原版**（:538 的 DAV_9201/9202 是上游自己的）

### fork pin 真相（重要认知修正）
- 当前 pin `8855ca67d...` = **preAllocation 完整特性提交**（"GM->L1拷贝支持9201/9202 preAllocation特性（放开验证，3510/host隔离）"，16 文件）
- HANDOFF 之前记录的 "cae560e = 基线+false尾参" **是错的**——cae560e/8855ca6/8d17919/ae9e4a6/16e1bff 全是同一 preAllocation 提交的不同 hash（重复 rebase），8855ca6 = cae560e + :92 加 false 尾参（1 行差异）
- fork 改动明细：① windowLen 参数化（Params 加字段，默认 4=老行为，安全）② streamK workspace 偏移 256×256→baseM×align32(baseN)（kernel 侧）③ sync.h 双 flag 行为从模板默认改为 #if __NPU_ARCH__==3510 宏守卫 ④ 4 个头文件守卫从 `==3510` 放宽为 `defined(__NPU_ARCH__)`（compute.h/datamove.h/epilogue compute.h/weight_prologue_mx.h）⑤ copy_gm_to_l1.h if constexpr→宏守卫
- run#12541 是本项目**第一次跑到 example 运行期**的 PreSmoke（之前全卡 gemm_v3 链接），preAllocation fork 从未在 910B 冒烟过

### executor.log 关键发现（3_smoke executor.log 在 ops-nn_next 根目录）
- 运行时 = CANN 9.3.0，vendor 包 `opp/vendors/<op>_nn/` 由 PR 编译产物安装
- **多包叠加时间线**：bmm 例子=1 包共存→全过；matmul_v3=2 包→全过；**qbmm=3 包共存→全崩**（transpose/wqbmm 作为 qbmm 依赖打入 qbmm 包内，不单独安装）
- qbmm vendor 包内容 = qbmm + trans_quant_param_v2 + convert_weight_to_int4_pack + quant_batch_matmul_v4 + transpose_batch_mat_mul
- 例子调用已废弃的 aclnnQuantMatmulV3/V4 组合（CANN 9.3.0 提示 2026.12 废弃迁 V5）；组合实现在 qbmm 包 opapi_quant_batch_matmul_v3.so（upstream 代码）；组合内部 l0op:: 只调 Contiguous/Reshape/TransData/Transpose/ViewCopy + l0op::QuantBatchMatmulV3/V4
- 各包 so 唯一命名（ophost_<op>.so / opapi_<op>.so），静态分析找不到符号冲突机制

### workspace 公式安全性结论（用户确认的认知）
- baseM/baseN 硬封顶 256（base_block_calculator.cpp:176-178 `min(shape, 256)`）→ per-AIC packed 槽位 ≤ 256×256 恒成立
- 布局一致性由 kernel 内部保证（写入侧+归约读取侧都在 fork 头文件，FIXPIPE_N_ALIGN_ELEMENTS=32 == BLOCK_BYTE_SIZE=32）
- **host 保持 256×256 固定分配 = 恒安全上界**，改公式纯属省内存优化，非正确性必需

### 对照实验（2026-10-18 已推送）
- `dd34a646d`：qbmm workspace 修复也恢复 upstream → **qbmm 与 upstream 零差异**，PR 变更 88→82 文件，提交信息去掉 qbmm 描述
- **判读**：仍崩=铁证与我们代码无关（找 CI 团队跑 upstream master 基线/查多包叠加）；过了=那 4 行有未知执行路径（推翻策略链分析）
- 残留嫌疑（按可能性）：① 多 vendor 包叠加（机制未明）② 上游/CI 环境问题（CANN 9.3.0+废弃API，上游 master 是否跑过这套 examples 未知）③ 未识别的构建级影响

---

## 七、用户工作习惯记录（重要！跨会话遵循）

1. **追加 push**：改动 → 用户检查 → 用户说"追加push" → `git add + git commit --amend + git push --force` 到最新提交（不新建 commit）
2. **先检查再推**：用户说"先不push，让我检查"——改完后展示 diff，等用户确认再推
3. **中文提交信息**：commit message 用中文
4. **代码风格**：按 upstream 风格，不改不该改的文件
5. **非责任田不动**：quant_batch_matmul_v4、weight_quant_batch_matmul_v2、fused_linear_online_max_sum 等不是用户负责的算子，不要改

---

## 八、2026-10-17 晚间新增（gemm_v3/qbmm 恢复）

### gemm_v3 完全恢复 upstream
- **原因**：gemm_v3 有 compile 问题（PreSmoke vendor 链接失败 + example 门禁矛盾），用户决定单独提代码解决
- **操作**：`git checkout 92cea9c38 -- matmul/gemm_v3/` + 删 960dt/pr config + 恢复 example 到 `examples/arch35/`
- **结果**：gemm_v3 与 upstream 零差异，PR 中不显示 gemm_v3 修改
- **连带**：`scripts/kernel/binary_config/ascendc_config.json` 的 GemmV3 行也恢复 upstream

### qbmm 恢复（重要认知修正）
- **之前理解错误**：以为 qbmm 960 支持是"我们加的然后回退"
- **实际**：upstream `92cea9c38` **已经有** qbmm 960dt/pr 全套（CMakeLists COMPUTE_UNITS + def.cpp AddConfig + config binary.json）
- **我们的"回退"其实是在删 upstream 的东西**（MetaDef 903→902 + 删 AddConfig）
- **恢复操作**：全部 qbmm 文件 checkout upstream，仅保留 `qbmm_streamk_tiling.cpp` 的 workspace 对齐修复（4行）
- **残留**：3 个文件末尾多一个换行符（钩子加的，忽略不计）

### example 门禁 vs PreSmoke 矛盾的最终解
- Check_Example 门禁要求：支持 910 芯片的算子不能只有 arch35 子目录的 example
- PreSmoke vendor 模式：根目录 example 链接 gemm_v3 的 aclnnGemm 符号 → gemm_v3 用 `aclnn_exclude` 无自有 ACLNN → 链接失败
- **最终方案**：gemm_v3 整体恢复 upstream（不改动），用户后续单独提 gemm_v3 适配代码

---

## 〇、最新状态（2026-10-17 19:30 快照）

### ops-nn
- **最新提交**：`4b39b9ba9`（gemm_v3 example 移到 examples/ 根目录，arch35/ 子目录删除）
- **基座**：upstream/master `92cea9c38`
- **工作区**：干净
- **PR**：https://gitcode.com/cann/ops-nn/merge_requests/11691
- **OPTENSOR_TAG_ID** = `cae560e`（fork master）

### ops-tensor（master 分支）
- **最新提交**：`cae560e`（回退到基线 + :92 加 `false` 尾参）
- **submodule**：`include/tensor_api` = `fd51475d8`（官方特性分支 pin）
- **.gitmodules URL**：`cann/asc-devkit.git`（官方）
- **工作区**：干净
- **注意**：`:92`（copy_gm_to_l1.h 9201 分支 nd2nz 调用）尾部加了 `false`——为用户 patch 的 9 参重载（带 pre_allocation 默认 false）预留匹配位；当前 fd51475d8 的 8 参 uint8_t 签名下这行编不过（9201 不参与 CI 编译，安全蛰伏）

### 当前等待
- CI on `dd1e8cac8`（gemm_v3 + qbmm 恢复后的验证）

---

## 一、2026-10-17 本日新增关键知识

### 1. UT 金标修复全记录（重要！含坑）

**修复量**：3 个文件 × 90 处金标（fused 45 + batch 7+1 + mm 33+4）

**核心坑**：
1. **多行 C 字符串拼接**：`"abc" "def"` = `"abcdef"`——Python 逐行正则 `(\d+)UL,\n\s*"([^"]*)"` 只匹配第一行！多行金标要用 `git diff` 或 `xxd` 辅助确认
2. **同 key 兜底配对错**：多个用例共享 tiling_key 时，"从 dump 中找 ≠ golden 的同 key 候选"会交叉配对——原 PASSING 的用例被错改。修复方法：从 git 历史（`git show <旧提交>:文件`）恢复原始金标
3. **DT_FLOAT 不能多删**：upstream /36 用例有金标 + **3 个 ge::DT_FLOAT**（k_equal_zero 场景需要 FLOAT 而非默认 FLOAT16），sed 行替换时误删了 2 个

**金标修复策略总结**：
| 类型 | 策略 | 验证 |
|---|---|---|
| fused（无过滤直比） | 日志 result 直贴 | result 精确匹配日志 dump |
| batch/mm（过滤比较） | 变换：word24 插 1024 + 显示位取 result | filter(new)==result 逆向校验 |
| BASIC key（全显） | result 直贴 | 同上 |
| 多行 C 字符串 | 逐行确认或用 git 恢复 | git diff 确认 |

### 2. DoOpTiling 直调用例段错误（架构差异）

**根因**：upstream `DoOpTiling` 开头有 `ResetBase`（自初始化）；我们的架构移到了 Check（IsCapable）里（9201 带副作用选 base）→ 直调测试绕过 IsCapable → `baseM=1`（默认值）→ `totalMNCnt=32768 > aicNum/2` → else 分支 `8/(32768%8=0)` **除零**

**修复**：ForTest 子类加 `ResetBasePublic()`，3 个 DoOpTiling 直调用例显式调用。注意用全限定名 `optiling::matmul_v3_advanced::MatMulV3TilingHelper::ResetBase(...)`（测试文件没有该命名空间的 using）

**不能在 DoOpTiling 加回 ResetBase**：会抹掉 9201 Check 性能模型选好的 base

### 3. 生产除零风险分析（已论证安全）

DoOpTiling else 分支的 `aicNum / (totalMNCnt_ % aicNum)` 除法在生产环境有守卫：
- **DPSK 路径**：Check 显式要求 `totalMNCnt % aicNum != 0`
- **SK 路径**：Check 的 MN 门槛 `mCnt*nCnt ≤ aicNum/2` → 走 if 分支不到 else
- 除零仅在绕过 IsCapable 直调时发生（UT 特有）

### 4. fused_mat_mul 16cast32 在 9201 跑不起来（未解决，暂搁置）

**分析结论**（未完成，用户说先不管）：
- ASWT_BASIC 的 IsCapable **没有** 920x 门禁（只拒绝 scale_add）→ 16cast32 能通过
- batch_asw 系列和 iterbatch **有** 920x 门禁（只放行 relu）→ 16cast32 被拒绝
- `FusedMatMulBatchStreamKTiling` 只注册了 DAV_3510，9201 没有 batch streamK
- streamK 的 mm 层有 K ≥ 8192 门槛
- **用户尚未提供具体报错信息和测试用例参数（batch? K?）**

### 5. hyolee patch（7b94db4e）验证结论（已回退）

- 3510 兼容 ✅（align 双重载：uint8_t 10个保留 + 枚举 10个新增）
- 9201 支持 ✅（npu_arch_9201 impl + 分发）
- **9202 未覆盖** ❌
- 签名：nd2nz/dn2nz 纯 uint8_t；align 双签名
- 出包报错 `copy_gm_to_cbuf_multi_nd2nz does not support target feature` = 内部函数 9202 架构覆盖缺口
- **与 preAllocation 参数无关**：C-API 从无此参数；加 false 治不了 target feature 错
- 依赖：23 个 kernel 文件需加 `#include "reg_compute/kernel_reg_compute_intf.h"`（回退时一并撤了）

### 6. ops-tensor copy_gm_to_l1.h :92 加了 `false` 尾参

用户主动要求加：为 patch 的 9 参重载（nd2nz 第9参 pre_allocation 默认 false）预留匹配位。
当前 fd51475d8（8参 uint8_t）下这行**编不过**——9201 不参与 CI 编译，安全蛰伏。

### 7. ops-tensor fork rebase 到 cbdc8cdc

- 基座从 `dcc896e` → **`cbdc8cdc`**（与 upstream ops-nn 92cea9c38 的 pin 对齐）
- 零冲突 rebase，三个验证全过：splitSingleCoreKBase/scaleGmAddr 字段齐备、我们的改动存活、submodule fd51475d8 不动

### 8. 文件名坑（持续存在！）

`test_fusedmatmul_tiling.cpp` 的文件名在某些工具下不可直接访问：
- `find` 能找到、`sed -n`（只读）能读、`ls` 能列出
- `cat`、`sed -i`（写入）、Python `open()`、`git show HEAD:path` 有时失败
- **workaround**：`cp → sed -i 副本 → mv 回`；或用 `find` 获取路径再操作
- 根因可能与文件系统缓存或文件名中的不可见字符有关

---

## 二、当前仓库状态（历史记录）

### ops-nn（分支 fusedmatmul-arch-unify-soc902）

- **最新提交**：`ee912ba30`（fused /36 金标 + DT_FLOAT 修复）
- **基座**：upstream/master `92cea9c38`
- **工作区**：干净
- **PR**：https://gitcode.com/cann/ops-nn/merge_requests/11691

#### ops-tensor 依赖现状（重要）
- **pin 指向 fork**：`yijiliang/ops-tensor_next@cae560e`（rebase 到 cbdc8cdc 基座 + 我们的改动）
- 原因：kernel 入口传 `aswWindowLen`（第9/19参）依赖 fork 的 scheduler Params windowLen 字段；upstream 钉版 cbdc8cdc 无此字段
- **后续**：windowLen 特性上推 cann/ops-tensor 合并后改回官方 pin

#### 2026-10-16 rebase 合并要点（与 upstream fp32精度优化的融合）
- `GetL0C2Out` 合并签名：`(compileInfo, args, MatMulV3RunInfo& runInfo, bool isSplitK = false, fe::PlatFormInfos* platformInfo = nullptr)`——isSplitK 保持 upstream 原位（第4参），我们的 platformInfo 追加尾部给默认值
- upstream 的 `model_` 成员机制 + `IsSplitSingleCoreK`（动态阈值 aicNum*16）取代我们的 `FP32_SPLIT_K_THRESHOLD`（2048）内联计算，`CheckFp32SplitK` 删除（调用点被 upstream 重构消灭）
- `FP32_SPLIT_K_THRESHOLD` 已从 common_advanced.h 删除；保留 `TIME_CONVERT_UNIT`（Dav9201 性能模型）+ upstream `FP32_SPLIT_K_BASE_FACTOR`
- streamk CheckStreamKSKTilingDav3510：upstream 三行对齐值 + 我们的 ResetBase/alignValue=baseN 共存；fp32 场景 upstream 的 FP32_MIN_BASE_BLOCK 覆盖逻辑生效
- **⚠️ 待办：2 个 UT 金标文件为占位（取 ours 侧）**——合并结构体 28 词（+splitSingleCoreKBase/+splitM/+aswWindowLen）+ 动态阈值导致金标必错（本地跑预计 53 个用例挂）。**处理约定：用户在自己环境跑 UT 后把金标 mismatch 报错反馈给助手，助手直接改金标**。涉及：`test_batch_mat_mul_v3_tiling.cpp`、`test_fusedmatmul_tiling.cpp`。本地 CANN 9.0.0 编译全量 UT 另有 3 处 upstream 预存 `SocVersion::ASCEND350` 编译错（emu_split_weight×2 + fused_linear_online_max_sum，非责任田不许改）

#### cmct 9201 守护最终结论（本轮分析定论）
- **保留 7 处**（9201 TU include 闭包内编译必需）：block_epilogue.h / block_epilogue_elementwise.h / block_epilogue_fixpipe.h / block_epilogue_fixpipe_fusion.h / block_mmad_utils.h / copy_out_split_m_with_params.h / tensor_utils.h
- **已回退 4 处死守护**（与 upstream 逐字节一致）：block_epilogue_cv.h（零消费者）、block_epilogue_rotate_quant.h（rotate_quant 无 960）、fill_utils.h（仅 qbmm，恢复 qbmm 时需加回）、matmul_emu_split_weight.cpp（无 960 编译目标）
- **"全走 tensor api" 不可行**：fused 920x 段 0 条 TENSOR 模板全 BASIC；batch 非连续/splitK 仅 BASIC 一条路；avoidTensorApi 语义无解。需 blaze 补能力后作为后续专项

#### 本次入库内容（9367bf078 追加部分）
- review修改：GetAivToAicRatio 抽公共函数、DoSkOpTiling 参数内部化、9202 宏守护同步（cmct 12文件+gemm_v3/emu+GetL0C2OutFuncMap）、非责任田回退×3（deterministic/unaligned/fused_linear_online_max_sum）、HIFLOAT4 注释删除
- mat_mul_v3_common.h 两处守护**保留**（编译必需：AIC_SYNC_AIV_MODE_4 被 cmct streamK kernel 无守护使用；MMLcm 排除避免与 cmct 重载歧义）
- fused_mat_mul review fix 移植：K=0 共享 HIGH_LEVEL 模板（920x OPTYPE 收窄 RELU）、IsCapable opType 门禁、GetRegistryPriorities 特化删除
- gemm_v3 960dt/pr 适配移植：CMakeLists/def.cpp/ascendc_config 注册、4 个 config 新文件、策略 map 补 9201/9202；**op_kernel/gemm_v3.cpp 的 ORIG_DTYPE_C 守护改动未采纳**（用户决定恢复 upstream 原状，避免影响 910b/950 存量行为，960 走 arch35 路径不受影响）
- clang-format 钩子自动修正 3 文件格式（含 fill_utils/tensor_utils 长行折行）

### ops-tensor（master 分支）

- **最新提交**：`8d17919`（✅ 验证态已完全回退，与基线 `cae560e` 内容逐字节一致）
- **工作区**：干净
- **submodule**：`include/tensor_api` = `fd51475d8`（官方特性分支 pin）
- **.gitmodules URL**：`cann/asc-devkit.git`（官方）

#### hyolee patch 验证结论（已回退，结论留档）
- patch：`7b94db4e` "A6(9201) Tensor API支持及C API移植"（hyolee fork，118文件+11971行）
- 3510 兼容：✅ align 双重载（uint8_t 10个保留 + 枚举 10个新增），我们全部直传可编
- 9201 支持：新增 `npu_arch_9201` impl 目录 + 分发，GM→L1 整链 9201 可编（需配套 23 个 kernel 文件加 `reg_compute/kernel_reg_compute_intf.h` include）
- **9202 未覆盖**：分发只有 2201/3510/9201——960pr 仍缺
- 签名风格：nd2nz/dn2nz 纯 uint8_t（与我们 :86 枚举预埋不匹配）；出包报错 `copy_gm_to_cbuf_multi_nd2nz does not support target feature` 为内部函数架构覆盖缺口（大概率 9202），与 preAllocation 参数无关（C-API 从无此参数，加 false 反而制造 no matching function 新错误）

#### preAllocation 特性（已确认放弃，不再恢复）

#### copy_gm_to_l1.h 最终架构（2026-10-17 修订）
```cpp
// :79（CopySliceGM2L1/slice）——保留双分支
#if __NPU_ARCH__ == 3510   → asc_copy_gm2l1_nd2nz(..., cacheMode直传, ...)   // uint8_t
#elif __NPU_ARCH__ == 9201 → asc_copy_gm2l1_nd2nz(..., static_cast<asc_load_l2_cache_mode>(cacheMode), ..., false) // 枚举+false尾参
#endif

// :306/:326（CopyConcatGM2L1 nd2nz/dn2nz）——回退单分支（用户确认不需要 9201）
#if __NPU_ARCH__ == 3510   → asc_copy_gm2l1_nd2nz/dn2nz(..., cacheMode直传, ...)
#endif

// align ×4 —— arch-common 直传 uint8_t（与 upstream 一致）
```
- **:92 的 false 尾参**：为用户 patch 的 9 参 nd2nz 重载（pre_allocation 默认 false）预留；当前 8 参签名下编不过（9201 不参与 CI 编译，安全蛰伏）

#### preAllocation 特性（已确认放弃，不再恢复）
- 原因：`gm_to_l1_trait{true}` 仅 asc-devkit master 开发线有；CANN 9.3.0 / feature 分支 / fd51475d8 均为空结构体
- 摘除内容：tile_trait.h 结构体、5 个 block_mmad ×7 处 make_copy trait、copy_gm_to_l1.h 形参/实参
- 留档：本地 tag `prealloc-full` = `16e1bff`（如将来 API 进发布版可参考，注意原 9 参 C-API 调用需改 instr 层）

#### 特性分支更新需求单（已交用户推动）
`feature/tensor_api_from_9.0.0` 的 `cube_datamove.h:30` impl 分发需扩为 `3510 || 9201 || 9202`（9202 必须一并，master 自己都没有）；签名风格对齐；顺带验证 9201/9202 arch 编译

### 两仓配套关系

ops-nn 的 streamK workspace 修改依赖 ops-tensor 的 blaze 侧配套修改，必须同时部署。

---

## 二、全部修改清单（按功能分组）

### A. streamK workspace 对齐修复（精度 bug 修复）

**根因**：fixpipe 1v2 模式下 AIC 写 workspace 行步长按 32 元素对齐（硬件约束，见 `kernel_matmul_streamk.h:153` 注释），槽位按 `baseM×baseN` 计算时装不下对齐后的实际占用，导致 partial 越界踩邻槽 + srcGap 变负数。

**修复**：四处几何统一为 `baseM × align32(baseN)`：

| 侧 | 仓库 | 文件 | 位置 |
|---|---|---|---|
| tiling 申请 (mm) | ops-nn | `matmul_v3_basic_streamk_tiling.cpp` | :435 |
| tiling 申请 (bmm) | ops-nn | `batch_matmul_v3_basic_streamk_tiling.cpp` | :146 |
| tiling 申请 (qbmm) | ops-nn | `qbmm_streamk_tiling.cpp` | :1206 |
| cmct AIC 写 | ops-nn | `cmct/kernel/kernel_matmul_streamk.h` | :406 |
| cmct AIV 读 | ops-nn | `cmct/epilogue/block_epilogue_streamk.h` | :314/:330 |
| cmct AIV 读 (fusion) | ops-nn | `cmct/epilogue/block_epilogue_streamk_fusion.h` | :350 |
| blaze AIC 写 (mm) | ops-tensor | `kernel_matmul_streamk.h` | :150-152 |
| blaze AIC 写 (qbmm MX) | ops-tensor | `kernel_qbmm_streamk.h` | :225-228 |
| blaze AIC 写 (qbmm pertensor) | ops-tensor | `kernel_qbmm_pertensor_streamk.h` | :206-208 |
| blaze AIV 读 (mm/qbmm MX 共用) | ops-tensor | `block_epilogue_matmul_streamk.h` | :247/:264 |
| blaze AIV 读 (qbmm pertensor) | ops-tensor | `block_epilogue_qbmm_pertensor_streamk.h` | :253/:365 |

### B. windowLen 参数化（32/36 核精度不一致修复）

**根因**：scheduler 正映射用自适应 windowLen（如 36 核 √36=6），epilogue 逆映射用硬编码 MAIN_WINDOW=4，映射错位导致 AIV 把 partial 写到错误的输出 tile。

**修复**：

| 侧 | 仓库 | 文件 | 改动 |
|---|---|---|---|
| scheduler (streamK) | ops-tensor | `block_scheduler_matmul_streamk.h` | :41/:48 Params 新增 windowLen 字段 |
| scheduler (basic) | ops-tensor | `block_scheduler_matmul_basic.h` | :50 同上 |
| epilogue (mm streamK) | ops-tensor | `block_epilogue_matmul_streamk.h` | Params 含 windowLen（review 修改后） |
| epilogue (qbmm pertensor) | ops-tensor | `block_epilogue_qbmm_pertensor_streamk.h` | 同上 |
| kernel AIV 透传 ×3 | ops-tensor | 3 个 `kernel_*_streamk.h` | 从 schParams 拷贝到 epParams.windowLen |
| tiling 下发 | ops-nn | `matmul_v3_base_tiling_advanced.h:450` | `tilingData.aswWindowLen = GetAswWindowLen()` |
| 入口传递 | ops-nn | 多个 kernel 入口 `.h` | schParams 构造中传 `tilingData.aswWindowLen` |

**GetAswWindowLen 逻辑**（`matmul_v3_base_tiling_advanced.h:318`）：
```cpp
// 返回 aicNum 的不超过平方根的最大因子
// 32核 → 4，36核 → 6，49核 → 7，50核 → 5
```

### C. 宏守护扩展（9201/9202 编译支持）

约 20 个文件的 `#if __NPU_ARCH__ == 3510` 扩展为 `== 3510 || == 9201`，涉及 cmct epilogue/utils/tile、mat_mul_v3 kernel、gemm_v3、matmul_emu_split_weight 等。

**已回退的**（非责任田或不需要）：
- `quant_batch_matmul_v4_tiling_def.h` — 回退到 upstream 原状
- `weight_quant_batch_matmul_v2` 的 tool.h/.cpp — 回退到 upstream 原状
- `arch.h:29` — 删除 9201，保留 3510 原样（L0C_SIZE 消费点已改用 `AscendC::TOTAL_L0C_SIZE`）

**cmct 是否需要 9201 的结论**：部分需要。9201 上非连续输入/split-K/isAvoidTensorApi 场景会发出 BASIC_LEVEL → 走 cmct。不能全部回退。

### D. fused_mat_mul 9201 适配

| 改动 | 文件 |
|---|---|
| tiling key 9201 段 | `fused_mat_mul_tilingkey.h:327`（MIX_AIC_1_1，不含 streamK 以避免与 :61 双重启用） |
| :61 守护回退 | `fused_mat_mul_tilingkey.h:61` 回退为 `!defined(__CCE_AICORE__) \|\| (== 3510)` |
| 960dt/pr 配置 | `config/ascend960dt/pr/fused_mat_mul_binary.json` |
| kernel 分发 | `fused_mat_mul.cpp` 增加 9201 分支 |

### E. batch iterbatch 9201 TENSOR 补注册

**问题**：`(210,45,43)×(240,43,145)` 的 tilingKey 258（TENSOR_LEVEL + ITER_BATCH_SINGLE_BIAS）在 9201 上报 `kernel register failed`。

**修复**：`batch_mat_mul_v3_tiling_key.h:133` 的 API_LEVEL 扩展为 `{BASIC_LEVEL, TENSOR_LEVEL}`。

**遗留**：1V2 变体（歪 N + TENSOR iterbatch）9201 段仍缺，待确认 MIX 配比。

### F. preAllocation 特性（ops-tensor）

| 文件 | 改动 |
|---|---|
| `tile_trait.h` | 定义 `CopyGM2L1TraitPreAllocation`（`asc::te::gm_to_l1_trait{true}`） |
| 5 个 block_mmad_*.h | 7 处 `make_copy` 使用 preAllocation trait |
| `copy_gm_to_l1.h` | 9201 分支调用 `asc_copy_gm2l1_nd2nz(..., pre_allocation)`；cache 参数改用 `asc_load_l2_cache_mode` 枚举；3 处 `if constexpr` 改为 `#if` 预处理条件 |
| `sync.h` | NotifyVector/WaitForVector 移除 NpuArch 模板参数 |
| 4 个聚合头 | 守护简化为 `defined(__NPU_ARCH__)` |

**依赖**：tensor_api submodule 需在 master 分支（`7a8fa728f` 或更新）。

### G. 死代码清理

已删除 3 处 9201/9202 开发中的废弃方案注释块 + 1 处 base_tiling_advanced.h 注释 + 7 处 block_mmad 中的回退行注释。

### H. qbmm 960dt/pr 编译目标回退（待恢复）

**回退的 6 个文件**（原因是 blaze/tensor_api 依赖链未就绪 + 非责任田）：

| 文件 | 回退内容 |
|---|---|
| `quant_batch_matmul_inplace_add/CMakeLists.txt` | 删除 `COMPUTE_UNITS ascend960dt` 块 |
| `quant_batch_matmul_v3/CMakeLists.txt` | 删除 `COMPUTE_UNITS ascend960dt ascend960pr` 块 |
| `config/ascend960dt/quant_batch_matmul_v3_binary.json` | 整文件删除 |
| `config/ascend960pr/quant_batch_matmul_v3_binary.json` | 整文件删除 |
| `quant_batch_matmul_v3_apt_tiling_key.h` | 4 处 9201 守护回退 |
| `quant_batch_matmul_v3.cpp` | 2 处 9201 守护回退 |

**恢复条件**：tensor_api submodule 固化到 master 后可恢复。

---

## 三、关键架构知识

### 四层几何契约（streamK workspace 正确性）

```
tiling 申请量 = aicNum × baseM × align32(baseN) × 4B
AIC 写偏移   =          baseM × align32(baseN)
AIV 读偏移   = kCnt   × baseM × align32(baseN)
AIV srcGap   =          baseM × align32(baseN)  − burstLen
```

### 正逆映射契约（windowLen 正确性）

```
Scheduler（正映射）: min(windowLen_, mBlockNums_) → tile → core
Epilogue（逆映射）:  min(windowLen_, mCnt_)      → core → tile → 输出
```

两侧必须用同一个 windowLen。

### blaze vs cmct 分发逻辑

```
API_LEVEL == TENSOR_LEVEL → blaze (GemmUniversal → kernel_*_streamk.h)
API_LEVEL == BASIC_LEVEL  → cmct (MatMulActKernel 等)
```

9201 上 BASIC_LEVEL 在非连续/split-K/avoidTensorApi 场景仍会发生 → cmct 仍需要 9201 守护。

### 共享模板的"租户隔离"问题

`BlockEpilogueMatmulStreamK` 被 mm streamK 和 qbmm MX streamK 共用（同一模板类，两处实例化）——改一处两侧同时生效。

### OPS_TENSOR submodule 机制

```
ops-nn → OPTENSOR_TAG_ID (FetchContent pin, cmake/third_party/ops-tensor.cmake:10)
  → ops-tensor
    → include/tensor_api (git submodule → cann/asc-devkit)
```

ops-nn 编译用的 ops-tensor 版本由 `OPTENSOR_TAG_ID` 控制，当前 pin 在 `29488cb`。

---

## 四、遗留事项与待办

| # | 事项 | 优先级 | 说明 |
|---|---|---|---|
| 1 | fused_mat_mul 16cast32 在 9201 跑不起来 | 高 | 需用户提供具体报错+测试参数（batch? K值?）；ASWT_BASIC 无 920x 门禁可过，但 batch 路径被拒 + streamK K≥8192 门槛 |
| 2 | qbmm 960dt/pr 恢复 | 中 | 6 个文件回退点已记录（见上文 H 节），tensor_api 固化后恢复 |
| 3 | 1V2 iterbatch 9201 补注册 | 中 | batch_mat_mul_v3_tiling_key.h 缺 MIX_AIC_1_1 + 1V2 条目 |
| 4 | windowLen 特性上推 cann/ops-tensor | 中 | PR#438 在审，合并后改回官方 pin |
| 5 | fused_mat_mul streamK 9201 策略 | 低 | batch 的 9201 策略列表中无 BATCH_STREAM_K |
| 6 | UT 金标 CI 验证 | ✅ 已通过 | run#12500（PreSmoke 挂了但 UT 全过）
| 7 | gemm_v3 PreSmoke 链接 | ✅ 已修复 | gemm_v3 整体恢复 upstream，后续单独提适配代码
| 8 | qbmm 恢复 | ✅ 已完成 | 恢复 upstream 原状，仅保留 workspace 修复
| 9 | fused_mat_mul 16cast32 在 9201 | 未解决 | 需用户提供具体报错+测试参数；ASWT_BASIC 无 920x 门禁可过，但 batch 路径被拒 + streamK K≥8192 门槛 |

---

## 五、关键文件速查表

| 用途 | 仓库 | 文件 |
|---|---|---|
| workspace 对齐注释 | ops-tensor | `kernel/kernel_matmul_streamk.h:153` |
| windowLen 计算 | ops-nn | `matmul_v3_base_tiling_advanced.h:318` (GetAswWindowLen) |
| tilingData 字段 | ops-nn | `mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h:135` (aswWindowLen) |
| OPS_TENSOR pin | ops-nn | `cmake/third_party/ops-tensor.cmake:10` (OPTENSOR_TAG_ID) |
| 1v2 触发条件 | ops-nn | `matmul_v3_basic_streamk_tiling.cpp:203-210` (GetL0C2OutFlagDav3510) |
| SK_SPLIT_K 触发 | ops-nn | `matmul_v3_basic_streamk_tiling.cpp:446` (FP32_SPLIT_K_THRESHOLD) |
| preAllocation trait | ops-tensor | `gemm/tile/tile_trait.h:39-43` |
| 精度修复报告 | ops-nn | `REVIEW_REPORT.md`（项目根目录） |

---

## 六、Review 意见处理记录

| 意见 | 状态 | 处理 |
|---|---|---|
| ops-tensor: windowLen 应放到 Params 里 | ✅ 已入库（`0314bd0`） | epilogue Params 新增 windowLen 字段，kernel 从 schParams 拷贝到 epParams 局部副本 |
| ops-nn: 返回1/2抽公共函数 | ✅ 已入库（`9367bf078`） | MatMulV3TilingHelper::GetAivToAicRatio |
| ops-nn: DoSkOpTiling 去掉传参 | ✅ 已入库 | 两个实现内部生成 singleCoreKAlignValue |
| ops-nn: 恢复 deterministic_splitk/unaligned/fused_linear_online_max_sum | ✅ 已回退 | 与 upstream 零差异 |
| ops-nn: 9201 同步 9202 | ✅ 已入库 | cmct 12 文件 + GetL0C2OutFuncMap 补 9202 |
| ops-nn: 删 562-563 注释 | ✅ 已删 | HIFLOAT4 两行 |
| ops-nn: mat_mul_v3_common.h 不用适配？ | ⚠️ 未采纳（有证据） | 编译必需，两处守护保留（见上文） |
| ops-nn: fused_mat_mul review fix | ✅ 已移植 | 对齐 PR#12000 的 5f8cc7f4d |
| gemm_v3 960dt/pr 适配 | ✅ 已移植 | 对齐 PR#11360 的 85b55fcd2+fb65ff7c8 |
| cmct 9201 都用不到了 | ⚠️ 部分不正确 | 非连续/split-K/avoidTensorApi 场景仍走 BASIC_LEVEL → cmct |
| 死代码注释删除 | ✅ 已完成 | 3+1+7 处已清理 |
| 非责任田回退 | ✅ 已完成 | quant_batch_matmul_v4 + weight_quant_batch_matmul_v2 回退 |

---

*本文档由 AI 助手生成，用于跨会话上下文传递。新会话可直接引用此文件恢复项目全貌。*
