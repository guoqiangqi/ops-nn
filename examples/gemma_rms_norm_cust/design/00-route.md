# §0 路线声明（distillate_brocast + distillate_reduce 双 skill 接入证据）

> 本文从 `env_status.md` §0 抽出，独立成文以满足 BRC-34（distillate_brocast）+ reduce addenda 双侧 §0 落地校验。

## 加载证据

- ops-orchestrator 复合 broadcast+reduce 流程已加载（primary=broadcast / secondary=reduce）
- `dispatch.py --validate-manifest broadcast+reduce` 输出 `MANIFEST-OK (composite: broadcast, reduce)`
- distillate_brocast manifest.yaml + distillate_reduce manifest.yaml 双 manifest 装载完毕
- prompt-merger fallback 模式已落盘 `.merged_prompts/{0..7c}_*.md`，verify-merge.sh 全 PASS
- 已加载 distillate_brocast_cann（broadcast 类深度合约入口 `references/broadcast/SKILL.md`，承载 5 大约束 / 13 H / 19 trap / arch35 布局 / REGISTER_NONE_TILING / RegBase VF / NDDMA broadcast / Hold-Law 三态）

## 选择路线

✅ **本 skill 路线**（ops-orchestrator 复合 broadcast+reduce 流程，primary=broadcast / secondary=reduce）

- 目标平台：Ascend950PR（regbase / arch35）
- 工程结构：`/workspace/ops-nn/examples/gemma_rms_norm_cust/`（example 工程，非 norm/ 上库路径）
- 不读 `/workspace/ops-nn/norm/gemma_rms_norm/op_host|op_kernel|tests`（用户硬约束）

## 跳过理由

N/A — 未跳过本 skill 路线。未使用 atvoss / ElementwiseSch / ReduceSch / OpDag 等其他 schedule 框架（已 grep 验证 op_kernel 下未出现这些 schedule 类型）。

## 兜底机制

N/A — 本 skill 路线全程主路径，无 fallback 触发。

---

## 硬约束承诺落地证据

### Broadcast addenda（BRC-1 ~ BRC-40）

| 承诺 | 落地位置 |
|------|---------|
| 五件套设计文档 | `design/01-semantics.md` / `02-physical.md` / `02-pseudo.md` / `03-budget.md` / `04-tiling.md` / `05-hold-law.md` |
| §0 路线声明 4 字段 | 本文件（加载证据 / 选择路线 / 跳过理由 / 兜底机制） |
| arch35 布局 | `code/op_kernel/arch35/` 目录（gemma_rms_norm_cust_impl.h / vf_functors.h / gemma_rms_norm_cust_struct.h） |
| RegBase 路线（DAV_3510 + vector 类） | `code/op_kernel/arch35/gemma_rms_norm_cust_impl.h` 直接使用 `AscendC::Reg::*` API + `AscendC::NdDma` |
| REGISTER_NONE_TILING | `op_host/gemma_rms_norm_cust_tiling.cpp`（TilingKey v4 双维度 RANK × isTailR） |
| RegBase VF（BroadcastScalarVF / IsInfVF / MulMulSelVF） | `code/op_kernel/arch35/vf_functors.h`（Phase 7c BroadcastScalarVF 修复版本） |
| NDDMA broadcast（MultiCopyParams + loopSrcStride=0 + NdDmaDci） | `code/op_kernel/arch35/gemma_rms_norm_cust_impl.h` weight broadcast 路径 |
| Inf select CONFLICT-1 RESOLVED | `design/01-semantics.md` + `code/op_kernel/arch35/vf_functors.h` 的 IsInfVF / MulMulSelVF 组合 |
| §1.1 / §2 / §5 三段 Hold-Law | `design/05-hold-law.md`（三段 hold-law 全部落地，DESIGN.md 仅索引不重复） |

### Reduce addenda（Reducer 抽象 / cacheBuf bisection / needs_bisection / isTailR / isEmptyTensor）

| 承诺 | 落地位置 |
|------|---------|
| Reducer 抽象 | `design/01-semantics.md` front-matter 声明 RMS 平方和 Reducer |
| cacheBuf bisection | `design/04-tiling.md` §cacheBuf 章节 |
| needs_bisection | `design/04-tiling.md`（按 R 维大小路由） |
| isTailR | `design/04-tiling.md` + `op_host/gemma_rms_norm_cust_tiling.cpp` TilingKey v4 RANK × isTailR 双维度 |
| isEmptyTensor | `op_host/gemma_rms_norm_cust_tiling.cpp` 空 tensor 短路分支 |

### ISSUE-1 已知豁免（reduce H2 单维度限制）

reduce addenda 默认要求 TilingKey 仅按 RANK 单维度切分（H2），但本算子按 PR6 双类并集决策保留 **RANK × isTailR 双维度**（v4），原因：

- broadcast addenda 需要按尾部 R 是否对齐切分搬运策略（NDDMA loopSrcStride=0 vs DataCopyPad）
- 已记录在 `CP1_CONFIRMATION.md §2` 作为已知豁免
- 不需要回退到 TilingKey v3 单维度

---

## EXIT-CHECK

| 字段 | 状态 |
|------|------|
| 加载证据 | ✅ 4 项齐全 |
| 选择路线 | ✅ 本 skill 路线 |
| 跳过理由 | ✅ N/A（未跳过） |
| 兜底机制 | ✅ N/A（主路径全程） |
| 硬约束承诺 | ✅ broadcast BRC-1~40 + reduce 核心几何约束 + Hold-Law 三段 + ISSUE-1 已知豁免 |

**EXIT-CHECK: PASS**
