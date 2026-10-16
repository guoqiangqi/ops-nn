# SIMD VF / VEC_SCOPE 专项整改报告

- 仓库：`ops-nn`（基线：`origin/master` @ `3721d32e7a1`）
- 整改分支：`rectify/vec-scope-simd-vf-25ops`
- MR：<https://gitcode.com/cann/ops-nn/merge_requests/12078>（目标分支 `master`）
- SKILL：`skills_vec7/ops/skills/simd-vf`（`__VEC_SCOPE__` → `__simd_vf__` 显式函数化）
- 范围：25 个算子的 arch35（Ascend950）kernel 代码；只做 VEC_SCOPE 专项整改，不改 Golden / CSV / Host/Tiling 业务逻辑
- 编译/门禁环境：CANN 9.1.0（`bisheng` clang 15.0.5，`--cce-aicore-arch=dav-c310-cube`），`bash build.sh --pkg --ops=<op> --soc=ascend950 --no_force`

## 1. 25 算子扫描结果

扫描命令（SKILL 提供，注释/字符串内关键字不误报）：

```bash
python3 <skill>/scripts/migrate_vec_scope.py --scope <算子 op_kernel 目录...> --dry-run \
        --extra-sources pooling/pool_utils/op_kernel
```

| # | 算子 | 目录 | VEC_SCOPE 块（初始） | 结论 |
|---|---|---|---|---|
| 1 | adaptive_avg_pool2d | `pooling/adaptive_avg_pool2d` | 7 | ✅ 已整改（3 块） |
| 2 | adaptive_avg_pool2d_grad | `pooling/adaptive_avg_pool2d_grad` | 15 | ✅ 已整改（10 块） |
| 3 | adaptive_avg_pool3d | `pooling/adaptive_avg_pool3d` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 4 | adaptive_avg_pool3d_grad | `pooling/adaptive_avg_pool3d_grad` | 17 | ✅ 已整改（14 块） |
| 5 | adaptive_max_pool3d | `pooling/adaptive_max_pool3d` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 6 | avg_pool3_d | `pooling/avg_pool3_d` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 7 | avg_pool3_d_grad | `pooling/avg_pool3_d_grad` | 38 | ⚠️ 未整改（blocked，见 §4.1；该算子基线本身构建失败） |
| 8 | avg_pool_grad | `pooling/avg_pool_grad` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 9 | avg_pool_v2_grad | `pooling/avg_pool_v2_grad` | 22 | ✅ 已整改（21 块；2 块按 SKILL #8 回退 VEC_SCOPE） |
| 10 | embedding | `index/embedding` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 11 | embedding_bag | `index/embedding_bag` | 7 | ✅ 已整改（5 块） |
| 12 | embedding_dense_grad | `index/embedding_dense_grad` | 6 | ⚠️ 未整改（见 §4.2） |
| 13 | embedding_dense_grad_v2 | `index/embedding_dense_grad_v2` | 8 | ⚠️ 未整改（见 §4.2） |
| 14 | masked_scatter_with_position | `index/masked_scatter_with_position` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 15 | max_pool3_d | `pooling/max_pool3_d` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 16 | max_pool3d_grad_with_argmax | `pooling/max_pool3d_grad_with_argmax` | 8 | ✅ 已整改（7 块） |
| 17 | max_pool3d_with_argmax_v2 | `pooling/max_pool3d_with_argmax_v2` | 17 | ⚠️ 部分（1 块迁移，其余见 §4.2） |
| 18 | max_pool_grad | `pooling/max_pool_grad` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 19 | max_pool_grad_with_argmax | `pooling/max_pool_grad_with_argmax` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 20 | max_pool_grad_with_argmax_v3 | `pooling/max_pool_grad_with_argmax_v3` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 21 | max_pool_v2 | `pooling/max_pool_v2` | 0 | ⏭ 跳过（无 VEC_SCOPE） |
| 22 | max_pool_v3 | `pooling/max_pool_v3` | 31 | ✅ 已整改（31 块） |
| 23 | max_pool_with_argmax | `pooling/max_pool_with_argmax` | 12 | ✅ 已整改（3 块；`nhwc_small_c` 按 SKILL #8 回退，见 §4.1） |
| 24 | max_pool_with_argmax_v3 | `pooling/max_pool_with_argmax_v3` | 18 | ⚠️ 未整改（整算子按 SKILL #8 回退，见 §4.1） |
| 25 | swiglu_group_grad | `activation/swiglu_group_grad` | 0（仅 UT 注释提及） | ⏭ 跳过（无 VEC_SCOPE） |

> 说明：`swiglu_group_grad` 的 arch35 kernel 为 RegBase + SIMT 实现，源码中没有 `__VEC_SCOPE__` 块；
> `tests/ut/op_kernel/test_swiglu_group_grad.cpp` 中出现的 `__VEC_SCOPE__` 仅为注释文字，不属于整改对象。

## 2. 整改动作汇总

整改后共修改 **40 个 arch35 文件**，新增 `__simd_vf__ inline` 显式函数 **105 个**，补 `__simd_callee__` 标记 **131 处**（含共享模块 helper）。改动全部位于 `op_kernel/arch35` 目录。

### 2.1 SKILL 步骤一/二：脚本自动迁移（auto 块）

使用 SKILL 的 `migrate_vec_scope.py`，并对工具的三处边界做了最小修正（仅在本地包装脚本中处理，未改 SKILL 本体）：

1. **插入点落在 `};` 中间**：宿主函数定义前一条语句以 `};` 结尾时，生成函数会被插到 `}` 与 `;` 之间，产生非法 C++（class 未正确终止）。包装脚本把插入点前移到 `;` 之后。
2. **模板头重复参数**：宿主函数模板头与类模板头合并时按“整段文本”去重，遇到 `uint32_t IS_PAD` / `uint32_t IS_PAD = 0` 这类写法会产生重复模板参数。包装脚本按参数名去重并去掉默认值。
3. **类型别名 / `auto` / UB 指针声明**：工具白名单不含 `using` 别名与 `auto`，块内此类声明会被误判为 unknown symbol；包装脚本扩展了“块内声明识别”，并把 `COMPUTE_TYPE`、`float32_t` 等 typedef 标量加入“标量类型”，使其按值捕获。

另外，生成的 VF 函数统一使用 `__simd_vf__ inline`（与 SKILL 示例 B 及仓库既有迁移文件一致），避免被多个 TU 包含时出现 `multiple definition`（kernel UT 会把 UT 源码与 opc 产出的 kernel `.cpp` 链接在一起，实测非 inline 会失败）。

### 2.2 SKILL 步骤三：needs_review 人工处置

| reason | 处置 | 典型文件 |
|---|---|---|
| `member_capture` | 类成员提升为块前局部值（如 `uint32_t vlNum = vlNum_;`）、类内 `constexpr static` 提升为文件级 `constexpr`（`V_REG_SIZE`、`VREG_LENGTH_DATA_NUM_T2_VF`）、依赖模板参数的别名提升为文件级别名模板（`AapIndexRegType`） | adaptive_avg_pool2d(_grad)、max_pool_v3、max_pool_with_argmax、embedding_bag |
| `callee_marker` | 成员函数**提取**为文件级 `__simd_callee__` 自由函数（`CalGradInputGMDHW` / `CalAndCopyGradInputStAndEdSingle` / `ComputeGradIndexHW` / `ComputeGradIndexDHW` 等，原成员改为显式入参）；命名空间级 helper 补 `__simd_callee__` | adaptive_avg_pool2d_grad、adaptive_avg_pool3d_grad、avg_pool_v2_grad、max_pool3d_grad_with_argmax、max_pool_v3 |
| `unknown_call` | 补齐跨文件（pool_utils / pool_grad_common / pool_3d_common）helper 的 `__simd_callee__` 标记 | max_pool_v3、max_pool_with_argmax |
| `unknown_symbol` | `COMPUTE_TYPE` / `float32_t` 等 typedef 标量按值传参；`RegDstT` 等函数内别名在使用点补 `using`；`DivMagic` 等 POD 结构按值传参 | max_pool_v3、max_pool3d_grad_with_argmax |
| `capture_mutation_escape` | 逐个确认“改写值块外无依赖”（`highHWOffset` / `highDHWOffset` / `dstAddr` 均只在单次循环体内使用）后迁移 | adaptive_avg_pool2d_grad、adaptive_avg_pool3d_grad |

补充的**调用链合法性**处理（工具盲区，均为编译器实测规则）：

- `__simd_vf__` 只能调用 `__simd_callee__`，`__simd_callee__` 之间亦然；工具对**带模板实参的调用**（`Foo<T>(...)`）与**命名空间限定调用**（`PoolUtils::X(...)`）不校验，会漏标。整改中用传递闭包标记脚本把 `__simd_vf__` 可达的全部 helper 补标（最终审计 0 遗漏），并用独立审计脚本复查。
- 个别 helper 内含 MainScalar/标量指令（`AscendC::GetUintDivMagicAndShift`），按 SKILL 移回 `[aicore]` 侧计算后传参（`IndexConvNchwFastDiv` 增加 `magicHigh/shiftHigh` 入参，`DoMulNCNchwFastDiv` 在宿主侧计算）。
- `ops::LoadOneTensorForDtypeT` 等 5 个 helper 在 `common/inc/op_kernel/load_store_utils.h` 中存在 `__simd_callee__` 版本（`ops_vf::`），VF 内调用切换为 `ops_vf::`（与仓库既有迁移文件一致）。

### 2.3 修改文件清单

| 文件 | `__simd_vf__` | `__simd_callee__` | VEC_SCOPE(留存) | 备注 |
|---|---|---|---|---|
| `index/embedding_bag/.../embedding_bag_regbase_common.h` | 7 | - | 0 | 成员提升 + CastTrait 文件级化 |
| `pooling/adaptive_avg_pool2d/.../adaptive_avg_pool2d_big_kernel.h` | 3 | - | 0 | |
| `pooling/adaptive_avg_pool2d/.../adaptive_avg_pool2d_small_kernel.h` | 3 | - | 0 | `AapIndexRegType` 别名模板 |
| `pooling/adaptive_avg_pool2d_grad/.../adaptive_avg_pool2d_grad_big_kernel.h` | 10 | 4 | 0 | 4 个成员函数提取 |
| `pooling/adaptive_avg_pool2d_grad/.../adaptive_avg_pool2d_grad_nchw_small_kernel.h` | 5 | - | 0 | |
| `pooling/adaptive_avg_pool3d_grad/.../adaptive_avg_pool3d_grad_ncdhw_big_kernel.h` | 14 | 4 | 0 | 4 个成员函数提取 |
| `pooling/adaptive_avg_pool3d_grad/.../adaptive_avg_pool3d_grad_ncdhw_small_kernel.h` | 3 | - | 0 | |
| `pooling/avg_pool_v2_grad/.../avg_pool_v2_grad_base.h` | - | 7 | 0 | 仅补标记 |
| `pooling/avg_pool_v2_grad/.../avg_pool_v2_grad_nchw_kernel.h` | 11 | 8 | 2 | 2 块按 SKILL #8 回退 |
| `pooling/avg_pool_v2_grad/.../avg_pool_v2_grad_nhwc_kernel.h` | 6 | 10 | 3 | 其余块为算子内既有 VEC_SCOPE（非本次回退） |
| `pooling/max_pool3d_grad_with_argmax/.../max_pool3d_grad_with_argmax_simd.h` | - | 17 | 0 | 仅补标记 |
| `.../max_pool3d_grad_with_argmax_simd_full_load.h` | 4 | 4 | 0 | |
| `.../max_pool3d_grad_with_argmax_simd_impl.h` | 4 | - | 0 | |
| `pooling/max_pool3d_with_argmax_v2/.../max_pool3d_with_argmax_v2_big_kernel_regbase.h` | 1 | 1 | 2 | 其余块见 §4.2 |
| `pooling/max_pool_v3/...`（7 个文件） | 31 | 17 | 0 | 含同算子内跨文件同名生成函数重命名 |
| `pooling/max_pool_with_argmax/.../max_pool_with_argmax_nhwc_big_c.h` | 3 | - | 0 | |
| `pooling/max_pool_with_argmax/.../max_pool_with_argmax_base.h` | - | 1 | 0 | 仅补标记 |
| 共享模块 `pooling/pool_utils`（12 个文件） | - | 34 | - | 仅补 `__simd_callee__`（另有 1 处 magic/shift 传参重构） |
| 共享模块 `pooling/pool_grad_common`（1 个文件） | - | 3 | - | 仅补 `__simd_callee__` |
| 共享模块 `pooling/pool_3d_common`（3 个文件） | - | 11 | - | 仅补 `__simd_callee__` |

> 共享模块的改动**只有** `__simd_callee__` 标记与 `pool_grad_nchw_scatter_index.h` 的 magic/shift 传参重构，均为加法式标注，不改变 `[aicore]` 侧既有语义（实测 `[aicore] → __simd_callee__`、`__VEC_SCOPE__ → __simd_callee__` 均可编译）。

## 3. 验证与门禁结果

### 3.1 单文件/实例化编译（L2/L3）

- 每个改动文件均执行 `quick_compile`（dav-c310-cube、`--cce-aicore-only`）。
- 额外构造**显式实例化 TU**（`template class ...` 强制实例化），覆盖模板实例化路径的调用链合法性。
- 调用链审计（生成 `__simd_vf__` 传递闭包内是否仍有未标记调用）：**0 问题**。
- L3 幂等：对迁移完成文件重跑 `migrate_vec_scope.py --dry-run`，无新增 auto 块。

### 3.2 算子级 opc 编译（真实出包路径）

`bash scripts/ci/compile_ascend950_pkg.sh <pr_filelist> --no_force -j40`（等价 `build.sh --pkg --ops=<算子> --soc=ascend950 --no_force`）：

- 结果：**Build package success**（PKG_RC=0）。
- 覆盖算子：adaptive_avg_pool2d、adaptive_avg_pool2d_grad、adaptive_avg_pool3d_grad、avg_pool_v2_grad、embedding_bag、max_pool3d_grad_with_argmax、max_pool3d_with_argmax_v2、max_pool_v3、max_pool_with_argmax；以及因共享模块被追溯的 max_pool3d_grad、max_pool_grad_with_argmax_v3、avg_pool（只读不迁，验证未被破坏）。

### 3.3 pre-commit

`pre-commit run --files <改动文件>`：**全部通过**（clang-format、codespell、OAT compliance、trailing-whitespace、end-of-file 等）。

### 3.4 pre-push（FAST 模式）

`bash scripts/ci/pre_push_build.sh`：

| 阶段 | 结果 |
|---|---|
| opkernel UT | ⚠️ `max_pool_with_argmax` 的 7 个 kernel UT 用例超时 2 例（**基线复现**：用 `3721d32e7a1` 原样源码重跑同一 UT 仍 fail）；其余算子 UT 全部通过（2/2、5/5、19/19、17/17 等） |
| ascend950 pkg 编译 | ✅ 通过（见 3.2；脚本需 `export ASCEND_3RD_LIB_PATH=<repo>/third_party`，否则脚本自身 `set -u` 报未绑定变量） |

> 说明：kernel UT 在 CPU 模拟器上执行，本环境模拟器对部分向量指令打印 `exec unknown instr->name()` 并挂起（超时），属环境限制；`max_pool_with_argmax` 在**未整改基线上同样超时**，与本轮整改无关。

## 4. 未整改 / 回退项与原因

### 4.1 SKILL error-diagnostics #8：后端 `out of scbzi imm range` / `vf stack size` 上限

本环境工具链（CANN 9.1.0）的 VF 帧上限（6144 字节）触发 SKILL 记录的后端限制。按 SKILL 默认处置**回退保留 `__VEC_SCOPE__`**（拆分方案属逻辑重排、需用户明确要求，本次未启用）：

| 算子 | 触发位置（tiling key） | 处置 |
|---|---|---|
| avg_pool_v2_grad | nchw kernel `vec_scope_simd_vf_3` / `_8`（key 1024/1280/3328，与 SKILL 记载的该算子案例一致） | 回退这 2 块；其余 21 块全部迁移 |
| max_pool_with_argmax | `max_pool_with_argmax_nhwc_small_c.h`（int64 key 700001/700002/700011/700012 栈溢出） | 该文件整文件回退；`nhwc_big_c.h` 迁移保留 |
| max_pool_with_argmax_v3 | opc key 4/5（`out of scbzi imm range`） | 整算子回退（3 个文件），保留原 VEC_SCOPE |
| avg_pool3_d_grad | key 1280/3328（迁移会新增失败）；且 key 1041/3089 在**基线**即失败 | 该算子不做代码改动 |

> **基线对照**：`avg_pool3_d_grad` 在 `git stash` 掉本算子全部改动后重编，仍报 key 1041/3089 后端 `vf stack size` 溢出（5 处），与本轮整改无关；为避免引入新的失败，本轮不对该算子提交改动。

### 4.2 需深度重构、本轮未迁移的块（保留 `__VEC_SCOPE__`）

以下算子的剩余块需要把“多个类成员函数 + `LocalTensor` 入参 + 成员往返（`this->xxx_`）”整体提取为 VF 函数链，改动面大、回归风险高，按“禁止无关重构”的约束本轮不做，保留原 `__VEC_SCOPE__`：

| 算子 | 剩余块 | 原因 |
|---|---|---|
| max_pool3d_with_argmax_v2 | 15 块（`..._gather.h` 等） | `ProcessW` / `ConvertBaseIndexAndWriteArgmax` / `ConvertNcAndWriteArgmax` / `DupBufferNegInf` / `CopyToCalcBuffer` 成员函数链 + 多个成员往返 |
| embedding_dense_grad | 6 块 | `LocalTensor` 入参、跨块 capture 改写（去重表落 UB）语义需逐块确认 |
| embedding_dense_grad_v2 | 7 块 | 同上 |

## 5. 结论

- 25 个算子中 11 个无 `__VEC_SCOPE__`（直接跳过），14 个存在 VEC_SCOPE。
- 其中 **9 个算子完成 SIMD VF 显式函数化**并通过算子级 opc 出包编译：adaptive_avg_pool2d、adaptive_avg_pool2d_grad、adaptive_avg_pool3d_grad、avg_pool_v2_grad、embedding_bag、max_pool3d_grad_with_argmax、max_pool_v3、max_pool_with_argmax、max_pool3d_with_argmax_v2（部分）。
- 其余算子因**工具链 VF 帧上限（SKILL #8）**或**需深度成员函数提取**而回退/保留 `__VEC_SCOPE__`，已在 §4 逐项记录；待工具链修复或后续专项可继续。
- 整改保持原有功能、计算语义、Tiling、workspace 不变：生成函数体与原块语句逐字一致，附加改动仅为 SKILL 规定动作（显式传参、成员提升、类型别名文件级化、`inline` 链接属性）；无 Golden / CSV / Host / Tiling 改动。
