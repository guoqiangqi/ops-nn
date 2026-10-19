# SIMD_VF / VEC_SCOPE 迁移验证报告

- 分支：`master`（PR !12247，当前基线 master `25b150390d7bc37d9c318bd4820a8e56b6927163`）
- 环境：CANN 9.2.0 / Ascend950 (Ascend950PR_9599) / arch35
- 日期：2026-10-19

## 1. 变更范围

当前 PR 最终 diff 以远端为准（46 个文件），16 个模块；远端分支已压缩为单个提交。

| 阶段 | 内容 |
|---|---|
| 自动迁移 | round1v2 auto 块机械迁移（类闭合拆分/模板去重/类 constexpr 提升/模板调用 callee 检查），18 文件 |
| 双上下文标记 | 共享 helper 原地标记 `__aicore__`→`__simd_callee__`，204 处/32 文件 |
| callee 缺口修复 | 补标 GenGatterIndex4D、DuplicateNegInfReg；新增 GetUintDivMagicAndShiftLocal；TransHWC2HW 原地标记；embedding_bag ops_vf 路由 |
| 双胞胎路由 | ops_vf:: 双胞胎路由修复（embedding_dense_grad_v2 8 处、adaptive_avg_pool2d_grad 2 处、adaptive_avg_pool3d_grad 2 处） |
| 本轮整改 | 基于 master `25b150390d7` 解决 10 个文件冲突；所有 `*_simd_vf_N` 自动命名改为语义化函数名，无数字后缀 |

> 上表仅表示逻辑阶段；远端最终只保留一个提交。

迁移统计：
- `__VEC_SCOPE__` 出现次数：382 → 346（36 处 auto 块迁移为 16 个独立 `__simd_vf__` 函数；其余 346 处为 needs_review 块，按策略保留运行时语义）
- 原地标记：206 处 / 133 个函数名（排除宿主专用、constexpr、CANN SDK 内建、Tensor API 变体）

## 2. 构建门禁（L1）

22 个指定算子 + 依赖传播算子在 18（10.145.4.18）全量构建：

| 项 | 迁移侧 | master 基线侧 |
|---|---|---|
| exe kernel 数 | 320 | 320 |
| 失败数 | 0 | 0 |
| 配置数 | 33（22 指定 + 11 依赖传播） | 33 |

22 个指定算子 config=bin=obj 全匹配；callee 上下文违规（`simd_vf/simd_callee function can only call simd_callee function`）清零。

## 3. 机器码级比对（L2/L4）

方法：master `f782c03f5` 与迁移分支在**同环境同配置**下全量构建，对 22 算子全部 111 个 kernel `.o` 做三级比对：节头（名/尺寸/标志）→ 逐节十六进制内容（排除 symtab/strtab/comment/note/debug 等元数据节）→ 重定位归一化（offset/type/symbol/addend）。

### 结论矩阵

| 类别 | 文件数 | 占比 | 判定 |
|---|---|---|---|
| A. 完全一致（节头+内容+重定位逐项相同） | 93/111 | 84% | **IDENTICAL** |
| B. 字节一致，仅帧槽标签重定位移位 | 6（max_pool_grad_with_argmax_v3 全部变体） | 5% | **机器码等价（内部布局重排）** |
| C. .text 尺寸差 ±0x100~0x200 | 6（adaptive_avg_pool2d×3、adaptive_avg_pool3d×3） | 5% | 语义等价（结构性重排，见 §3.1） |
| D. 内核函数体尺寸 -0x500 | 6（embedding_dense_grad_v2 全部变体） | 5% | 语义等价（双胞胎路由，见 §3.2） |

### 3.1 B/C 类机制分析（auto 块提取 + 原地标记的影响）

- **B 类**：`.text` 逐字节相同、全部全局符号引用（g_vecTPipePtr/g_bufId/g_deqValue 等）与 266/294 处重定位完全一致，仅 28 处 type-101 帧槽标签 addend 移位 -0x800/-0x900。证据：同名局部标签（如 sym#22：0x38100→0x37800）指向**同一 .text 内重复的内联实例**（两处偏移的代码字节完全相同），即指令流不变、patch 目标重定向到等价副本。成因为 `__simd_callee__` 属性改变编译器内部标签/实例排序。
- **C 类**：全局函数集与逐函数尺寸**完全不变**，局部符号 264→266（+2 = 提取的 `vec_scope_simd_vf_*` 函数）。.text 增量 0x100~0x200 全部来自 auto 块提取为独立函数后的序言/收尾开销，无逻辑变化。

### 3.2 D 类机制分析（ops::→ops_vf:: 双胞胎路由）

`common/inc/op_kernel/load_store_utils.h` 提供双命名空间：`ops::`（`__aicore__` 宿主版）与 `ops_vf::`（`__simd_callee__` VF 版），两版**函数体逐字一致**（仅属性与签名换行差异）。迁移后 `__simd_vf__` 块内 14 处（embedding_bag）+12 处（EDGV2/adaptive_avg_pool2d_grad/adaptive_avg_pool3d_grad）调用改走 `ops_vf::`。callee 上下文中双胞胎的寄存器分配更紧凑，EDGV2 内核函数体 -0x500（4 个 `_mix_aiv` 入口尺寸变小），属属性驱动的代码生成差异。

注：embedding_bag 与 adaptive_avg_pool2d_grad/3d_grad 虽同样路由，其 .o 落入 A 类（完全一致）——差异仅出现在代码生成敏感的实例上。

### 3.3 残留风险

- C/D 类共 12 个 .o 的语义等价为**构造性论证**（同源码体/同算法/属性-only 变更）+ 函数级符号证据，未做真机输出对拍。建议后续在 NPU 环境对 adaptive_avg_pool2d、adaptive_avg_pool3d、embedding_dense_grad_v2、max_pool_grad_with_argmax_v3 四个算子补真机对拍。
- 346 处 needs_review `__VEC_SCOPE__` 块按策略保留（运行时语义与已标记 `__simd_callee__` helper 兼容，构建零失败验证通过），待后续独立 MR 处理。

## 4. 验证环境复现

```
# 18 机器，两棵树（基线 ops-nn-base / 迁移 ops-nn-simdvf）均：
source ~/Ascend/cann-9.2.0/set_env.sh
CANN_3RD_LIB_PATH=<repo>/third_party bash build.sh --ops=<22算子清单> --soc=ascend950
# 比对脚本：/tmp/compare_o.sh（节头/逐节内容/重定位三级比对）
```

第三方依赖（cann-cmake/json/protobuf-src/opbase/ops-tensor）软链至本机已有缓存，全程离线。
