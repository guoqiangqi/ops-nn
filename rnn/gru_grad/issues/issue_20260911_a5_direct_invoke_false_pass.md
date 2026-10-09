# Issue 20260911: A5 kernel 直调编译假通过（__NPU_ARCH__ 未定义）

## 现象

`/tmp/opencode/build_a5.sh`（`bisheng --asc-aicore-lang --npu-arch=dav-3510`）此前多轮报告
"A5 kernel 编译通过"，但本轮 TilingData 回退（恢复 a3/a5 共享头）后该命令编译失败，
错误位于 `graph/types.h` 的 DT_FLOAT 枚举（被 `kernel_type.h` 宏污染）。

## 根因（探针实证）

1. **`--npu-arch=dav-3510 --asc-aicore-lang` 下 bisheng 不定义任何架构宏**
   （`__NPU_ARCH__` / `__CCE_AICORE__` / `__AICORE_ARCH__` 全部未定义，两种 SoC 模式的
   预定义宏几乎无差异；`__CCE_ARCH__=100` 是唯一恒定义的编译器内置宏）。
2. 因此 `gru_grad.cpp` 的 `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)` 判 false，
   **实际编译的是 `#else` 分支的 A3 KFC 代码**（tikcfw 头在 -I 中齐全，故能编过）。
   上轮产物 `gg_a5_fp16.o` 内容为 A3 代码 —— 历轮 A5 "编译验证" 均为假通过。
3. 本轮共享头回退后，该路径经共享头三路条件判到 host 分支（`tiling/tiling_api.h`，
   因 `__CCE_AICORE__`/`__NPU_ARCH__` 均未定义）→ 拉入 `register/tilingdata_base.h` →
   `graph/types.h` 与 `kernel_type.h` 的 DT_* 宏冲突 → 编译失败，从而揭穿假通过。

## 修复（本轮已实施）

共享头 `op_kernel/gru_grad_tiling_data.h` 的 kernel 侧判定增加 `__CCE_ARCH__` 兜底：

```c
#elif defined(__CCE_AICORE__) || defined(__NPU_ARCH__) || defined(__CCE_ARCH__)
#include "kernel_tiling/kernel_tiling.h"
```

- 直调 kernel 编译（无架构宏注入）：`__CCE_ARCH__=100` 命中 tikcfw，恢复上轮行为。
- 真实 opc 构建：`__NPU_ARCH__`/`__CCE_AICORE__` 由 ascendc_compile_v220.py 等构建脚本
  显式 `-D` 注入（`-D__NPU_ARCH__=3510`/`2201`），判定不受影响。
- g++ host：`__CCE_ARCH__` 不存在，仍走 `tiling/tiling_api.h`。

## 遗留风险

**真正的 A5 分支（GruGradA5Kernel）在本机从未做过语义级编译**：
- `--npu-soc=ascend950`：bisheng 报 "NPU soc is not supported"。
- `--npu-arch=dav-3510` + `-D__NPU_ARCH__=3510`：编译器强制 include 的内置头
  `__clang_cce_types.h` 即报错（`__hif8 is not supported on this target`、构造函数重定义），
  先于任何用户代码，无法绕过。
- `--cce-aicore-arch=dav-3510`：报 "Unsupported CCE architecture"（该 flag 仅 opc 内部
  编译器 wrapper 接受特定值）。

本轮已用预处理级验证替代（`-E -D__NPU_ARCH__=3510`）：A5 分支命中、共享头 `a5/../`
相对路径解析、TCubeTiling 来源树 diff 一致、无旧类型名残留。语义级验证需在支持
dav-3510 的真实构建环境（ops-nn build.sh --soc=ascend950 全量构建或 CI）补做。

## 相关产物

- 探针：`/tmp/opencode/arch_probe_rb.c`、`/tmp/opencode/macro_probe.c`
- 本轮编译日志：`/tmp/opencode/rb_a3_fp16.log`、`rb_a3_fp32.log`、`rb_a5_fp16.log`、
  `rb_a5_fp32.log`、`pre_a5.i`（A5 分支预处理产物）
