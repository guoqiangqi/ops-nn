# PLAN.md — FakeQuantWithMinMaxVarsPerChannelGradient

> 范围：仅 tiling + kernel，目标编译通过。FP32 / Ascend950 / arch35 / regbase。

## 步骤一：op_host 实现

- 创建目录 `op_host/`、`op_graph/`、`op_kernel/arch35/`，骨架对齐 `quant/fake_quant_affine_cachemask`。
- 实现：
  - `fake_quant_with_min_max_vars_per_channel_gradient_def.cpp`（OpDef，4 输入 / 3 输出 / 2 attr）。
  - `fake_quant_with_min_max_vars_per_channel_gradient_infershape.cpp`（bpx 同 x，bp_min 同 min，bp_max 同 max）。
  - `fake_quant_with_min_max_vars_per_channel_gradient_tiling.h/.cpp`（按 DESIGN §2，TilingKey=1001，TilingData 8 字段，CompileInfo 走 GetCoreNumAiv + UB size）。
- 验收：`bash build.sh` 编译通过；TilingData 打印日志可见。

## 步骤二：op_kernel 实现（regbase）

- `op_kernel/arch35/fake_quant_with_min_max_vars_per_channel_gradient_regbase.h`
  - `Kernel<float>` 模板类，按 DESIGN §3 实现 Init / PrepareNudged / Process / ComputeChunkRegbase / EpilogueAtomicAdd。
  - 全部 vector 段在 `__VEC_SCOPE__` 内用 `MicroAPI::DataCopy / UpdateMask / Cmplt / Cmpgt / Select / Add / Duplicate`。
  - 禁用 SetValue/GetValue。
- `op_kernel/fake_quant_with_min_max_vars_per_channel_gradient.cpp`
  - 入口函数 `__global__ __aicore__ void`，单 TilingKey 1001 直接实例化 `Kernel<float>` 调 Init/Process。

## 步骤三：编译验证

- 把算子加入 `quant/CMakeLists.txt`（参考 fake_quant_affine_cachemask 的接入方式）。
- 执行 `bash build.sh`，目标：
  - op_host 静态库链接通过；
  - op_kernel 走 ascendc_kernel_compile（arch35 → DAV_3510）通过；
  - 生成 .o 与 kernel 二进制 artifact。
- 不做 ST/UT/精度回归（用户范围限定）。

## 失败回退

- 编译失败定位优先级：tiling 字段对齐 → kernel 模板符号 → MicroAPI 命名差异。MicroAPI 命名差异时直接对照 `activation/gelu_quant/op_kernel/arch35/gelu_quant_base_regbase.h` 与 `gelu_static_quant_regbase.h` 现有用法替换。
