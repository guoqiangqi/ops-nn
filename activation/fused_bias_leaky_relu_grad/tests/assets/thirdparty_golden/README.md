# FusedBiasLeakyReluGrad 第三方 Golden（ST 参照）

- 来源：operator-artifacts `FusedBiasLeakyReluGrad/Golden/`（仓 @ `98630857570ffa62f7a695a966404c90222a88b9`）的 `cpu_golden.py`、`gpu_golden.py`。
- 用途：`cpu_golden.py` 为 ST/TTK Kernel 通路 `--plugin` 参考实现，`__golden__` 注册 `fused_bias_leaky_relu_grad`；FP16/BF16 先升 FP32，再按 NPU 顺序 `coef=where(features>0,1,negative_slope)` → `y_grad*coef` → `*scale`。`gpu_golden.py` 为消费 NPU dump 输入的 GPU 交叉比对 CLI（含 `--perf` graph 复测路径）。
- `cpu_golden.py` 入库差异：仅补 CANN Open Software License 头并经 ruff format，`ast.parse` 结构与交付件原件完全一致，未改任何计算逻辑。
- `gpu_golden.py` 入库差异：补 License 头与 ruff format 之外，另有 2 处为满足本仓 `ruff-check` 门禁的最小修正，除此之外 AST 与原件一致（已用 `ast.dump` 比对确认）：
  - 原第 23 行 `import math` 删除（全文件仅此一处出现 `math`，无引用，F401）；
  - 原第 294 行 `out = compute_golden(...)` 改为 `_ = compute_golden(...)`（`out` 之后从未被读，性能路径仅用 `graph.replay()`；保留调用本身以维持 CUDA graph capture 内容，F841）。
- 逐字节原件：Longtail-fix `group_06/FusedBiasLeakyReluGrad/golden/thirdparty_golden/`（`cpu_golden.py` sha256 `ad7a683d…20f`，`gpu_golden.py` sha256 `1f86b0fa…4700`）。
- 执行状态：本机无 NPU，且 CANN 9.2.0 未安装 `aclnnFusedBiasLeakyReluGrad` 公开接口，两份 Golden 均未被执行，无精度或交叉比对证据。
