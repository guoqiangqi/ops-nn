# FusedBiasLeakyReluGrad 第三方 Golden（ST 参照）

- 来源：operator-artifacts `FusedBiasLeakyReluGrad/Golden/cpu_golden.py`（仓 @ `98630857570ffa62f7a695a966404c90222a88b9`）。
- 用途：ST/TTK Kernel 通路 `--plugin` 参考实现，`__golden__` 注册 `fused_bias_leaky_relu_grad`；FP16/BF16 先升 FP32，再按 NPU 顺序 `coef=where(features>0,1,negative_slope)` → `y_grad*coef` → `*scale`。
- 入库差异：仅补 CANN Open Software License 头并经 ruff format，`ast.parse` 结构与交付件原件完全一致，未改任何计算逻辑；逐字节原件见 Longtail-fix `group_06/FusedBiasLeakyReluGrad/golden/thirdparty_golden/`（`cpu_golden.py` sha256 `ad7a683d…20f`）。
- 未收录：`gpu_golden.py`（GPU 交叉比对 CLI）在交付件中存在 2 处 ruff 违规（含未使用变量），纳入本仓需修改 Golden 代码，与"验证不改动被测 Golden"边界冲突，故只在 Longtail-fix 保留逐字节副本。
- 执行状态：本机无 NPU，且 CANN 9.2.0 未安装 `aclnnFusedBiasLeakyReluGrad` 公开接口，本 Golden 未被执行，无精度或交叉比对证据。
