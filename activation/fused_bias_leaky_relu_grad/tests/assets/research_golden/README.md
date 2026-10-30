# FusedBiasLeakyReluGrad 需求分析各框架 Golden 参考（资料归档，非 ST 判据）

- 来源：operator-artifacts `FusedBiasLeakyReluGrad/需求分析/research/`（仓 @ `98630857570ffa62f7a695a966404c90222a88b9`）的 4 份 `golden.py`。
- 交付件 blob（与 Longtail-fix 逐字节副本一致）：
  - `cann/golden.py` `5454bc70b09263743cdd58b969e5b8df94626e31`
  - `opensource/mmcv/golden.py` `5dc66a5a9fd9fd0579d9521e77d19b7ec0817851`
  - `opensource/pytorch/golden.py` `a49455688bf4e513d6f6036cac4718ad0ed484f3`
  - `opensource/tensorflow/golden.py` `6c039d517e942b14f8cf69a003c99add09d6346b`
- 性质：需求分析阶段按 CANN/MMCV/PyTorch/TensorFlow 各框架语义整理的公式参考，用于核对
  `x_grad = scale * y_grad * where(features > 0, 1.0, negative_slope)`、`features == 0` 归负半轴与升精度口径。
- **不是 ST 判据**：ST/TTK 比对参考是 [../thirdparty_golden/cpu_golden.py](../thirdparty_golden/cpu_golden.py)（`__golden__` 注册 kernel 通路）。本目录文件未注册进 TTK，不参与任何精度比对。
- 入库差异：4 份均补 CANN Open Software License 头并经 ruff format；`cann`、`mmcv` 两份 `ast.dump` 与交付件完全一致。
  另按本仓 `ruff-check` 门禁删除 6 个未使用的导入名（F401，文件内无引用），除此之外 AST 无差异：
  - `opensource/pytorch/golden.py`：`from golden_common import (...)` 去掉 `run_test_suite`、`compare_results`
  - `opensource/tensorflow/golden.py`：同处去掉 `validate_output_basic`、`run_test_suite`、`run_framework_comparison`、`print_failure_diagnosis`
  导入语句本身与 `sys.path.insert(...)` 定位逻辑保持原样，未改计算函数与校验逻辑。
- 依赖说明：这些脚本 `from golden_common import ...`，其模块在交付件中按 `<仓库根>/common/scripts/golden_common.py` 定位；
  `98630857` 交付树内并不存在 `common/scripts/`，因此这些脚本在交付件原地也不可运行，本目录仅作公式参考归档。
- 执行状态：本机无 NPU/GPU，本目录 4 份参考均未执行，无精度或交叉比对证据。
