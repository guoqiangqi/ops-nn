# FusedBiasLeakyReluGrad Golden 检视补充（2026-10-31，2026-11-02 更新）

针对「竞品是谁、要不要用竞品写 golden、golden 对不对、三方能不能跑、检视有没有提」，实测与资料核对结论如下。交付件 Golden 与用例原件均未改动（验证不修改被测/交付件），本文件只记录发现与已补的测试资产。

## 1. 竞品是谁

- 需求来源：MMCV `FusedBiasLeakyReLU` 的**反向**梯度（REQUIREMENTS §1、§21），StyleGAN2/3 训练路径。
- 框架侧对标：MMCV `fused_bias_leakyrelu`、PyTorch `leaky_relu_backward`（REQUIREMENTS §13 勾选「框架 API」）；TensorFlow 侧为 `LeakyReluGrad` + `BiasAddGrad` 分立组合。
- 需求分析阶段已按 CANN / MMCV / PyTorch / TensorFlow 各写一份参考 golden（Longtail 副本 `../golden/research/`）。
- 语义口径：`features > 0` 严格大于，`features == 0` 归负半轴，「与 MMCV / TensorFlow / PyTorch 行为一致」（REQUIREMENTS §219）。
- 调用面：主路径为图模式 + torchair GE raw op，aclnn 作底层接口（REQUIREMENTS §41）；torch_npu 单算子与 torch.compile 未勾选。

## 2. 需要用竞品实现 golden 吗：不需要替换，竞品实现应放 third_party 槽

- 本机竞品可用性实测：`torch 2.10.0+cpu`；`F.leaky_relu_backward` 已不对外暴露，但 `torch.ops.aten.leaky_relu_backward` 可用（schema：`grad_output, self, negative_slope, self_is_result`）；`mmcv`/`mmengine` **未安装**，即真·竞品（MMCV 融合算子的 autograd 反向）在本环境不可得。
- 融合语义无单一竞品 API：`spec.yaml` 自标 `reference_oracle.absent=true`（「No single torch/numpy API implements this fused operation」），`scale` 与 bias 归约都需外部组合，所以"完全用竞品写 golden"实际仍要我们自己拼公式。
- 数值上竞品与现 golden 等价：fp32 边界组（含 `+0.0`/`-0.0`/`NaN`/`±Inf`）实测逐元素一致，说明把 golden 换成竞品实现**不会带来正确性收益**。
- 反而有代价：内核 fp16 路径是 `Cast→fp32→Mul→Muls`，golden 若改用 torch fp64 竞品，会把内核自身的 fp16 舍入路径当成偏差来判，容差口径需整体重定；而"与实现同序的 FP32 参照"才是当前 golden 的职责。
- 结论：golden 保持现状（另需修 fp64 降精度，见第 3 节，属交付件改动，交资料/交付侧决定）；**竞品实现放 `third_party` 槽**，即第 6 节已补的配置。
- 交付件内部口径冲突（资料缺陷）：`REQUIREMENTS` §105 写「精度标杆: PyTorch CPU float64 计算结果作为 golden 基准」，与实际交付 `cpu_golden.py`（numpy、无条件 FP32 中间并强制回 FP32）不一致，需资料侧裁定该句应指 third_party 还是 golden。

## 3. golden 写得对不对（本机实测）

正确的部分：

- 公式与运算顺序：`coef = where(features > 0, 1.0, negative_slope)` → `tmp = y_grad * coef` → `x_grad = tmp * scale`，与 `spec.formula`、TEST.md §4.1 及内核 VF 链（`fused_bias_leaky_relu_grad_kernel.h` 的 Compare/Select/Mul/Muls）一致；`negative_slope`/`scale` 在 tiling 结构中即 `float`，golden 以 `np.float32` 常量参与运算与之匹配。
- 升精度策略与实现一致：内核 fp16 先 `AscendC::Cast` 到 `float` 再算（`kernel.h` 343/351/356 行），golden 同样先升 FP32。fp16 随机 4096 元素下，golden 与「fp32 计算路径」逐元素偏差 **0**。
- 边界：`features` 为 `+0.0`、`-0.0`、`NaN` 均取 `negative_slope` 分支（实测 2.0×0.25×1.0 = 0.5），符合严格大于与 spec 口径。
- bf16 解码：`_bf16_to_f32`（`<<16`）在小端 uint16/void 载体上实测正确（`0x3f80/0xc000/0x3f00 → 1.0/-2.0/0.5`）。

问题（三项，建议按缺陷处理）：

1. **fp64 被降精度**：`cpu_golden.py:84` 无条件 `return x_grad.astype(np.float32)`，fp64 输入实测返回 `float32`、与 fp64 参考偏差 2.4e-08。风险登记为 `G6-PROMOTE-FusedBiasLeakyReluGrad`（证据行 65–68、75、81、84）。OpDef/README 不实现 fp64，但 `spec.yaml` 仍把 float64 列入 `dtype_set`，一旦按 spec 生成 fp64 正向用例，golden 自身不可信。
2. **aclnn 通路没有注册 golden**：`__golden__` 只有 `"kernel"` 键（48–52 行）。aclnn 模式 TTK 会告警 `Golden data generation method for [aclnnFusedBiasLeakyReluGrad] is not registered!`，即 657 条 aclnn 用例即使补出 API 也没有比对参考。
3. **bf16 分支从未被执行验证**：`_is_bf16` 依赖 `dtype.kind == "V" and itemsize == 2` 的载体形态，若 loader 传 `uint16` 等非 void 形态则判假、按整数参与运算；现有 aclnn/kernel 套件 **0 条 bf16 用例**（评审 `DTYPE.BFLOAT16` 记 GAP），该分支无执行证据。
   附带更正：文件内的 `ThirdPartyImpl` 类**不被 TTK 调用**（全仓检索无引用，TTK 只按 `__golden__`/`__spec__` 取实现），它只是插件自带的参考代码：实测 fp16/fp32 可算、bf16 载体直接 `TypeError: can't convert np.ndarray of type numpy.void`，不能当三方通路。

## 4. 三方（竞品）比对本机跑不了，且交付件的三方不是 TTK 三方通路

- TTK 的三方是 **XPU 远端专用**：`--compare cross_check`、`--golden-mode XPU`、`--dump xpu` 都要求 `remote.endpoints`，而 `ttk/config/default.yaml:22` 注明「endpoints 默认不启用 —— 必须显式配置」；无本地后端，取不到三方产物即 `GOLDEN_FAILURE`/FAIL 或告警跳过。
- 本机条件：`torch 2.10.0+cpu`、`cuda.is_available()=False`、NPU 不可用、无 `ttk.conf.yaml` → 三方不可执行，属未验证范围，不得写成已通过。
- 交付件的《精度报告（三方）》是另一条路：`gpu_golden.py` 消费 NPU dump 输入、在 GPU 上用 PyTorch 算并写 `.npy`＋manifest，再与 NPU 结果比对（`tests/reports/new_precision/gpu_run/...`），手工两段式，仅 100 例 fp16/fp32，无 bf16。

## 5. 换环境能不能跑三方：原判断更正，缺口只剩两条

**更正**：本文件 2026-10-31 版曾写「kernel 路由没有三方通路」，该判断错误，来源是 TTK 重构前的旧树（`7136cc9`，kernel 代码当时在 `core_modules/npu/` 下）。现行代码 `core_modules/kernel/worker.py` 有 `_do_xpu_profiling`/`_extract_third_party`（委托 `remote.client.dispatch_xpu`），官方示例即 `ttk kernel -i cases.csv --plugin … --config ttk.conf.yaml --compare cross_check`（`docs/tips/cross_check_guide.md`）。kernel 路由支持三方。

换环境仍跑不了的剩余两条：

1. 插件没有 `__spec__`/`third_party` 声明：用 TTK 自身加载器实测，未补声明前 `TestSpecManager.load("fused_bias_leaky_relu_grad")` 与 `load("aclnnFusedBiasLeakyReluGrad")` 均返回 `None`（对照 ForeachSigmoid 交付 golden 可加载出 spec 类并带 `third_party={'torch': …}`、`tolerance standard=cross_check`）。缺声明时按「no third_party declaration → GOLDEN_FAILURE」处理。→ **本条已在第 6 节补齐**。
2. aclnn 通路本身起不来（无公开 API，只有 ES 接口）。按结论 aclnn 暂不需要，故只配 kernel 路由。

## 6. 已补 third_party 声明（仅 kernel，不含 aclnn）（2026-11-02）

新增 ops-nn `activation/fused_bias_leaky_relu_grad/tests/assets/thirdparty_golden/fused_bias_leaky_relu_grad_spec.py`，交付件原件未改：

- `__spec__ = {"fused_bias_leaky_relu_grad": "FusedBiasLeakyReluGradKernelSpec"}`，只注册 kernel 一个键。
- `golden` 复用交付件 `cpu_golden.py` 的函数（同目录 import，不复制公式，避免两份实现漂移）。
- `third_party = {"torch": …}`：`aten::leaky_relu_backward(grad_output, self, negative_slope, self_is_result=False)` 再乘 `scale`（`absent=true`，`scale` 无对应竞品入参需外部相乘；`bias` 已并入前向保存的 `features`）。
- `tolerance = {float16/float32/bfloat16: {"standard": "cross_check", "level": "L1"}}`。

本机验证：

- `TestSpecManager(search_paths=(该目录,)).load("fused_bias_leaky_relu_grad")` 成功返回 spec 类，`third_party` 键 `['torch']`、判据 `cross_check/L1`；`ruff check`／`ruff format`／`py_compile` 通过。
- 数值：fp32 边界组 golden 与竞品实现逐元素一致。
- **fp16 大值不一致，判据口径需先定**：`y_grad=60000`（fp16）时 golden 走 FP32 中间得 84852.81，竞品在 fp16 溢出得 `inf`。这恰是 cross_check 要暴露的差异，但不先约定「以内核 FP32 中间精度为准、竞品侧允许溢出」，fp16 大值用例会一律判不一致。
- bf16：CPU 侧 torch 仍 `TypeError`，三方需 GPU 远端，且套件仍无 bf16 用例。

仍未解除的阻塞：

1. 本机无 NPU、未配 `remote.endpoints` → `--compare cross_check` 拿不到三方产物，三方结论仍不可产出。
2. **环境回归需先确认**：TTK 已更新到 `ea32d02`（10-24 记录用 `7136cc9`），同一批 fused kernel 用例现在 `--validate` 返回 `SOC_NOT_SUPPORT`（当时 181/181 VALID），而同机 `foreach_sigmoid` 补充套件仍 5/5 VALID，安装库中该算子 TBE 实现仍在（`opp/.../ops_legacy/dynamic/fused_bias_leaky_relu_grad.py`）。是 SoC 注册口径变化还是新版 TTK 判定变化未定；不解决则配好远端也进不到执行阶段。

## 7. 检视意见里提了吗

- **上一轮提过（部分）**：`issues/ALL_OPERATOR_ISSUE_PATTERN_FINDINGS.md` 登记 `G6-PROMOTE-FusedBiasLeakyReluGrad`（CONDITIONAL_GOLDEN_RISK，附 cpu_golden 行级证据）与 `DESIGN-FUSED-DTYPE`（spec dtype_set 与 OpDef 冲突）；`materials-manifest.md` 二、3 也把两者列为「已登记风险」。
- **本轮 st-review 有漏项**：只在 `dtype:F1/F2` 提了 dtype 资料冲突，未把 fp64 降精度、aclnn 未注册、bf16 无验证写成发现；`ST.SCENARIO.OUTPUT.ORACLE` 对 aclnn 判 **COVERED**（只核对了参数顺序与公式）属误判——该接口既无公开 API 也无注册 golden，应为 DEFECT/GAP。补评时需更正该项并把上述三点纳入发现。
- 本轮为只读评审，未改动 Golden 与用例原件；上述结论待补评或算子侧修复后复核。
