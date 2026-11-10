# MaxPoolV3Grad PR #12949 审查与三方验证

审查分支：`dev_max_pool_v3_grad`，远端提交 `f15363b362d8632087f4c5e01b1fa3bacab6e00d`。
已核对该提交与 PR #12949 的 head 一致。本次改动修复下述问题，并加入独立三方验证及泛化测试。

## 发现并修复的问题

**P1：CALCULATED 模式下 ceil 保留不完整末窗口时，NHWC 快速路径读取越过有效输入，导致梯度丢失。**

最小复现：输入 NHWC `(1,4,4,3)` 全为 `-1`，窗口 `3×3`、步长 `2×2`、pads 全零、`ceil_mode=True`，输出梯度 `(1,2,2,3)` 全为 `1`。每个通道应在 `(0,0)、(0,2)、(2,0)、(2,2)` 各得到梯度 `1`；修复前 NPU 在后两个位置输出 `0`，NumPy 与原生 PyTorch 一致给出 `1`。

根因是 `ComputeOneDim` 只下发显式 `padAfter=0`，而末窗口实际上需要下侧/右侧各补 `1`。NHWC 因此未预留 padded input 缓冲，按完整窗口从 GM 读取。现根据最后一个有效窗口的覆盖范围补齐实际尾部 padding，保持输出 shape 推导不变，并保留整数溢出检查。

`ceil_baseline_pairs/` 中 9 条合法 CALCULATED 用例全部复现错误，覆盖 float32/float16/bfloat16 和 C=3/65/129。`ceil_reproducer.json` 保存了最小输入属性和实际/期望输出。`ceil_baseline.csv` 另有 9 条最初 shape 不合法的 VALID 控制用例，不计入功能错误证据；最终测试集已按 VALID 忽略 ceil 的规则修正。

新增的 host 回归测试在修复前失败（53 通过、1 失败），修复后 54 条全部通过。

**验证缺口：原 `golden.py` 中的 tf provider 与 golden 共用 NumPy 算法。**

原 provider 不能构成独立的原生 TensorFlow 数值验证。本次新增独立 PyTorch CPU 参考：由原生 `max_pool2d` 计算索引并 scatter 累加，与 NumPy 和当前分支 NPU 输出分别比较。全 `-Inf` 窗口对显式 padding 的索引作有效性修正；NaN 采用本算子和 PyTorch 的最后 NaN 规则。原生 TensorFlow 的 NaN 行为在本机探针中不同，因此未将其作为这些边界输入的等价参考。

验证入口置于 `tests/st/arch35/three_way.py`，避免默认 assets 目录同时发现两个同名算子 spec。

## 最终结果

环境：Ascend950PR 真机设备 3/6，CANN 9.2.0-beta.1，PyTorch 2.10.0+cpu。使用私有目录中的本分支算子包，并强制校验实现来源 `custom=maxpool_review_nn`，防止回退到系统算子。

| 验证 | 结果 |
| --- | --- |
| 原有 590 条 + 新增 348 条，种子 20261110 | 938/938 通过 |
| 第二组形状与数据种子 20261111 | 348/348 通过 |
| NumPy ↔ PyTorch、NPU ↔ NumPy、NPU ↔ PyTorch | 共 1,286 次用例检查，三对比较失败元素数均为 0 |
| Host tiling / shape UT | 54/54 通过 |
| 新向量化 NumPy / 原 golden / PyTorch CPU 对照 | 263 条小形状随机与特殊值用例通过 |
| 最终插件路径与格式化后定向复测 | 18/18 通过 |
| Ruff 0.14.14、修改行 C++ 格式、git diff --check | 通过 |
| 共享 helper/TPL 编译回归 | max_pool_grad、max_pool3d_grad 通过 |

两组 NPU 验证共检查 4,936,527,598 个输出元素。覆盖 NHWC SIMD key 275/787、NCHW/NHWC SIMT 回退 key 258/274，以及 float32、float16、bfloat16、int8、uint8、int16、uint16、int32、int64。

新增用例覆盖通道对齐与尾块、窗口面积 127/128/129、重叠批次数 255/256、非对称 padding、ceil 的不完整末窗、重复最大值、全 `-Inf`、混合 NaN/Inf、带符号零及整数回退。原有用例继续覆盖大形状、极值与空张量。

浮点结果逐元素检查 NaN 位置和 Inf 符号，有限值采用 float32 累加的前向误差界与目标 dtype 舍入界；整数要求精确相等。这里的三方是 **NPU + NumPy float64 + 原生 PyTorch CPU**，不是远端 GPU/XPU 性能对比，也不是 TTK 远端 `cross_check` 指标。

## 证据与复现

版本库收录本报告、`summary.json` 和 `ceil_reproducer.json`。原始逐例 CSV/JSON、运行日志及隔离安装包保留在验证工作区；下列运行产物路径均相对此目录。

- `summary.json`：精确计数、dtype/tiling key 覆盖、三对错误数、修复前后 tiling 库 SHA-256。
- `fixed_seed20261110.csv` / `fixed_seed20261111.csv`：最终完整逐例结果。
- `fixed_seed20261110_pairs/` / `fixed_seed20261111_pairs/`：逐例独立三方比较 JSON。
- `host_ut_after_fix.log`：54 条 host 单测。
- `shared_kernel_build.log`：两个受共享头文件修改影响的 kernel 编译回归。
- `ceil_ut_before_fix.log`：新增回归测试在未修复版本上的失败证据。

用例生成及运行命令见 `pooling/max_pool_v3_grad/tests/st/arch35/README.md`。
最终结果使用修复版安装目录 `validation/max_pool_v3_grad/install_fixed/`；`install/` 保留修复前实现用于对照。

这些结果支持本分支在上述 Ascend950PR 环境与测试范围内的功能正确性。其他产品的运行行为与性能不在本次结论范围内；两个共享算子只做了编译回归。
