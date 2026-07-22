# InplaceApplyFtrl Ascend 950 TTK 验证报告

验证时间：2026-07-21 至 2026-07-22  
设备：Ascend950PR_9579  
TTK：ops-test-kit 3.0.0  
CANN：9.0.0-beta.2

## 结论

- 指定编译命令执行成功，安装包重新部署成功。
- 500 条原始 L1 用例已一对一转换并通过 TTK CSV 格式校验。
- 474 条可执行用例完成 Ascend 950 动态 Kernel 上板验证，性能状态、精度状态和内存越界检查均为 PASS，失败数为 0。
- 其余 26 条超大用例全部完成动态编译和 tiling 校验；全尺寸数据执行受容器 32 GiB 主机内存硬上限阻塞，未产生可比较的精度结果，不能计作精度通过或算子失败。
- 已修复通用 lr_power 分支的数值消减问题。最终 474 条结果中的最低输出精度为 99.99845480298738%，对应 L1_126；其余验收项均通过。

## 编译和部署

编译命令：

    bash build.sh --pkg --soc=ascend950 --ops=inplace_apply_ftrl -j16

编译结果：成功。仅出现 Sign 旧头文件弃用告警，无编译错误。

安装包：

    build_out/cann-ops-nn-custom_linux-x86_64.run

安装包大小：1,933,596 bytes  
SHA256：a025a73dc415814e92fb68067b66b34ed767eefded4c9f1669f02a63621692fd

部署命令：

    ./build_out/cann-ops-nn-custom_linux-x86_64.run

部署结果：SUCCESS。部署后的 arch35/inplace_apply_ftrl.h 与源码 SHA256 一致：

    ac5b8d1fdcf9700d6ec0364ae5100c7384284ea6b5112a5a149ec80703cc03c6

重新部署后再次执行关键回归 L1_443，结果为性能 PASS、精度 PASS、内存检查 PASS；三路输出精度分别为 99.99983162772216%、100.0%、99.99865302177727%。

## 用例与 Golden

- 原始 ST CSV：inplace_apply_ftrl_l1_functional.csv，共 500 条。
- TTK CSV：tests/ttk/inplace_apply_ftrl.csv，共 500 条。
- 转换关系：原始 500 条与 TTK 500 条 testcase_name、shape、dtype、数据范围、属性和容差一一对应。
- 外部 Golden：tests/assets/golden.py，通过 TTK --plugin 接入。
- Golden 使用分块 NumPy FP32 计算，避免超大张量临时内存随元素数无限放大，并与 Kernel 的 FP32 中间计算语义保持一致。

## 上板结果

| 分组 | 元素规模 | 用例数 | PASS | FAIL |
| --- | ---: | ---: | ---: | ---: |
| small | 不超过 50M | 419 | 419 | 0 |
| medium | 50M 至 300M | 40 | 40 | 0 |
| large | 300M 至 700M | 15 | 15 | 0 |
| 合计 | 可执行范围 | 474 | 474 | 0 |

覆盖情况：

- 执行覆盖率：474/500，94.8%。
- 已执行用例通过率：474/474，100%。
- 状态组合：474 条均为 perf_status=PASS、precision_status=PASS、memory_oob_status=PASS。
- dtype：float16 163 条、bfloat16 156 条、float32 155 条。
- multiply_linear_by_lr：False 242 条、True 232 条。
- 已执行 tiling key：0、1、27、256、257、283。
- 最低单输出精度：L1_126 的 var 输出 99.99845480298738%。

有效结果文件：

- ttk_executed_final_474.csv：474 条真实上板执行结果。
- ttk_final_all_500.csv：474 条真实执行结果与 26 条 COMPILE_ONLY 记录的完整索引。
- ttk_post_deploy_l1_443.csv：最终重新部署后的关键用例确认结果。

## 超大用例资源阻塞

按首个张量元素数大于 700M 划分的 26 条用例无法在当前容器内完成 TTK 全尺寸精度执行。

只读诊断结果：

- cgroup memory.limit_in_bytes：34,359,738,368，即 32 GiB。
- memory.max_usage_in_bytes 已达到 34,359,738,368。
- TTK 子进程被系统以 SIGKILL，退出码 -9；没有 NPU Kernel 错误码，也没有精度比较结果。
- L1_396、L1_233、L1_355 连续复现同一问题。L1_396 的单个主张量含 1,880,751,903 个 bfloat16 元素；TTK 同时持有多输入、Golden 和回读输出，最低驻留需求超过容器限额。
- TTK 的 --reuse-hbm 仅复用多轮执行之间的设备内存，本次 run=1，无法降低主机侧数组驻留。

恢复验证：

- 停止继续触发无效 OOM 后，对缺失的 26 条使用 TTK COMPILE_ONLY 执行。
- 动态编译成功 26/26，失败 0。
- blockDim 全部为 56。
- 覆盖 tiling key 256、257、283。
- 编译记录见 ttk_huge_compile_only_26.csv。
- 三条 OOM 复现记录见 ttk_full_current_huge_serial_26.csv。

因此，26 条的最终状态是“编译/tiling 通过，受主机资源限制未执行精度”，不是精度失败。

## 精度修复回归

通用 lr_power 分支中，两个非常接近的幂值直接相减会发生灾难性消减，再被 var/lr 放大。修复后 Kernel 与 Golden 都使用基于有效 FP32 accumulator 增量的七阶二项式差值，并保留 lr_power=-0.5 和 -1 的精确快速路径。

关键回归：

- L1_443 修复前 linear 精度：99.890263367917%，FAIL。
- L1_443 修复后 linear 精度：99.99865302177727%，PASS。
- 修复后 9 条精度边界/代表性回归：9/9 PASS。
- 最终 474 条全量可执行回归：474/474 PASS。

详细原因和实现说明见 docs/precision-debug-summary.md。

## TensorFlow Golden 交叉验证

使用独立的 TensorFlow 2.21.0 `ResourceApplyFtrl` 外部插件再次执行 TTK：

- `lr_power=-0.5/-1`、覆盖 float32/float16/bfloat16 的 6 条代表用例均三输出 100%，6/6 PASS。
- 通用指数用例 L1_443 的 `accum` 为 100%，但 `linear` 仅 99.39461747502197%，精度 FAIL。
- 同一输入使用稳定 NumPy Golden 时，L1_443 的 `linear` 为 99.99865302177727%，精度 PASS。

dump 证明差异来自通用幂指数下两个近值幂结果直接相减的消减误差，并被 `1/lr` 放大；不是 TensorFlow 插件未加载，也不是 FTRL 公式不同。详细实验、逐输出误差和诊断插件说明见 `tensorflow-golden-probe.md`。
