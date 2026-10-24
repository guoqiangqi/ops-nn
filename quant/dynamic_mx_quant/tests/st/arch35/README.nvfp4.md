# DynamicMxQuantV3 NVFP4 测试

本目录覆盖 `scaleAlg=3` 的尾轴 block16 量化，以及原 `scaleAlg=0/1/2` 的回归。
输入支持 FP16/BF16，输出为打包 E2M1 和 E4M3FN scale。
数值契约见 [V3 接口说明](../../../docs/aclnnDynamicMxQuantV3.md)。

## 测试资产

- `nvfp4_cases.json`：基础合法调用、非法参数、空张量和图推导用例。
- `nvfp4_whitebox_cases.json`：任务分配、UB 批次、尾块和特殊值白盒用例。
- `ttk_kernel_dynamic_mx_quant_st.csv`：注册到 ops-test-kit 的合法 kernel 用例。
- `../../assets/nvfp4_fixtures.zip` 和 `nvfp4_whitebox_fixtures.zip`：冻结输入、期望输出和特殊值掩码。
- `../../assets/nvfp4_golden.py`：独立枚举 E4M3/E2M1 的参考计算。
- `../../assets/nvfp4_checker.py`：普通有限 E2M1 最多允许 1 个相邻可表示 ULP；scale、符号、特殊值和 pad 必须精确一致。
- `nvfp4_acl_runner.cpp`：通过 ACLNN V3 执行实际 kernel，并检查输入/输出保护区。

用例包含 rint/round/floor、NaN 个数与位置、全 NaN、±Inf、±0、scale 下溢、
maxLowBound、E4M3 饱和、有效尾块和 scale pad。有效元素全 NaN 与部分 NaN
分别验证；填充元素不参与全 NaN 判定。非法参数通过 Host/API 拒绝路径验证，
不作为 kernel CSV 中的合法调用。

## CPU 自检

在仓库根目录执行。Python 需要 numpy、ml-dtypes 和 pytest；TTK golden 检查还需要
ops-test-kit。输出目录必须是尚不存在的新目录。

```bash
repo_root="$PWD"
export WORK_DIR="$repo_root/build/nvfp4-test"
export PYTHON="$(command -v python3)"
mkdir -p "$WORK_DIR"
# 记录实际 Python/CANN/vendor 环境；设备测试前补入对应的 source/export。
cat > "$WORK_DIR/运行环境.sh" <<ENV
export WORK_DIR="$WORK_DIR"
export PYTHON="$PYTHON"
ENV
entry="$repo_root/quant/dynamic_mx_quant/tests/assets/nvfp4_record.py"
whitebox="$repo_root/quant/dynamic_mx_quant/tests/st/arch35/nvfp4_whitebox_cases.json"

"$PYTHON" "$entry" --st self-check --extra-manifest "$whitebox" \
  --output "$WORK_DIR/self-check"

# 从独立目录收集 checker 测试，避免仓库顶层 quant 包影响 pytest 导入。
mkdir -p "$WORK_DIR/checker"
cp quant/dynamic_mx_quant/tests/assets/test_nvfp4_contract.py "$WORK_DIR/checker/"
PYTHONPATH="$repo_root/quant/dynamic_mx_quant/tests/assets${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m pytest -q -p no:cacheprovider "$WORK_DIR/checker/"
```

`self-check --framework ttk` 会经 TTK parser/plugin 验证 CSV 和 golden。
CPU 自检不会加载 ACL，也不会被记录为设备测试通过。

## 设备测试

先加载本机 CANN 和待测自定义算子包环境。`ASCEND_CUSTOM_OPP_PATH` 必须指向
本次构建的 vendor 目录，安装目录需位于当前仓库内。以下变量替换为实际路径：

```bash
# source /path/to/cann/set_env.sh
# source /path/to/install/vendors/<vendor>/bin/set_env.bash
"$PYTHON" "$entry" --st build-runner --output "$WORK_DIR/runner"

"$PYTHON" "$entry" --st run --extra-manifest "$whitebox" \
  --runner "$WORK_DIR/runner/nvfp4_acl_runner" \
  --opapi "$ASCEND_CUSTOM_OPP_PATH/op_api/lib/libcust_opapi.so" \
  --build-evidence "$WORK_DIR/build-evidence.json" \
  --graph-runner "$WORK_DIR/host-ut/tests/ut/op_host/nn_op_host_ut" \
  --graph-build-evidence "$WORK_DIR/graph-build-evidence.json" \
  --device 0 --output "$WORK_DIR/device-run"
```

构建证据文件由实际构建过程记录，不能用旧构建或 CPU 结果代替：

- `build-evidence.json` 包含成功的 `build_exit_code`、`install_root`、`sources`
  （仓库相对路径到 SHA256）和 `artifacts`（安装产物绝对路径到 SHA256）。
  源码覆盖本算子的全部 op_host、op_kernel、op_graph；产物包含 opapi、tiling 和 kernel。
- `graph-build-evidence.json` 另外记录 `command`、`cwd`、`build_log`、
  `build_log_sha256`、Host UT 二进制及依赖哈希。图测试构建日志和产物须位于 WORK_DIR。
- runner 的 `build.json` 由 `build-runner` 自动生成，绑定 runner 源码和二进制。

测试入口检查上述哈希，以及实际加载库和 kernel 选择。缺少来源证据会报错，
不会退回 CPU actual。`nvfp4_record.py` 在执行前后记录命令、依赖、源码、资产和输出哈希。
报告保留每个 case 的结果；失败、阻塞和未执行会导致非零退出。

`--level L0,L1,L2` 与可重复的 `--case ID` 可以筛选用例。
`run_nvfp4_st.sh` 是可选的环境封装，要求 WORK_DIR 中已有 `运行环境.sh`，
并将临时文件、缓存及设备日志放到 WORK_DIR。

## Host UT 与验证记录

原有 infershape/arch35 tiling UT 包含新增合同和白盒测试头，由现有 CMake 收集。
覆盖 shape/dtype 推导、属性拒绝、单行大 K 分核、余数任务分配、尾块和 UB 批次配置。

2026-10-24 在 CANN 9.2.0、Ascend950PR_957b 上，当前优化版本已有以下本地验证：

- 完整回归 274/274 PASS，包括 271 项 ACLNN 路径和 3 项 Host 图推导。
- NVFP4 Host 测试 169/169 PASS。
- 额外缓冲区复用压力测试 24/24 PASS，覆盖 FP16/BF16 × 三种舍入模式 × 四种形状。
- 压力测试普通有限 E2M1 最大差异为 1 相邻 ULP，scale、符号和特殊值错误均为 0。

这些记录仅表示对应本地环境中的验证；其他芯片和外部 CI 需另行执行。
