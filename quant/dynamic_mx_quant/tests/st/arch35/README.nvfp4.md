# DynamicMxQuantV3 NVFP4 测试

本测试覆盖 `scale_alg=3`、尾轴 block16、FP16/BF16 输入、E2M1 输出和
E4M3FN scale。数值与参数约束见 [V3 接口文档](../../../docs/aclnnDynamicMxQuantV3.md)。

## 测试文件

- `../../assets/nvfp4_golden.py` 独立枚举 FP8/FP4 可表示值，在源 dtype 内完成 abs/max，
  再计算 FP32 scale、倒数及元素乘积。
- `../../assets/golden.py` 接入 TTK；FP32 carrier 根据原始输入类型恢复 FP16/BF16，
  不把 FP16 无条件舍入为 BF16。仅在可信 TTK Promote 路径接受已经扩宽的 FP32 数据。
- `../../assets/test_nvfp4_golden.py` 检查舍入中点、FP16 carrier 回归、±0、NaN、
  ±Inf、极大/极小值、scale 下溢与非法参数，并检查旧算法的 maxLowBound/dstTypeMax 传递。
- `ttk_kernel_dynamic_mx_quant_st.csv` 保留原有算法用例，增加 NVFP4 dtype/round-mode、
  尾块、任务边界及 15 条 BF16 网络尺寸用例；重复网络尺寸保留。
- `run_nvfp4_st.py` 和 `nvfp4_acl_runner.cpp` 经真实 ACLNN V3 执行系统测试，
  比较 packed y、scale 的全部字节，并检查输入不变及输入/输出 GM 保护区。
- `../../ut/op_host/` 在现有 CMake 入口中接入 shape/dtype 推导、非法属性及 tiling 边界测试。

所有输入、期望输出、runner 二进制、日志和报告在运行时生成到仓库外；不需要冻结数据压缩包。

## CPU golden 测试

需要 Python 3.10+、numpy、ml-dtypes 和 pytest。TTK 输出类型转换另需 en-dtypes。
把 golden 测试及其两个源码依赖复制到仓外执行，避免 pytest 在收集测试时加载
仓库顶层的 `quant` 模块：

```bash
repo_root=/path/to/ops-nn
output_root=/path/to/external/nvfp4-tests
mkdir -p "$output_root/golden"
for name in golden.py nvfp4_golden.py test_nvfp4_golden.py; do
  cp "$repo_root/quant/dynamic_mx_quant/tests/assets/$name" "$output_root/golden/"
done
cd "$output_root"
export PYTHONDONTWRITEBYTECODE=1
python3 -m pytest -q -p no:cacheprovider --import-mode=importlib \
  --rootdir="$output_root" \
  "$output_root/golden/test_nvfp4_golden.py"
```

CPU 测试不会执行设备算子。

## ACLNN 系统测试

先加载 CANN 9.2.0 与本次构建的 custom vendor 环境：

```bash
source /path/to/Ascend/cann/set_env.sh
source /path/to/install/vendors/nvfp4_nn/bin/set_env.bash
export PYTHONDONTWRITEBYTECODE=1
python3 "$repo_root/quant/dynamic_mx_quant/tests/st/arch35/run_nvfp4_st.py" \
  --opapi "$ASCEND_CUSTOM_OPP_PATH/op_api/lib/libcust_opapi.so" \
  --device 7 --output "$output_root/st"
```

设备号按实际环境调整。`--output` 必须是仓库外的新目录。默认使用已加载 CANN 的
include/lib64 和 g++ 编译 ACLNN adapter；`--runner` 可指定已有 adapter。
默认 152 条用例覆盖 FP16/BF16 × rint/round/floor、小 shape、大 shape、有效尾块、
scale 奇数 pad、空输入、非连续输入、特殊值以及空 roundMode 指针。
非连续输入同时提供逻辑 shape、stride 和完整 backing storage shape。

添加 `--network` 会额外执行 15 条 BF16 网络尺寸。大尺寸用例会在输出目录保存输入与
实际/期望输出，需要相应磁盘空间。失败时返回非零状态；`summary.json` 记录逐例失败信息。
比较口径为 y/scale 逐字节相等，包含符号、特殊值和 pad，不使用误差容差代替。

## TTK 与 Host UT

在 ops-test-kit 目录运行。以下示例使用 8 个可见设备中的物理卡 7，按实际设备配置调整：

```bash
python3 -m ttk kernel \
  -i "$repo_root/quant/dynamic_mx_quant/tests/st/arch35/ttk_kernel_dynamic_mx_quant_st.csv" \
  --plugin "$repo_root/quant/dynamic_mx_quant/tests/assets/golden.py" \
  --dev 8 --device-whitelist 7 --pc 1 -b release \
  --compare binary --run 3 --warmup true --task-prof false \
  -o "$output_root/ttk.csv"
```

Host UT 使用仓库原有入口。为保持提交目录整洁，在仓外 checkout 中执行：

```bash
git clone --shared "$repo_root" "$output_root/source"
cd "$output_root/source"
bash build.sh -u --ophost --soc=ascend950 --ops=dynamic_mx_quant --ut_mode=fast -j8
```

需要覆盖率时加 `--cov`。UT 数据头中的 tiling key 与 UB 预算对应当前三段 VecScope、
TPipe/TQue 实现；ST 不依赖这些 tiling 内部细节来生成数值期望。
