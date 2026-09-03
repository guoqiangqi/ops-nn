# MatMul WeightNZ 自定义算子包 — 构建、部署与测试指南

本文记录在 **9.0.1 CANN 环境 + 9.0.0-beta.1 分支源码** 上，从源码同步、自定义算子包编译、
环境变量设置到测试验证的完整流程（2026-09-03 实测通过：功能 8/8 PASS，性能有效几何加速比 1.0916）。

## 0. 涉及路径

| 项 | 路径 |
|---|---|
| 源码仓（9.0.0-beta.1 分支，已含优化） | `/mnt/workspace/gitCode/cann/xf/ops-nn` |
| CANN 环境（9.0.1） | `/mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1` |
| 自定义算子包安装位 | `$CANN_ROOT/opp/vendors/custom_nn_nn` |
| ST 测试目录 | `matmul/mat_mul_v3/tests/st_perf/` |

优化内容（已合入源码，4 文件 +64/-3）：SC2 shape 感知路由（M<128 强制 V3 / M≥128 原生 V2）、
满核均衡、ClampDepthForLargeK、列优先调度、L2 flag 修复、MidM SplitK 通道。

---

## 1. 环境变量设置（编译前）

```bash
source /mnt/workspace/gitCode/cann/9.0.1/cann/set_env.sh
# 验证:
echo $ASCEND_HOME_PATH   # => /mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1
which msprof atc         # => <CANN_ROOT>/bin/...
```

> 注意：9.0.0 环境为 `bin/setenv.bash`，9.0.1 环境为根下 `set_env.sh`，二者取一即可。

## 2. 自定义算子包编译

```bash
cd /mnt/workspace/gitCode/cann/xf/ops-nn

# 2.1 清理构建残留（必须！旧 kernel_meta lock 会导致 "Another process is using this dir"）
rm -rf build build_out scripts/kernel/binary_script/kernel_meta_*

# 2.2 编译 MatMul 自定义算子包（只编 mat_mul_v3，约 35~60 分钟，含 kernel ccec）
bash build.sh --pkg --soc=ascend910b --ops=mat_mul_v3 --vendor_name=custom_nn -j16

# 产物:
ls build_out/
#   cann-ops-nn-custom_nn-linux.aarch64.run     <-- 自定义算子包 (~33MB)
```

参数说明：`--pkg` 打 run 包；`--soc=ascend910b` 目标芯片；`--ops=mat_mul_v3` 只编该算子；
`--vendor_name=custom_nn` 决定安装目录名（安装后为 `custom_nn_nn`）。

> 长构建建议放后台并脱离进程组，避免被终端超时连带终止：
> `setsid nohup bash build.sh --pkg ... > build.log 2>&1 &`

## 3. 安装与环境变量设置（运行前）

### 3.1 安装

```bash
bash build_out/cann-ops-nn-custom_nn-linux.aarch64.run \
     --install-path=/mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1 --quiet
```

### 3.2 关键步骤：移到旧式安装位

安装器默认装到 `<CANN_ROOT>/vendors/`，但 beta 分支的 `LegacyCommonMgr` 按相对路径
（上溯 10 级 + `/opp`）查找内置 `libophost_comm_legacy.so`，**必须位于旧式 `opp/vendors/` 位**，
否则 V3 路径报 561103（ACLNN_ERR_INNER_NULLPTR）：

```bash
mv $CANN_ROOT/vendors/custom_nn_nn $CANN_ROOT/opp/vendors/custom_nn_nn
```

### 3.3 运行环境变量（每次测试前 source）

```bash
source /mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1/set_env.sh          # CANN 主环境
source $CANN_ROOT/opp/vendors/custom_nn_nn/bin/set_env.bash             # vendor 包环境
# (set_env.bash 会导出 ASCEND_CUSTOM_OPP_PATH 与 vendor op_api 的 LD_LIBRARY_PATH)
```

验证安装：
```bash
ls $CANN_ROOT/opp/vendors/custom_nn_nn/{op_api/lib/libcust_opapi.so,op_proto/lib/linux/aarch64/libcust_opsproto_rt2.0.so}
```

## 4. 测试脚本验证

### 4.1 一键执行（推荐）

```bash
cd /mnt/workspace/gitCode/cann/xf/ops-nn/matmul/mat_mul_v3/tests/st_perf

python3 run_st_test.py --cann-root /mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1
# 等效 bash 版:
# bash run_functional_test_v2.sh /mnt/workspace/gitCode/cann/9.0.1/cann-9.0.1
```

脚本自动完成（首次运行自动编译 harness，产物在 `build_py/`）：

| 步骤 | 内容 |
|---|---|
| [1/5] 前置检查 | 用例/vendor 包/CANN setenv 存在性 |
| [2/5] 构建+指纹 | 编译 golden/probe；5 个新分支日志串指纹校验（vendor 库有 / 内置库无）+ golden 链接绑定 |
| [3/5] 功能验收 | 8 case（M=32..256，[M,5120]×[5120,8704] bf16 WeightNZ）CPU golden 逐元素比对，**每 case 独立进程** |
| [4/5] 分支覆盖 | 路由双态（V3-forced/native）、Core balance、MidM SplitK、ColFirst 逐分支日志实证 |
| [5/5] 汇总 | 28 项校验统计，退出码 0/1/2 |

### 4.2 判定口径

- 功能：MERE < 2⁻⁷（bf16 单标杆）**且** 逐元素 `|diff| ≤ 1e-4 + 2⁻⁷·|golden|`（违规=0；
  绝对值豁免覆盖 K=5120 近零抵消点，经评审确认）
- 每 case 独立进程是硬性设计：规避 CANN `aclnnTransMatmulWeight` 单进程多次调用的环境缺陷

## 5. 验证结果报告（2026-09-03 实测，9.0.1 + opp/vendors/custom_nn_nn）

### 5.1 功能 + 分支（run_st_test.py）

```
 结论: ALL PASS  (校验项 28 通过 / 0 失败)
```

| 类别 | 明细 |
|---|---|
| 分支指纹 | SC2 路由/满核均衡/ClampDepth/ColFirst/MidM 日志串均在 vendor 库、内置库 0 命中 |
| 功能验收 | 8/8 PASS：m032=0.00140934 / m064=0.00140761 / m096=0.00141008 / m128=0.00141001 / m160=0.00140994 / m192=0.00141041 / m224=0.00141076 / m256=0.00141027（MERE，全部 < 0.0078 阈值，且与 9.1.0/9.0.0 轨道逐位一致） |
| 路由实证 | m32/m64/m96 → `route=V3-forced` + `Hit matmul_v3`（vendor V3，20 核）；m128/m192/m256 → `route=native`、0 次 V3 命中（内置 V2） |
| 满核均衡 | m32/m64 触发（17→20 核）；m96 守卫正确不触发 |
| 深层分支 | MidM SplitK（ND M=96）、ColFirst（ND M=2048）、原生判据 V3（ND M=2048）均实证 |

### 5.2 性能（msprof，10 组 × 16 背靠背 kernel 中位数，抖动口径）

| case | 9.0.1 原生 (us) | 自定义包 (us) | 提升 | 核数 |
|---|---:|---:|---:|---|
| M=32 | 83.05 | 75.12 | **-9.6%** | 17→20 |
| M=64 | 88.92 | 81.11 | **-8.8%** | 17→20 |
| M=96 | 96.24 | 89.68 | **-6.8%** | 17→20 |
| M=128~256 | 81.0~126.4 | 80.2~126.2 | ±0.9%（抖动带，V2 按设计不变） | 不变 |

有效 case 3/3 全提升，**有效几何加速比 1.0916**（与 9.0.0 轨道 1.0965 交叉一致）。

### 5.3 产物位置

- 测试明细：`st_perf/st_out_py_<时间戳>/`（逐 case JSON、分支日志、acceptance.json）
- 性能数据：`/tmp/opencode/mmv3_901/perf/`（base/cust 两侧 collection + effect 统计）
- 回退方式：删除 `$CANN_ROOT/opp/vendors/custom_nn_nn` 即恢复纯 9.0.1 原生

## 6. 常见问题

| 现象 | 原因与处置 |
|---|---|
| kernel 编译报 "Another process is using this dir" | 源码树残留旧 `kernel_meta_*.lock`；构建前清 `scripts/kernel/binary_script/kernel_meta_*` |
| V3 路径报 561103 (ACLNN_ERR_INNER_NULLPTR) | vendor 包装在了新式 `<CANN>/vendors/`；移到 `opp/vendors/`（见 3.2） |
| op_proto 加载报 `undefined symbol: EsReshape` | 9.0.0 轨道的包缺 ES 运行时；从 `build/es_packages_math/lib64/libes_math.so` 拷到 vendor `op_proto/es/lib/linux/aarch64/`（9.0.1-beta 分支不用 ES DSL，无此问题） |
| golden 测出的是内置算子 | `ldd build_py/golden` 检查 `libcust_opapi.so` 是否指向 vendor 目录；先 source 3.3 的环境变量 |
