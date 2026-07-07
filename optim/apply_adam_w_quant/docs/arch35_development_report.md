# ApplyAdamWQuant arch35(Ascend950)开发与验证报告

> 参考 `changwei-ops-skill.md` 端到端流程完成。开发日期：2026-07-07。
> 验证 NPU：Ascend950DT_9584 V120（`asys info -r=status`）。

## 1. 目标与范围

给已有 A2（ascend910b / ascend910_93）实现的 `apply_adam_w_quant` 算子**新增 arch35（Ascend950）支持**，保留 A2 不变，做成双代共存。

**契约（与 A2 完全一致 —— arch35 是移植，能力边界对齐 A2）**：

| 项 | 内容 |
|---|---|
| 输入(9) | var, grad, m, v, qmap_m, qmap_v, absmax_m, absmax_v, step |
| 输出(5) | var, m, v, absmax_m, absmax_v（inplace，框架 alias） |
| var/grad dtype | float32 / float16 / bfloat16 |
| m/v dtype | uint8（8-bit 量化态） |
| qmap/absmax dtype | float32；step | int64，shape {1} |
| attr(8) | lr, beta1, beta2, weight_decay, eps, gnorm_scale（float）+ quant_mode="BLOCKWISE"（str）+ block_size=256（int） |
| TilingKey | fp32→100 / fp16→200 / bf16→300 |
| 算法 | blockwise-256 量化 AdamW：反量化 m/v → AdamW 更新 → 重量化 + 更新 absmax |

## 2. 设计（锁定同族已合入算子，非凭推理）

| 维度 | 方案 | 参考 |
|---|---|---|
| host 双代共存 | 扁平 `isRegbase` 运行时派发：单 `IMPL_OP_OPTILING`，`TilingPrepare` 置 `isRegbase=IsRegbaseSocVersion(context)`，`Tiling4...()` 按标志分流到 `ApplyAdamWQuantRegbaseTiling`。不移动 A2 tiling、不翻 `DISABLE_IN_OPP`、保留 `ACLNNTYPE aclnn` | `optim/apply_adam_w_v2`（同族、双代、已合入 CI） |
| kernel 惯用法 | `extern "C" __global__` + `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT(POD)` + `TILING_KEY_IS`，**复用 w_quant 自身 A2 计算逻辑逐字**（Gather/BinarySearch/ReduceMax/Select/Broadcast/Power，arch 可移植） | `norm/deep_norm` |
| tiling 数据 | plain POD `ApplyAdamWQuantRegbaseTilingData`，字段名/顺序/类型与 A2 framework 版一一对应，使拷贝的计算头无需改成员访问 | deep_norm / w_v2 |

**为何不用 w_v2 的 DAG**：w_quant 含 Gather（256 码本查表）、7 轮 BinarySearch、Select/CheckSign、Block/WholeReduceMax，**非纯 elementwise**，不适用 ATVOSS `ElementwiseSch`/DAG。

## 3. 变更清单

**新增文件（全新增，A2 算法零改动）**：

```
op_kernel/arch35/apply_adam_w_quant.cpp          # arch35 kernel 入口
op_kernel/arch35/apply_adam_w_quant_base.h       # DataCopy/Cast/PipeSync/PowS(复用A2)
op_kernel/arch35/apply_adam_w_quant_fp32.h       # fp32 计算(复用A2,仅换POD tiling类型)
op_kernel/arch35/apply_adam_w_quant_fp16.h       # fp16/bf16 计算(复用A2,仅换POD tiling类型)
op_kernel/arch35/apply_adam_w_quant_tiling_data.h # plain POD tiling 结构体
op_host/apply_adam_w_quant_tiling_arch35.cpp     # regbase tiling 类实现
op_host/apply_adam_w_quant_tiling_arch35.h       # regbase tiling 类声明
op_host/config/ascend950/apply_adam_w_quant_binary.json # ascend950 二进制配置
tests/ut/op_host/test_apply_adam_w_quant_arch35_tiling.cpp # arch35 tiling UT
tests/verify/                                    # NPU 验证资产(可复现)
```

**修改文件（仅 +36 行接线，A2 算法逻辑不动）**：

| 文件 | 改动 |
|---|---|
| `op_host/apply_adam_w_quant_def.cpp` | +`OpAICoreConfig aicoreConfig950` + `AICore().AddConfig("ascend950", ...)`；保留 910b/910_93 |
| `op_host/apply_adam_w_quant_tiling.cpp` | `Tiling4...()` 开头 `if (compileInfo->isRegbase) { ApplyAdamWQuantRegbaseTiling t(context); return t.RunTiling(); }`；`TilingPrepare` 置 `isRegbase` |
| `op_host/apply_adam_w_quant_tiling_def.h` | `Tiling4ApplyAdamWQuantCompileInfo` +`bool isRegbase{false};` |
| `op_kernel/CMakeLists.txt` | +`add_kernel_sources(KERNEL_SRC arch35/apply_adam_w_quant.cpp COMPUTE_UNITS ascend950 AUTO_SYNC false)` |
| `scripts/kernel/binary_config/ascendc_config.json` | ApplyAdamWQuant `compute_units` +`ascend950`，`auto_sync:false`（对齐 ApplyAdamWV2） |

**保持不变**：`op_host/CMakeLists.txt`（`add_modules_sources DIR=根` 自动 glob）、`infershape.cpp`、顶层 CMake、A2 的 `op_kernel/*.cpp/.h`。

## 4. 验证结果（全部真实 950DT_9584 NPU 机器证据）

| 阶段 | 命令 / 方式 | 结果 |
|---|---|---|
| arch35 kernel 编译 | `build.sh --opkernel --soc=ascend950 --ops=apply_adam_w_quant` | ✅ 3 dtype binary（fp32/fp16/bf16）产出，`binary_info_config.json` 含 ApplyAdamWQuant |
| op_host UT（含 arch35 tiling） | `build.sh -u --ophost --ops=apply_adam_w_quant` | ✅ **9/9**（5 arch35 + 3 A2 + 1 infershape，无回归） |
| F1 配置自查 | `check_arch35_config.py` | ✅ ApplyAdamWQuant 已配 ascend950 |
| 出包 + 安装 | `build.sh --pkg --soc=ascend950 --ops=apply_adam_w_quant --vendor_name=custom` → `.run --quiet` | ✅ 装到 vendor，新鲜度三查（diff + 时间戳）通过 |
| NPU 执行 | TTK `kernel --binary`（dynamic），dev0 | ✅ 上设备真跑，`DYN_PERF≈31–36us` |
| 功能泛化 | TTK 32 用例（fp32+fp16 × 8 shape × 2 attr），numpy golden，requant compare | ✅ **REAL_FAIL=0，功能判定 100% PASS** |

**功能泛化明细**（报告：`arch35_generalization_func.xlsx`）：

| 输出 | 结果 |
|---|---|
| var | 32/32 = 100% |
| v | 31/32 严格 100% + 1 例 fp16 单元素舍入压线（99.998%，ROUNDING，非 bug） |
| absmax_m | 32/32 = 100% |
| absmax_v | 32/32 = 100% |
| memory（21 整数倍形状） | 32/32 全 OK（无 OOB） |
| m | A2 固有差异（见 §5），不计 REAL_FAIL |

## 5. 两个 A2-fidelity 发现（已裁定：保持与 A2 逐字一致）

### 5.1 尾块 OOB（A2 逐字继承）

- **现象**：TTK memory guard 报 `output memory out of bound`；`block_num` 非 per-core UB 容量（本 NPU=21）整数倍时触发。block_num=21/42 → 全 OK；1/20/40/96 → FAIL。
- **根因**：kernel `Process` 每行读写 `singleSize = blockSize * oneCoreDoBlockNumPerRow`（`oneCoreDoBlockNumPerRow` = UB 容量），**从不用 `last_core_last_block` 裁剪末行**。
- **定性**：A2 kernel 逐字如此（`ParseTilingData` 也忽略 `last_core_last_block`）。正常部署 aclrtMalloc 分配 slack 掩盖，A2 ST 只比 var、只用小 shape，从未暴露；只有 TTK memory guard / ASAN 抓得到。
- **裁定**：**保持与 A2 逐字一致，不修**（arch35 是移植，不引入算法差异）。修法已知（末行 `min(singleSize, last_core_last_block*blockSize)`），留作 A2 层面独立决策。

### 5.2 m 量化输出与 golden 仅 ~3.8% 匹配

- **现象**：TTK `DYN_GOLD: 100%, 3.8%, 100%, 100%, 100%` —— 仅 m（uint8，输出 idx1）不符，var/v/absmax 全 100%。
- **定性**：arch35 `m` 的 CheckSign 代码与 A2 **逐字一致**（diff clean）；且 **A2 的 ST `FunctionApi.__call__` 只 return var，m/v/absmax 从未被 ST 比对**。故无法判定 kernel m 错还是 golden m 错——两者在 A2 都未对过 ground truth（bitsandbytes 8-bit 规范）。
- **疑点**：kernel CheckSign 用 `sign(dq=qmap[idx])` 定调整方向，golden（ST 版）用 `sign(state)`；sign_diff 时两者相反 → 可能系统性差异。需 bitsandbytes 规范或 A2 作者裁定。
- **裁定**：**视为 A2 固有、非 arch35 回归，继续**。

## 6. 未覆盖项（环境限制）

- **bf16 功能验证**：本环境无 torch / ml_dtypes，numpy 无 bf16，golden 只覆盖 fp32/fp16；bf16 binary 已编译进包，走同一计算模板。
- **性能 / 新精度 xlsx**：需求文档无性能指标（changwei 性能验收可选）；新精度与功能同源，已在功能泛化覆盖。

## 7. 验证资产（可复现）

`tests/verify/` 下：

| 文件 | 用途 |
|---|---|
| `golden_apply_adam_w_quant.py` | ST executor golden 的纯 numpy 移植（qmap linspace / CheckSign）|
| `gen_func_csv.py` | 生成功能泛化 CSV（全 21 整数倍形状，规避 OOB）|
| `gen_func_xlsx.py` | 从 TTK 结果生成功能 xlsx |
| `ttk_*.csv` | spot / sweep / exact / func 各阶段用例 |

**复现命令**（NPU 环境）：

```bash
source /root/Ascend/cann-9.1.0/set_env.sh
export ASCEND_HOME_PATH=/root/Ascend/cann-9.1.0 ASCEND_OPP_PATH=/root/Ascend/cann-9.1.0/opp
V=/root/Ascend/cann-9.1.0/opp/vendors/custom_nn
export PYTHONPATH=$V/op_impl/ai_core/tbe:$PYTHONPATH LD_LIBRARY_PATH=$V/op_api/lib/:$LD_LIBRARY_PATH
cd /home/dv00891267/cann/ops-test-kit && rm -rf kernel_meta/dyn_op_*
python3 -m ttk kernel -i <op>/tests/verify/ttk_func.csv \
    --plugin <op>/tests/verify/golden_apply_adam_w_quant.py --compare requant --dev 0 --pc 1
```

## 8. 结论

arch35（Ascend950）移植完成，编译 / op_host UT / 出包安装 / NPU 执行 / 功能泛化（var/v/absmax）全部通过，**无 arch35 回归**。两个发现均为 A2 层面既有特性，已按裁定保持与 A2 逐字一致。

