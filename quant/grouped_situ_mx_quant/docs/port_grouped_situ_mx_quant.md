# GroupedSituMxQuant 独立移植记录（cann-recipes-infer → ops-nn）

> 移植日期：2026-11-09。移植方式：**独立算子**（非合并；与 `quant/situ_mx_quant/` 的合并版并存）。
> 上游：cann-recipes-infer `ops/ascendc/src/grouped_situ_mx_quant/`。
> 关联文档：合并版审查 `quant/situ_mx_quant/docs/merge_review_findings.md`（F1/F2/F3 编号沿用）。

---

## 1. 移植决策（独立算子 vs 合并版的差异）

| 维度 | 决策 | 说明 |
|---|---|---|
| 接口命名 | **保留 recipes 原名**：`beta/linear_beta/high_precision`，输入 `group_index` **必选**，y 固定 e4m3fn | 独立算子无历史包袱，recipes 调用方迁移零改动；合并版（SituMxQuant）的 linear_beta→linear_beta 映射不适用于本算子 |
| group_index 必选（REQUIRED） | **自然规避 F3**：opc 生成的 simplifiedKey 自动包含 int64 段（`.../27,2/9,2/36,2/37,2`），eager 模式无需手工补 key（合并版需补，见 F3） | 本包 binary_info_config 已验证含 4 段 key |
| tiling key | **单变体 key=0**（无 TPL），high_precision 为 kernel 内运行时分支 | 与 recipes 完全一致（合并版为复用 TPL 框架走了 12 实例） |
| kernel 入口 | `extern "C" __global__ void grouped_situ_mx_quant(...)`（recipes 原版）+ ops-nn 式 `REGISTER_TILING_DEFAULT`/`GET_TILING_DATA_WITH_STRUCT` | 非 extern "C" 会导致 kernel UT 双重定义链接失败（UT target 同时编用例与 tbe 源拷贝，模板函数无此问题，见 §4 坑 2） |
| **校验口径（用户裁定）** | **全面对齐 recipes 原版**：无空 tensor 拒绝（[0,128] 放行→blockDim/validRows=0 退化、空 group_index 放行→validRows=0 空转）、无 tiling 层 x/y/y_scale dtype 校验、无 EPR≤3072 上限拒绝、aclnn 壳/torch 扩展同步放开（保留非空指针/dtype 白名单/输出 shape 比对等"提前报错等效"防呆） | 移植不得夹带合并版口径（空 tensor 拒绝、F2 防呆均源自合并版，已按用户裁定全部移除） |
| **CheckFormat 保留（用户裁定）** | aclnn 壳保留线性格式白名单（ND/NCL/NCHW/NCDHW），**维度无关**：任意维数 + NZ 等非线性格式标签一律拒绝 | 与 recipes 的行为差异（有意保留）：非线性格式下 recipes eager 为静默错数据、移植版报 ACLNN_ERR_PARAM_INVALID——用户裁定保留该防御纵深。已知局限：校验只看 format 标签，"标签 ND 实际分形存储"拦不住（GE 图模式下由 def FORMAT_ND 注册在编译期按标签匹配，两版一致） |
| **EPR≤3072 防呆（owner 决策）** | tiling `CalculateTiling` 校验 `epr > MAX_TILE_COLS` 拒收（ez 报错） | 确认为上游粒度缺陷（kernel CopyIn 整行搬运 vs tiling UB 检查用封顶 chunk，recipes 永远拦不住；真机实测 EPR=4096 越界 y 98% 错），fix-forward：这是移植版对 recipes tiling 的**唯一有意偏差** |
| F1 / D2 遗留 | 保持 recipes 原行为：EPR<128 时 y_scale 静默丢失；EPR%32≠0 尾组垃圾——base.h 头注释 KNOWN LIMITATIONS 标记，由上游 MoE 场景保证不触达 | 与 EPR>3072（已防）不同，这两项不越界，维持保真 |

## 2. 文件清单与来源

| 文件 | 来源 |
|---|---|
| `op_kernel/arch35/grouped_situ_mx_quant_base.h` | recipes 原封；两处外科适配：① `Reg::ReduceDataBlock<Reg::ReduceType::MAX>` 全限定（本环境 CANN 9.0.0-beta.2 无 `AscendC::ReduceType` 顶层别名，9.2.0 两种写法均合法，语义等价）② 头注释（KNOWN LIMITATIONS + 移植说明） |
| `op_kernel/arch35/grouped_situ_mx_quant_quant.h` | recipes 原封（含 Reg:: 全限定修复） |
| `op_kernel/arch35/grouped_situ_mx_quant_tiling_data.h` | recipes `BEGIN_TILING_DATA_DEF` 九字段转 ops-nn 裸 POD struct（字段名/类型逐一致，kernel 体 `tiling_->xxx` 引用不变） |
| `op_kernel/grouped_situ_mx_quant_apt.cpp` | recipes 入口改 ops-nn 规范：`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT` + `KERNEL_TASK_TYPE_DEFAULT`，extern "C" 保留 |
| `op_host/grouped_situ_mx_quant_def.cpp` | recipes def 适配：opFile.value 改 `grouped_situ_mx_quant_apt`、AutoContiguous、Regbase 配置 |
| `op_host/grouped_situ_mx_quant_infershape.cpp` | recipes proto.cpp 同口径（rank≥1 无上限、lastDim 正偶、-1 动态、-2 拒、y=e4m3fn/y_scale=e8m0 写死），ops-nn EZ 错误码风格 |
| `op_host/arch35/grouped_situ_mx_quant_tiling_arch35.{h,cpp}` | recipes tiling 逻辑整行单 chunk/行级发牌/UB 密度账(16B/elem, 7/8)/TilingParse 平台缓存 + ops-nn 类式九步结构 + **EPR≤3072 防呆** + null PlatformInfo workspace 兜底（合并版 P3 教训） |
| `op_host/op_api/aclnn_grouped_situ_mx_quant.{h,cpp}` | 新写防呆壳（aclnn_inner 双层架构）：非空/dtype/format/shape 全套校验 + EZ0010/0015/0018/0026 错误码 + **ACLNN_API 导出宏（坑 3）** |
| `op_host/config/ascend950/grouped_situ_mx_quant_binary.json` | 新写 2 条目（fp16/bf16 × e4m3fn），group_index REQUIRED |
| `op_graph/grouped_situ_mx_quant_proto.h` | **用户点名适配**：REG_OP IR 注册（INPUT x/group_index、OUTPUT y/y_scale、ATTR beta/linear_beta/high_precision）+ doxygen |
| `tests/ut/...` | infershape 9 例 + tiling 9 例 + kernel UT 3 例（faker 直构，避坑 1） |
| `examples/arch35/test_aclnn_grouped_situ_mx_quant.cpp` | 上板测试（CPU 参考按 recipes 语义逐位比对 + 哨兵验 padding + scan 诊断模式） |

## 3. 验证记录（2026-11-09，本环境 CANN 9.0.0-beta.2 / Ascend950PR 真机）

| 验证项 | 命令 | 结果 |
|---|---|---|
| host UT（infershape 9 + tiling 9） | `bash build.sh -u --ophost --ops=grouped_situ_mx_quant --soc=ascend950` | ✅ **18/18 PASS** |
| kernel UT（CPU 仿真 3 例：bf16 基础/padding+zero-token+hp/EPR=3072 边界） | `bash build.sh -u --opkernel --ops=grouped_situ_mx_quant --soc=ascend950` | ✅ **3/3 PASS**（无 unknown instr 环境问题） |
| host 全链路（def/infershape/tiling/aclnn 壳/Inner 生成/opgraph） | 独立构建目录（ENABLE_GEN_ACLNN=ON） | ✅ exit 0，Inner 签名与手写壳逐参吻合 |
| kernel binary | `bash build.sh --opkernel --soc=ascend950 --ops=grouped_situ_mx_quant` | ✅ 2 dtype × kernelList=1（单变体） |
| 出包 + eager 上板 | `--pkg` 出包安装 → `--run_example grouped_situ_mx_quant eager cust` | ✅ **6/6 功能**（y/y_scale 逐字节 match，padding 0 触碰）**+ 8/8 负向探针** |
| **图模式（C++ GE API）端到端** | `--run_example grouped_situ_mx_quant graph`（`examples/arch35/test_geir_grouped_situ_mx_quant.cpp`） | ✅ **2/2 PASS**（GR1 全有效行 hp=false / GR2 zero-token+padding hp=true；validRows 内 y/y_scale 与 CPU 参考全 match） |

图模式验证覆盖完整链路：`op_graph` proto 建图 → 图编译期 infershape → tiling 排产 →
binary_info_config（4 段 simplifiedKey 含 int64）匹配 → kernel 执行。至此 eager + graph 两种
调用形态均已在真机闭环。

### 3.1 torch 侧接入验证（2026-11-09）

| 项 | 结果 |
|---|---|
| `torch_extension/` 四件套（csrc + schema/meta + torchair converter + init） | ✅ whl 构建（`--torch_extension --ops=grouped_situ_mx_quant`）、安装、导入成功 |
| **torch.ops eager 真机** | ✅ **6/6 功能**（T1 多专家 hp=false / T2 hp=true / T3 zero-token+padding / T4 validRows 钳制 / T5 3 专家不均 / T6 EPR=3072 fp16，validRows 内 y/y_scale 与 CPU 参考逐位一致）**+ 6/6 负例**（beta≤0、linear_beta≤0、空 group_index、末维奇数、EPR=4096、x dtype float32 均正确拒收） |
| torchair 图模式 converter | ✅ 代码就绪（`graph_convert_grouped_situ_mx_quant.py`，与 torch.ops schema/GE IR 对齐）；⚠️ 本环境无 torchair，无法真机验证图模式转换（遗留） |
| 验证脚本 | `tests/torch/test_grouped_situ_mx_quant.py`（自适应 cann_ops_nn / cann_ops_nn_custom 包名） |

**环境级修复（固化到仓内 `torch_extension/cann_ops_nn/op_builder/builder.py`）**：
torch_npu 2.12 内置 acl 头（新，`acl_rt.h` 引用 `aclmdlRITask`）与本环境 CANN 9.0.0-beta.2 的
`acl_base_rt.h`（旧，无该类型）混用 → JIT 编译 csrc 必挂。修复 = builder 的 `include_paths()`
把 torch_npu 的 `include/third_party/acl/inc` 前置（该头集自洽；对版本匹配环境同样无害）。
固化后不带任何临时 patch 复跑 6/6+6/6 全绿。该问题影响本环境**所有**算子的 torch 扩展 JIT，
属公共组件级修复。

上板用例：G1 多专家 hp=false / G2 hp=true / G3 zero-token 专家 + padding 行(5/8) / G4 validRows 钳制 / G5 3 专家不均 / G6 EPR=3072 chunk 边界；
探针：beta≤0、linear_beta≤0、y dtype e5m2、空 group_index、末维奇数、EPR=4096>3072（双处防呆生效）。

## 4. 移植踩坑记录（新环境复刻必读）

1. **host UT 收编（P5 同源）**：`tests/ut/op_host/CMakeLists.txt` 必须显式两条
   `add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME}/OP_INFERSHAPE_MODULE_NAME ...)`，
   arch35 子目录在 `ASCEND_COMPUTE_UNIT MATCHES "ascend950"` 下收集；attrs 按 def 注册顺序（beta, linear_beta, high_precision）。
2. **kernel UT 双重定义**：UT target 同时编译用例源与 tbe 拷贝的 kernel 源。非模板 kernel 函数若在用例中 `#include apt.cpp` 会重复定义；
   正确做法：apt.cpp 用 `extern "C"`（recipes 原版），UT 中 extern "C" 声明并链接 tbe 拷贝（dtype 宏由 `-include <op>_tiling_def.h` 注入，固定 bf16）。
3. **ACLNN_API 导出**：ophost opapi 编译带 `-fvisibility=hidden`，手写壳头文件的函数声明必须加
   `ACLNN_API`（`common/inc/op_api/aclnn_util.h` 定义 `__attribute__((visibility("default")))`），
   否则符号 HIDDEN，`libcust_opapi.so` 不导出，example 链接报 undefined reference。
4. **faker 头文件名**：`kernel_run_context_facker.h`（facker 拼写如此，勿写 faker）。
5. **EPR 边界**：EPR>3072 由 tiling+aclnn 双处防呆拒收（F2）；EPR<128 的 y_scale 静默丢失（F1）与 EPR%32≠0 尾组（D2）
   保持 recipes 行为（KNOWN LIMITATIONS 标记在 base.h），安全区间 **128 ≤ EPR ≤ 3072 且 EPR%32==0**。

## 4.6 TTK golden 测试（aclnn 模式）

**资产**（`tests/assets/`）：`golden.py`（TTK `__spec__` 插件，逐位复刻 kernel 语义，
五个关键口径的推导与出处见文件内注释）+ `grouped_situ_mx_quant_aclnn.csv`（12 用例：
bf16/fp16 × EPR 128/256/512/1024/3072 × 多核/rank1-3 × hp 两态 × 非默认标量）。

**运行命令**（在 ops-test-kit 仓目录下执行；环境 = CANN + 已安装的算子 opp 包）：

```bash
# 1. 环境准备（两个 source 缺一不可：CANN runtime + 算子 custom opp 包）
source <CANN_HOME>/bin/set_env.sh                       # 如 /workspace/crl/Ascend_1009/cann-9.3.0
source <OPP_PKG>/vendors/custom_nn/bin/set_env.bash     # 算子包安装目录（build.sh --pkg 产物安装后）
source /workspace/crl/Ascend_1009/cann-9.3.0/bin/setenv.bash
source /tmp/bench/opsnn930_pkg/vendors/custom_nn/bin/set_env.bash


# 2. 跑 TTK（在 ops-test-kit 仓根目录）
cd <ops-test-kit>
python3 -m ttk aclnn \
    -i <ops-nn>/quant/grouped_situ_mx_quant/tests/assets/grouped_situ_mx_quant_aclnn.csv \
    --plugin <ops-nn>/quant/grouped_situ_mx_quant/tests/assets/golden.py \
    --compare mixed --pc=1 --seed=42 \
    -o grouped_situ_mx_quant_aclnn_result.csv
```

**参数说明**：

| 参数 | 含义 |
|---|---|
| `-i` | 用例 csv（8 列格式：testcase_name/api_name/shape/dtype/attributes/ranges/输出位/备注） |
| `--plugin` | golden 插件（`__spec__` 按 api_name 路由到 AclnnGroupedSituMxQuantSpec） |
| `--compare mixed` | 比对模式：y(e4m3fn) 走 fp8 mix_tolerance，y_scale(e8m0) 走 binary_equal |
| `--pc=1` | 性能采集（profiling），输出耗时统计 |
| `--seed=42` | 随机种子（(seed, 用例名) 派生确定性输入，重跑同用例输入逐位一致，便于复现失败） |
| `-o` | 结果 csv 输出路径 |

**结果判读**：末尾汇总表 `Total/PASS/FAIL/PassRate`；单用例状态 `precision_status=PASS`，
比对明细在 result.csv（含 matched_ratio、max_abs_error、各输出 dtype 的比对标准）。

**常用变体**：

```bash
# 换种子扩数据覆盖（用例结构不变，输入全新随机一批）
... --seed=123 ...

# 调试单个用例：先从 csv 抽出行首列名，用 head 拼个单例 csv 再跑
head -1 full.csv > one.csv && grep "^aclnn_bf16_e128_2expert_hp1," full.csv >> one.csv
python3 -m ttk aclnn -i one.csv --plugin golden.py --compare mixed --pc=1 --seed=42

# 查看 TTK 环境识别（NPU/opp 包是否被正确发现）
python3 -m ttk info
```

**验证记录**（2026-11-10，CANN 9.3.0 + Ascend950PR 真机）：**12/12 PASS**，
Comparison 100%（y: mix_tolerance rtol 0.25 / atol 0.0625 / matched_ratio 1.0；
y_scale: binary_equal）。golden 与真机 22 case bench 输出逐位比对基本全对
（c20 ±0 符号差数值等价、c07 单点 1ulp/131072，详见 `docs/open_items.md` O4）。

**注意**：TTK 用例中 group_index 由 golden 的 `customize_inputs` 修为满额分布
（padding 场景由 bench 0xA5 哨兵对拍覆盖）；csv 的 y_scale shape 末两维 =
`(EPR/64, 2)`（groupCount/2 对，EPR=1024 时为 (16,2)，勿写成 (32,2)）。

## 5. 遗留事项

统一记录于 `docs/open_items.md`（唯一权威清单，含现状/证据/建议动作/闭环状态速览），
要点：F1/D2 边界（保真裁定维持 recipes 原行为）、torchair converter 待环境验证、
9.2.0 复核备忘、接口文档补写、合并版 simplifiedKey 固化（O5，待裁定）。

---

*生成于 2026-11-09。验证产物：build/libcust_opapi.so（含 ACLNN_API 导出）、
/tmp/opencode/gsmq_opp（已安装 custom opp 包）。*
