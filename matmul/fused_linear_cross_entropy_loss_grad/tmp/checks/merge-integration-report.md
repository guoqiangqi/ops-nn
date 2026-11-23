# MR 集成报告：flceg-a5-mr（flceg-a5-redev + upstream/master@b4ea74bd9）

- **merge commit**：`85ff66f0a`（分支 flceg-a5-mr，merge 未再改动工作树）
- **集成语义**：以我方 A5/ascend950 物理隔离实现（arch35 目录族 + 运行期 soc 分发桩 + 8 TilingKey）替换 upstream/master 的共享文件原地扩展 950 路径；A2/3 路径整体取 upstream 演进态。
- **结论**：9 冲突全解、构建适配完成；950 包构建（CANN 9.3.0）8/8 kernel hash 对齐；A2/3 隔离回归 PASS（二进制/参数/源码三重一致）；UT 双环境全过；容器 ST Real 56/56 PASS。

---

## 1. 冲突决策表（9 文件，实际执行与决策框架一致）

| # | 文件 | 冲突类型 | 决策 | 实际处置 |
|---|------|---------|------|---------|
| 1 | cmake/modules/Findmmpa.cmake | AA 双新增 | 取 upstream | `git checkout --theirs`。我方新增的 MMPA_INC_DIR 头检索逻辑在合并树无任何引用方（upstream 清理后仅本文件自用），取 upstream 精简版与全局构建体系一致 |
| 2 | README.md | UU | hunk 级合并 | 产品支持表取 upstream 命名（950 √ 语义两边一致）；中段参数说明/约束（upstream 演进 + 我方 BOOL/UINT8 语义，与 def.cpp 注册一致）自动合并保留；调用说明表取 upstream（aclnn API + PyTorch API 行 + docs 链接）+ 我方两模式示例注释与 A5 章节整段保留。README_en.md 保留（双方都有） |
| 3 | docs/aclnnFusedLinearCrossEntropyLossGrad.md | UU | hunk 级合并 | 产品支持表取 upstream npu-marker 新格式（950 支持）；链接迁移（两段式接口/aclnn返回码/编译与运行样例英文文件名）、公式修正（`softmax·weight` 转置去除）、参数表 BOOL/UINT8 与 V≥128 模式化语义全部保留 upstream 演进；**调用示例章节整章取我方**（与我方保留的 examples 双模式+golden 实现配套） |
| 4 | examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp | UU | 取我方 | `git checkout --ours`。我方双模式+CPU FP64 golden 版本已 NPU 实测（RUN_EXIT=0）；upstream a7c8caa8d/e90815f42 的 example 修复针对旧结构，我方重写已覆盖 |
| 5 | op_host/CMakeLists.txt | UD（upstream 删） | git rm + 逻辑移植 | `git rm` 跟随 upstream 单 CMakeLists 新体系；`add_modules_sources(COMPUTE_UNIT/TILING_DIR 配对 + DEPENDENCIES 末置)` 逻辑并入根 CMakeLists（见 §2） |
| 6 | op_host/config/ascend950/fused_linear_cross_entropy_loss_grad_binary.json | AA | 取我方 | `git checkout --ours`。8 签名同集 + format_match_mode(FormatAgnostic, 80 处) + opFile 语义与 arch35 kernel 编译产物一一对应（本地构建 8/8 bin_filename hash 全对齐，见 §3.1） |
| 7 | op_host/fused_linear_cross_entropy_loss_grad_def.cpp | UU | 950 注册块取我方 | dtype 签名集两边本就同集（8 组合）；upstream 仅格式化重排（自动合并保留）；**950 AddConfig 块取我方**（`NeedCheckSupportFlag(false)` + `ExtendCfgInfo("opFile.value", ...)` + `ExtendCfgInfo("softsync.flag", "true")`，POC P-2 实测定稿），弃 upstream 的裸 `AddConfig("ascend950")` |
| 8 | op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.cpp | UU | hunk 级合并 | 保留 upstream：`<vector>`/`base/err_msg.h` include、EZ1001 错误码上报（`OP_LOGE_WITHOUT_REPORT` + `REPORT_PREDEFINED_ERR_MSG`）、平台门控 platformInfo/socVersion 重构（**含 ASCEND950**，与我方 P-2 增量同向）、CheckAttrValid const 化、clang-format 全量；保留我方：`level0/fill.h` include（弃 `zero_op.h`）与 **BT=0/V=0 Fill 清零实现**（与 upstream b6bf19315 ZerosLike 修复语义等价，我方版本经 A5/A2 三源 1747/1747 NPU 实测，加注释说明取舍）；弃 `op_api/op_api_def.h` include（upstream cleancode 已全仓移除，我方 Fill 代码不依赖） |
| 9 | tests/ut/op_kernel/CMakeLists.txt | UD（upstream 删） | git rm + 逻辑移植 | `git rm`；AddOpTestCase(ascend910B1) 与 arch35 per-bin 4 TU 对象库注册移植至根 CMakeLists（见 §2.3） |

另：op_kernel/CMakeLists.txt（我方新增文件，upstream 无——merge 无冲突保留）按任务指示**并入根 CMakeLists 后删除**（`git rm`），避免 kernel 源双注册 FATAL_ERROR。

**合并面 vs upstream/master 的最终 git diff**：算子目录 911 A（我方 arch35 全套 + 测试 + 文档 + issues + tmp 证据）+ 8 M（上表 #1 不在本算子目录；#2/#3/#4/#5/#6/#7/#8 + 根 CMakeLists.txt）——**A2/3 共享源（root kernel、910b/910_93 binary.json、tiling.h 等）零改动**，与隔离回归结论互证。

---

## 2. 构建适配（核心工作）

### 2.1 机制调研结论（cmake/func.cmake / ut.cmake 实读）

- `add_all_modules_sources`：`COMPUTE_UNIT`（multi，soc 或 npuArch 混配，逐项经 `get_npu_arch_by_soc_version` 折算 arch）与 `TILING_DIR`（multi）**按位置一一配对**；`add_tiling_sources` 恒收集 `op_host/*_tiling*.cpp` 根目录源 + 当前构建芯片配对目录的 `op_host/<dir>/*_tiling*.cpp`。UT 侧 `add_all_ut_sources` 同规则折算（`find_values_by_key`，空串条目跳过，重复 (arch,dir) 自动去重）。
- kernel 源不经 TILING_DIR：`add_kernel_sources(KERNEL_SRC ...)` 登记 `kernel_src_list`（cache），`insert_kernel_src.py` 将 `kernelSrc.value=<src>` 写入 `aic-<soc>-ops-info.ini`；**同名 KERNEL_SRC 同 soc 双注册 FATAL_ERROR**，不同 src 双登记按登记顺序后者覆盖前者（故必须清掉 upstream 根 CMakeLists 的 950 默认注册，不能与 arch35 注册并存）。
- `AddOpTestCase` 新签名支持省略算子名（ARGV0 以 ascend 开头时从 OP_DIR 推导）；支持 `UT_SRC_DIR` 指定用例目录与 per-dtype 编译选项（rotate_quant 先例）；其标准 glob 对 950 会把根目录 A2/3 测试与 arch35 模板 kernel 混链（与本算子 plain-struct tiling 的 gen_tiling_head_file 链不兼容），故 950 kernel UT 不走标准路径。
- include 顺序：`dependencies.cmake`（tikicpulib）→ `cmake/ut.cmake`（gtest ALIAS）→ `add_category_subdirectory()`（算子根/op_kernel 等子目录 CMakeLists）→ `add_subdirectory(tests/ut)`（per-soc UT exe 从 `fastOpTestSocVersions` + `OPKERNEL_OBJECT_LIBS` 装配）——根 CMakeLists 里的对象库注册时机正确。
- 先例：`matmul/rotate_quant`（新体系 + TILING_DIR + arch 子目录 kernel/UT 全套）、`rnn/single_layer_lstm`（新体系 + 旧 tests 链并存）、`conv3d_backprop_input` 等。
- SIMPLIFIED_KEY：upstream 注册为 1；**我方 binary.json 无 simplified_key 字段（缺省语义 "0"）**，P-1/P-3 POC 定稿（None 会被 gen_binary_info_config.py 剔除致运行期 561112），故不声明该参数（缺省 "0"），构建产物 `binList.simplifiedKeyMode=0` 验证一致。

### 2.2 根 CMakeLists.txt（改写结果）

```cmake
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend950")
set(SUPPORT_TILING_DIR "root" "root" "arch35")
add_all_modules_sources(ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES mat_mul_v3)
add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93)          # A2/3 根 kernel（缺省 src）
add_kernel_sources(KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp
    COMPUTE_UNITS ascend950)                                       # 950 arch35 隔离源（SIMPLIFIED_KEY 缺省 0）
```

- dav_2201（910b/910_93）→ "root" 占位目录（不存在，glob 为空；A2/3 tiling 在 op_host 根目录被恒收集，与旧 op_host/CMakeLists 行为严格一致）；dav_3510 → arch35（950 构建编入 op_host/arch35/ tiling，运行期分发桩走 A5 实现，A2/3 回退零改动）。
- DEPENDENCIES 末置（dependency_parser.py KEYS 白名单含 COMPUTE_UNIT/TILING_DIR，解析安全）。
- 删除 upstream 的 `add_kernel_sources(COMPUTE_UNITS ascend950 SIMPLIFIED_KEY 1)`（登记根 kernel 为 950 源——其共享文件 950 路径被本 MR 替换，且会与 arch35 注册并存致 kernelSrc 覆盖歧义）。

### 2.3 UT 接入

- **op_host UT**：`add_all_ut_sources` 经 target_dir=arch35（ascend950→ascend950pr_9599→arch35）自动收集 `tests/ut/op_host/arch35/test_*_tiling.cpp`（TILING_DIR 同名目录 glob 结果由 CMake 源级去重，无双编）；910b/910_93 构建仅收根目录 A2/3 用例（实测 910b ophost UT 中 Arch35 计数为 0）。
- **kernel UT（A2/3）**：`AddOpTestCase("ascend910B1" "")`（新签名，opName 自 OP_DIR 推导）——从 upstream 注册的 "ascend910B1;ascend950pr_9599" 收窄为仅 910B1：950 走标准 glob 会把根目录 A2/3 测试与 arch35 模板 kernel 混链。
- **kernel UT（950 arch35）**：自旧 tests/ut/op_kernel/CMakeLists.txt 移植至根 CMakeLists（路径改按算子根重写）：主 TU + 3 个 per-bin TU（`DTYPE_INPUT/DTYPE_MASKED_TARGET` 宏瓜分 8 TilingKey，ODR 纪律）注册为 `OPKERNEL_OBJECT_LIBS` 全局对象，追加 `fastOpTestSocVersions += ascend950pr_9599`，由仓库标准 per-soc exe `nn_op_kernel_ut_ascend950pr_9599` 统一构建/运行；`TARGET tikicpulib::ascend950pr_9599` 探测守卫保留（无 sim 库自动跳过）。

### 2.4 环境前置（重要发现，详见 issue）

upstream/master 依赖闭包（`ebc47adcf` 后 batch_mat_mul_v3 → transpose_batch_mat_mul 进闭包，blaze kernel 用 tensor_api@767a2ab3）**编译期需 CANN ≥ 9.3.0**（3510 的 `dcci_dst_t::CACHELINE_UB` 与 3 参 `vgatherb` 仅 9.3.0 满足；910b/910_93 依赖不含 blaze 路径，CANN 9.1.0 可编）。故：

- 950 包构建用本机 `cann_local/cann-9.3.0`（`source .../set_env.sh`）；
- A2/3 构建与隔离回归用系统 CANN 9.1.0；
- UT 公共层 `tests/ut/acl_platform_stub.cpp` 亦需 9.3.0 头，ophost/opkernel UT 构建统一用 9.3.0（kernel UT 运行用 9.1.0 sim 亦可，直跑实测 14/14）。

问题全记录：`issues/issue_20261123_merge_integration_cann_min_version_1.md`（关联既有 `issue_20261123_upstream_flceg_broken_on_cann901_1.md`）。

---

## 3. 验证结果

### 3.1 950 包构建（CANN 9.3.0，本地）

`bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad` → **EXITCODE=0**（`tmp/checks/mr_build_950_cann93.log`）。

- 8 个 arch35 kernel 二进制（`build/binary/ascend950/bin/ascend950/fused_linear_cross_entropy_loss_grad/`：8×.o + 8×meta.json）与源 `op_host/config/ascend950/*_binary.json` 的 8 个 `bin_filename` **逐一 hash 对齐**（6a63b629/421d8805/1463ec29/95f9e39c/1836102b/d8147fd9/953138c9/0665ab45）。
- 产物 `build/binList.simplifiedKeyMode=0`（与我方 binary.json 缺省语义一致）；依赖闭包（TransposeBatchMatMul/MatMulV3/BatchMatMulV3/FusedMatMul/MatMulV3/mat_mul_v3）在 9.3.0 下全部编过。
- run 包：`build_out/cann-ops-nn-custom_linux-x86_64.run`（15.7MB）。

### 3.2 A2/3 隔离回归（CANN 9.1.0，同工作目录/同命令，iter3-isolation-report 口径）

| 项 | merged(85ff66f0a) vs upstream/master(b4ea74bd9) | 结论 |
|---|---|---|
| kernel 二进制 + meta json（910b，8×2 项） | md5 全一致（diff 为空） | PASS |
| 编译参数 manifest `gen/*_param.json`（910b） | md5 全一致 | PASS |
| 源码 git diff（root kernel / 910b binary.json / tiling.h 等 A2/3 共享源） | 零差异（合并面仅 §1 所列 8+911 文件） | PASS |
| 910b / 910_93 包构建 | 双双 EXITCODE=0（CANN 9.1.0） | PASS |

manifest：`tmp/checks/mr_910b.md5` vs `tmp/checks/base_910b.md5`（master 基线构建；其 tbe/config 分裂 json 中间件因基线构建时盘满 CPack 失败被清，非比对对象——kernel 与参数节完整且全一致）；910_93 manifest `tmp/checks/mr_910_93.md5`（8 二进制 + 参数）。注：与 iter3 基线（旧 master e03c2c959）md5 不同属预期——A2/3 源已取 upstream 演进态（SetScheduleMode/错误码上报等），本 MR 的隔离判据为"对 upstream/master 零影响"。

### 3.3 UT（双环境）

| 项 | 环境 | 结果 |
|---|---|---|
| op_host UT（soc=ascend950） | 本地 CANN 9.3.0 | **615/615 PASS**（我方：Arch35 tiling 13 + A2/3 tiling 16；其余为依赖闭包用例） |
| op_host UT（soc=ascend910b） | 本地 CANN 9.3.0 | **486/486 PASS**（A2/3 tiling 16；**Arch35 计数 0**——UT 层隔离生效） |
| op_kernel UT（soc=ascend950，arch35 4 TU×14 用例） | 本地直跑 | **14/14 PASS**（exit=0，69.5s；`tmp/checks/mr_ut_kernel_local_directrun.log`） |
| 同上 | 容器（9.0.1 sim 库） | **14/14 PASS**（exit=0；`tmp/checks/mr_ut_kernel_container.log`）——双环境一致 |
| op_kernel UT（soc=ascend910b，A2/3 标准 AddOpTestCase 路径） | 本地 CANN 9.3.0 | **4/4 PASS**（A2/3 kernel UT 首次纳入本地验证，超出旧 UT38 基线范围） |

注 1：`build.sh -u --opkernel` 的 per-case runner（run_kernel_ut.sh 单用例单进程）在 950 CPU sim 下触发既有 **issue_20261121_cpu_sim_teardown_buildsh_hang_1**（ConstDefiner 析构 free() 崩溃，用例本体先 PASS 后进程退出码 1）——旧基线同以"直跑全套"稳定路径验证，本次沿用，非本 MR 引入。
注 2：A2/3 kernel UT 的 gen_tiling_head_file 链需 CANN python 具备 scipy（本机 pip 补装 scipy-1.10.1 后通过）；属 UT 基建环境项，与本 MR 代码无关。

### 3.4 容器冒烟（w30038782，CANN 9.0.1 + Ascend950PR）

1. **同步**：merge 后 `tests/st` + `tests/assets` 打包同步（tar 流式经跳板/NPU/容器三层，md5 一致）；run 包（本地 CANN 9.3.0 构建）同法入容器（md5 9e88d6bc… 两端一致）。
2. **官方安装器部署**：`bash cann-ops-nn-custom_mr.run --install-path=/usr/local/Ascend` → 安装器符号校验报 `EsGatherShapes` 未定义（校验环境未带全库路径的伪报：装后 `nm -D libcust_opsproto_rt2.0.so` 无该符号、ctypes 加载成功、libcust_opapi.so 直接加载 OK），`--force` 安装完成，SUCCESS。
3. **vendors md5 校验**：安装后 vendors 清单 `tmp/checks/mr_vendors_installed.md5`（418 文件，8 个 flceg kernel 全在位，bin_filename 与包内容一致；kernel 二进制 md5 与 iter3 基线不同属预期——构建工具链改为 9.3.0，按任务口径以用例通过率判定）。
4. **ST Real 冒烟**：`bash run.sh`（锚定全量）→ **总计 56，通过 56，失败 0**；Golden 自测 PASS（失败 0）；含 FIX-RED7 BT=0 奇字节边界（v=130/316）等修复回归用例；精度指纹 ratio=1.0000、max_abs_err 1.22e-04/2.44e-04（fp16 容差量级，与修复后基线一致）。日志：`tmp/checks/mr_st_real_container.log`（ST_EXIT=0）。

**跨版本运行期兼容实证**：CANN 9.3.0 编译的 host .so 与 kernel 二进制在 CANN 9.0.1 运行时正常加载计算（ST 56/56 + UT 14/14）；风险与建议见 issue（建议容器后续升级 CANN ≥9.3.0 后复跑全量）。

### 3.5 验证总表

| 验证项 | 结果 |
|---|---|
| 950 包构建（CANN 9.3.0） | ✅ EXITCODE=0，8/8 kernel hash 对齐 |
| 910b / 910_93 构建（CANN 9.1.0） | ✅ 双双 EXITCODE=0 |
| A2/3 隔离（kernel/参数/源码 vs upstream master） | ✅ PASS（diff 为空） |
| UT 本地（950 ophost / 950 kernel / 910b ophost / 910b kernel） | ✅ 615 / 14 / 486 / 4 全过 |
| UT 容器（950 kernel） | ✅ 14/14 |
| 容器安装 + vendors 校验 | ✅ 官方安装器 SUCCESS，418 文件在位 |
| ST Real 容器全量 | ✅ 56/56，指纹与修复后基线一致 |

---

## 4. 遗留事项

1. **CANN 版本下限**（issue_20261123_merge_integration_cann_min_version_1）：upstream master 950 构建需 ≥9.3.0；本机系统 9.1.0 / 容器 9.0.1 均低于下限（A2/3 不受影响）。建议后续容器升级 CANN 后复跑全量回归。
2. 安装器 `EsGatherShapes` 校验告警为环境伪报（当前包无该符号引用）；若后续包真引入 es 符号，9.0.1 将无法加载——已在 issue 记录。
3. per-case UT runner 的 CPU sim teardown 崩溃为既有 issue_20261121（非本 MR 引入），稳定路径为直跑全套，沿用。
4. 磁盘水位：本机 1.7T 卷长期 100%（多用户共享），本次构建需反复清理；后续重型验证建议先确认 ≥3G 可用。
