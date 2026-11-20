# Issue: ST Real 模式被官方 libopapi.so 内置同名算子符号劫持（迭代一汇合验证）

- **编号**: issue_20261121_st_official_libopapi_symbol_hijack_1
- **类型**: 测试工程缺陷（非算子缺陷；算子主线代码零改动）
- **创建**: 2026-11-21
- **状态**: ✅ 已解决（当日修复闭环，6/6 用例 NPU 全 PASS）
- **算子**: fused_linear_cross_entropy_loss_grad（A5 / Ascend950PR_958b）
- **环境**: 容器 w30038782，CANN 9.0.1 x86_64
- **阻塞的验收项**: 迭代一汇合验证 ST Real 模式首跑 6/6 全挂

## 现象

汇合验证首跑（部署纪律三项已全过：重编 .run → 官方安装器 → vendors md5 417/417 MATCH），
ST Real 模式 6 条 L0 用例全部失败：

- 5 条 `ret=361001`（CheckPlatformSupported 报 "Current platform is not supported"）
- 1 条（BT=0）`ret=0` 但回读失败

## 根因（三层，逐层暴露）

1. **符号劫持（主根因）**：官方 `libopapi.so` 内置同名算子
   `aclnnFusedLinearCrossEntropyLossGrad*`（其平台白名单仅 910B/910_93，950 被拦 → 361001）。
   测试二进制链接了 libopapi.so（aclCreateTensor 等符号需要），而 libcust_opapi.so 因
   linker `--as-needed` 被丢弃（当时未引用其任何"未定义符号"）→ aclnn 调用**静默解析到
   官方内置版本**，vendors 自定义算子从未被执行。
   - 关键线索：plog 报错行号 221 ≠ 本仓 op_api 源码行号 228（OP_LOGE 所在行）→ 加载的
     不是本仓产物；`ldd` 确认 DT_NEEDED 无 libcust_opapi.so；`nm -D` 双库同名符号证实。
2. **输出缓冲 32B 哑元 bug**（修复 1 后暴露）：输出 tensor 误用
   `CreateDevTensor(nullptr, 0, …)` 落入空 tensor 哑元路径，inputGradOut（8KB）/
   weightGradOut（512KB）仅分配 32B → kernel 越界写破坏 SVM 段 → 回读
   `aclrtMemcpy` 报 `svm_copy_check_addr_prop_consistency Invalid addr … seg break`，
   现象为 6/6 `ret=0` + callOk=false。
3. **vendor 环境依赖缺失**（修复 2 后暴露）：外部环境未 source
   `vendors/custom_nn/bin/set_env.bash`（导出 `ASCEND_CUSTOM_OPP_PATH`）时 op_host/tiling
   库加载失败 → 6/6 `ret=561103`。run.sh 原依赖调用方手动 source，存在环境漂移风险。

## 修复（全部 B 测试工程侧，4 文件）

| 文件 | 改动 |
|------|------|
| `tests/st/CMakeLists.txt` | ① vendor lib 目录推导两次 `get_filename_component(DIRECTORY)` 多退一级改一次（修复 find_library 落空）；② 探测追加 CANN arch 头路径 `*-linux/include{,/aclnnop}`（aclnn_base.h/aclnn_util.h）；③ vendor 库前置 + `-Wl,--no-as-needed` 强制保留 + find_library 失败改 FATAL_ERROR（防再劫持） |
| `tests/st/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp` | 输出 tensor 按实际字节分配（igBytes/wgBytes）；BT=0 空 tensor 仍走 32B 哑元路径（语义不变） |
| `tests/st/run.sh` | Real 模式自动探测并 source vendors `bin/set_env.bash`（新旧布局兼容）；LD_LIBRARY_PATH 双布局兼容；头文件存在性检查 glob 误报修复 |
| `tests/st/EXECUTION_LIST.md` | NPU 执行结果落账（6/6 PASS） |

## 验证结果（终验，2026-11-21）

- 修复后连续 **5 轮全量 NPU 执行 6/6 全 PASS**，误差指标逐轮逐位一致（确定性）
- 容差全达标：ratio=1.0000，max_abs_err ≤ 9.77e-04（门限 atol=rtol=2⁻⁹、max_abs≤0.1）
- 详见 `tests/reports/iter1-integration-report.md` 与 `tests/st/logs/iter1_st_real_npu.log`

## 经验沉淀（后续迭代 ST 执行纪律）

1. **aclnn 自定义算子 ST 测试链接铁律**：vendor `libcust_opapi.so` 必须置于
   `libopapi.so` 之前且加 `--no-as-needed`——官方库内置同名算子时，任何仅链官方库的
   配置都会**静默测错对象**（本例 361001 平台拦截恰好救了一命；若无白名单差异，
   将测出"官方版本的结果"而完全无法察觉）。
2. **报错行号对账**：plog 中 OP_LOGE 行号与本仓源码不匹配 = 加载了非本仓产物，优先
   怀疑符号解析/部署产物。
3. **Real 模式环境自足**：run.sh 内部自动 source vendor set_env.bash，不依赖外部调用方
   手动补环境（`ASCEND_CUSTOM_OPP_PATH` 缺失 → 561103）。
