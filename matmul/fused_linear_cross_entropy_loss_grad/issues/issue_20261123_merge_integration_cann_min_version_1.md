# issue_20261123_merge_integration_cann_min_version_1.md

## 问题标题

MR 集成分支（flceg-a5-mr = flceg-a5-redev + upstream/master@b4ea74bd9）的 ascend950 包构建在本地系统 CANN 9.1.0 与容器 CANN 9.0.1 下均失败：依赖闭包 kernel（TransposeBatchMatMul / MatMulV3 / BatchMatMulV3 的 blaze 路径）编译报 `dcci_dst_t::CACHELINE_UB` 成员缺失与 `vgatherb` 无 3 参重载。**构建需 CANN ≥ 9.3.0**。

## 现象

- `bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad`（CANN 9.1.0）在依赖算子预编译阶段失败：
  - `tensor_api/impl/c_api/reg_base_impl/cache_ctrl_intf_impl.h:67: no member named 'CACHELINE_UB' in 'dcci_dst_t'`
  - `ub_gather_intf_impl.h:373: no matching function for call to 'vgatherb'`（3 实参形态）
  - 级联：fatbin 链接报 `kernel_meta_*.o: No such file or directory`，构建以 ld.lld 错误收尾
- 我方算子本体 8 个 kernel 二进制编译全部成功（失败仅在依赖闭包）。
- 容器（CANN 9.0.1）同链路同因失败（同 issue_20261123_upstream_flceg_broken_on_cann901_1 定位证据 5）。

## 根因

upstream/master 依赖闭包扩张（`ebc47adcf bmm非连续切blaze` 使 batch_mat_mul_v3 → transpose_batch_mat_mul 进入闭包）+ 新版 `cmake/third_party/ops-tensor.cmake` 钉住 `OPTENSOR_TAG_ID=767a2ab3`：

| 头文件能力 | CANN 9.1.0 / 9.0.1 | CANN 9.3.0 |
|---|---|---|
| `cce_aicore_intrinsics.h` 的 `dcci_dst_t::CACHELINE_UB`（arch 3510） | `#if !(__NPU_ARCH__ == 3510)` 排除 | 无条件定义 ✓ |
| `vgatherb`（3510）3 实参形态 | 仅 4 实参（带 `vector_bool pg`） | `cce_aicore_intrinsics.h` builtin-alias 可变参 ✓ |

即 upstream master 代码基线面向 CANN 9.2/9.3 世代开发，本机系统 9.1.0 与容器 9.0.1 均低于其编译期下限。

## 处置（本 MR 采取的验证路线）

1. **950 包构建**：改用本机用户级 CANN 9.3.0（`/home/m00813309/cann_local/cann-9.3.0`，toolkit.run+ops950.run 安装）source 后构建——构建成功，8 kernel 二进制与 binary.json hash 全对齐（详 `tmp/checks/mr_build_950_cann93.log`）。
2. **A2/3（910b/910_93）构建**：A2/3 依赖闭包 kernel 不含 blaze 路径，CANN 9.1.0 可正常构建（隔离回归通过，见集成报告 §3.2）。
3. **容器冒烟**：本地 9.3.0 构建的 run 包经官方安装器部署到 CANN 9.0.1 容器——host .so 与 kernel 二进制**运行期跨版本兼容实测成立**（安装器符号校验的 `EsGatherShapes` 告警为校验环境未带全库路径的伪报，实际 `nm -D` 无该引用、`ctypes.CDLL` 加载成功；ST Real 56/56 PASS）。
4. **UT 基建**：merged 树 UT 公共层 `tests/ut/acl_platform_stub.cpp` 引用较新 acl platform API，910b UT 亦需 9.3.0 头文件编译（用 9.3.0 构建后用例全过）。

## 遗留风险与建议

- 容器 CANN 9.0.1 为 950 存量环境：9.3.0 编译产物在 9.0.1 运行期**本 MR 实测兼容**（ST 56/56 + UT 14/14），但属跨大版本组合，后续上游 binary 格式演进（fatbin ELF 变更）可能打破；建议容器环境升级到与上游基线一致的 CANN（≥9.3.0）后复跑一次全量。
- 本机系统 CANN 9.1.0 已不满足 upstream master 950 构建下限：后续迭代统一以 `cann_local/cann-9.3.0` 为 950 构建基准环境。
- `EsGatherShapes` 安装器校验告警：若后续包真实引入该符号（op_graph es 依赖），9.0.1 将无法加载——当前包无此引用，`--force` 安装 + 加载实测通过，无实际影响。

## 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh   # CANN 9.1.0
bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad
# → 依赖闭包 CACHELINE_UB / vgatherb 编译失败
source /home/m00813309/cann_local/cann-9.3.0/set_env.sh
bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad
# → 构建成功（8/8 kernel）
```

关联：`issue_20261123_upstream_flceg_broken_on_cann901_1.md`（运行期侧同根因记录）。
