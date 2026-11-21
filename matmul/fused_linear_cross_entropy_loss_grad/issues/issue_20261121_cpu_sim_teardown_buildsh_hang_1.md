# Issue: CANN 9.1.0 CPU 仿真拆卸缺陷在 build.sh 内嵌执行路径下升级为 make 挂起（迭代二 Wave2 UT）

- **编号**: issue_20261121_cpu_sim_teardown_buildsh_hang_1
- **类型**: 测试基础设施缺陷（CANN CPU 仿真框架，非本算子代码缺陷）
- **创建**: 2026-11-21
- **状态**: ⚠️ 已定位并规避（UT 结论不受影响；根治需 CANN 仿真框架修复，超出本算子范围）
- **算子**: fused_linear_cross_entropy_loss_grad（A5 / DAV_3510 / arch35）
- **环境**: 本地 CANN 9.1.0 x86_64（Ascend950PR_9599 sim）；容器 w30038782 CANN 9.0.1 不受影响
- **影响范围**: 迭代二 Wave2 UT 双环境实跑（本地 op_kernel UT 的 build.sh 内嵌执行路径）

## 现象

迭代二 Wave2 新增 3 个 per-bin kernel UT TU（KEY=1/5、2/6、3/7）后，本地执行
`bash build.sh -u --opkernel --ops=fused_linear_cross_entropy_loss_grad --soc=ascend950 -j8`：

- 第 6 个用例（wave1 既有 `kernel_entry_full_memsave_wave_golden`）打印
  `double free or corruption (out)` 后 CORE_0/CORE_1 子进程正常退出（exit success），
  随后 make 整体挂起（复现 4/4 次，每次均卡在同一用例，新用例尚未开始执行）；
- 同一二进制经直接驱动（`make nn_op_kernel_ut` 或
  `make nn_op_kernel_ut_ascend950pr_9599`，同一 POST_BUILD "Run fast op utest" 钩子）
  稳定 12/12 PASS（复现 3/3 次），手动直跑二进制亦稳定 PASS；
- 容器 w30038782（CANN 9.0.1）同代码同用例全套 12/12 PASS，无挂起。

## 根因定位

1. **拆卸噪声本体（迭代一既有）**：CANN CPU 仿真 ConstDefiner/KFC 全局态拆卸缺陷——
   KFC 类用例结束时 glibc 报 `munmap_chunk(): invalid pointer` /
   `double free or corruption (out)`（INTEGRATION_REPORT §3.4 已记录，5/5 PASSED 状态下
   已接受）。通过运行的直接 make 日志可见同款消息 8 处且全部非致命（用例均 OK）。
2. **升级形态（本 issue）**：`build.sh` 的 UT 执行链为
   `cmake --build . --target <ut> -- -j8`（cmake 作为构建驱动层）。当拆卸缺陷触发
   abort 的孙进程继承了 cmake/make 的 jobserver 文件描述符且未正常关闭时，顶层 make
   在全部子进程退出后仍等待 jobserver 管道释放 → 挂起。直接 `make <target>` 驱动
   （少一层 cmake 进程）未复现该 FD 继承路径。

## 定界证据

| 驱动方式 | 结果 | 复现次数 |
|---|---|---|
| `build.sh -u --opkernel ... -j8`（cmake --build 驱动） | 挂起于 wave1 既有 memsave 用例后 | 4/4 |
| `make nn_op_kernel_ut -j8`（umbrella 直接驱动，同 POST_BUILD 钩子） | 12/12 PASS | 1/1 |
| `make nn_op_kernel_ut_ascend950pr_9599 -j8`（单目标直接驱动） | 12/12 PASS | 2/2 |
| 手动直跑二进制（全套/过滤） | 12/12 PASS | 2/2 |
| 容器 CANN 9.0.1 同代码 | 12/12 PASS | 1/1 |

关键判据：挂点位于 **wave1 既有用例**（本轮未改动其代码），且挂起发生时本轮新增用例
尚未执行；同一二进制换驱动方式即稳定通过——排除本轮 UT 代码引入的可能。

## 规避方案（已落地）

本地归档日志（`tests/ut/logs/iter2_wave2_ut_opkernel_arch35_cpu_sim_local.log`）取自
标准 POST_BUILD 钩子的直接 make 驱动运行（构建经 `build.sh --noexec` 完成），执行链与
既有归档口径一致（"Run fast op utest" 钩子自动运行）。容器侧不受影响，按常规方式执行。

## 后续建议

- 短期：本地跑 kernel CPU 仿真 UT 时优先使用 `build.sh --noexec` + 直接 make/二进制运行；
- 长期：依赖 CANN CPU 仿真框架修复 ConstDefiner/KFC 拆卸缺陷（与 INTEGRATION_REPORT
  §3.4 已知事项 1 同源），修复后 build.sh 内嵌执行路径应自然恢复。
