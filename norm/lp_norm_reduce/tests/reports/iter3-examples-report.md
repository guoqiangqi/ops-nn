# lp_norm_reduce 迭代 3 GEIR 样例验证报告（A1-Main）

- **日期**: 2026-09-06
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，GEIR-only 无 aclnn）
- **任务**: PLAN iter3 wave1.a1_main —— examples GEIR 静/动态图样例 + README + binary json 随仓交付
- **真机环境**: 本机 Ascend950PR（NPU 0），CANN cann-9.2.0；**vendor 通道**（`tmp/ttk_env_vendor.sh`，`$CANN/opp/vendors/custom_nn`）

**状态**: ✅通过

**验证摘要**:
| 验证项 | 结果 | 详情 |
|-------|------|------|
| g++ 直编（主样例 + arch35 副本） | 通过 | probe 同款命令（-std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI=0 + CANN graph/ge 头 + libgraph/ge_runner/graph_base/ge_compiler），exit 0 |
| cmake 构建（examples/CMakeLists.txt） | 通过 | 两 target（test_geir_lp_norm_reduce + _arch35）全过，exit 0 |
| 静态构图运行（NPU 真机） | 通过 | 5/5 场景 PASS，精度 matched=18/18，max_abs_err=0.000000 |
| 动态构图运行（NPU 真机） | 通过 | 5/5 场景 PASS（desc 全 -1 + ge.compile_dynamic_mode=1）；InferShape/InferDataType 显式断言全对（含 0 维标量输出 / [1,1] / [2] / [2,1] / [1,3,4]） |
| 仓级定向编译回归 | 通过 | `bash build.sh --ops=lp_norm_reduce --soc=ascend950 -j16` exit 0（Build binary success），kernel_meta.lock 无残留 |
| binary json 随仓一致性 | 通过 | op_host/config/ascend950/lp_norm_reduce_binary.json 与重编译产物 build/tbe/config/ascend950/... 逐字节一致（3 条 per-dtype x≡y，hash 与 vendor 部署一致） |

**样例场景矩阵**（p=2，FP16，输入 pattern 0.25 步进确定性序列）:

| # | 场景 | x.shape | axes | keepdim | 期望 y.shape | static | dynamic |
|---|------|---------|------|---------|--------------|--------|---------|
| s0 | axes_empty_keep0_2d | [2,3] | {} | false | [] | PASS | PASS |
| s1 | axes_empty_keep1_2d | [2,3] | {} | true | [1,1] | PASS | PASS |
| s2 | axes_neg1_keep0_2d | [2,3] | [-1] | false | [2] | PASS | PASS |
| s3 | axes_neg1_keep1_2d | [2,3] | [-1] | true | [2,1] | PASS | PASS |
| s4 | axes0_keep1_3d | [2,3,4] | [0] | true | [1,3,4] | PASS | PASS |

**关键说明**:
- 样例以 probe_geir_dyn 修复版源码为基干（本地 golden 索引 bug 修复版：keepdim=true 时归约占位维坐标恒 0），精简为 5 场景单进程循环（每场景独立 Session，GEInitialize/GEFinalize 全程各一次 —— 多 Session 设计首次实测通过，单进程即可跑完全部场景）。
- 精度断言 FP16 atol=rtol=1e-3 vs host golden（fp32 域累加），全部场景 max_abs_err=0.000000（与 probe 动静 bitwise 一致结论吻合）。
- 运行命令：`./test_geir_lp_norm_reduce static` / `./test_geir_lp_norm_reduce dynamic`（详细编译命令见样例文件头注释与 README.md 调用说明）。

**交付物清单**:
- examples/test_geir_lp_norm_reduce.cpp（主样例）
- examples/arch35/test_geir_lp_norm_reduce.cpp（arch35 目录副本，照 lp_norm_update 先例，仅 include 路径差异）
- examples/CMakeLists.txt（独立构建，不接入 build.sh 主构建，不影响算子包编译）
- README.md（产品支持仅 950 / 功能说明含 7 分支表 / 参数表 / 约束含 4 项 caveat：负 p Power 精度差、axes 指向 shape=1 维精度差、P0 计数 bf16>256 尾数舍入、空 Tensor×±inf 报错域 Option 2 口径 / 调用说明仅 GEIR + 样例链接）
- op_host/config/ascend950/lp_norm_reduce_binary.json（随仓交付，照 lp_norm_v2 先例）
