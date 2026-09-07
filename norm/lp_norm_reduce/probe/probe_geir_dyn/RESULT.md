# probe_geir_dyn 验证结果（迭代二 · 穿刺5：GEIR 动态图前置验证）

**状态**: ✅通过

**运行环境**: NPU（Ascend950PR 真机，NPU 0，CANN cann-9.2.0）

**验证日期**: 2026-09-06（首轮两轮未遂：一为工具中断、一为子代理空返回；本报告为主 Agent 接管直跑）

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| Part 1: TTK geir 静/动双腿 | 通过 | 8/8 PASS（CST_GOLD + DYN_GOLD 全 PASS，PRECISION_STATUS PASS） |
| Part 2: 显式动静一致性矩阵 | 通过 | 8 场景 × {const, dynamic} 全 PASS（dtype/shape/精度全对） |
| 动静输出一致性 | 通过 | 全部 8 场景 const vs dynamic 输出 **bitwise 一致**（确定性归约） |
| InferShape 规则覆盖 | 通过 | axes 空→全轴（含 0 维输出）、负轴归一（[-1]≡[1]）、keepdim true/false、3D 非尾轴 |

## 关键指标

- 总用例数: 8（TTK geir）+ 16（显式矩阵进程）= 24 项执行点
- 通过数: 24，失败数: 0
- 覆盖组合: axes={[],[-1],[1],[0]} × keepdim={false,true} × rank={2,3}，输出含 0 维标量/[2]/[2,1]/[1,1]/[1,3,4]

## 过程记录（两项重要发现）

1. **custom 通道 staging 不通 GEIR**（首轮 8/8 全挂 `E89999: compile info not contain [_pattern]`）：
   iter1 的 custom 通道 staging（`ASCEND_CUSTOM_OPP_PATH` → build/custom_opp，`op_tiling/liboptiling.so` 平铺路径）只服务
   TTK kernel 模式（TTK registries.py 按平铺路径显式 CDLL）；GE 图编译走官方 `op_tiling/lib/<os>/<arch>/` 发现规则且
   需完整 vendor 闭环。**修复**：按 ascendc-ttk-devops skill 正规部署——`build_deploy.sh --pkg`（CPack 打包 → .run
   安装 → vendor custom_nn）+ `$CANN/opp/vendors/config.ini` 登记 `load_priority=custom_nn` +
   `$CANN/opp/vendors/custom_nn` 软链 → `$CANN/vendors/custom_nn` + 环境切换 `tmp/ttk_env_vendor.sh`
   （**unset ASCEND_CUSTOM_OPP_PATH**，踩坑 29：custom 后加载会盖掉 vendor 登记）。单例 kernel 冒烟
   BINARY_MATCH 验证后 geir 即通。**此通路为迭代三 GEIR 样例与 ST 的正式通路**。
2. **显式程序本地 golden 索引 bug**（次轮 keepdim=true 全挂，max_abs_err 8.125/4.0，s6 伴随 core dump）：
   `ComputeGoldenPerElement` 把归约维的输入索引直接当输出坐标（`idx[d]*stride`，归约占位维坐标应恒 0），
   keepdim=true 场景 golden 散射错位 → 误报精度失败。op 本身正确（Part 1 TTK geir 的 keepdim=true
   用例全过即为佐证）。修复索引映射（归约占位维坐标取 0 + 输出维到输入维显式映射）后 24/24 全过，
   s6 core dump 随之消失。

## 结论

GEIR 动态图通路（vendor 通道）端到端打通；动态图 InferShape/InferDataType 推导与静态完全一致
（含 0 维标量输出与 3D 非尾轴归约），确定性归约动静 bitwise 一致。**迭代三 GEIR 样例策略无需修订**，
样例可直接复用本次的 vendor 通道环境与构图方式（src/test_geir_lp_norm_reduce_dyn.cpp 即为模板）。

## 证据文件

- `reports/ttk_geir_dyn_result.csv` / `ttk_geir_dyn_run.log`（Part 1 TTK 双腿）
- `reports/explicit_shape_matrix.md`（Part 2 一致性矩阵）
- `reports/explicit_logs/s{0..7}_{const,dynamic}.log`（16 进程明细）
- `reports/explicit_build.log`（编译日志）
