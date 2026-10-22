# ApplyRMSProp atc V1 冒烟（本算子）

## 定位与分工

| 通路 | 资产 | 验证内容 |
|---|---|---|
| ttk e2e | `../ttk_e2e_inplace_apply_rms_prop_st.csv` + `../../assets/golden.py` | **Resource 变体**全链路（TF→插件→atc→执行）数值正确性 |
| 本冒烟 | 本目录 | **V1 变体**（无 Resource 前缀）编译级路由：atc 离线编译 frozen pb，om 取证 `InplaceRMSProp` |

V1 是 ref 算子，TF2 eager 无法执行（`Arg 'out' is a ref`），ttk e2e 覆盖不了；
atc 只解析编译不执行，是 TF2 环境下验证 V1 插件路由的唯一通路。本算子插件的
OriginOpType 认领 V1+Resource 双变体，本冒烟补 V1 侧盲区。

用例矩阵 **1:1 镜像**本算子 ttk_e2e csv 的全部 10 条用例（同形状/dtype/属性，
仅算子名 `ResourceApplyRMSProp`→`ApplyRMSProp`）；镜像由 `gen_pb.py` 运行时直读 csv
实现，csv 扩充后自动同步。

## 用法

```bash
# 前置：source CANN 环境（atc 可用）；--python 指向带 TensorFlow 的 python（CPU 即可）
bash run_atc_smoke.sh --soc_version=Ascend950PR_957b     --python=/path/to/tf-venv/python
```

输出在 `atc_out/`（已 gitignore）：10 个 `*_v1.pb`、逐例 `atc_*.log`、`out_*.om`
与结果汇总。

## 判定规则

- 期望算子与插件装载期路由同规则（`ShouldUseInplaceOpMapping`，Ascend950 系前缀匹配）：
  soc 为 Ascend950 系时 om 应含 `InplaceRMSProp`（strings 不区分大小写）；
- **期望基于 `--soc_version` 与本地设备一致的假设**：插件装载期读的是本机设备
  （`rtGetSocVersion`），不带 950 设备的机器上插件会保守回退注册 A2 目标；
- atc 编译 daemon 异步落盘可能导致 om 检查假失败，脚本已内置 3 次重试。

## 已知失败（当前代码基线）

10 例编译失败——tiling C3 标量 [1] origin vs TF 0 维 origin（inplace_apply_rms_prop_tiling_arch35.cpp:168；插件不做子图适配，本套 0D 用例为已知失败记录）；另 opp 无 InplaceApplyRMSProp 内核二进制，即使形态满足也会 EZ3003（内核部署待定）
