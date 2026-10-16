# ApplyAdagradDA TF 插件 atc 离线通路 smoke

## 用途

验证 `ApplyAdagradDA` / `ResourceApplyAdagradDA` 两种 TF 变体经 **atc 离线编译**的插件通路（TF 图解析 → 插件转换 → 装载期 SoC 路由 → 编译）。V1 变体在 TF2 eager 无法执行（ref 张量限制），atc 离线是其唯一可测通路；Resource 变体的在线数值验证见 `../ttk_e2e_inplace_apply_adagrad_da_st.csv`。

## 前置

- 已 source CANN 环境（`atc` 可用），且 `liboptf_plugin_nn.so` 已部署到 `$ASCEND_HOME_PATH/opp/built-in/framework/tensorflow/`
- 一个带 TensorFlow 的 python（CPU 即可，用于生成 pb）

## 用法

```bash
# 950 环境（Ascend950 系，期望 om 含 InplaceApplyAdagradDA）
bash run_atc_smoke.sh --soc_version=Ascend950PR_957b --python=<TF环境python>

# 非 950 环境（A2 等，期望 om 含内置 ApplyAdagradDA —— 装载期回退路由的证据）
bash run_atc_smoke.sh --soc_version=<实际芯片型号> --python=<TF环境python>
```

`--soc_version` 需与本机实际设备一致（可用 `npu-smi info` 查芯片名；完整串可用 CANN runtime 查询）。注意：无设备的交叉编译场景下，插件装载期 `rtGetSocVersion` 查询失败会保守回退注册 A2 目标，此时 om 中将是 `ApplyAdagradDA`。

## 文件

| 文件 | 说明 |
|---|---|
| `gen_pb.py` | 生成 4 个 pb（V1/Resource × fp32/fp16）；关键点：`global_step` 恒为 int64、标量 shape 显式 CopyFrom、producer=2474 |
| `run_atc_smoke.sh` | 生成 pb → atc 编译全部用例（`--input_format=ND`，V1 加 `--out_nodes`）→ 统一 om 期望算子检查 → PASS/FAIL 汇总 |
| `.gitignore` | 忽略 `atc_out/` 测试产物 |

期望算子判定与插件装载期路由同规则（`IsInplaceSoc()`，Ascend950 系前缀匹配）：soc 为 Ascend950 系 → `InplaceApplyAdagradDA`；否则（A2/960 等）→ `ApplyAdagradDA`。

om 检查说明：om 中 kernel 名为小写（如 `te_inplaceapplyadagradda_<hash>`），CamelCase 算子名不必然出现，故检查用不区分大小写匹配；且 `applyadagradda` 是 `inplaceapplyadagradda` 的子串，A2 期望（内置算子）需同时确认不含 Inplace 前缀。atc 返回后 om 可能由并行编译 daemon 异步落盘（可超过 5 秒），脚本先编译全部用例再统一检查以规避该时序。

## 说明

- 本目录不被 ttk 用例发现机制扫描（`ops_st_test.sh` 仅收集 `tests/st/` 顶层的 `ttk_*_*.csv`），需手动执行
- 产物（pb/om/日志）输出在 `atc_out/`（可用 `--workdir` 改路径），已加入 `.gitignore` 忽略（若无则勿提交）
