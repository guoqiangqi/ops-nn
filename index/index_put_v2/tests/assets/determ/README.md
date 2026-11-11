# IndexPutV2 确定性模板 ST 资产（ttk 插件）

本目录是 IndexPutV2 确定性全局排序模板的 ttk 测试插件，配套两个 ST 用例 CSV：

- `tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv`：ACLNN 通路（`ttk aclnn`），227 例
- `tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv`：Kernel 通路（`ttk kernel`），224 例

## 来源

用例来自 Ascend950PR_958b 上已完成执行的 `aclnnIndexPutImpl` ttk campaign 结果文件：
131 例通过（普通通路精度比对），96 例为重复替换场景在非确定性执行下与 FIRST 基准不匹配的记录。
`golden.py` 按用户提供的参考实现移植（FIRST 替换基准 + FP32 拓宽累加基准），并通过
`manifest.json` + `customize_inputs` 按 `pattern`（same/hotspot/negative/alternating/runs/reverse/unique）
物化确定性输入数据，保证用例可复现。

## 运行

```bash
python3 -m ttk aclnn -i index/index_put_v2/tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
python3 -m ttk kernel -i index/index_put_v2/tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
```

## 用例语义

- ACLNN CSV：131 例原样启用；96 例重复替换场景标注 `attributes.batch_deterministic_level=1`，
  由 ttk 注入确定性执行后验证 FIRST 路径（本 PR 的新模板，或其他平台的确定性链路）。
- Kernel CSV：仅保留 op def 支持的 8 种 dtype（int16 仅存在于 ACLNN，已剔除）。
  重复替换与窄浮点（FP16/BF16）重复累加需要确定性执行才能与基准一致，这些用例同样标注
  `batch_deterministic_level=1`；由于 ttk kernel 模式当前不注入确定性（仅 aclnn/e2e 注入），
  它们暂以 `is_enabled=False` 保留，待 runner 支持后启用。其余 61 例
  （无重复替换、整型累加按位回绕、FP32 累加容差比对）默认启用。


## V5 双范式回归

`v5_manifest.json` 与 `tests/st/arch35/ttk_{aclnn,kernel,geir,e2e}_index_put_v2_v5_st.csv` 各含 38 例，覆盖前缀/后缀/中间/分离索引轴、退化前导轴、M=1、标量索引、FP16/BF16/FP32 的严格 256B 边界、跨核重复段和整数/BOOL FIRST。整数/BOOL 直接与独立 golden 按位比较，无须远程第三方服务。

当前 TTK CSV 不支持 TensorList 中嵌套的 None，而且输入钩子的返回值会被忽略。因此 E2E CSV 中涉及省略索引轴的 8 例明确禁用，完整 38 例通过 `run_v5_e2e.py` 执行，保留原始 mask，不能用轴重排改变路由后声称覆盖原布局。`run_v5_api_edges.py` 另含 8 例，直接调用已安装 vendor 的 ACLNN 接口，验证混合 int32/int64 索引广播、非连续 self/values、完整和部分 values 别名。PyTorch 在下发前拒绝 values 重叠，因此别名验证必须使用 ACLNN 接口。

在具有 torch_npu 和 ttk 的 Python 环境中，先加载目标 SDK 和 vendor 环境。以下从仓库根目录运行，设备编号按空闲设备调整：

```bash
source /data/z00953754/Ascend1104/cann-9.3.0/bin/setenv.bash
source /data/z00953754/Ascend1104/vendors/indexputdetfinal_nn/bin/set_env.bash
export ASCEND_CUSTOM_OPP_PATH=/data/z00953754/Ascend1104/vendors/indexputdetfinal_nn
export ASCEND_CACHE_PATH=/tmp/indexputdetfinal_cache
mkdir -p "$ASCEND_CACHE_PATH"
export TTK_VERIFY_KERNEL_REPEAT=1 TTK_PRESERVE_SCALAR_ORIGIN=1
python -m ttk aclnn -i index/index_put_v2/tests/st/arch35/ttk_aclnn_index_put_v2_v5_st.csv \
    --plugin index/index_put_v2/tests/assets/determ --device-whitelist=7 --pc=1 --run=3 \
    --warmup=false --deterministic-level=1 -o /tmp/indexput_aclnn.csv
python -m ttk kernel -i index/index_put_v2/tests/st/arch35/ttk_kernel_index_put_v2_v5_st.csv \
    --plugin index/index_put_v2/tests/assets/determ --device-whitelist=7 --pc=1 --run=3 \
    --warmup=false -b=release -c=false -d=false --compile-opts enable_deterministic_mode=1 \
    --deterministic-level=1 -o /tmp/indexput_kernel.csv
python -m ttk geir -i index/index_put_v2/tests/st/arch35/ttk_geir_index_put_v2_v5_st.csv \
    --plugin index/index_put_v2/tests/assets/determ --device-whitelist=7 --pc=1 --run=3 \
    --warmup=false -b=release -c=true -d=true --deterministic-level=1 -o /tmp/indexput_geir.csv
python index/index_put_v2/tests/assets/determ/run_v5_e2e.py \
    --device=7 --repeat=3 --output=/tmp/indexput_e2e.json
python index/index_put_v2/tests/assets/determ/run_v5_api_edges.py \
    --device=7 --output=/tmp/indexput_api_edges.json
```

TTK 的工作根目录必须可写；本次使用独立工具副本，未修改共享测试框架目录的权限。`--dev` 是设备数量，不能当设备 ID 使用。运行前可复制 CSV 到临时目录，避免 runner 自动补充字段改写资产。Kernel/GEIR 的 `indexed_sizes` 是常量 mask。实际验证结果、重跑记录和性能验证边界见 `consistance.md` 第三章。
