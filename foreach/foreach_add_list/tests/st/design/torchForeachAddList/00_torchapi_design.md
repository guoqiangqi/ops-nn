# ForeachAddList torch 通路（PTA 接口层）ST 设计总览

## 1. 承载形态

**TTK framework_api（e2e-torch）通路 CSV**（`python3 -m ttk e2e -i ttk_torchapi_foreach_add_list_*_st.csv [--plugin tests/assets/golden.py]`）。
依据（文件:行号）：
- `ttk/core_modules/framework_api/testcase.py:74` — `api_name` 列直接写 torch 全限定名；
- `ttk/core_modules/framework_api/torch/api_loader.py:55-62` — `torch._foreach_add`（含下划线私有 API）按 `__import__('torch')` + 属性遍历可解析；
- `ttk/core_modules/framework_api/info_keeper.py:41` — 实测解析出 4 个重载签名（.List/.Scalar/.ScalarList/.Tensor）；
- `ttk/core_modules/aclnn/testcase.py:912` + `ttk/core_modules/aclnn/info_keeper.py:236-241` — aclnn 通路 api_name 只认 aclnnop 头文件解析的 `aclnnXxx` C 符号名 → torch API 名无法承载；
- **仓内 `tests/assets/golden.py:17-18` 的 `__spec__` 注册 `"torch._foreach_add"/"torch._foreach_add.List": "TorchForeachAddListSpec"` 正是 e2e 插件键**（`ttk/core_modules/common/plugin/spec_loader.py` 以 api_name 为键），证明本算子 torch 通路预期承载即 e2e。

## 2. 接口事实

- aten schema（实测 `torch.ops.aten._foreach_add` 12 个签名，Python 绑定 4 重载）：
  - `.List: _foreach_add(Tensor[] self, Tensor[] other, *, Scalar alpha=1)` — **主路径**（op_plugin_functions.yaml:231）
  - `.Scalar: _foreach_add(Tensor[] self, Scalar scalar)`
  - `.ScalarList: _foreach_add(Tensor[] self, Scalar[] scalars)`
  - `.Tensor: _foreach_add(Tensor[] self, Tensor other, *, Scalar alpha=1)` — other 须 0 维（实测 2 维报 "scalar tensor expected to be 0 dim"）
  - inplace 变体 `torch._foreach_add_`（aten (a!) 注解，self 原地修改）
- NPU dtype（aclnnForeachAddList.md）：x1/x2/out = FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8（7 种，同 dtype）。
- **PTA 分发（以当前源码 sha256 冻结版为准，v2 修订；ForeachAddKernelNpuOpApi.cpp
  sha256=7f63177713744170a272d98b7b0fb253c642226083a28c7b02e89f080eeb4eaa）**：
  1. **`.List` 全系（out 与 inplace）均 aclnnForeachAddListV2 优先**：out `DO_COMPATIBILITY(aclnnForeachAddListV2, _foreach_add_v1)`（:96），inplace 同构（:121）；**V1（:23-57）完全退化为老包/符号缺失回退层**；
  2. alpha：**V2 路径 :67 `adaptToDouble` → aclScalar**；Scalar→0-dim tensor 转换（`copy_scalar_to_device`，:38/:51）**仅存在于 V1 回退路径**；
  3. 分批（`_split_and_exec_npu_cmd_add` :57-90）：`max_tensor_count = is_inplace ? 24 : 16`（:64）；≤max 单批（:70）；超过则整批循环（:77）+ `remaining_count` 尾批（:80-85）；**cpp:70 是公共执行辅助的单批调用，并非 .Tensor 重载入口**；
  4. soc 白名单 `is_support_nd_out`（910B1≤soc<310B1 或 soc>310B4，:90-92/:115-117）未命中 → `foreach_tensor_add_list_kernel_slow`（**原设备逐 tensor 慢路径，非 CPU 设备执行**）；
  5. fast-route 检查失败（`can_use_fast_route`，含混 dtype）→ 同样走 slow 逐 tensor 路径（:99）——L2 负向用例的 NPU 行为/错误码**待上板验证**（未必到达 aclnn 层报 161002）；
  6. `op_plugin_functions.yaml:231-247`（sha256=49fccbd01c0cf727c78bf4ff0dc30c7ee92c978f27b202fe7eb18f02e09f41d0）仅注册 `.List/.Scalar/.ScalarList`（out 与 inplace）——**无 `.Tensor` 注册**，其 NPU 路由待上板追踪（CPU 存在不能推断 NPU 分发）。

## 3. PTA 特有覆盖点（v2 修订：按当前源码分发优先级）

| 优先级 | 覆盖点 | 用例 |
| --- | --- | --- |
| P0 | **V2 主链路（.List out 与 inplace 全系）**：out :96 / inplace :121 DO_COMPATIBILITY(aclnnForeachAddListV2)，V1（:23-57）仅老包回退层 | 全部 .List 用例（out 与 inplace） |
| P0 | **alpha V2 路径 :67 adaptToDouble→aclScalar**（fp→float / int→int 字面量）；Scalar→0-dim tensor（copy_scalar_to_device :38/:51）仅 V1 回退路径 | dtype×alpha 35 条、L0_008~011 |
| P1 | **inplace .List**（_foreach_add_.List，V2 优先 :121，分批阈值 24） | L0_016/018、L1 inplace×dtype 7 条（本地预期 FAIL：TTK clone 缺陷 torch_backend.py:208） |
| P1 | **inplace .Scalar**（_foreach_add_.Scalar，yaml 已注册 :231-247；**ForeachAddKernelNpuOpApi.cpp 全文（205 行）无 .Scalar 实现函数（仅 .List :23-128 与 .ScalarList :130-204），NPU 路由待上板追踪**） | L0_017（本地 FAIL 于 OnEagerComparison 精度比对：TTK mutable 轮换键为空 utils.py:240-244，kw-only self 未被覆盖，inplace 逐轮累加未复位——与 clone 缺陷不同源的 TTK mutable 键遗漏；原始日志附件 `design/torchForeachAddList/10_L0_017_eager_comparison_trace.log`） |
| P1 | V1 老包回退路径（V2 符号缺失，含 V1 独有 Scalar→tensor 转换） | 上板环境属性触发，用例层不构造，归档标注 |
| P1 | 重载边界：`.Scalar` / `.ScalarList`（scalars 与 self 等长） | L0_013/014、L1 .Scalar/.ScalarList×dtype 各 7 条 |
| P2 | `.Tensor` 重载（other 0 维）：**yaml 无注册（231-247），NPU 路由待上板验证**；CPU 可跑且实测插件 golden PASS | L0_015、L1 .Tensor×dtype 7 条 |
| P2 | **分批边界（:64 阈值 out=16 / inplace=24）**：16 单批上界、32 两整批；**v2 补充 15/17/33（out 阈值±1 与尾批档）、25（inplace 阈值+1 尾批）——触发 :80-85 remaining_count 尾批** | L0_022/023、L1 长度 16 用例、L1_171-174（v2 新增 4 条） |
| P2 | soc 白名单（is_support_nd_out 未命中 → foreach_tensor_add_list_kernel_slow，原设备逐 tensor 慢路径，非 CPU 设备执行） | 上板环境属性触发，用例层不构造，归档标注 |
| P2 | 整型溢出 wrap（alpha 与加法按位宽回绕，golden _reduce_alpha 同位宽归一） | L1 wrap 6 条 |
| P3 | NPU 不支持 dtype（float64/int64）：**上板行为待验证**（fast-route 失败走 slow 逐 tensor 路径，未必达 aclnn 层报 161002） | L2_001/002（本地 CPU golden 兜底 PASS） |
| P3 | PTA/NPU 语义差异：x1/x2 dtype 不一致（CPU type promotion；NPU fast-route 失败走 slow，行为待上板验证） | L2_004 |


## 4. 129/133 场景清单适用性对照（PTA 层）

| 场景组 | 适用性 | 说明 |
| --- | --- | --- |
| Rank 0-8 | 涉及 | 成员 rank 覆盖 0（0 维成员）、1/2/3（rank 多样、异构 list）；中 shape 成员 |
| Rank >8 | 不涉及 | aclnn 0-8 维约束 |
| 空/单元素/小/中 shape | 涉及 | 空张量成员、空列表、(1,) 成员、numel≤8192 成员 |
| 大/超大 shape | 不涉及（用例层不构造） | 遵循 OOM 约束 |
| dtype 7 种 | 涉及 | NPU 支持列表全覆盖 |
| float64/int64/uint16/complex/fp8 | 不涉及（L2 标注） | f64/i64 为 L2 归档（NPU 预期 161002，待上板确认）；complex/fp8 无通路 |
| ND 格式 | 涉及 | torch 张量恒 ND |
| FRACTAL 等排布 | 不涉及 | PTA 层无排布概念 |
| 数值边界（inf/nan/±0/极值/全零/wrap） | 涉及 | L1 30 条数值边界 + 6 条整型 wrap |
| TensorList 输入 | 涉及（本算子核心） | 长度 1~32、异构 shape、异构 rank、空成员、空列表、0 维成员 |
| TensorList 空列表 | 涉及 | L1 空列表 1 条（返回 []） |
| TensorList 长度上下界 | 涉及 | 1/2/4/8/16/32（分批边界逼近） |
| 输入 dtype/shape 不一致 | 涉及（L2） | shape 不一致（预期 RuntimeError）、dtype 不一致（CPU promotion vs NPU 预期 161002 待上板确认）、长度不一致（预期报错） |
| host scalar 参数 | 涉及 | alpha Scalar、.Scalar/.ScalarList 重载 |
| 非连续/offset | 部分涉及 | stride 视图 ✓；storage offset 受 TTK e2e TensorList offset 扁平化缺陷限制（归档标注，普通张量槽不受限） |
| 原地输出（inplace） | 涉及 | _foreach_add_（.List V2 优先 :114-128，V1 仅老包回退 :121）10 条 |
| 输出 shape/dtype | 涉及 | out[i]==x1[i] 同 dtype 同 shape；返回新 TensorList |
| golden oracle | 涉及 | 双链路：--plugin（TorchForeachAddListSpec）/ 无 plugin CPU 同名兜底 |
| 异常/诊断 | 涉及（L2） | dtype 越界、shape/长度不一致 |
| GEIR 动态 shape | 不涉及 | e2e/torch 通路无动态 shape 声明 |
| 正交组合覆盖 | 涉及 | dtype×alpha、dtype×长度、dtype×数值边界、dtype×非连续、dtype×重载、dtype×异构 |

## 5. golden 链路（v2 修订：默认路由与插件适用清单精确化）

**默认路由（TTK golden.py:368-383）**：golden 默认 Enable 分支不传 exec_backend——**即使被测后端是 NPU，默认同 API golden 仍走 CPU 参考实现**；上板若需 NPU 侧同 API 自比对须显式配置（golden-mode NPU 等显式路径）。本地校验（`--backend cpu`，不带 plugin）即默认 CPU 参考实现路径。

**插件适用清单（按 `tests/assets/golden.py:14-19` 注册键 `torch._foreach_add` / `torch._foreach_add.List` 逐类实测）**：
- `.List`（out）用例：插件命中 TorchForeachAddListSpec，正常（上板推荐 `--plugin`）；
- **空列表用例**：插件 `golden(x1, x2, ...)` 取 `x1[0].dtype`（golden.py:102-106）有越界风险——空列表用例**不带 plugin 跑**；
- `.Tensor`（L0_015 实测）：插件 PASS（0 维 other 由 torch._foreach_add 处理）；
- `.Scalar`：插件失败——kwargs 混入 None 键（extra attrs 并入）TypeError；
- `.ScalarList`：插件失败——float 列表被当 TensorList 传入；
- **inplace（`torch._foreach_add_`）：未注册插件键**（`__spec__` 只有 `torch._foreach_add`），不会因该插件签名错位——走默认 CPU 参考实现。

**上板建议命令（按 case 分组）**：
```bash
# .List（out）主链路：带仓内插件
python3 -m ttk e2e -i ttk_torchapi_foreach_add_list_l0_st.csv -t <.List 用例清单> --plugin tests/assets/golden.py
# .Scalar/.ScalarList/空列表/inplace：不带插件（默认 CPU 参考实现；inplace 还需 TTK clone/mutable 修复）
python3 -m ttk e2e -i ttk_torchapi_foreach_add_list_l0_st.csv -t <其余用例清单>
```


## 6. 产物清单

- `testcases/ttk_torchapi_foreach_add_list_l0_st.csv`（33 条）
- `testcases/ttk_torchapi_foreach_add_list_l1_st.csv`（174 条，v2 新增 4 条分批边界）
- `testcases/ttk_torchapi_foreach_add_list_l2_st.csv`（5 条）
- `design/torchForeachAddList/03_参数定义.yaml` ~ `09_coverage_report.md`

## 7. 本地校验结论

- `--validate`：L0 33/33、L1 170/170、L2 5/5 全部 valid。
- `--backend cpu` 实跑（无 plugin，默认 CPU 参考实现 golden）：
  - L0：30/33 PASS——FAIL 3 条均为 inplace 用例但**归因两分**（v2 修订）：L0_016/018（.List）为 TTK TensorList clone 缺陷（torch_backend.py:208 `'list' object has no attribute 'is_contiguous'`）；L0_017（.Scalar）FAIL 于 OnEagerComparison 精度比对——TTK mutable 轮换键为空（utils.py:240-244 未覆盖 kw-only self），inplace 逐轮累加未复位（实测 Actual≈x1+4×5 vs golden x1+5），非 clone 缺陷；
  - L1：alpha 段 50/50、数值边界段 30/30、重载段 20/27（7 FAIL=inplace 7 条 clone 缺陷）、**v2 新增分批边界 4 条：L1_171/172/173（out 15/17/33）PASS、L1_174（inplace 25）FAIL（clone 缺陷，预期内）**；
  - L2：3/5 PASS（FAIL 2 条 = shape 不一致 / list 长度不一致，torch 报错预期内）；f64/int64/dtype 不一致 3 条本地 PASS（CPU 兜底/promotion 语义；上板行为待验证，见覆盖点表 P3）。
