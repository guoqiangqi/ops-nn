# SituGluGroupQuant 遗留事项清单（open items）

> 权威记录：独立移植算子（`quant/situ_glu_group_quant/`）、合并版算子（`quant/situ_mx_quant/`）
> 与环境级的全部未闭环事项。每条含现状/证据/建议动作。闭环后请更新本文档并划掉对应条目。
> 关联文档：`port_situ_glu_group_quant.md`（移植记录）、`merge_review_findings.md`（合并审查）、
> `bit_compare_guide.md`（对拍指导）。

---

## 一、算子行为类（继承自 recipes 原样，上游 MoE 场景不触达）

### O1. EPR < 128（groupCount < 4）时 y_scale 静默丢失
- **现状**：`ComputeScaleOcpVF` 的 masked `StoreAlign PACK_B16` 有效载荷 < 8B 时数据不落盘，
  y_scale 输出为 UB 残留（跨运行变化）。
- **证据**：真机扫描（bench scan 模式）：g=1/2/3 输出垃圾且跨运行不同；g≥4 逐字节正确。
- **建议**：若未来需要支持小 EPR，修 kernel scale 存储的最小写粒度；或 tiling 加 EPR≥128 防呆。
- **标记位置**：`op_kernel/arch35/situ_glu_group_quant_base.h` KNOWN LIMITATIONS。
- **责任**：上游 recipes 同源问题（非移植引入），裁定维持原样。

### O2. EPR % 32 ≠ 0 时尾组垃圾（D2）
- **现状**：`groupCount_ = epr_ / 32` 整除截断，尾部不足一组的元素不量化，但 CopyOut 把整行
  y 拷出（尾部为未初始化 UB 数据）；y_scale shape 按 ceil 推导，与 kernel 口径不一致。
- **证据**：kernel 代码审查（`groupCount_` 截断）+ shape 推导对照。
- **建议**：调用方保证 EPR%32==0（MoE 场景 hidden 维天然满足）；若需开放，tiling 加防呆或
  kernel 补尾组处理。
- **标记位置**：同 O1（KNOWN LIMITATIONS）。
- **责任**：上游 recipes 原样，裁定维持。

## 二、验证覆盖类

### O3. torchair 图模式 converter 未真机验证
- **现状**：`torch_extension/graph_convert_situ_glu_group_quant.py` 代码就绪（与 torch.ops
  schema / GE IR 对齐），但本环境未安装 torchair，无法跑 fx2ge 转换链路。
- **建议**：在具备 torchair 的环境跑一次 `torchair` 图模式调用（参考
  `quant/situ_mx_quant/torch_extension/graph_convert_situ_mx_quant.py` 的使用方式），
  确认 GE 节点生成与执行。eager torch.ops 与 C++ GE 建图两条路径均已真机闭环。
- **验收**：一个最小 torchair 脚本调用 → 图编译执行 → 输出与 eager 一致。

### O4. golden 已知容差内差异（c20 已闭环，仅剩硬件 exp 单点）
- **现状**（2026-11-14 更新）：`tests/assets/golden.py` 与真机 22 case 输出比对：
  20 case 逐位全对；c20（NaN 注入）原 34 处 ±0 符号差**已修复**（`5129c5337`：设备对 NaN
  位置恒输出 +0/e4m3 0x00，删除输入符号 XOR 假设，修复后 c20 逐位一致）；余下仅
  c06/c07（同输入）各 1 处硬件 exp 舍入边界 1ulp 差——元素 [25,553] 的 fp32 激活值距
  bf16 舍入中点仅 2e-8，硬件 Exp 近似使其翻转（golden=0x41 vs 板=0x40）。
- **三方验证**：recipes 原算子（hp=true）上板在同元素同样输出 0x40，与移植版逐字节
  一致；golden 对 recipes/移植版两个实现的差异模式（用例/位置/值/scale 全零差异）
  完全相同——属 CPU 参考 vs NPU 硬件指令的固有差异，已在 golden.py 注释 KNOWN
  LIMITATION 记录。scale 22/22 零差异。
- **建议**：无需处理；若追求 100% 逐位，可将激活链 exp 换 glibc expf（ctypes）或
  numpy f64 路径（实验中 np64==libc 位级一致）。
- **状态**：TTK 26/26、torch 6/6、test_each_paths（±1ulp 容差）均 PASS 不受影响。

## 三、合并版专属（`quant/situ_mx_quant/`）

### O5. simplifiedKey optional 段固化（F3）—— ✅ 已闭环（2026-11-11）
- **落地**（group_index 改 OPTIONAL 时一并实施）：`gen_output_json.py` 与
  `gen_binary_info_config.py` 均已增加 `_optional_input_variant_keys` 通用后处理——凡
  opc 输出/算子声明含 optional 输入，自动为每个非空子集生成"实例化"变体 key（在该输入
  声明位插入 `<dtype>,2` 段），惠及全仓所有带 optional 输入的算子。
- **验证**：出包后 binary_info_config 每 binary 自带 8 个 key（4 原生 + 4 个 `9,2/` 变体），
  无需手工补；eager 传 tokens / 不传 tokens 双模式真机跑通。合并版（SituMxQuant）亦可
  直接受益（其 32 个手工 key 的变体已由脚本自动生成）。

## 四、文档与复核类

### O6. 9.2.0 环境复核（你已计划）
- **内容**：
  1) `Reg::ReduceType::MAX` 全限定写法在 9.2.0 编译验证（两版 CANN 语义同一枚举；
     `op_kernel/arch35/situ_glu_group_quant_quant.h` 两处注释已备忘，代码无需改动）；
  2) 可用 `tests/bench/` 对拍工具在 9.2.0 重跑一轮新旧算子比对（流程见
     `docs/bit_compare_guide.md`，本机 9.3.0 已验证 22/22 逐字节一致）。
- **验收**：9.2.0 下编译零改动通过 + 对拍全绿。

### O7. 接口文档补写
- **现状**：`aclnnSituMxQuant.md` / `aclnnSituGluGroupQuant.md`（中英 + torchapi 两份）仍是
  合并前老签名；头文件 doxygen（`aclnn_situ_glu_group_quant.h`）已是完整新签名。
- **建议**：按头文件 doxygen 内容 + `port_situ_glu_group_quant.md` 的属性×路径合法值域矩阵
  落成 md（体例参照仓内其他算子文档）。

## 五、环境与流程类

### O8. pre-push 门禁在本地环境被跳过
- **现状**：`scripts/ci/pre_push_build.sh`（FAST 模式 JIT 全仓构建）在本机 CANN 9.0.0-beta.2
  下必挂——存量算子（`matmul/confidence_head_fused` 等 4 处 `SocVersion::ASCEND350`）与本地
  CANN 版本不兼容（与本次提交内容无关）。历次推送均用脚本官方开关 `SKIP=pre-push-build`
  跳过（比 `--no-verify` 更符合脚本设计意图）。
- **建议**：合并 MR 前在配套 CI 环境完整跑一次门禁；或上游修复那 4 处存量兼容问题后本地恢复。
- **责任**：环境问题，非本分支引入。

### O9. torch 扩展 JIT 的 acl 头顺序修复（已固化，留意回归）
- **现状**：`torch_extension/cann_ops_nn/op_builder/builder.py` 已把 torch_npu 自带 acl 头
  前置（修复 torch_npu 2.12 内置 acl 头与本地 CANN 头混用导致的 JIT 编译失败；该问题影响
  本环境**所有**算子的 torch 扩展，对版本匹配环境无害）。9.3.0 下已验证 torch.ops 6/6。
- **建议**：若未来升级 CANN/torch_npu 后 torch 扩展编译异常，优先检查此顺序。

### O10. CANN 9.3.0 (Ascend_1114) op_build 缺符号 —— ✅ 已闭环（2026-11-14）
- **现象**：9.3.0 下出包/UT 构建报 `op_build: undefined symbol:
  _ZN3ops10OpParamDef16GetInitValueListEv`，曾被误判为 9.3.0 安装损坏并降级 9.0.0-beta.2。
- **根因**：shell 会话 profile 每次自动重载默认 CANN（9.0.0-beta.2）环境，其 lib64 的
  `libopp_registry.so` 在 `LD_LIBRARY_PATH` 中**遮蔽** 9.3.0 同名库（旧版无该符号），
  导致 op_build 加载到错误库。
- **修复**：干净环境构建——`env -i HOME=$HOME TERM=xterm
  PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin bash -c
  'source <9.3.0>/set_env.sh;
  export LD_LIBRARY_PATH=/opt/buildtools/python-3.12.9/lib:/usr/local/dcmi:/usr/lib64:$LD_LIBRARY_PATH;
  bash build.sh ...'`。
- **验证**：9.3.0 下出包成功；host UT 35/35（`--soc=ascend950` 必带，否则 arch35 tiling
  用例不编入，只剩 infershape 9 例）；kernel UT 3/3（AddOpTestCase 首次在 9.3.0 跑通）。
- **意义**：UT/出包不再依赖 9.0.0-beta.2 降级；多 CANN 并存环境构建前先
  `echo $LD_LIBRARY_PATH | grep -c <目标版本>` 自检。

---

## 闭环状态速览

| # | 事项 | 级别 | 状态 |
|---|---|---|---|
| O1 | EPR<128 y_scale 静默丢失 | 功能边界 | 遗留（保真裁定） |
| O2 | EPR%32≠0 尾组垃圾 | 功能边界 | 遗留（保真裁定） |
| O3 | torchair converter 真机验证 | 验证覆盖 | 待环境 |
| O4 | golden c20 ±0（已修复）/硬件 exp 单点 1ulp | 容差内 | c20 ✅ 闭环；1ulp 备查 |
| O5 | simplifiedKey optional 段固化（F3） | 功能 | ✅ 闭环（通用后处理落地） |
| O6 | 9.2.0 复核 | 复核 | 你已计划 |
| O7 | 接口文档 | 文档 | 待补写 |
| O8 | pre-push 门禁本地跳过 | 流程 | 待 CI 环境 |
| O9 | op_builder acl 头顺序 | 已固化 | 留意回归 |
| O10 | 9.3.0 op_build 缺符号（libopp_registry 遮蔽） | 环境 | ✅ 闭环（干净环境构建） |

---

*生成于 2026-11-10。闭环一条划掉一条，保持本文档为唯一权威遗留清单。*
