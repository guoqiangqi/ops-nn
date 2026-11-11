# GroupedSituMxQuant 遗留事项清单（open items）

> 权威记录：独立移植算子（`quant/grouped_situ_mx_quant/`）、合并版算子（`quant/situ_mx_quant/`）
> 与环境级的全部未闭环事项。每条含现状/证据/建议动作。闭环后请更新本文档并划掉对应条目。
> 关联文档：`port_grouped_situ_mx_quant.md`（移植记录）、`merge_review_findings.md`（合并审查）、
> `bit_compare_guide.md`（对拍指导）。

---

## 一、算子行为类（继承自 recipes 原样，上游 MoE 场景不触达）

### O1. EPR < 128（groupCount < 4）时 mxscale 静默丢失
- **现状**：`ComputeScaleOcpVF` 的 masked `StoreAlign PACK_B16` 有效载荷 < 8B 时数据不落盘，
  mxscale 输出为 UB 残留（跨运行变化）。
- **证据**：真机扫描（bench scan 模式）：g=1/2/3 输出垃圾且跨运行不同；g≥4 逐字节正确。
- **建议**：若未来需要支持小 EPR，修 kernel scale 存储的最小写粒度；或 tiling 加 EPR≥128 防呆。
- **标记位置**：`op_kernel/arch35/grouped_situ_mx_quant_base.h` KNOWN LIMITATIONS。
- **责任**：上游 recipes 同源问题（非移植引入），裁定维持原样。

### O2. EPR % 32 ≠ 0 时尾组垃圾（D2）
- **现状**：`groupCount_ = epr_ / 32` 整除截断，尾部不足一组的元素不量化，但 CopyOut 把整行
  y 拷出（尾部为未初始化 UB 数据）；mxscale shape 按 ceil 推导，与 kernel 口径不一致。
- **证据**：kernel 代码审查（`groupCount_` 截断）+ shape 推导对照。
- **建议**：调用方保证 EPR%32==0（MoE 场景 hidden 维天然满足）；若需开放，tiling 加防呆或
  kernel 补尾组处理。
- **标记位置**：同 O1（KNOWN LIMITATIONS）。
- **责任**：上游 recipes 原样，裁定维持。

## 二、验证覆盖类

### O3. torchair 图模式 converter 未真机验证
- **现状**：`torch_extension/graph_convert_grouped_situ_mx_quant.py` 代码就绪（与 torch.ops
  schema / GE IR 对齐），但本环境未安装 torchair，无法跑 fx2ge 转换链路。
- **建议**：在具备 torchair 的环境跑一次 `torchair` 图模式调用（参考
  `quant/situ_mx_quant/torch_extension/graph_convert_situ_mx_quant.py` 的使用方式），
  确认 GE 节点生成与执行。eager torch.ops 与 C++ GE 建图两条路径均已真机闭环。
- **验收**：一个最小 torchair 脚本调用 → 图编译执行 → 输出与 eager 一致。

### O4. golden 已知容差内差异（不阻塞，记录备查）
- **现状**：`tests/assets/golden.py` 与真机 22 case 输出比对：20 case 逐位全对；
  c20（NaN 注入）34 处 ±0 符号差（数值等价，is_close 判等）；c07（131072 元素）单点
  1 个 fp8 1ulp 差（`torch.exp` 与硬件 exp 的舍入边界翻转，fp8 容差内吸收）。
- **建议**：无需处理；若追求 100% 逐位，可将激活链 exp 换 glibc expf（ctypes）或
  numpy f64 路径（实验中 np64==libc 位级一致）。
- **状态**：TTK 12/12 PASS 不受影响。

## 三、合并版专属（`quant/situ_mx_quant/`）

### O5. simplifiedKey optional 段固化（F3）
- **现状**：opc 生成的 simplifiedKey 不含 optional 输入（expert_tokens）的 int64 段，
  合并版 grouped 路径 eager 实调用时 regInfo 匹配失败（161001）；真机验证靠手工给安装包
  `binary_info_config.json` 补 32 个含 `9,2` 段的 key 跑通。独立移植版因 expert_tokens
  必选**天然无此问题**。
- **建议（二选一，待裁定）**：
  a) `scripts/kernel/binary_script/gen_output_json.py` 通用后处理——凡 binary.json inputs 含
     optional 条目的算子，自动为每条 key 生成"optional 出现"的变体 key（影响面：全仓
     带 optional 输入的算子，收益同样惠及全仓）；
  b) 合并版算子局部后处理脚本。
- **验收**：重打包后不改安装包 json，eager grouped 用例直接跑通。

## 四、文档与复核类

### O6. 9.2.0 环境复核（你已计划）
- **内容**：
  1) `Reg::ReduceType::MAX` 全限定写法在 9.2.0 编译验证（两版 CANN 语义同一枚举；
     `op_kernel/arch35/grouped_situ_mx_quant_quant.h` 两处注释已备忘，代码无需改动）；
  2) 可用 `tests/bench/` 对拍工具在 9.2.0 重跑一轮新旧算子比对（流程见
     `docs/bit_compare_guide.md`，本机 9.3.0 已验证 22/22 逐字节一致）。
- **验收**：9.2.0 下编译零改动通过 + 对拍全绿。

### O7. 接口文档补写
- **现状**：`aclnnSituMxQuant.md` / `aclnnGroupedSituMxQuant.md`（中英 + torchapi 两份）仍是
  合并前老签名；头文件 doxygen（`aclnn_grouped_situ_mx_quant.h`）已是完整新签名。
- **建议**：按头文件 doxygen 内容 + `port_grouped_situ_mx_quant.md` 的属性×路径合法值域矩阵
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

---

## 闭环状态速览

| # | 事项 | 级别 | 状态 |
|---|---|---|---|
| O1 | EPR<128 mxscale 静默丢失 | 功能边界 | 遗留（保真裁定） |
| O2 | EPR%32≠0 尾组垃圾 | 功能边界 | 遗留（保真裁定） |
| O3 | torchair converter 真机验证 | 验证覆盖 | 待环境 |
| O4 | golden ±0/单点 1ulp | 容差内 | 无需处理（备查） |
| O5 | 合并版 simplifiedKey 固化 | 功能 | **待裁定** |
| O6 | 9.2.0 复核 | 复核 | 你已计划 |
| O7 | 接口文档 | 文档 | 待补写 |
| O8 | pre-push 门禁本地跳过 | 流程 | 待 CI 环境 |
| O9 | op_builder acl 头顺序 | 已固化 | 留意回归 |

---

*生成于 2026-11-10。闭环一条划掉一条，保持本文档为唯一权威遗留清单。*
