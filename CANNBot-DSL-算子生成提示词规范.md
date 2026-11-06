# CANN / cannbot-dsl 算子生成提示词规范

> 用途：把「写几个融合算子」这类模糊需求，整理成 AI 能一次做对、可验收、可复现的提示词。
> 本规范由 MoE FFN SiTU 三算子任务（`skill/skill.md`）的实际过程沉淀而来。

## 1. 提示词结构（8 段）

| 段 | 作用 | 必须写清 |
|---|---|---|
| 1 角色 | 限定能力边界 | CANN、cannbot-dsl、Mix/1:2、K3 风格 |
| 2 目标 | 成功定义 | 几个算子、正/反向、交付到哪、验收标准 |
| 3 语义 | 防歧义 | 公式、shape、布局、dtype、边界、默认假设 |
| 4 交付物 | 防漏项 | sample/test/README/catalog/native/CI/workflow |
| 5 参考 | 防跑偏 | 具体文件/PR/样例，说明每个参考看什么 |
| 6 性能 | 防「能跑但没用」 | 基线组成、目标、测量口径 |
| 7 流程 | 防乱序 | 盘点→澄清→方案→实现→测试→提交→rebase |
| 8 输出格式 | 防刷屏/漏结论 | 先理解+问题，后方案，最后结果表+阻塞 |

## 2. 完整模板（占位符版）

```text
你是 CANN 算子工程师，熟悉 cannbot-dsl / AscendC / Ascend 950（arch35）的
Mix 调度、1:2 AIV、UB/L1/L0C/FixPipe、grouped matmul 与 Kimi K3 算子风格。

【任务】
在 {repo} 仓实现 {N} 个 {量化/非量化} {dtype} 融合算子：
1) {op1}：{替代的原图算子}，{是否有 mul/反向}
2) {op2}：...
3) {op3}：...
交付到 {分支/目录}，并接入 {catalog/net k3/native export/torch dispatcher}。

【语义规格】
- 前向：{公式}；{gate/up 切分、beta/linear_beta、activate_left、mul}
- 反向：{公式}；{反向输出，必须列出所有输出及 shape/dtype}
- 布局：weight {逻辑 shape}；group_list {dtype/长度/0 cumsum 1 count}；
  gate_up {layout}；输出 {layout}
- 边界：空专家、sum(group_list)<M、非对齐尾块、非连续拒绝、int32/int64
- 默认假设（待确认项）：{逐条列出，给默认值}

【交付物】
- samples/{category}/{op}/{op}.py + README.md
- test/{category}/{op}/test_{op}.py（FP32 golden，NPU pytest）
- catalog/operators.json + net/k3/network.json + sync_catalog.py --write
- K3 风格：__all__、ProfileSpec、@export、torch.library DEF/Meta/PrivateUse1、
  substitute_in_graph、native sources
- 更新 /home/{user}/skill/{task}/WORKFLOW.md

【参考】（写清每个参考看什么）
- {公式/语义参考}：{path/PR}
- {最接近的 DSL 样例}：{path}（tiling/epilogue/Mix）
- {K3 风格样例}：{path}（ProfileSpec/@export/torch/native）
- {流水/性能参考}：{path}（Cube+Vector 重叠、RingBuffer、staged）

【性能】
- 目标 shape：{...}；设备：{...}；核数：{...}
- 小算子拼接基线：{逐个小算子列出，mul 必须融进 situ kernel}
- 指标：单次 forward + synchronize；warmup+重复取 min/median；
  vector 覆盖率 = 1 - (fused_total - cube_only) / vector_standalone
- 验收：精度优先；性能目标 {70%~95%}；达不到要如实报告并给替代路径

【流程】
1. 先盘点 skill/ 下所有成品（py/tar/rar），diff 出演进关系
2. 先输出理解、假设、待确认问题；确认后再写代码（或明确“直接按假设做”）
3. 先正向、再 mm、再反向；每个算子单测通过再下一个
4. K3 风格对齐 + catalog/native/K3 分组
5. pytest → 目标 shape → 小算子基线对比 → TTK（如需）
6. 提交用 conventional commit；推送私仓；rebase 官方 master；
   中心文件冲突用「官方为 base + 追加本算子 + sync_catalog.py --write」

【输出格式】
- 第一轮：理解 + 假设 + ≤10 个关键问题
- 实现中：文件路径 + 关键设计 + 已过用例
- 结束后：精度表、性能表、vector 覆盖率、阻塞项、下一步
```

## 3. 本次 MoE FFN SiTU 三算子的填好版

```text
你是 CANN 算子工程师，熟悉 cannbot-dsl / Ascend 950（arch35）的 Mix 调度、
1:2 AIV、UB/L1/L0C/FixPipe、grouped matmul 与 Kimi K3 算子风格。

【任务】
在 huangkejie1647/cannbot-dsl 仓实现 3 个非量化 bf16 MoE FFN 融合算子：
1) grouped_matmul_situ_glu：替代 GroupMatmul×2 + ConcatD + SituGlu，含 mul，
   正向额外保存 gate/up；路线专家。
2) grouped_matmul_situ_glu_grad：替代 GMM(down dx) + SituGluGrad，含 mul；
   优先做 down dx + situ 反向的 CV 融合；down dw 不融合。
3) matmul_situ_glu：替代 MatmulV3×2 + ConcatD + SituGluV2，无 mul、无反向；
   共享专家；down projection 保持在融合外。
交付到私仓 feat/moe-ffn-situ-fusion 分支；不交付 ops-transformer。

【语义规格】
前向（activate_left=True）：
  gate, up = split(C, 2, -1)
  situ_a = beta * tanh(gate/beta) * sigmoid(gate)
  up' = linear_beta * tanh(up/linear_beta) (lb>0) else up
  y = situ_a * up' * mul[token]
反向：
  dy_raw = grad_out @ down_weight^T          # (M,N)
  dy = dy_raw * mul                           # 门控/up 梯度用
  grad_gate = dy*up' * sigmoid(g) * ((1-tanh²(g)) + beta*tanh(g)*(1-sigmoid(g)))
  grad_up   = dy*situ_a * (1-tanh²(u/lb)) (lb>0) else dy*situ_a
  grad_mul[i] = sum_j(situ_a[i,j] * up'[i,j] * dy_raw[i,j])   # (M,) fp32
布局：
  weight (2E,N,K) bf16，前 E 片 gate、后 E 片 up；down_weight B 布局 (E,N,Kd)
  group_list (E,) int32/int64，type 0 cumsum / 1 count
  gate_up (2,M,N) bf16，index 0 为 activate_left 分支
  输出：y (M,N) bf16；grad_gate_up (2,M,N) bf16；grad_mul (M,) fp32
边界：空专家、count 尾部不写、非连续拒绝、int32/int64 都接受、
      mM 动态，N/K 目标 3072/3584（64 对齐）
默认假设：weight 前 E gate/后 E up；op2 down weight 用 B 布局；
          op3 只融 mm+situ，down mm 在外；mul 反向由 op2 输出。

【交付物】
- samples/matmul/{op}/{op}.py + README.md
- test/matmul/{op}/test_{op}.py（FP32 golden，NPU pytest；op1 另含 bench）
- catalog/operators.json + net/k3/network.json + sync_catalog.py --write
- K3 风格：__all__、ProfileSpec、@export、torch.library DEF/Meta/PrivateUse1、
  substitute_in_graph、native sources
- 更新 /home/h00940336/skill/moe_ffn_situ_fusion/WORKFLOW.md

【参考】
- 公式：ops-nn activation/situ_glu、situ_glu_grad（master 已合入）
- 最新单 kernel 参考：/home/.../skill/grouped_matmul_situ_glu.py
- 多后端参考：/home/.../skill/grouped_matmul_situ_glu.rar（situ_glu_mul 独立 kernel）
- DSL 基础：samples/matmul/grouped_matmul、samples/matmul/fused_matmul
- K3 风格：samples/attention/quant_mla_prolog、samples/vector/block_attn_res_update_rms_norm
- 流水：samples/attention/flash_kda_staged.py、mega_recurrent_kda.py
- 性能指南：docs/zh/guide/performance.md、cube-and-mix.md
- 分组/专家：samples/mc2/moonep（tokens_per_expert int32/cu_seqlens）

【性能】
目标 shape：M=7683, K=3584, N=3072, E=7；Ascend950PR_958b（32 AIC/64 AIV），
目标 950DT 32 core。
小算子拼接基线：
  op1 = 2×npu_grouped_matmul + torch.cat + situ_glu_mul（mul 融进 kernel）
  op2 = down GMM + situ_glu_grad（输出 grad_gate_up + grad_mul）
  op3 = 2×matmul + torch.cat + situ_glu（无 mul）
测量：单次 forward + torch.npu.synchronize()；warmup 3~5 次，重复 10~100 次，
      取 min/median；固定设备/并发；对比时两边同一口径。
指标：vector 覆盖率 = 1 - (fused_total - cube_only) / vector_standalone；
      承诺 70%，预期 95%。
验收：16 个 pytest 全过；目标 shape 精度通过；覆盖率/延迟如实报告。

【流程】
1. 先盘点 skill/ 下 py/tar/rar 三份成品，diff 演进关系
2. 第一轮输出理解+假设+问题（≤10 个）；确认后按假设做
3. 先 op1 正向 → op3 mm → op2 反向；每个单测通过再下一个
4. K3 风格 + catalog/native/K3 分组；sync_catalog --check
5. pytest → 目标 shape → 小算子基线 → 单 per-tile/两 loop 对比 → TTK（如需）
6. conventional commit → 推私仓 → rebase 官方 master：
   中心文件冲突 = 官方 base + 追加本算子 + sync_catalog.py --write

【输出格式】
第一轮：理解 + 假设 + 关键问题
实现中：文件路径 + 关键设计 + 已过用例
结束：精度表 + 性能表 + vector 覆盖率 + 阻塞 + 下一步

【已知 DSL/性能坑】（提示词里可直接带上）
- vload 不接受 mask；尾块用 update_mask 只用于后续元素运算
- 1D 运行时 slice 不支持；用 2D + None 或 tile_slice
- `dst_subblock` 的单目标 F32→BF16 copy 单次可用但多次会 AICore timeout；
  dual-destination fixpipe 不支持 narrowing；bf16 CV 需要单独确认
- 1:2 Mix 的 AIV 分区用 partition/cv_valid_extent；不要用 is_aic()/is_aiv()
- unit_flag 乘加与搬出必须同时开；direction 一致
- depth!=流水；单次 forward 测量，别把跨迭代重叠算成收益
- 小算子基线的 mul 必须融进 situ kernel，否则对比不公平
```

## 4. 交互流程（推荐）

1. **第一轮只澄清**：理解、假设、问题，不写代码。
2. **第二轮给方案**：接口/公式/布局/交付/性能/风险。
3. **实现**：先正向，再 mm，再反向；每个算子单测通过再下一个。
4. **结果**：精度表、性能表、覆盖率、阻塞、下一步。
5. **提交**：conventional commit → 私仓 → 官方 master rebase → MR。
6. **文档**：每次结果/冲突/结论同步到 skill 的 WORKFLOW.md。

## 5. 验收清单

- [ ] 三个算子接口、公式、shape、dtype、边界与需求方确认
- [ ] 正向 `return_gate_up` / 反向 `grad_gate_up + grad_mul` 两个输出
- [ ] group_list cumsum/count、int32/int64、空专家、尾块
- [ ] K3 风格：ProfileSpec / @export / torch.library / native / net k3
- [ ] pytest 全过（含 int32、空专家、契约）
- [ ] 目标 shape 精度 + 小算子基线同口径性能 + 覆盖率
- [ ] catalog/network/test_config/operator_groups 一致（--check）
- [ ] conventional commit + 私仓 + 官方 master rebase + MR
- [ ] WORKFLOW.md 更新

## 6. 常见反模式

| 反模式 | 后果 |
|---|---|
| 只说「写融合算子」不写公式/布局/输出 | 反复返工 |
| 不区分「假设」和「已确认」 | 错的方向做很久 |
| 性能对比不写基线组成/测量口径 | 结论不可信 |
| 小算子基线不融 mul | 对比不公平 |
| 反向漏掉 mul weight 梯度 | 训练图缺输出 |
| 直接在两 loop 上加单 per-tile | 只剩 0.08ms 收益 |
| 把 FP32 CV 当 bf16 用 | fixpipe narrowing 报错 |
| 用 1D 运行时 slice / vload mask | DSL 直接报错 |
| 不加 --force-with-lease | 覆盖别人提交 |
| 中心文件冲突手工改生成文件 | 生成不一致 |
