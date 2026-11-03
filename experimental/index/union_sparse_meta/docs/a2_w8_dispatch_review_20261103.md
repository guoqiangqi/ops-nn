# UnionSparseMeta W8：最小分派修复与 A2/A5 对比（2026-11-03）

本轮未发现精度错误，修复了几处明显的错误分派。A2 真实 prefill 正式调用仍比 A5 慢约1.51–1.68倍，不能宣称已追平A5或达到性能上限。原生组件参照没有显示本算子存在普遍的数量级异常；真实 prefill 的归并/压紧与控制成本仍需后续专项优化。

## 改动与范围

源码基线为 `4cdd42667`，候选为 `writer_cost67`。生产代码只改 arch22 同一文件内的三处表达式：允许W8在table可用时评估已有streaming路径；允许W8使用小于vector batch的writer tile；共同输出成本权重由words/16改为words/128。后者是经过A/B校准的经验工作单位，不是硬件周期或带宽公式。UB预算、10%预测收益门槛、整数精度、归并实现、writer、完整padding和三个输出契约均未改。

本轮性能范围为 `unionSize=8`、`blockY=8/16/128`。现有W16/32冻结兼容后端保留，未做它们的新性能验收。没有新增B/H/K/seqlen公共白名单。A5 arch35源码和binary保持此前版本。

## A2 最小修复收益

以下均为正式ACLNN桥接调用的event时间，单位µs；范围列出正/反两个窗口的中位数。每个窗口warmup5、repeat50、3组，收益判定要求两窗的组范围均改善超过5%，相邻规格无超过5%的稳定退化。

| W8规格 | 修复前 | 修复后 |
| --- | ---: | ---: |
| Y8/K1025/Q512 | 483.04–485.23 | 295.63–315.49 |
| Y16/K1025/Q512 | 441.71–443.20 | 275.55–276.55 |
| Y128/K1025/Q512 | 277.59–278.88 | 248.24–250.05 |
| Y16/K513/Q480/count≤129 | 220.59–221.24 | 70.01–73.93 |
| Y128/K513/Q56 | 455.86–456.39 | 147.74–148.31 |

31个聚焦合成规格：16项稳定改善、0项稳定退化；2个真实dump规格没有超过5%的稳定变化。小case的单窗波动保留在原始记录中。Y16/K128、129初轮有5–9%的调用变慢迹象，针对这两例重测后未复现稳定退化；各5次BasicInfo kernel中位数分别为45.78→45.18µs、49.36→47.30µs。没有把其波动原因归结为已证实的CPU或频率问题。

基线profile中，Y8/K1025、Y16/count129、Y128少group的scalar占比约96%、93%、91%。修复后对应约39.90%、50.73%、45.40%；Y128少group的vector占比约61.76%。pipe指标可以重叠，不能相加作为时间分解。BasicInfo对应Y16/count129约58.00µs，Y128少group约148.28µs；单次profile用于归因和binary核验，验收仍以上述双窗口为准。

## 同输入 A2 / A5

两边使用相同生成器、seed、输入tensor SHA256和三个完整输出golden；G/U/E、实际union数与输出字节数也逐项一致。真实dump仅用于Y8；Y16/128使用按对应粒度生成的合法输入。

| W8规格 | 输出MB | A2正式event µs | A5正式event µs | A2/A5耗时比 |
| --- | ---: | ---: | ---: | ---: |
| Y8/K513/Q512 | 4.72 | 78.22–78.55 | 551.80–551.82 | 0.14 |
| Y8/K1025/Q512 | 4.72 | 295.63–315.49 | 709.24–710.28 | 0.43 |
| Y16/K513/Q512 | 4.46 | 84.36–84.84 | 441.73–442.09 | 0.19 |
| Y16/K1025/Q512 | 4.46 | 275.55–276.55 | 532.13–532.66 | 0.52 |
| Y128/K513/Q512 | 4.23 | 81.91–81.95 | 127.50–127.99 | 0.64 |
| Y128/K1025/Q512 | 4.23 | 248.24–250.05 | 187.03–188.12 | 1.33 |
| Y16/K513/Q480/count≤129 | 16.74 | 70.01–73.93 | 414.57–414.62 | 0.17 |
| Y16/K513/Q480/2行有效 | 16.74 | 70.16–72.18 | 409.31–410.52 | 0.17 |
| Y128/K513/Q56 | 14.82 | 147.74–148.31 | 1670.41–1672.30 | 0.09 |

| 真实Y8/W8 | A2正式event µs | A5正式event µs | A2/A5耗时比 |
| --- | ---: | ---: | ---: |
| K512 | 1096.77–1097.18 | 718.41–730.19 | 1.51 |
| K513 | 1236.62–1240.98 | 726.58–746.50 | 1.68 |

真实输入为H=1、Q=KV=16384，G=2048、U=2048，三个公共输出共151,003,136 bytes，padding约62.9%。K513是按原协议append-current-region后的输入。dump SHA256为 `c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef`。

A2为Ascend910B3、物理卡3、CANN9.2.0、driver26.1.1、Python3.10/PyTorch2.7.1+cpu/torch_npu2.7.1.post8；A5为Ascend950PR V100、物理卡3、CANN9.2.0-beta.2、driver25.7.rc1.7、Python3.12/PyTorch2.12.0+cpu/torch_npu2.12.0。软件栈及硬件均不同，不能将耗时比解释为纯硬件代差。正式event包含launcher和输出分配；public wrapper的event/wall及正式wall也完整保存在JSON中。

BasicInfo独立样本中，真实K513 kernel为A2 1244.50µs / A5 726.05µs，block dim为40/56，采样频率1800/1650MHz，支持真实dump存在设备侧差距这一判断。A5工具提示部分subblock可能缺动态插桩信息，本轮只使用其BasicInfo，不声明A5 pipe统计完整。

A5卡4/5/6在设备初始化阶段失败，日志为507033/TsdOpen/HDC；未启动算子。换卡1后出现其他用户进程，该窗口排除性能结论。最终卡3采样前后空闲，周期监控未观察到foreign PID；卡1结果和失败日志均保留。

## A2 同规模原生组件参照

使用同一真实输入容量和E，独立核对每个组件输出，计时口径仍为warmup5/repeat50/3组和正反两个窗口。

| 真实输入规格 | bounded FP32分组排序 µs | int32 membership scatter µs | 三完整输出padding µs |
| --- | ---: | ---: | ---: |
| K512 | 403.67–404.21 | 7525.45–7525.68 | 63.56–64.13 |
| K513 | 408.06–418.80 | 7550.54–7552.23 | 63.45–63.45 |

排序只合并顺序，不生成membership/causal/公共输出；本dump的合法ID小于2048，因此这个FP32组件可精确表示，不能推广为通用int32实现。scatter使用CPU预先完成的过滤/行内去重index和bit（这部分成本不计时），计时包括device table清零和scatter；它输出dense membership表，不输出排序union和exactMask。padding仅按同样151MB输出形状填-1/0。它们不是等价完整算子，不能将时间相加或相减来推导UnionSparseMeta的阶段成本，也不能把zero时间当HBM峰值或理论下界。

9个合成同规模参照还包含原生int32 sort；trace确认其为 `aclnnSort_SortAiCpu_Sort`，K1025样本约52.8ms，故不将它作为高效SIMD排序基线。bounded FP32路径实际为 `aclnnSort_SortAiCore_Sort`；scatter为 `aclnnScatterAdd_ScatterElements_ScatterElementsV2`，K1025样本kernel约537µs。

仓库依据：`index/top_k_top_p_sample/op_kernel/top_k_top_p_sort_cumsum.h:142` 使用耗尽暂停MrgSort及GetMrgSortResult消费数，随后GatherMask拆分key/value；这是现有streaming归并的借鉴依据。`index/scatter_elements_v2/op_kernel/scatter_elements_v2.h:72` 等路径仍有逐索引GetValue/SetValue更新。两者均注册ascend910b/ascend910_93。本轮原生组件实测来自已安装CANN9.2.0的ACLNN，未重新编译这些仓库算子，不能声称已安装binary逐行对应当前checkout。

## 验证、证据和限制

31个合成规格覆盖全部Y、K128/129/512/513/1024/1025/1026/4097、随机/重叠/分布突变、少有效行与少count、少group、合法大ID、H2、空request、effective length和partial group。每个输入都在public wrapper及正式torch extension/ACLNN入口比较三个完整int32输出（含padding）。新收录的8例小基准另以precision-only执行一次；它们属于上述31例，不重复计数。

对新启用的W8 streaming路径，物理卡7运行Y8/K1025和Y128/K1025各memcheck/synccheck/initcheck，共6项严格检查，每项至少3次实际检查且均No error detected，并有独立完整输出验证。使用独立插桩binary `writer_san68`；它不用于release性能计时。本轮无新增搬运/同步算法，未扩展到全量racecheck。

运行时msprof dump的release `.o` 与实际安装文件SHA256逐字节一致：
- A2 `writer_cost67`: `02eb6fbfed42aca4640c7c944274895fa0b2210b547fa11fa678c72838f3dfa3`。
- A5: `cad44073b1d266a78ca7ae50cf9fb01650b643c606055ecdb7de6900566c0673`。

保持原有接口桥接包，实际重编kernel和host tiling并安装到独立vendor；没有将只重编调用示例当作算子更新。交付源码与被测header的可编译内容一致，仅补充解释性注释。

本轮没有复跑287/384/309全矩阵、>2GiB输出、A3编译/上板或GBSA端到端；既有版本的记录不冒充本轮验收。不能给出当前版本的TPS或A3性能结论。剩余明确差距是实际Y8 prefill约1.24ms对A5约0.74ms，以及Y128/K1025约249µs对A5约188µs。它们仍有优化空间，但本轮保持三处分派修复，不继续扩展新算法。

实测结论：普通W8聚焦集合已消除若干明显不合理的标量回退，性能表现具有同规模A2组件参照支撑；真实prefill尚未达到A5水平。理论分析：vector归并、分段OR和控制依赖仍可能改进。尚未验证：更大范围的性能最优性、完整业务SLA和A3结果。

## 复现入口

A2根目录 `R=/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102`。基线vendor为 `results/installs/minimal_tail64`，最终为 `results/installs/writer_cost67`。复用接口wheel目录 `results/release_fb8223a5f/torch_install`；每个进程使用新的shell，runner明确绑定并核验vendor。新构建须使用唯一tag，不覆盖被测安装。

```bash
export USM_INSTALL_PATH=$R/results/installs/writer_cost67
export USM_TORCH_INSTALL_PATH=$R/results/release_fb8223a5f/torch_install
bash $R/scripts/program_final.sh 3 bench_w8_dispatch.py --out w8_forward.json
bash $R/scripts/program_final.sh 3 bench_w8_dispatch.py --reverse --out w8_reverse.json
```

完整聚焦集合及A/B脚本见证据包：`windows_cost67.sh`、`windows_typical.sh`、`windows_final67.sh`；A5为`cross_platform_review_v2.sh`和`monitor_a5.sh`。构建为`build_writer_cost.sh`，插桩为`build_instrumented68.sh`，严格工具审计为`check_dispatch_sanitizers.sh`。初轮构建缺少现有dos2unix辅助路径，补充`/home/chenlinxin/bin`后重编成功，错误日志保留。

A2原始证据在 `$R/results/cross_platform_review/`，包含所有候选、失败/波动窗口、profile、native trace、JSON、实际binary dump、`FINAL_AUDIT.json`及独立A5证据包。候选67的各集合比较在`cost67/candidate_comparison.json`。A5根目录为 `/home/bartonfang/union_sparse_meta_a2_optimization_regression_20261102`。源码提交和可移植归档的最终hash见本轮交付manifest；未推送或修改现有PR。
