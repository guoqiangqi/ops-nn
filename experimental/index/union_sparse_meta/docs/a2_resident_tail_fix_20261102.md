# A2/W8 驻留归并尾窗口：最小性能修复

基线为96efa01b8，生产实现为fb8223a5f；候选tag为`minimal_tail64`。本轮只修改`PreferVectorWork`的一处成本估计，不改公共接口、归并算法、UB布局、writer或tiling。

原模型对每个输入run都计64单位，1-ID尾窗口也按满窗口计费。驻留路径改为每run计32单位固定成本，另按aggregate occupied vector tile计32单位数据成本。streaming保留原估计，10%预测收益门槛保留，不按测试标签分派。

Y16/W8/Q480/KV2097152、每group两行有效时，K512的模型决策不变；K513的向量估计由478降到446单位，使比较从`50940 < 50778`（假）变为`50620 < 50778`（真），进入已有且经过验证的向量路径。以上是模型计算，不是硬件耗时。

## A2实测

物理卡3映射逻辑0，CANN9.2.0、Ascend910B3；独立vendor，实际重编kernel和tiling，复用接口未变的最终torch桥接包。正式调用event，warmup5/repeat50/3组，正反序：

| 两行有效、随机输入 | 基线正/反序 | 修复后正/反序 |
| --- | --- | --- |
| K512 | 68.20 / 67.20us | 69.94 / 66.26us |
| K513 | 218.07 / 219.14us | 65.47 / 69.57us |
| K514 | 218.07 / 219.31us | 67.82 / 64.83us |
| K520 | 220.45 / 221.28us | 68.00 / 65.37us |

K513正式调用约加速3.15–3.33倍。14个合成形状：6项稳定改善、0项稳定退化；三个完整int32输出逐位比较，含padding，Python wrapper和正式ACLNN桥接均通过。覆盖相邻K511/512/513/514/520、随机/高重复、count129、Y8/Y128控制，以及H2、空request、effective length、partial group和合法大于2^24的ID。

真实Y8/W8 dump仅作退化检查：K512基线1092.37/1093.13us，候选1085.85/1087.65us；K513基线1242.06/1245.68us，候选1241.77/1246.79us。无超过5%的稳定变化。

目标K513的msprof BasicInfo单次采样：kernel217.70us→53.58us。它用于核对kernel变化与实际加载binary，不代替双窗口验收。msprof导出的运行`.o`与安装`.o`逐字节SHA相同：基线`01bf6241ce9a5266c2342ad1d3a8755571beeddffb9a67afa2581df7166f37d9`，候选`6b2bc0fd40a1f8bb3bd4404a809f7fabe948c9e669366fa710535038f73a1fc0`。

## 验证范围与复现

按本轮“最小测试”要求，仅测14个合成形状及2个真实dump规格，未复跑完整287/384/309矩阵或A3/A5回归。首轮小case有明显单窗波动；显式设置与原基准一致的4个CPU线程后重新运行完整小集合，结果如上，首轮记录仍保留，不断言波动原因。最初补充大ID输入的KV前缀总量超int32范围，基线在输入生成时拒绝，已修正并隔离该无效窗口。

Y16/count129仍约220us，Y128大U/少group仍约456us，K1025未专项优化；不把本次台阶修复描述成这些场景均已解决。

远端根目录为`/home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102`，安装为`results/installs/minimal_tail64`，复测tag的安装仅是其symlink。最终对比为`results/minimal_tail64_repeat_{tail_min,real_min}_comparison.json`；运行binary及kernel时延为`results/minimal_tail64_runtime_profile.json`。构建和运行脚本为`scripts/build_minimal_tail.sh`、`windows_minimal_tail_repeat.sh`、`profile_minimal_tail.sh`；聚焦测试为`tests/bench_resident_tail.py`。原始日志、源码diff及JSON保留于本轮独立证据包。
