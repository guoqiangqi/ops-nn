# UnionSparseGen 用例设计

## 验收目标

200个合法调用泛化规格，重点 Y128；每项三个完整输出与独立 CPU 集合标杆完全一致。另以每架构5项覆盖所有 key，执行50次确定性和一次 memcheck。内存检测针对融合 kernel，性能对照使用纯 NPU 小算子，二者分开运行。

## 冻结矩阵

- block_y: 128=166, 8=12, 16=11, 4=11
- union_size: 8=122, 16=39, 32=39
- top_k: 16=12, 129=10, 513=11, 17=11, 1=10, 2=10, 7=10, 31=9, 32=9, 33=9, 63=9, 64=9, 65=9, 127=9, 128=9, 255=9, 256=9, 257=9, 511=9, 512=9, 1024=9
- pattern: random=41, overlap=40, duplicates=40, boundary=40, zero=39
- semantics: (True, 0)=53, (False, 1)=50, (False, 0)=49, (True, 1)=48

每项 seed 为20261111+case_id×7919。包含零 count、越界 count 的合法夹取、重复 ID、无效 ID、有效前缀后的非 -1 干扰、空请求、partial group、独立 seqUsedQ/KV、可选 KV 前缀和。mode0保留合法但 causal 后全零的块；mode1按 query 补非完整可见尾部，和显式选块合并 membership，不挤占已选块。

## key 代表项

| 架构 | case_id | Y/W/K | 逻辑域上界 | key / 算法 |
|---|---:|---|---:|---|
| A2 | 0 | 128/8/16 | 128 | 0 OrderedMerge |
| A2 | 1 | 128/8/129 | 1024 | 8 OrderedVector256 |
| A2 | 2 | 8/8/513 | 2048 | 108 OrderedVector512 |
| A2 | 3 | 128/8/16 | 64 | 1 MembershipTable |
| A2 | 4 | 128/8/513 | 1048576 | 2 MembershipAdaptive |
| A5 | 0 | 128/8/16 | 128 | 0 OrderedWarpMerge W8 |
| A5 | 3 | 128/8/16 | 64 | 1 PackedMembership |
| A5 | 4 | 128/8/513 | 1048576 | 2 RadixMembership |
| A5 | 5 | 128/16/17 | 129 | 16 OrderedWarpMerge W16 |
| A5 | 6 | 128/32/17 | 129 | 32 OrderedWarpMerge W32 |

表中是预期分发，必须用实际运行日志核实。case4使用足够长的逻辑域，避免 A5 packed 表整域驻留而无法触达 Radix。case6第一组有32个有效 query，覆盖 bit31；case3包含 count=0 仍需补尾的行。

## 全 NPU 小算子基线

排序方案将选块编码成 `(blockId, querySlot)`，NPU 排序后同时识别相邻块变化和相邻完整键变化。前者给出升序输出位置，后者排除同一 query 的重复块；按 query 位权做整数 scatter_add 等价于 OR，因为重复项已排除。再根据每组 causal 边界生成 token mask。

稠密方案直接 scatter 到 `(group, block, querySlot)` 的 occupancy，重复项饱和为存在关系后按 query 位权归约，再压紧有块位置。所有计算都用 NPU 张量算子完成，稠密方案仅作为资源允许时的另一个有效基线。整数求和溢出的符号位与 int32 bit31 表示一致。

两方案均支持输入无序、重复、count边界、有效长度和尾部；不会把输出容量误作真实 union count。校验包含 padding，不只比较 count 范围内的结果。

## 额外同规模合成集合

10项：Y128/W8，Q=KV16384/K16 和 Q2048/KV262144/K512，各覆盖 random/overlap、residual0/1；均无序输入。逐 query 从 causal 可见域内无放回采样；mode1只选完整可见块，overlap 使用每组首行的共享选择，随后各行只打乱顺序。另加2项有序、不补尾的 Q=KV16384/K16 random/overlap，保留旧有序模型路径的性能对照。该集合在200项 ATK之外单独计数，不混报为真实模型数据。

## 证据要求

保存源码 HEAD、设备/API/tiling二进制 SHA、输入输出 SHA、ATK JSON/xlsx及日志、正反两窗全部原始样本、实际 key 日志、确定性次数和 memcheck kernel 条目。精度失败或实际无 kernel 检测不能算通过。性能以两种有效小算子中更快者对照，含 CPU fallback 的探索计时不纳入结论。
