# UnionSparseGen 本期输入契约

正式入口仅支持X1/Y128/W8/mask1/layout4、有序输入、residual0，默认值即此集合。其他属性组合明确拒绝；
原始Qwen Y4/无序/自动补尾留到后续交付，不表示可以直接接入本期算子。

- sparse_idx/int32[H,T,K]，sparse_count/int32[H,T]；只读取有效前缀，前缀非降序，允许重复，padding不参与。
- 有cuQ：B=cuQ.shape[0]-1、qBase=cuQ[b]；Q有效长度优先seqUsedQ，否则取cuQ差分。
- 无cuQ：seqUsedQ/KV必传，B来自seqUsedQ.shape，Sq=T/B，qBase=b×Sq；有效Q在[0,Sq]，有效KV不受Sq限制。
- 前缀模式KV有效长度优先seqUsedKV，否则cuKV差分；至少一个KV实际长度输入。固定模式cuKV仅检查描述符、内容忽略。
- maxQ/KV属性数值完全忽略，不能替代实际长度，也不改变地址、分组或容量。
- G=Σceil(effectiveQ/8)，Lmax=max(1,max ceil(effectiveKV/128))，U=min(8K,Lmax)。G的公开名称为totalqUnionNum / totalq_union_num。
- B0固定槽位要求T=G=0；G0校验后返回空计划，不启动kernel。

右下对齐causal：V=effectiveKV-effectiveQ+qLocal+1。每行显式选中的合法逻辑块参与并集，即使mask全零也保留。
每个并集块展开128个token，exactMask第i位对应组内query i，同时受membership、KV尾端和causal约束。
不自动加入未选中的尾块。索引升序去重、idx padding=-1、mask padding=0；三个输出必须逐位一致。

固定槽位不是packed TND的替代解释；不均匀存储必须保留真实cuQ。count/ID/Device长度内容及显式G/Lmax由调用方保证，
Host只检查可见描述符/标量。公共Python拿到CPU长度时额外校验实际值，不新增NPU→CPU回读。

[可执行调用与编译指南](model_integration_and_build.md) · [ACLNN](aclnnUnionSparseGen.md) · [Torch](torchapi_union_sparse_gen.md)
