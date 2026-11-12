# UnionSparseGen

UnionSparseGen forms the sorted, deduplicated union of the logical KV blocks selected by adjacent queries
within one request. It produces three INT32 outputs:
`unionSparseIdx[H,G,U]`, `unionSparseCount[H,G]`, and `exactMask[H,G,U×128]`.
Bit i of exactMask indicates whether query i in the group can see that KV token, so sharing a union does
not expand the selection of an individual query.

The supported attributes are `blockShape=[1,128]`, `unionSize=8`, `maskType=0/1` (default 0),
`layoutSparsePattern=4`, `isInputIdxSorted=true`, and `residualBlockMode=0`. The defaults are blockShape=[1,128], maskType=0 and the other listed values.
Other combinations are explicitly rejected. Each valid input prefix must be nondecreasing; duplicate IDs
are allowed. Unselected blocks are not added automatically.

When cuQ is present, it specifies query storage boundaries. Without cuQ, both seqUsed tensors are required
and storage consists of B equally sized slots. Effective lengths prefer seqUsed. The numeric values of the
max attributes are ignored and cannot replace missing actual lengths.
`G=Σceil(effectiveQ/8)`, `Lmax=max(1,max ceil(effectiveKV/128))`, and `U=min(8K,Lmax)`.
The low-level G parameter is named `totalqUnionNum / totalq_union_num`; old keyword aliases are not retained.

| Directory | Contents |
|---|---|
| op_api / op_graph | ACLNN, L0, and graph prototype |
| op_host / op_kernel | A2/A5 tiling and device implementations |
| torch_extension | Public Python API, Fake implementation, and native Torch bridge |
| examples | ACLNN example |
| tests/ut, tests/test_*.py | CPU references, validation, and device regression tests |
| tests/st/aclnnUnionSparseGen | ATK YAML, generator, executor, 200-case configuration, and all-NPU composition baseline |

- [ACLNN interface](docs/aclnnUnionSparseGen.md): parameters, length contract, error codes, and C++ examples.
- [Torch interface](docs/torchapi_union_sparse_gen.md): public/low-level APIs, Fake, migration, and calls.
- [Design](docs/design_en.md): data flow, A2/A5 algorithms, UB, output writing, and synchronization.
- [Build and model integration](docs/model_integration_and_build_en.md): isolated installation and runnable examples.
- [ST delivery and reproduction](tests/st/aclnnUnionSparseGen/README.md),
  [validation summary](tests/st/aclnnUnionSparseGen/validation_report.md).

Raw Qwen Y4 unordered TopK and implicit tails are outside the current supported set and cannot be passed
directly. Downstream attention requires separate acceptance. This operator does not wrap attention or change
model routing. There are no A3 hardware validation conclusions.
