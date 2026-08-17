# ApplyCamePart3 NPU/GPU performance validation

Date: 2026-08-19

## Environment and timing

- NPU: `Ascend950PR_9579`, installed `custom_nn` package built from this tree.
- GPU: NVIDIA A100-PCIE-40GB, PyTorch 2.13.0+cu126.
- NPU final comparison: one device, one reused worker, 100 runtime iterations;
  `bin_perf_us` from TTK release-binary profiling.
- GPU final comparison: `torch.compile(fullgraph=True)`, 20 warmups, five groups
  of 100 iterations. Each group is enclosed by CUDA Events on the same stream;
  `gpu_us` is the median per-call elapsed time. Compilation is excluded.

## Case coverage

The fixed set contains 200 cases: 25 shapes by 8 variants. It covers row/column
partitioning, singleton dimensions, 32/64/128 boundaries, vector tails,
rectangles and large squares, optional `global_shape`, and both values of
`use_first_moment`.

- GPU CUDA Events: 200/200 passed.
- NPU release package: all 200/200 cases passed binary matching, four-output
  precision comparison, and memory checks: FP16 67/67, FP32 67/67, and BF16
  66/66.
- The earlier FP16/BF16 binary-match failures were caused by the generated CSV
  retaining the FP32 template's `output_dtypes`. The generator now sets the
  first output dtype to the moment dtype.

## Comparable result

Across all 200 valid, name-matched cases:

| Metric | NPU (us) | GPU (us) | GPU/NPU |
| --- | ---: | ---: | ---: |
| Median | 19.347 | 179.267 | 8.655x |
| Mean | 30.153 | 189.867 | 10.852x |
| Minimum | 4.180 | 138.414 | 2.380x |
| Maximum | 142.435 | 548.454 | 44.008x |

NPU is faster in all 200 comparable cases. Median GPU/NPU is 7.426x for FP16,
9.084x for FP32, and 8.774x for BF16. By element-count bucket it is 13.543x for
<=4096 elements (64 cases), 6.515x for 4097..1,000,000 (120 cases), and 5.152x
for >1,000,000 elements (16 cases). Tiny cases are
launch-bound, so the overall arithmetic mean should not be used alone.

The weakest NPU advantage is the FP32 4097x4097 no-global/no-first-moment case
at 2.380x. The strongest is the FP16 1x1 global/first-moment case at 44.008x.

## Conclusion

The FP16, FP32, and BF16 release binaries demonstrate a consistent performance
advantage over the compiled A100 implementation for this fixed case set. All
200 NPU cases pass precision and memory checks, and every name-matched case is
faster than its A100 counterpart.
