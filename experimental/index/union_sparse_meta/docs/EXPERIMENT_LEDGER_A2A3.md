# A2/A3 formal implementation experiment ledger

Base: d92d077bcdc25e212357fbd1358f7d781a6b7469.
Branch: feature/union-sparse-meta-a2a3-simd. Existing A5 PR is unchanged.
A2 host: chenlinxin@179.166.1.3, Ascend910B3 physical7 correctness / physical5 performance.

| Candidate | Diff / validation | Decision |
|---|---|---|
| 1d1c32c89 | Arch22 registration, packed metadata scan and integer tournament; init signature mismatch in A2 build | Rejected compile, log union_sparse_meta_a2a3_build_ascend910b.log |
| 23dfe37cd | Init signature corrected; A2 binary/package build succeeds, isolated installation succeeds | Compilation evidence only |
| initial DMA | First actual NPU invocation faults; device plog identifies MTE unaligned UB address. Metadata slices had stride129 int32 | Reject; retain exact3 log and exception dump |
| cc20fbb6f / 574044116 | Scalar diagnostic fallback; first compile needed non-const output GlobalTensor. Subsequent invocation completes but full indices differ | Reject; scalar GM writes are not the production solution |
| aligned DMA + semantics | Metadata stride136, n<=128; mask buffer128; explicit pipeline events; group q start includes local offset; causal uses full effectiveQ; request effectiveKV ID filtering; host restrictions aligned to A5 | Minimal NPU W8/16/32:3 passed; full regression running. Not a performance baseline yet |

Raw logs currently retained under /home/chenlinxin/fzy/union_sparse_meta_a2a3_*.log.
Independent remote checkout: /home/chenlinxin/fzy/union_sparse_meta_a2a3_build.
Isolated installation: /home/chenlinxin/fzy/union_sparse_meta_a2a3_install.
Isolated Python wheel: /home/chenlinxin/fzy/union_sparse_meta_a2a3_torch_install.

No A3 hardware results, formal perf results, sanitizer acceptance or convergence claim yet.
## Tiled integer-tree checkpoint

- Packed baseline after alignment/metadata fixes: existing full suite 287 passed (169.15s).
- Runtime UB budget, 32 KiB output ping-pong, Brcb Y8/16, Duplicate Y128,
  vector padding, sequential request progression, int64 output/address arithmetic.
- Tiled full suite: 287 passed (168.92s).
- Independent per-query reference: main315 + edge42 cases, both public wrapper
  and direct formal extension/ACLNN invocation, all three complete int32 outputs.
- All Y/W and K16/17/128/129/512/513/1025, filtered/duplicate/single/switch inputs;
  B4097, effective lengths, G0, disjoint inputs and IDs above2^24 included.
- Actual large-output execution: U4194321, Y128, output2164269640 bytes;
  all541067410 int32 values compared, passed on physical7 (1.445s including checks).
- Candidate snapshot: remote results/tree/ binary + host + SHA256SUMS.
- Performance forward/reverse windows running; no algorithm dispatch accepted yet.