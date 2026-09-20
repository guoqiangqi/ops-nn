# Conv3DTransposeV2 1D polyphase: 64-case verification (2026-09-20)

## Scope and method

- Source: `convbp-1d-perf` at `24e2fb0da`; implementation lives in Conv3DBackpropInputV2 and is invoked by Conv3DTransposeV2.
- Device: Ascend950DT_9592; CANN 9.2.0; TTK kernel binary release mode, seed 42, 10 runs, one test process.
- Input: [64 frozen BF16/NCDHW cases](../../../conv3d_transpose_v2/tests/st/arch35/ttk_kernel_conv3d_transpose_v2_polyphase_1d.csv), SHA256 `315916598547b4b2650b579da57e213a3c187a473ebff0670d30eb19c871936b`. The measured CSV had CRLF line endings (SHA256 `93af6995b8bb41bae3a98c8f45b8c09b186b175cabe1d5fc86d6b4527df0e553`); CSV parsing confirms identical rows and fields after line-ending normalization.
- Candidate binary contains tiling keys `184549380` (40 cases) and `218103812` (24 cases). The candidate `.o` SHA256 is `1ba4920a79850fc6788f0d06bf29dfac3ec31f495cdd94ba8a93959180b65db6`; the host so SHA256 is `345fba8433a55c869b576ee62139b7d3a2187976706031ab6c0f3cd3c3a00c78`.
- The original baseline is an archived binary measurement from 2026-09-18 on the same SoC with five runs. The previous candidate was measured on 2026-09-20 with the same seed and ten-run protocol. These are comparisons against archived measurements, not a freshly paired baseline run.

Reproduce with the fixture above and the Transpose test plugin:

```shell
python3 -m ttk kernel \
  -i conv/conv3d_transpose_v2/tests/st/arch35/ttk_kernel_conv3d_transpose_v2_polyphase_1d.csv \
  --plugin conv/conv3d_transpose_v2/tests/assets \
  -d=false -b=release --compare close --seed 42 --run 10 \
  --device-whitelist=0 --process-count=1 --single-log --dump-on-fail
```

## Results

| Route | Cases | Geometric mean speedup vs original baseline | Cases reaching 3x |
| --- | ---: | ---: | ---: |
| Depthwise | 40 | 2.591x | 10 |
| Dense coarse | 11 | 1.491x | 0 |
| Dense general | 13 | 20.694x | 9 |
| **All** | **64** | **3.594x** | **19** |

All 64 cases passed memory checking and reached the requested BF16 precision threshold of 99.9%; the minimum measured precision was 99.9757%. TTK's stricter `close` rule passed 52/64, so its overall summary reports 52 passes and 12 precision failures. All 64 cases have valid performance measurements and the expected polyphase tiling keys.

The geometric mean speedup against the prior candidate is 0.998x, consistent with this source-layout change preserving the generated kernel binary. The target of **3x on every case is not met**: 45 cases remain below 3x. The slowest ratios are case 51 at 1.058x, case 54 at 1.122x, case 55 at 1.162x, and case 53 at 1.178x. [Per-case results](polyphase-1d-full64-20260920-cases.csv) include latency, route, key, core count, precision and memory status.

The installed CANN host so and BF16 `.o/.json` were backed up before the run and restored afterward; byte comparisons passed for all three files.
