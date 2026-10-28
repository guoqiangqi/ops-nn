# Held-out MACAQ accuracy

**MACAQ lowers CPU-reference model perplexity by 23.7% versus ordinary W4A4 (33.4286 → 25.4962), and lowers actual NPU projection NMSE against both native scaling presets on all nine fixed projections.** The model pilot and kernel latency sweep are separate experiments. The online MACAQ transform is fused with quantization and matmul; calibration and weight transformation are offline. Competitive latency is demonstrated for the reported small-batch workloads, not every shape or end-to-end model execution.

These experiments compare calibrated MACAQ against ordinary MXFP4 W4A4. The independent NPU baseline quantizes both original BF16 weights and activations with native `npu_dynamic_mx_quant` (block32 E2M1, round-to-even) and calls `npu_quant_matmul`. Both supported FP4 scaling presets, `scale_alg=0` and `scale_alg=2`, are evaluated with their default type maximum. These presets were fixed before evaluation; neither was selected or tuned on the held-out results.

## Actual NPU projection outputs

Nine projections were fixed before evaluation: q, up and down projections at layers 0, 14 and 27 of Qwen/Qwen3-0.6B. Calibration used 1,024 WikiText-2 training tokens; evaluation used 1,024 separate test tokens. ops-nn, the TileLang standard API, the TileLang prepared callable and native alg0 matched their respective CPU algorithm references exactly for all 36 outputs. Nine additional native alg2 matmul outputs matched CPU decoding of their actual FP4 codes/scales within BF16 rtol=atol=1/128. MACAQ reduced NMSE against both native presets in all nine projections. ops-nn zero-padded unsupported K/N pairs to supported shapes and sliced the original output columns; these padded calls support an accuracy claim only. TileLang ran the original dimensions.

![Projection accuracy](accuracy-npu-projections.png)

| Projection | Native alg0 NMSE | Native alg2 NMSE | MACAQ NMSE, all interfaces | Reduction vs alg0 | Reduction vs alg2 |
|---|---:|---:|---:|---:|---:|
| L0 down_proj | 0.030517 | 0.031154 | 0.018509 | 1.65x | 1.68x |
| L0 up_proj | 0.032722 | 0.040139 | 0.018919 | 1.73x | 2.12x |
| L0 q_proj | 0.012962 | 0.011487 | 0.005795 | 2.24x | 1.98x |
| L14 down_proj | 0.034110 | 0.037999 | 0.021642 | 1.58x | 1.76x |
| L14 up_proj | 0.027275 | 0.030853 | 0.016969 | 1.61x | 1.82x |
| L14 q_proj | 0.014667 | 0.016256 | 0.007577 | 1.94x | 2.15x |
| L27 down_proj | 0.021753 | 0.019562 | 0.004722 | 4.61x | 4.14x |
| L27 up_proj | 0.021788 | 0.025911 | 0.008336 | 2.61x | 3.11x |
| L27 q_proj | 0.014878 | 0.017160 | 0.007907 | 1.88x | 2.17x |

## Grouped arithmetic on real projection fixtures

The same preselected down projections at layers 0, 14 and 27 also exercise the grouped kernels. Each fixture replicates its calibrated weights and diagonal into four identical expert banks. This is arithmetic coverage on real held-out projection inputs, not an MoE-model quality evaluation or an independent accuracy dataset. M=1024 and K=3072 are unchanged; zero weight columns pad N from 1024 to 2048 for TileLang and to the supported 7168 for ops-nn. Outputs are sliced back to the original 1024 columns. These padded calls make no runtime claim.

All 24 grouped outputs match their CPU algorithm references exactly: native CANN algorithms 0/2, MACAQ regular and prepared-16 calls with contiguous or alternating-16 routes, and MACAQ prepared-128 / ops-nn calls with valid contiguous 256-row expert runs. The adaptive TileLang kernel is explicitly confirmed as the selected prepared-16 implementation. All six MACAQ checks per projection have identical NMSE, lower than both native presets.

| Projection | Native grouped alg0 NMSE | Native grouped alg2 NMSE | MACAQ grouped NMSE |
|---|---:|---:|---:|
| Layer 0 down | 0.030517 | 0.031154 | 0.018509 |
| Layer 14 down | 0.034110 | 0.037999 | 0.021642 |
| Layer 27 down | 0.021753 | 0.019562 | 0.004722 |

[Grouped raw outputs](accuracy-grouped-dynamic.json) · [Grouped source/protocol metadata](accuracy-grouped-dynamic.metadata.json).

[Current dense projection data](accuracy-npu-dynamic-final.json) · [Current dense source/runtime metadata](accuracy-npu-dynamic-final.metadata.json).


## CPU model reference pilot

All 196 decoder linear projections were quantized. Embeddings and the LM head remained BF16 in every arm. The test used the first 16,384 held-out WikiText-2 tokens, 1,024-token contexts, and 16,368 scored next-token predictions. Calibration used 1,024 training tokens. MACAQ hyperparameters were fixed: alpha=0.75, ridge=1, eight flip iterations and exponent offsets (1,0,-1). No hyperparameters were tuned on the held-out tokens. The ordinary quantizer in this model pilot uses scale algorithm 0; algorithm 2 model perplexity has not been measured.

![CPU model perplexity](accuracy-perplexity.png)

| Model reference | Perplexity |
|---|---:|
| BF16 | 21.3111 |
| Ordinary MXFP4 W4A4 (alg0) | 33.4286 |
| MACAQ W4A4 | 25.4962 |

This is a one-model CPU reference pilot using the Ascend BF16 transform/quantization rules. It is not a full-dataset perplexity result, full-model NPU execution, or a model-throughput measurement. The nine NPU projection checks validate the arithmetic bridge; they do not turn this CPU pilot into an NPU perplexity run.

Runtime and accuracy are separate experiments. No joint model-level speed-and-accuracy claim is made from these results.
