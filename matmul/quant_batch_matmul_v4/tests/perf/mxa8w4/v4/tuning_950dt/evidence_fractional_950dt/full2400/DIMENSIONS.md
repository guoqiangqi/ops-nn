# Shape and dtype breakdown

|Group|Dimension|Bucket|Count|Total change|Mean case change|>3%|Max delta us|
|--|--|--|--:|--:|--:|--:|--:|
|decode_nd_bias|dtype|bf16|150|-30.750%|-27.060%|4|+4.780|
|decode_nd_bias|dtype|fp16|150|-32.454%|-28.588%|4|+1.272|
|decode_nd_nobias|dtype|bf16|150|-30.488%|-26.916%|4|+6.169|
|decode_nd_nobias|dtype|fp16|150|-32.424%|-28.472%|4|+1.781|
|decode_nz_bias|dtype|bf16|150|-11.167%|-9.675%|9|+2.085|
|decode_nz_bias|dtype|fp16|150|-12.657%|-8.462%|10|+4.264|
|decode_nz_nobias|dtype|bf16|150|-9.778%|-8.417%|11|+3.135|
|decode_nz_nobias|dtype|fp16|150|-11.609%|-7.221%|16|+3.059|
|prefill_nd_bias|dtype|bf16|150|-26.257%|-22.764%|0|+1.450|
|prefill_nd_bias|dtype|fp16|150|-28.677%|-23.804%|4|+2.001|
|prefill_nd_nobias|dtype|bf16|150|-26.226%|-22.792%|0|+10.416|
|prefill_nd_nobias|dtype|fp16|150|-28.379%|-23.910%|3|+1.956|
|prefill_nz_bias|dtype|bf16|150|-12.743%|-10.718%|6|+5.353|
|prefill_nz_bias|dtype|fp16|150|-12.817%|-9.872%|7|+5.730|
|prefill_nz_nobias|dtype|bf16|150|-11.451%|-9.773%|10|+7.692|
|prefill_nz_nobias|dtype|fp16|150|-11.568%|-8.853%|6|+3.777|
|decode_nd_bias|KN_bucket|K,N<=1024|56|-20.226%|-17.758%|3|+0.174|
|decode_nd_bias|KN_bucket|K,N>=10000|49|-28.235%|-29.481%|0|-11.787|
|decode_nd_bias|KN_bucket|K<=1024,N>1024|37|-22.965%|-20.899%|2|+1.215|
|decode_nd_bias|KN_bucket|N<=1024,K>1024|37|-34.457%|-26.069%|1|+0.344|
|decode_nd_bias|KN_bucket|other|121|-38.735%|-34.466%|2|+4.780|
|decode_nd_nobias|KN_bucket|K,N<=1024|56|-19.923%|-17.460%|3|+0.211|
|decode_nd_nobias|KN_bucket|K,N>=10000|49|-28.101%|-29.414%|0|-10.552|
|decode_nd_nobias|KN_bucket|K<=1024,N>1024|37|-22.938%|-20.809%|2|+1.257|
|decode_nd_nobias|KN_bucket|N<=1024,K>1024|37|-34.348%|-25.840%|1|+0.398|
|decode_nd_nobias|KN_bucket|other|121|-38.587%|-34.406%|2|+6.169|
|decode_nz_bias|KN_bucket|K,N<=1024|56|-8.254%|-7.299%|13|+1.658|
|decode_nz_bias|KN_bucket|K,N>=10000|49|-14.215%|-11.680%|2|+4.264|
|decode_nz_bias|KN_bucket|K<=1024,N>1024|37|-18.101%|-15.819%|3|+1.203|
|decode_nz_bias|KN_bucket|N<=1024,K>1024|37|-6.969%|-6.895%|0|+0.426|
|decode_nz_bias|KN_bucket|other|121|-7.359%|-7.430%|1|+2.085|
|decode_nz_nobias|KN_bucket|K,N<=1024|56|-8.133%|-7.056%|13|+1.697|
|decode_nz_nobias|KN_bucket|K,N>=10000|49|-13.270%|-10.224%|2|+3.059|
|decode_nz_nobias|KN_bucket|K<=1024,N>1024|37|-17.779%|-15.568%|3|+1.505|
|decode_nz_nobias|KN_bucket|N<=1024,K>1024|37|-5.682%|-5.941%|0|+0.497|
|decode_nz_nobias|KN_bucket|other|121|-5.386%|-5.403%|9|+3.135|
|prefill_nd_bias|KN_bucket|K,N<=1024|56|-16.744%|-14.728%|3|+1.091|
|prefill_nd_bias|KN_bucket|K,N>=10000|49|-27.986%|-26.183%|0|-7.280|
|prefill_nd_bias|KN_bucket|K<=1024,N>1024|41|-26.615%|-26.668%|1|+0.642|
|prefill_nd_bias|KN_bucket|N<=1024,K>1024|41|-31.216%|-25.110%|0|-0.128|
|prefill_nd_bias|KN_bucket|other|113|-25.442%|-24.378%|0|+2.001|
|prefill_nd_nobias|KN_bucket|K,N<=1024|56|-17.342%|-15.423%|2|+0.969|
|prefill_nd_nobias|KN_bucket|K,N>=10000|49|-27.794%|-25.990%|0|+10.416|
|prefill_nd_nobias|KN_bucket|K<=1024,N>1024|41|-26.322%|-26.517%|1|+0.549|
|prefill_nd_nobias|KN_bucket|N<=1024,K>1024|41|-30.886%|-25.009%|0|-0.116|
|prefill_nd_nobias|KN_bucket|other|113|-25.413%|-24.385%|0|+1.956|
|prefill_nz_bias|KN_bucket|K,N<=1024|56|-16.812%|-15.005%|8|+0.824|
|prefill_nz_bias|KN_bucket|K,N>=10000|49|-14.812%|-10.820%|0|+0.582|
|prefill_nz_bias|KN_bucket|K<=1024,N>1024|41|-20.887%|-20.863%|1|+0.922|
|prefill_nz_bias|KN_bucket|N<=1024,K>1024|41|-4.479%|-4.853%|1|+2.168|
|prefill_nz_bias|KN_bucket|other|113|-5.220%|-5.874%|3|+5.730|
|prefill_nz_nobias|KN_bucket|K,N<=1024|56|-15.733%|-13.850%|8|+1.130|
|prefill_nz_nobias|KN_bucket|K,N>=10000|49|-13.499%|-9.472%|0|+7.347|
|prefill_nz_nobias|KN_bucket|K<=1024,N>1024|41|-21.071%|-21.037%|1|+1.240|
|prefill_nz_nobias|KN_bucket|N<=1024,K>1024|41|-4.359%|-4.133%|3|+2.742|
|prefill_nz_nobias|KN_bucket|other|113|-3.835%|-4.622%|4|+7.692|

All M buckets and K/N modulo-128 marginal groups are in dimensions.csv.
Subgroup association alone does not establish a hardware mechanism.
