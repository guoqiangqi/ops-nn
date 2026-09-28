# Shape and dtype breakdown

|Group|Dimension|Bucket|Count|Total change|Mean case change|>3%|Max delta us|
|--|--|--|--:|--:|--:|--:|--:|
|decode_nd_bias|dtype|bf16|150|-27.371%|-20.788%|15|+4.008|
|decode_nd_bias|dtype|fp16|150|-30.064%|-21.943%|17|+5.395|
|decode_nd_nobias|dtype|bf16|150|-28.377%|-23.020%|12|+3.307|
|decode_nd_nobias|dtype|fp16|150|-30.918%|-24.461%|8|+2.013|
|decode_nz_bias|dtype|bf16|150|-10.037%|-9.227%|7|+1.633|
|decode_nz_bias|dtype|fp16|150|-13.109%|-8.395%|11|+1.633|
|decode_nz_nobias|dtype|bf16|150|-8.395%|-8.030%|13|+13.147|
|decode_nz_nobias|dtype|fp16|150|-11.296%|-6.974%|17|+3.373|
|prefill_nd_bias|dtype|bf16|150|-26.150%|-21.610%|3|+10.632|
|prefill_nd_bias|dtype|fp16|150|-27.999%|-22.738%|5|+2.292|
|prefill_nd_nobias|dtype|bf16|150|-26.238%|-22.449%|1|+1.438|
|prefill_nd_nobias|dtype|fp16|150|-28.227%|-23.718%|3|+1.727|
|prefill_nz_bias|dtype|bf16|150|-12.790%|-10.705%|4|+4.974|
|prefill_nz_bias|dtype|fp16|150|-12.614%|-9.401%|10|+9.582|
|prefill_nz_nobias|dtype|bf16|150|-11.385%|-9.556%|9|+10.632|
|prefill_nz_nobias|dtype|fp16|150|-11.766%|-8.467%|9|+8.336|
|decode_nd_bias|KN_bucket|K,N<=1024|56|-13.318%|-10.706%|7|+0.907|
|decode_nd_bias|KN_bucket|K,N>=10000|49|-26.638%|-24.989%|0|+2.058|
|decode_nd_bias|KN_bucket|K<=1024,N>1024|37|-13.901%|-10.189%|9|+4.569|
|decode_nd_bias|KN_bucket|N<=1024,K>1024|37|-33.530%|-24.272%|3|+0.992|
|decode_nd_bias|KN_bucket|other|121|-33.905%|-27.361%|13|+5.395|
|decode_nd_nobias|KN_bucket|K,N<=1024|56|-16.680%|-14.512%|3|+0.805|
|decode_nd_nobias|KN_bucket|K,N>=10000|49|-27.529%|-26.063%|0|+0.949|
|decode_nd_nobias|KN_bucket|K<=1024,N>1024|37|-20.230%|-17.119%|6|+2.013|
|decode_nd_nobias|KN_bucket|N<=1024,K>1024|37|-33.389%|-24.261%|3|+0.969|
|decode_nd_nobias|KN_bucket|other|121|-34.510%|-28.937%|8|+3.307|
|decode_nz_bias|KN_bucket|K,N<=1024|56|-8.585%|-7.565%|12|+1.633|
|decode_nz_bias|KN_bucket|K,N>=10000|49|-13.870%|-11.266%|0|+0.597|
|decode_nz_bias|KN_bucket|K<=1024,N>1024|37|-17.284%|-15.107%|4|+1.633|
|decode_nz_bias|KN_bucket|N<=1024,K>1024|37|-6.950%|-6.884%|0|+0.425|
|decode_nz_bias|KN_bucket|other|121|-7.071%|-7.057%|2|+1.605|
|decode_nz_nobias|KN_bucket|K,N<=1024|56|-8.548%|-7.442%|11|+1.649|
|decode_nz_nobias|KN_bucket|K,N>=10000|49|-11.975%|-9.095%|3|+13.147|
|decode_nz_nobias|KN_bucket|K<=1024,N>1024|37|-17.295%|-14.950%|2|+1.735|
|decode_nz_nobias|KN_bucket|N<=1024,K>1024|37|-5.594%|-5.396%|1|+0.491|
|decode_nz_nobias|KN_bucket|other|121|-5.302%|-5.251%|13|+2.990|
|prefill_nd_bias|KN_bucket|K,N<=1024|56|-14.088%|-11.960%|5|+1.171|
|prefill_nd_bias|KN_bucket|K,N>=10000|49|-27.711%|-25.825%|0|+10.632|
|prefill_nd_bias|KN_bucket|K<=1024,N>1024|41|-25.332%|-24.794%|2|+1.056|
|prefill_nd_bias|KN_bucket|N<=1024,K>1024|41|-31.114%|-25.160%|0|-0.171|
|prefill_nd_bias|KN_bucket|other|113|-24.835%|-23.617%|1|+2.292|
|prefill_nd_nobias|KN_bucket|K,N<=1024|56|-16.470%|-14.586%|3|+1.025|
|prefill_nd_nobias|KN_bucket|K,N>=10000|49|-27.760%|-25.826%|0|-2.940|
|prefill_nd_nobias|KN_bucket|K<=1024,N>1024|41|-26.405%|-26.264%|1|+0.771|
|prefill_nd_nobias|KN_bucket|N<=1024,K>1024|41|-31.008%|-25.137%|0|-0.082|
|prefill_nd_nobias|KN_bucket|other|113|-25.225%|-24.207%|0|+1.727|
|prefill_nz_bias|KN_bucket|K,N<=1024|56|-16.853%|-15.056%|6|+0.819|
|prefill_nz_bias|KN_bucket|K,N>=10000|49|-14.833%|-10.953%|0|-0.407|
|prefill_nz_bias|KN_bucket|K<=1024,N>1024|41|-20.829%|-20.121%|2|+0.906|
|prefill_nz_bias|KN_bucket|N<=1024,K>1024|41|-4.916%|-5.094%|1|+2.158|
|prefill_nz_bias|KN_bucket|other|113|-4.778%|-5.328%|5|+9.582|
|prefill_nz_nobias|KN_bucket|K,N<=1024|56|-15.051%|-13.277%|9|+0.899|
|prefill_nz_nobias|KN_bucket|K,N>=10000|49|-13.657%|-9.630%|0|+4.279|
|prefill_nz_nobias|KN_bucket|K<=1024,N>1024|41|-21.567%|-21.118%|2|+1.117|
|prefill_nz_nobias|KN_bucket|N<=1024,K>1024|41|-3.862%|-3.628%|3|+2.620|
|prefill_nz_nobias|KN_bucket|other|113|-3.553%|-4.191%|4|+10.632|

All M buckets and K/N modulo-128 marginal groups are in dimensions.csv.
Subgroup association alone does not establish a hardware mechanism.
