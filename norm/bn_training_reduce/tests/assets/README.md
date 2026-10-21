# BNTrainingReduce regression assets

The Golden uses TensorFlow sufficient_statistics and preserves FP64 reference inputs. The Torch provider retains its input device. Run the small CPU suite with `python test_bn_training_reduce_golden.py` in an environment containing NumPy, Torch and TensorFlow.

`bn_training_reduce_full_regression.csv` contains the accepted native Kernel CSV matrix: 1375 cases, including 1306 nonempty numerical cases and 69 empty/OOB checks. It was executed with seed 42 using package version `bnreduce_full1375_short_c1_20261020_v2`. The terminal receipt SHA256 is `bb8e6c914eba705f7a32876ef4d45c278903710f685775c5605b9927d56d5e85`.

The accepted source closure is pinned by SOURCE41_MANIFEST SHA256 `23784f0d41b5bb8b62c67738ff0178a680a4e7ca3a8b703f3eb7038dad4299e3`. Existing filenames containing `candidate` identify the frozen reduction implementations used by that package. This change preserves their calculations; it applies repository formatting and license headers. Updated Host UTs cover stable group reduction, short C1 routing bounds and cancellation. Historical Host results comprise 33 expected rejections and 7 legal controls; historical GEIR24 used a distinct prototype/package and is not a same-prototype v2 validation.

The CSV SHA256 is `2a933573ae7d5ce3df0363b0e436f149fe223830e78451814df4c15c154fa3ee`. The accepted Golden before repository formatting has SHA256 `42452e5c7687f0d041527ae51c3bb210098c2ca7628a5d4620145246032d3ad9`. No precompiled packages or runtime binaries are included.
