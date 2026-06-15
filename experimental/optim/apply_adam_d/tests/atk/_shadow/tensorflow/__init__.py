# Shadow stub: TensorFlow coexisting with torch_npu segfaults this box. ApplyAdamD has no TF path
# (and uses ATK kernel+cpu backends only), so we make `import tensorflow` a clean ImportError to keep
# ATK's atb_backend (the only TF consumer) from crashing the process at startup.
raise ImportError("tensorflow disabled for ApplyAdamD ATK run (torch_npu coexistence segfault)")
