#!/usr/bin/env python3
"""One-request xpu-server smoke test for the strict compiled competitor."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19090)
    parser.add_argument("--ttk-root", type=Path, default=Path("/home/c00947812/ops-test-kit"))
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(args.ttk_root))
    from ttk.config.loader import load_config
    from ttk.remote.dispatcher import dispatch_to_remote

    plugin = Path(__file__).with_name("apply_came_part3_xpu_plugin.py").resolve()
    load_config(str(Path(__file__).with_name("ttk_xpu.conf.yaml")))
    u = np.arange(6, dtype=np.float32).reshape(2, 3) / 10
    m = np.arange(6, dtype=np.float16).reshape(2, 3) / 20
    scalars = [np.array([1e-6], np.float32), np.array([0.9], np.float32),
               np.array([1.0], np.float32), np.array([2.0], np.float32)]
    global_shape = np.array([2, 3], np.int64)
    result = dispatch_to_remote(
        "apply_came_part3",
        [u, m, *scalars, global_shape],
        input_names=["u", "m_in", "eps", "beta1", "clip_threshold", "sum_square_u", "global_shape"],
        op_type="ApplyCamePart3",
        provider="torch",
        attrs={"use_first_moment": True},
        endpoint_host="127.0.0.1",
        endpoint_port=args.port,
        tenant_id="applycame_strict_smoke",
        timeout=900,
        max_retries=5,
        mode=3,
        spec_search_roots=[str(plugin.parent)],
        execution_type="spec",
        spec_module=plugin.stem,
        spec_class="ApplyCamePart3TestSpec",
        spec_file=str(plugin),
        return_result=True,
        runtime=3,
        param_order=["u", "m_in", "eps", "beta1", "clip_threshold",
                     "sum_square_u", "global_shape", "use_first_moment"],
    )
    assert len(result.outputs) == 4, len(result.outputs)
    assert result.perf and isinstance(result.perf.get("device_us"), (float, int)), result.perf
    print({"outputs": [tuple(item.shape) for item in result.outputs],
           "perf": result.perf, "api": result.api,
           "fullgraph_required": True, "eager_fallback": False})


if __name__ == "__main__":
    main()
