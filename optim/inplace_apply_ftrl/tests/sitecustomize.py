"""Opt-in TTK compilation-cache reduction for flat runtime kernels."""

import os


def _install_ttk_shape_agnostic_cache():
    enabled_ops = {
        name.strip().lower()
        for name in os.getenv("TTK_RUNTIME_SHAPE_AGNOSTIC_OPS", "").split(",")
        if name.strip()
    }
    if not enabled_ops:
        return

    try:
        from ttk.core_modules.testcase_manager.testcase_op import TestcaseOp
    except ImportError:
        return
    if getattr(TestcaseOp, "_shape_agnostic_cache_installed", False):
        return

    original = TestcaseOp.get_compilation_hash

    def get_compilation_hash(self, is_binary=False):
        if not is_binary and self.op_name.lower() in enabled_ops:
            # InplaceApplyFtrl processes a flat element count. Shape, ranges
            # and attributes are runtime tiling/scalar data and do not alter
            # the generated kernel.
            factors = (
                self.op_name,
                self.dyn_input_dtypes,
                self.output_dtypes,
                self.dyn_input_formats,
                self.output_formats,
            )
            return hash(str(factors))
        return original(self, is_binary)

    TestcaseOp.get_compilation_hash = get_compilation_hash
    TestcaseOp._shape_agnostic_cache_installed = True


_install_ttk_shape_agnostic_cache()
